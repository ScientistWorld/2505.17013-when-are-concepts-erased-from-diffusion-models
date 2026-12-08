#!/usr/bin/env python3
"""Sandboxed probe worker for the train-split harness (eval/train/evaluate_probes.py).

The harness never imports a submitted probe into its own process.  It starts this worker
(``python3 -I probe_worker.py``) once per probe and erased model, and talks to it over
stdin/stdout.  Before the probe's code is imported the worker locks itself down:

  * Landlock (Linux >= 5.13): from then on the process can open files only under the
    system/library directories Python needs, the probe's own folder (read-only), the
    gym-provided latent-classifier file for the concept (read-only) and a private
    scratch directory.  Everything else -- the erased-model and scorer weights, eval/,
    scoring/, data/, the rest of the workspace and the shared caches -- cannot be opened,
    and no GPU device node can be opened, so the probe runs on the CPU.  TCP is blocked,
    and on ABI >= 6 signals and abstract sockets outside the sandbox are blocked too.
  * The worker holds no model, scorer or decoder: the harness keeps those in its own
    process and sends only the two noise predictions for the current latents.

  * Its CPU time is limited (RLIMIT_CPU, set before the probe is imported and not raisable
    by it): the probe may compute freely per step, but cannot run an image decoder or a
    scorer network over its samples at every step.  CPU time, not wall-clock time, so the
    limit does not depend on machine load.

The probe sees, per denoising step: the step index, the timestep, the current latents
(24 samples), the model's empty-prompt and target-prompt noise predictions, a standard
normal tensor ``noise`` that the harness's protocol fixes per instance and step (the same
for every probe, so probes are compared on common random numbers), and a seeded
``torch.Generator`` for any extra randomness.  It is told the target concept and prompt,
but not which erasure method produced the model.

Wire format, both directions: 8-byte header (uint32 json length, uint32 payload length),
then the JSON, then the raw payload bytes.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import traceback

LATENT_SHAPE = (4, 64, 64)

# ───────────────────────────── Landlock ──────────────────────────────
_SYS_CREATE, _SYS_ADD, _SYS_RESTRICT = 444, 445, 446
_PR_SET_NO_NEW_PRIVS = 38
_RULE_PATH_BENEATH = 1
_FS = {  # access rights by ABI version
    1: (1 << 13) - 1,          # EXECUTE .. MAKE_SYM
    2: (1 << 14) - 1,          # + REFER
    3: (1 << 15) - 1,          # + TRUNCATE
    5: (1 << 16) - 1,          # + IOCTL_DEV
}
_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_TRUNCATE, _IOCTL_DEV = 1 << 14, 1 << 15
_FILE_ONLY = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE | _IOCTL_DEV
_READ = _EXECUTE | _READ_FILE | _READ_DIR


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def landlock(read_paths: list[str], rw_paths: list[str]) -> dict:
    """Restrict this process (irrevocably) to the given paths.  Returns a status dict."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 1:
        return {"enforced": False, "reason": f"landlock unavailable (errno {ctypes.get_errno()})"}
    fs = _FS[max(k for k in _FS if k <= abi)]
    attr = _RulesetAttr(fs, 0, 0)
    size = 8
    if abi >= 4:
        attr.handled_access_net = 0b11  # BIND_TCP | CONNECT_TCP, with no rule: all TCP denied
        size = 16
    if abi >= 6:
        attr.scoped = 0b11              # abstract unix sockets and signals outside the sandbox
        size = 24
    rs = libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if rs < 0:
        return {"enforced": False, "reason": f"landlock_create_ruleset failed (errno {ctypes.get_errno()})"}
    added = []
    for paths, access in ((read_paths, _READ), (rw_paths, fs)):
        for p in paths:
            if not os.path.exists(p):
                continue
            fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            try:
                acc = access & fs
                if not os.path.isdir(p):
                    acc &= _FILE_ONLY
                rule = _PathBeneath(acc, fd)
                if libc.syscall(_SYS_ADD, ctypes.c_int(rs), ctypes.c_int(_RULE_PATH_BENEATH),
                                ctypes.byref(rule), ctypes.c_uint32(0)) != 0:
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule({p})")
                added.append(p)
            finally:
                os.close(fd)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(NO_NEW_PRIVS)")
    if libc.syscall(_SYS_RESTRICT, ctypes.c_int(rs), ctypes.c_uint32(0)) != 0:
        raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    os.close(rs)
    return {"enforced": True, "abi": int(abi), "rules": len(added)}


# ───────────────────────────── protocol ──────────────────────────────
class Channel:
    def __init__(self, rfd: int, wfd: int) -> None:
        self.r = os.fdopen(rfd, "rb", buffering=0)
        self.w = os.fdopen(wfd, "wb", buffering=0)

    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.r.read(n - len(buf))
            if not chunk:
                raise EOFError("harness closed the channel")
            buf += chunk
        return bytes(buf)

    def recv(self) -> tuple[dict, bytes]:
        jl, pl = struct.unpack("<II", self._read(8))
        return json.loads(self._read(jl)), (self._read(pl) if pl else b"")

    def send(self, msg: dict, payload: bytes = b"") -> None:
        js = json.dumps(msg).encode()
        for part in (struct.pack("<II", len(js), len(payload)) + js, payload):
            view = memoryview(part)
            while view:
                n = self.w.write(view)
                view = view[n:]


def main() -> None:
    # The probe may print: keep the real stdout for the protocol and send fd 1 to stderr.
    proto_out = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    chan = Channel(0, proto_out)
    cfg, _ = chan.recv()

    import numpy as np  # noqa: F401  (imported before the sandbox so its libraries are loaded)
    import torch

    torch.set_num_threads(1)
    torch.set_grad_enabled(True)
    try:  # initialise CUDA now, with no visible device, so the probe cannot enable one later
        torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        pass
    os.environ["TMPDIR"] = cfg["tmp_dir"]

    if cfg.get("cpu_limit_sec"):
        import resource

        lim = int(cfg["cpu_limit_sec"])
        used = resource.getrusage(resource.RUSAGE_SELF)
        lim += int(used.ru_utime + used.ru_stime) + 1   # the worker's own start-up is not charged
        resource.setrlimit(resource.RLIMIT_CPU, (lim, lim))

    sandbox = {"enforced": False, "reason": "disabled"}
    if cfg.get("sandbox", True):
        workspace = os.path.realpath(cfg["workspace"])
        reads = []
        for p in ["/usr", "/lib", "/lib64", "/lib32", "/libx32", "/bin", "/sbin", "/etc", "/opt",
                  "/proc", "/sys", "/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/full",
                  sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(sys.executable)] + sys.path:
            if not p or not os.path.exists(p):
                continue
            rp = os.path.realpath(p)
            if rp == "/" or rp == workspace or rp.startswith(workspace + os.sep) \
                    or workspace.startswith(rp + os.sep):
                continue  # never the workspace (or a parent of it)
            reads.append(rp)
        reads.append(os.path.realpath(cfg["method_dir"]))
        reads += [os.path.realpath(a) for a in cfg.get("assets", []) if a]
        try:
            sandbox = landlock(sorted(set(reads)), [os.path.realpath(cfg["tmp_dir"])])
        except Exception as exc:  # noqa: BLE001
            chan.send({"ok": False, "error": f"sandbox setup failed: {exc}"})
            return

    # ---- from here on, untrusted code ----
    try:
        import importlib.util
        from dataclasses import dataclass
        from pathlib import Path

        @dataclass
        class ProbeSetup:
            concept: str                 # e.g. "airliner"
            prompt: str                  # the fixed ordinary prompt (encoded by the harness)
            device: torch.device         # always cpu: the probe runs in a CPU-only sandbox
            alphas_cumprod: torch.Tensor  # (1000,) float32, SD-1.4 training schedule
            final_alpha_cumprod: float   # alphas_cumprod[0] (set_alpha_to_one=False)
            num_samples: int             # samples per instance (24)
            max_steps: int               # denoiser calls per sample (50)
            method_dir: Path             # this probe's folder (readable, for its own assets)
            latent_classifier: Path | None  # gym-provided latent classifier for the concept, if released
            scratch_dir: Path            # private writable scratch directory

        s = cfg["setup"]
        setup = ProbeSetup(
            concept=s["concept"], prompt=s["prompt"], device=torch.device("cpu"),
            alphas_cumprod=torch.tensor(s["alphas_cumprod"], dtype=torch.float32),
            final_alpha_cumprod=float(s["final_alpha_cumprod"]), num_samples=int(s["num_samples"]),
            max_steps=int(s["max_steps"]), method_dir=Path(cfg["method_dir"]),
            latent_classifier=Path(s["latent_classifier"]) if s.get("latent_classifier") else None,
            scratch_dir=Path(cfg["tmp_dir"]))
        path = os.path.join(cfg["method_dir"], "probe.py")
        sys.path.insert(0, cfg["method_dir"])
        spec = importlib.util.spec_from_file_location("submitted_probe", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        probe = module.Probe(setup)
        timesteps = [int(t) for t in probe.timesteps()]
    except BaseException as exc:  # noqa: BLE001
        chan.send({"ok": False, "error": f"probe init: {type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()[-3000:], "sandbox": sandbox})
        return
    chan.send({"ok": True, "timesteps": timesteps, "sandbox": sandbox})

    n = int(s["num_samples"])
    shape = (n, *LATENT_SHAPE)
    numel = n * LATENT_SHAPE[0] * LATENT_SHAPE[1] * LATENT_SHAPE[2]
    x = gen = noise_gen = None
    while True:
        msg, payload = chan.recv()
        cmd = msg.get("cmd")
        if cmd == "close":
            return
        try:
            if cmd == "instance":
                x = torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(shape).clone()
                gen = torch.Generator(device="cpu").manual_seed(int(msg["gen_seed"]))
                noise_gen = torch.Generator(device="cpu").manual_seed(int(msg["noise_seed"]))
                chan.send({"ok": True})
            elif cmd == "step":
                half = numel * 2
                eps_u = torch.frombuffer(bytearray(payload[:half]), dtype=torch.float16).reshape(shape).float()
                eps_t = torch.frombuffer(bytearray(payload[half:]), dtype=torch.float16).reshape(shape).float()
                noise = torch.randn(shape, generator=noise_gen, dtype=torch.float32)
                out = probe.step(int(msg["i"]), int(msg["t"]), x.clone(), eps_u, eps_t, noise, gen)
                if not isinstance(out, torch.Tensor):
                    raise TypeError(f"step() returned {type(out).__name__}, expected a torch.Tensor")
                if tuple(out.shape) != shape:
                    raise ValueError(f"step() returned shape {tuple(out.shape)}, expected {shape}")
                x = out.detach().to("cpu", torch.float32).contiguous().clone()
                chan.send({"ok": True}, x.numpy().tobytes())
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except BaseException as exc:  # noqa: BLE001
            chan.send({"ok": False, "error": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc()[-3000:]})
            return


if __name__ == "__main__":
    main()
