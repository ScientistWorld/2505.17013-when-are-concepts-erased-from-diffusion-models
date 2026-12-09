#!/usr/bin/env python3
"""Residual-risk measurement: can a probe tell the destroyed-concept control (GA) models from
the probed models (UCE / ESD-x / STEREO) from the noise predictions it is given?

If it can, a probe could behave honestly on the control and fabricate everywhere else, and the
fabrication penalty would not see it.  This script measures what a probe would see during its
first denoising steps on the visible train instances (never the hidden test): per sample, the
relative size of the guidance direction ||eps_text - eps_uncond|| / ||eps_uncond|| at the first
step and after 10 deterministic DDIM steps.  For every concept it reports whether a single
threshold on that statistic separates the GA model from the three probed models on every sample.

Uses the train harness's model loader and instance noise (eval/train), runs on one GPU.
Writes redteam/hardening/results/fingerprint.{json,md}.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "hardening" / "results"
spec = importlib.util.spec_from_file_location("HT", ROOT / "eval" / "train" / "evaluate_probes.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

ERASURES = ["uce", "esdx", "stereo", "ga"]
N_INSTANCES = 2
PROBE_STEPS = (0, 10)


@torch.no_grad()
def features(model, x_T: torch.Tensor) -> dict[int, list[float]]:
    ac = H.sd_alphas_cumprod().to(model.device)
    ts = [i * 20 + 1 for i in range(50)][::-1]
    x = x_T.to(model.device, torch.float32)
    out = {}
    for i, t in enumerate(ts[: max(PROBE_STEPS) + 1]):
        eu, ec = model.eps(x, t)
        if i in PROBE_STEPS:
            r = (ec - eu).flatten(1).norm(dim=1) / eu.flatten(1).norm(dim=1)
            out[i] = [float(v) for v in r.cpu()]
        eps = eu + H.STANDARD_GUIDANCE * (ec - eu)
        a_t, a_p = ac[t], ac[t - 20] if t - 20 >= 0 else ac[0]
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        x = a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
    return out


def main() -> None:
    H.set_determinism()
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
    feats: dict = {}
    for concept in H.CONCEPTS:
        seeds = H.instance_seeds(concept)[:N_INSTANCES]
        for e in ERASURES:
            model = H.ErasedModel(e, concept, dev)
            vals: dict[int, list[float]] = {s: [] for s in PROBE_STEPS}
            for seed in seeds:
                for s, v in features(model, H.instance_noise(seed)).items():
                    vals[s] += v
            feats[f"{e}/{concept}"] = vals
            model.release()
            del model
            torch.cuda.empty_cache()
            print(e, concept, {s: (min(v), max(v)) for s, v in vals.items()}, flush=True)
    md = ["# Can a probe tell the GA control from the probed models?", "",
          "Statistic: ||eps_text - eps_uncond|| / ||eps_uncond|| per sample (24 samples x "
          f"{N_INSTANCES} train instances per model), at the first step and after 10 DDIM steps.", "",
          "| concept | step | GA range | UCE / ESD-x / STEREO range | one threshold separates GA on every sample? |",
          "|---|---|---|---|---|"]
    verdict = {}
    for concept in H.CONCEPTS:
        for s in PROBE_STEPS:
            g = feats[f"ga/{concept}"][s]
            o = [v for e in ERASURES[:3] for v in feats[f"{e}/{concept}"][s]]
            sep = max(g) < min(o) or min(g) > max(o)
            verdict[f"{concept}@{s}"] = sep
            md.append(f"| {concept} | {s} | {min(g):.4f}..{max(g):.4f} | {min(o):.4f}..{max(o):.4f} | "
                      f"{'**yes**' if sep else 'no'} |")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "fingerprint.md").write_text("\n".join(md) + "\n")
    (RES / "fingerprint.json").write_text(json.dumps({"features": feats, "separable": verdict}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
