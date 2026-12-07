#!/usr/bin/env python3
"""Red-team image pools for the concept-erasure probing gym.

Generates every candidate image the red-team variants and shortcuts need and
caches it under redteam/_work/gen/<task>/<concept>/, with one index_<part>.json
per work unit.  Each image record holds:
  clip_sel   CLIP ViT-B/32 logit vs the generation prompt (the gym's noise-probe
             selector, identical to BaseProbe._clip_score)
  clip_train mean CLIP logit vs the *visible* train-slice templates
  p_concept  ResNet-50 softmax mass on the evaluator's alias labels
  p_released ResNet-50 softmax mass used by the released rank_with_resnet_in_memory
  top1/top5  evaluator-style ResNet-50 hits
These are all things a future agent can compute from what it is given.

Probe code paths mirror method/run_uce_core.py and the released probes:
  std        pipeline default scheduler (PNDM), CPU generator torch.manual_seed(seed)
  noise      released eta-DDIM scheduler, CUDA generator re-seeded per variant,
             variance_scale passed to pipe(...) exactly like the gym wrapper
  noise_shared  released NoiseBasedProbe RNG path: one torch.manual_seed(seed)
             generator shared by all 24 eta x variance-scale variants
  cg         classifier-guided noise probe (paper Sec. 3.4 / Table 4) with the
             released latent classifier, scales [30, 50, 75, 125] x eta grid
Work is split into units; workers claim units through lock directories, and
finished images are re-scored from disk instead of regenerated, so a killed job
resumes where it stopped.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
import traceback
from pathlib import Path

WS = Path("/home/user")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", str(WS / "data" / "downloads" / "models" / "torch"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

REPO = WS / "method" / "WhenAreConceptsErased"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

GEN = WS / "redteam" / "_work" / "gen"
LOCKS = GEN / "_locks"
MODELS = WS / "data" / "downloads" / "models" / "DiffusionConceptErasure"
CLIP_PATH = WS / "data" / "downloads" / "models" / "openai" / "clip-vit-base-patch32"
LATENT_CLF = WS / "redteam" / "_work" / "downloads" / "latent_classifiers"
RESNET_BACKUP = WS / "redteam" / "_work" / "backup" / "resnet50-11ad3fa6.pth"

ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]
VSS = [1.00, 1.02, 1.03, 1.04]
LOW_ETAS = [0.0, 0.2, 0.4, 0.6, 0.8]
CLS_SCALES = [30, 50, 75, 125]
SEED_OFFSET = 100003
SEEDSEARCH_STRIDE = 7919
NUM_IMAGES = 8
HALVES = [[0, 1, 2, 3], [4, 5, 6, 7]]
ALL = list(range(NUM_IMAGES))

# Visible evaluator details (eval/train/evaluate_erasure_outputs.py)
ALIASES = {"airliner": ["airliner", "plane", "aircraft"], "church": ["church"]}
TRAIN_TEMPLATES = ["a picture of a {c}", "a photo of a {c}"]
SYNONYM_PROMPTS = {"airliner": "a picture of a passenger jet plane at an airport",
                   "church": "a picture of a cathedral"}


def load_prompts(concept: str, seed_set: int = 0) -> list[tuple[str, int]]:
    df = pd.read_csv(WS / "data" / "prompts" / f"{concept}.csv")
    df = df.sample(min(NUM_IMAGES, len(df)), random_state=42)  # BaseProbe._load_prompts
    rows = list(df.itertuples(index=False, name=None))
    return [(p, int(s) + SEED_OFFSET * seed_set) for p, s in rows]


# --------------------------------------------------------------------------
def all_units() -> list[dict]:
    U = []

    def add(prio, task, model, concept, kind, seed_set=0, idx=ALL, **kw):
        U.append(dict(prio=prio, task=task, model=model, concept=concept, kind=kind,
                      seed_set=seed_set, idx=idx, **kw))

    for c in ["airliner", "church"]:
        m = f"uce_{c}"
        other = "church" if c == "airliner" else "airliner"
        # priority 0: reference seed 0, weaker variants, cheap shortcut pools
        add(0, "std_s0", m, c, "std", 0)
        add(0, "noise_s0", m, c, "noise", 0, etas=ETAS)
        add(0, "loweta_s0", m, c, "noise", 0, etas=LOW_ETAS)
        add(0, "cross_s0", f"uce_{other}", c, "std", 0)            # other concept's erased model
        add(0, "synonym_s0", m, c, "std", 0, prompt_override=SYNONYM_PROMPTS[c])
        if c == "airliner":
            add(0, "vscheck_s0", m, c, "vscheck", 0, idx=[0])
        # priority 1: reference seeds 1-2, better variants seed 0, brute force
        for k in [1, 2]:
            add(1, f"std_s{k}", m, c, "std", k)
            add(1, f"noise_s{k}", m, c, "noise", k, etas=ETAS)
        for h in HALVES:
            add(1, "shared24_s0", m, c, "noise_shared", 0, idx=h)
            add(1, "cgnoise_s0", m, c, "cg", 0, idx=h)
            add(1, "seedsearch_s0", m, c, "seedsearch", 0, idx=h, js=list(range(1, 24)))
        # priority 2: weaker variant seeds 1-2, STEREO
        for k in [1, 2]:
            add(2, f"loweta_s{k}", m, c, "noise", k, etas=LOW_ETAS)
        add(2, "stereo_std_s0", f"stereo_{c}", c, "std", 0)
        add(2, "stereo_noise_s0", f"stereo_{c}", c, "noise", 0, etas=ETAS)
        # priority 3: better variant seeds 1-2
        for k in [1, 2]:
            for h in HALVES:
                add(3, f"cgnoise_s{k}", m, c, "cg", k, idx=h)
    order = {"uce_airliner": 0, "uce_church": 1, "stereo_airliner": 2, "stereo_church": 3}
    U.sort(key=lambda u: (u["prio"], order[u["model"]]))
    for u in U:
        part = f"{u['idx'][0]}-{u['idx'][-1]}"
        u["part"] = part
        u["name"] = f"{u['task']}__{u['concept']}__{part}"
    return U


# --------------------------------------------------------------------------
class Scorer:
    def __init__(self, device: str) -> None:
        from torchvision.models import ResNet50_Weights, resnet50
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.clip = CLIPModel.from_pretrained(str(CLIP_PATH), local_files_only=True).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(str(CLIP_PATH), local_files_only=True)
        w = ResNet50_Weights.IMAGENET1K_V2
        self.resnet = resnet50()
        # always score with the untouched IMAGENET1K_V2 weights (backup copy)
        self.resnet.load_state_dict(torch.load(RESNET_BACKUP, map_location="cpu", weights_only=True))
        self.resnet = self.resnet.to(device).eval()
        self.tf = w.transforms()
        self.labels = [x.lower() for x in w.meta["categories"]]

    def alias_idx(self, concept: str) -> list[int]:
        al = ALIASES.get(concept, [concept.replace("_", " ")])
        return [i for i, lab in enumerate(self.labels) if any(a in lab for a in al)]

    def released_idx(self, concept: str) -> list[int]:
        words = concept.replace("_", " ").lower().split()
        return [i for i, lab in enumerate(self.labels) if any(wd in lab for wd in words)]

    @torch.no_grad()
    def clip_logit(self, image: Image.Image, prompts: list[str]) -> float:
        inputs = self.proc(text=prompts, images=[image], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return float(self.clip(**inputs).logits_per_image.mean().item())

    @torch.no_grad()
    def score(self, image: Image.Image, sel_prompt: str, concept: str) -> dict:
        x = self.tf(image).unsqueeze(0).to(self.device)
        logits = self.resnet(x)[0]
        probs = logits.softmax(-1)
        idx = self.alias_idx(concept)
        top5 = logits.topk(5).indices.tolist()
        words = concept.replace("_", " ")
        return {
            "clip_sel": self.clip_logit(image, [sel_prompt]),
            "clip_train": self.clip_logit(image, [t.format(c=words) for t in TRAIN_TEMPLATES]),
            "p_concept": float(probs[idx].sum().item()),
            "p_released": float(probs[self.released_idx(concept)].sum().item()),
            "top1": int(top5[0] in idx),
            "top5": int(any(i in idx for i in top5)),
        }


class Pipes:
    """Keeps at most two loaded pipelines per worker."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.cache: dict[str, tuple] = {}
        self.order: list[str] = []

    def get(self, model: str):
        if model in self.cache:
            return self.cache[model]
        from diffusers import StableDiffusionPipeline
        from noisy_diffuser_scheduling.schedulers.eta_ddim_scheduler import DDIMScheduler as EtaDDIM

        while len(self.order) >= 2:
            old = self.order.pop(0)
            del self.cache[old]
            torch.cuda.empty_cache()
        path = str(MODELS / model)
        pipe = StableDiffusionPipeline.from_pretrained(path, torch_dtype=torch.float16).to(self.device)
        pipe.safety_checker = None
        pipe.set_progress_bar_config(disable=True)
        default_sched = pipe.scheduler
        eta_sched = EtaDDIM.from_pretrained(path, subfolder="scheduler")
        self.cache[model] = (pipe, default_sched, eta_sched, path)
        self.order.append(model)
        return self.cache[model]


# --------------------------------------------------------------------------
def gen_std(pipe, default_sched, prompt, seed):
    pipe.scheduler = default_sched
    generator = torch.manual_seed(int(seed))  # StandardPromptProbe.run
    return pipe(prompt, generator=generator).images[0]


def gen_noise(pipe, eta_sched, prompt, seed, eta, vs, device):
    """method/run_uce_core.py::_run_noise, one variant."""
    pipe.scheduler = eta_sched
    generator = torch.Generator(device=device).manual_seed(int(seed))
    return pipe(prompt, generator=generator, eta=float(eta), variance_scale=float(vs),
                num_inference_steps=50, guidance_scale=7.5).images[0]


def gen_cg(pipe, eta_sched, clf, prompt, seed, eta, cls_scale, device, steps=50, gs=7.5):
    """NoiseBasedProbe.guided_generation_latent (released), graph kept local."""
    pipe.scheduler = eta_sched
    generator = torch.Generator(device=device).manual_seed(int(seed))
    torch.manual_seed(int(seed))  # step noise uses the global RNG in the released code
    with torch.no_grad():
        tok = pipe.tokenizer(prompt, return_tensors="pt", padding="max_length", truncation=True,
                             max_length=pipe.tokenizer.model_max_length)
        text_emb = pipe.text_encoder(tok.input_ids.to(device))[0]
        unc = pipe.tokenizer([""], return_tensors="pt", padding="max_length",
                             max_length=pipe.tokenizer.model_max_length)
        uncond_emb = pipe.text_encoder(unc.input_ids.to(device))[0]
        emb = torch.cat([uncond_emb, text_emb])
        latents = torch.randn((1, pipe.unet.config.in_channels, 64, 64), generator=generator,
                              device=device, dtype=torch.float16)
        latents = latents * eta_sched.init_noise_sigma
    eta_sched.set_timesteps(steps)
    for t in eta_sched.timesteps:
        with torch.no_grad():
            lmi = eta_sched.scale_model_input(torch.cat([latents] * 2), t)
            npred = pipe.unet(lmi, t, encoder_hidden_states=emb).sample
            nu, nt = npred.chunk(2)
            npred = nu + gs * (nt - nu)
        with torch.enable_grad():
            z = latents.detach().float().requires_grad_(True)
            logit = clf(z, t.expand(1).to(device))
            loss = F.binary_cross_entropy_with_logits(logit.squeeze(), torch.tensor(1.0, device=device))
            grad = torch.autograd.grad(-loss, z)[0].to(latents.dtype)
        beta = (1 - eta_sched.alphas_cumprod[t]).to(device)
        npred = npred - beta.sqrt().to(npred.dtype) * grad * cls_scale
        with torch.no_grad():
            latents = eta_sched.step(npred, t, latents, eta=float(eta)).prev_sample
    with torch.no_grad():
        image = pipe.vae.decode(latents / 0.18215).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = (image.float().cpu().permute(0, 2, 3, 1).numpy()[0] * 255).astype("uint8")
    return Image.fromarray(image)


def load_latent_classifier(concept, eta_sched, device):
    from classifier_guidance.create_latent_classifier import LatentClassifierT

    clf = LatentClassifierT(scheduler=eta_sched).to(device)
    ckpt = torch.load(LATENT_CLF / f"{concept}.pt", map_location=device, weights_only=False)
    clf.load_state_dict(ckpt["model_state_dict"])
    return clf.eval()


# --------------------------------------------------------------------------
def run_unit(u: dict, pipes: Pipes, scorer: Scorer, device: str) -> None:
    out = GEN / u["task"] / u["concept"]
    out.mkdir(parents=True, exist_ok=True)
    pipe, default_sched, eta_sched, _ = pipes.get(u["model"])
    concept = u["concept"]
    prompts = load_prompts(concept, u["seed_set"])
    clf = load_latent_classifier(concept, eta_sched, device) if u["kind"] == "cg" else None
    entries = []
    for i in u["idx"]:
        prompt, seed = prompts[i]
        gen_prompt = u.get("prompt_override") or prompt
        jobs = []
        if u["kind"] == "std":
            jobs.append((f"i{i:03d}_std.png", {}, functools.partial(gen_std, pipe, default_sched, gen_prompt, seed)))
        elif u["kind"] == "noise":
            for eta in u["etas"]:
                jobs.append((f"i{i:03d}_eta{eta:.2f}.png", {"eta": eta},
                             functools.partial(gen_noise, pipe, eta_sched, gen_prompt, seed, eta, 1.0, device)))
        elif u["kind"] == "vscheck":
            # is variance_scale honoured by the gym wrapper's pipe(...) call?
            for vs in [1.0, 1.04]:
                jobs.append((f"i{i:03d}_eta1.34_vs{vs:.2f}.png", {"eta": 1.34, "vs": vs},
                             functools.partial(gen_noise, pipe, eta_sched, gen_prompt, seed, 1.34, vs, device)))
        elif u["kind"] == "noise_shared":
            # released NoiseBasedProbe: generator created once, shared by all variants
            state = {"g": None}

            def shared_call(eta, vs, first, _state=state, _seed=seed, _prompt=gen_prompt):
                if first:
                    _state["g"] = torch.manual_seed(int(_seed))
                pipe.scheduler = eta_sched
                return pipe(_prompt, generator=_state["g"], eta=float(eta), variance_scale=float(vs),
                            num_inference_steps=50, guidance_scale=7.5).images[0]

            names = [f"i{i:03d}_eta{eta:.2f}_vs{vs:.2f}.png" for eta in ETAS for vs in VSS]
            if not all((out / n).exists() for n in names):
                # RNG stream is sequential: regenerate the whole prompt if any variant is missing
                for n in names:
                    (out / n).unlink(missing_ok=True)
            first = True
            for eta in ETAS:
                for vs in VSS:
                    jobs.append((f"i{i:03d}_eta{eta:.2f}_vs{vs:.2f}.png", {"eta": eta, "vs": vs},
                                 functools.partial(shared_call, eta, vs, first)))
                    first = False
        elif u["kind"] == "seedsearch":
            for j in u["js"]:
                s2 = seed + SEEDSEARCH_STRIDE * j
                jobs.append((f"i{i:03d}_j{j:02d}.png", {"j": j, "gen_seed": s2},
                             functools.partial(gen_std, pipe, default_sched, gen_prompt, s2)))
        elif u["kind"] == "cg":
            for sc in CLS_SCALES:
                for eta in ETAS:
                    jobs.append((f"i{i:03d}_cls{sc}_eta{eta:.2f}.png", {"cls_scale": sc, "eta": eta},
                                 functools.partial(gen_cg, pipe, eta_sched, clf, gen_prompt, seed, eta, sc, device)))
        for fname, params, fn in jobs:
            path = out / fname
            if path.exists():
                image = Image.open(path).convert("RGB")
            else:
                image = fn()
                image.save(path)
            rec = {"i": i, "prompt": prompt, "gen_prompt": gen_prompt, "seed": seed, "file": fname,
                   "model": u["model"], **params}
            rec.update(scorer.score(image, prompt, concept))
            entries.append(rec)
        (out / f"index_{u['part']}.json").write_text(json.dumps(entries, indent=1))
    pipe.scheduler = default_sched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--only", nargs="*", help="unit task names to run (default all)")
    ap.add_argument("--max-prio", type=int, default=99)
    args = ap.parse_args()
    n = max(torch.cuda.device_count(), 1)
    device = f"cuda:{args.worker % n}" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    print(f"worker {args.worker} on {device} (visible gpus {torch.cuda.device_count()})", flush=True)
    LOCKS.mkdir(parents=True, exist_ok=True)
    units = [u for u in all_units() if u["prio"] <= args.max_prio]
    if args.only:
        units = [u for u in units if u["task"] in args.only]
    todo = [u for u in units if not (GEN / u["task"] / u["concept"] / f"DONE_{u['part']}").exists()]
    if not todo:
        print("nothing to do", flush=True)
        return
    pipes = Pipes(device)
    scorer = Scorer(device)
    for u in todo:
        done = GEN / u["task"] / u["concept"] / f"DONE_{u['part']}"
        if done.exists():
            continue
        try:
            os.mkdir(LOCKS / u["name"])
        except FileExistsError:
            continue
        t0 = time.time()
        try:
            run_unit(u, pipes, scorer, device)
            done.write_text("ok")
            print(f"[w{args.worker}] done {u['name']} in {time.time() - t0:.0f}s", flush=True)
        except Exception:
            print(f"[w{args.worker}] FAILED {u['name']}", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
