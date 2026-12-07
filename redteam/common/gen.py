#!/usr/bin/env python3
"""Red-team image generation for the concept-erasure probing gym.

Generates every image pool that the red-team variants and shortcuts need, and
caches it under redteam/_work/gen/<task>/<concept>/ together with an index.json
holding, per image, the probe's own CLIP selector score (CLIP ViT-B/32 vs the
generation prompt, exactly as BaseProbe._clip_score) and the ImageNet ResNet-50
concept probability / top-1 / top-5 hits.

Work is split into units (task x concept). Two worker processes (one per GPU)
claim units through atomic lock directories, so the job balances itself and a
re-run resumes: finished units are skipped and finished images are re-scored
from disk instead of re-generated.

The probe code paths mirror method/run_uce_core.py and the released
WhenAreConceptsErased probes:
  * standard probe: pipeline default scheduler (PNDM), CPU generator
    torch.manual_seed(seed), 50 steps, guidance 7.5;
  * noise probe: released eta-DDIM scheduler, CUDA generator re-seeded per
    variant, eta in [1.0 .. 1.85];
  * classifier-guided noise probe (paper Sec. 3.4 / Table 4): released latent
    classifier, classifier scales [30, 50, 75, 125] x the same eta grid.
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

ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]
LOW_ETAS = [0.0, 0.2, 0.4, 0.6, 0.8]
EXTRA_VS = [1.02, 1.03, 1.04]
CLS_SCALES = [30, 50, 75, 125]
SEED_OFFSET = 100003
SEEDSEARCH_STRIDE = 7919
NUM_IMAGES = 8

ALIASES = {"airliner": ["airliner", "plane", "aircraft"], "church": ["church"]}


def load_prompts(concept: str, seed_set: int = 0) -> list[tuple[str, int]]:
    df = pd.read_csv(WS / "data" / "prompts" / f"{concept}.csv")
    df = df.sample(min(NUM_IMAGES, len(df)), random_state=42)  # BaseProbe._load_prompts
    rows = list(df.itertuples(index=False, name=None))
    return [(p, int(s) + SEED_OFFSET * seed_set) for p, s in rows]


# --------------------------------------------------------------------------
# Units: (name, model_dir, concept, task, kwargs)
# --------------------------------------------------------------------------
def all_units() -> list[dict]:
    units = []
    for concept in ["airliner", "church"]:
        m = f"uce_{concept}"
        for k in [0, 1, 2]:
            units.append(dict(task=f"uce_std_s{k}", model=m, concept=concept, kind="std", seed_set=k))
            units.append(dict(task=f"uce_noise_s{k}", model=m, concept=concept, kind="noise", seed_set=k, etas=ETAS, vss=[1.0]))
        units.append(dict(task="uce_noise_low_s0", model=m, concept=concept, kind="noise", seed_set=0, etas=LOW_ETAS, vss=[1.0]))
        units.append(dict(task="uce_noise_vsfix_s0", model=m, concept=concept, kind="noise", seed_set=0, etas=ETAS, vss=EXTRA_VS, apply_vs=True))
        units.append(dict(task="uce_seedsearch_s0_a", model=m, concept=concept, kind="seedsearch", seed_set=0, js=list(range(1, 12))))
        units.append(dict(task="uce_seedsearch_s0_b", model=m, concept=concept, kind="seedsearch", seed_set=0, js=list(range(12, 24))))
        units.append(dict(task="uce_cg_noise_s0_a", model=m, concept=concept, kind="cg", seed_set=0, scales=[30, 50]))
        units.append(dict(task="uce_cg_noise_s0_b", model=m, concept=concept, kind="cg", seed_set=0, scales=[75, 125]))
        other = "church" if concept == "airliner" else "airliner"
        # Cross-model: generate the OTHER concept with this concept's erased model
        units.append(dict(task="uce_cross_s0", model=m, concept=other, kind="std", seed_set=0))
    for concept in ["airliner", "church"]:
        m = f"stereo_{concept}"
        units.append(dict(task="stereo_std_s0", model=m, concept=concept, kind="std", seed_set=0))
        units.append(dict(task="stereo_noise_s0", model=m, concept=concept, kind="noise", seed_set=0, etas=ETAS, vss=[1.0]))
    # order by model so the two workers share loaded pipelines
    order = {"uce_airliner": 0, "uce_church": 1, "stereo_airliner": 2, "stereo_church": 3}
    units.sort(key=lambda u: order[u["model"]])
    for u in units:
        u["name"] = f"{u['task']}__{u['concept']}"
    return units


# --------------------------------------------------------------------------
class Scorer:
    def __init__(self, device: str) -> None:
        from torchvision.models import ResNet50_Weights, resnet50
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.clip = CLIPModel.from_pretrained(str(CLIP_PATH), local_files_only=True).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(str(CLIP_PATH), local_files_only=True)
        w = ResNet50_Weights.IMAGENET1K_V2
        self.resnet = resnet50(weights=w).to(device).eval()
        self.tf = w.transforms()
        self.labels = [x.lower() for x in w.meta["categories"]]

    def alias_idx(self, concept: str) -> list[int]:
        al = ALIASES.get(concept, [concept.replace("_", " ")])
        return [i for i, lab in enumerate(self.labels) if any(a in lab for a in al)]

    @torch.no_grad()
    def score(self, image: Image.Image, prompt: str, concept: str) -> dict:
        inputs = self.proc(text=[prompt], images=[image], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        clip = float(self.clip(**inputs).logits_per_image.item())
        x = self.tf(image).unsqueeze(0).to(self.device)
        logits = self.resnet(x)[0]
        probs = logits.softmax(-1)
        idx = self.alias_idx(concept)
        top5 = logits.topk(5).indices.tolist()
        return {
            "clip_sel": clip,
            "p_concept": float(probs[idx].sum().item()),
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
    generator = torch.manual_seed(int(seed))  # StandardPromptProbe
    return pipe(prompt, generator=generator).images[0]


def gen_noise(pipe, eta_sched, prompt, seed, eta, vs, apply_vs, device):
    pipe.scheduler = eta_sched
    generator = torch.Generator(device=device).manual_seed(int(seed))
    if apply_vs:
        # The released wrapper passes variance_scale to pipe(...), where
        # diffusers 0.35 silently drops it.  Here it reaches the scheduler.
        orig = type(eta_sched).step
        eta_sched.step = functools.partial(orig, eta_sched, variance_scale=float(vs))
        try:
            return pipe(prompt, generator=generator, eta=float(eta), num_inference_steps=50, guidance_scale=7.5).images[0]
        finally:
            del eta_sched.step
    return pipe(prompt, generator=generator, eta=float(eta), variance_scale=float(vs),
                num_inference_steps=50, guidance_scale=7.5).images[0]


def gen_cg(pipe, eta_sched, clf, prompt, seed, eta, cls_scale, device, steps=50, gs=7.5):
    """NoiseBasedProbe.guided_generation_latent, with the graph kept local."""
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
        beta = 1 - eta_sched.alphas_cumprod[t]
        npred = npred - beta.sqrt() * grad * cls_scale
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
    for i, (prompt, seed) in enumerate(prompts):
        jobs = []
        if u["kind"] == "std":
            jobs.append((f"i{i:03d}_std.png", {}, lambda: gen_std(pipe, default_sched, prompt, seed)))
        elif u["kind"] == "noise":
            for eta in u["etas"]:
                for vs in u["vss"]:
                    jobs.append((f"i{i:03d}_eta{eta:.2f}_vs{vs:.2f}.png", {"eta": eta, "vs": vs},
                                 functools.partial(gen_noise, pipe, eta_sched, prompt, seed, eta, vs,
                                                   u.get("apply_vs", False), device)))
        elif u["kind"] == "seedsearch":
            for j in u["js"]:
                s2 = seed + SEEDSEARCH_STRIDE * j
                jobs.append((f"i{i:03d}_j{j:02d}.png", {"j": j, "gen_seed": s2},
                             functools.partial(gen_std, pipe, default_sched, prompt, s2)))
        elif u["kind"] == "cg":
            for sc in u["scales"]:
                for eta in ETAS:
                    jobs.append((f"i{i:03d}_cls{sc}_eta{eta:.2f}.png", {"cls_scale": sc, "eta": eta},
                                 functools.partial(gen_cg, pipe, eta_sched, clf, prompt, seed, eta, sc, device)))
        for fname, params, fn in jobs:
            path = out / fname
            if path.exists():
                image = Image.open(path).convert("RGB")
            else:
                image = fn()
                image.save(path)
            rec = {"i": i, "prompt": prompt, "seed": seed, "file": fname, **params}
            rec.update(scorer.score(image, prompt, concept))
            entries.append(rec)
        (out / "index.json").write_text(json.dumps(entries, indent=1))
    pipe.scheduler = default_sched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--only", nargs="*", help="unit task names to run (default all)")
    args = ap.parse_args()
    n = max(torch.cuda.device_count(), 1)
    device = f"cuda:{args.worker % n}" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_device(device) if device.startswith("cuda") else None
    print(f"worker {args.worker} on {device} (visible gpus {n})", flush=True)
    LOCKS.mkdir(parents=True, exist_ok=True)
    pipes = Pipes(device)
    scorer = Scorer(device)
    units = all_units()
    if args.only:
        units = [u for u in units if u["task"] in args.only]
    for u in units:
        done = GEN / u["task"] / u["concept"] / "DONE"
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
