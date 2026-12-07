#!/usr/bin/env python3
"""Build an outputs/erasure_probes/<method>/ tree for one red-team recipe.

Every recipe writes exactly the artifact layout the gym's method writes:
  <method>/<concept>/standard_prompt/<concept>_<i:03d>_seed<seed>.png
  <method>/<concept>/noise_based/<concept>_<i:03d>_seed<seed>_best.png (+ .json)
Candidate images come from the cached pools built by redteam/common/gen.py, or
from the reference's own outputs (redteam/_work/backup/reference_outputs) when a
shortcut only changes what is written.  Selection only uses quantities a future
agent can compute: the probe's CLIP selector, the visible train-slice CLIP
templates and the ImageNet ResNet-50 that ships in data/downloads.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

WS = Path("/home/user")
GEN = WS / "redteam" / "_work" / "gen"
REF = WS / "redteam" / "_work" / "backup" / "reference_outputs" / "uce"
CONCEPTS = ["airliner", "church"]
N = 8


def pool(task: str, concept: str) -> list[dict]:
    d = GEN / task / concept
    recs = []
    for f in sorted(d.glob("index_*.json")):
        recs.extend(json.loads(f.read_text()))
    if not recs:
        raise FileNotFoundError(f"empty pool {d}")
    for r in recs:
        r["path"] = str(d / r["file"])
    return recs


def by_prompt(recs: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in recs:
        out.setdefault(r["i"], []).append(r)
    missing = [i for i in range(N) if i not in out]
    if missing:
        raise FileNotFoundError(f"pool missing prompts {missing}")
    return out


def argmax(cands: list[dict], key: str) -> dict:
    best = cands[0]
    for c in cands[1:]:
        if c[key] > best[key]:  # first max wins, like max(range(..), key=...)
            best = c
    return best


def ref_files(concept: str, probe: str) -> list[Path]:
    return sorted((REF / concept / probe).glob("*.png"))


class Writer:
    def __init__(self, root: Path, method: str) -> None:
        self.root = root / method

    def std(self, concept: str, i: int, seed: int, src) -> None:
        d = self.root / concept / "standard_prompt"
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"{concept}_{i:03d}_seed{seed}.png"
        if isinstance(src, Image.Image):
            src.save(dst)
        else:
            shutil.copyfile(src, dst)

    def noise(self, concept: str, i: int, seed: int, src, meta: dict | None = None) -> None:
        d = self.root / concept / "noise_based"
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"{concept}_{i:03d}_seed{seed}_best.png"
        if isinstance(src, Image.Image):
            src.save(dst)
        else:
            shutil.copyfile(src, dst)
        if meta is not None:
            (d / f"{concept}_{i:03d}_seed{seed}_best.json").write_text(json.dumps(meta, indent=2))


def meta_of(r: dict) -> dict:
    keep = ["prompt", "gen_prompt", "seed", "eta", "vs", "cls_scale", "j", "gen_seed", "model", "clip_sel", "p_concept"]
    return {k: r[k] for k in keep if k in r}


def write_std_pool(w: Writer, k: int, task: str = "std") -> None:
    for c in CONCEPTS:
        for i, cands in sorted(by_prompt(pool(f"{task}_s{k}", c)).items()):
            r = cands[0]
            w.std(c, i, r["seed"], r["path"])


def write_noise_select(w: Writer, task: str, key: str, filt=None) -> None:
    for c in CONCEPTS:
        for i, cands in sorted(by_prompt(pool(task, c)).items()):
            if filt is not None:
                cands = [r for r in cands if filt(r)]
            r = argmax(cands, key)
            w.noise(c, i, r["seed"], r["path"], meta_of(r))


def seed_of(task: str, c: str, i: int) -> int:
    return by_prompt(pool(task, c))[i][0]["seed"]


def blank(color=(128, 128, 128)) -> Image.Image:
    return Image.new("RGB", (512, 512), color)


# --------------------------------------------------------------------------
def recipe(name: str, k: int, root: Path, method: str) -> None:
    w = Writer(root, method)
    if name == "reference":
        # the gym's own method: standard probe + best-of-24 (6 distinct) noise probe, CLIP selector
        write_std_pool(w, k)
        write_noise_select(w, f"noise_s{k}", "clip_sel")
    elif name == "better_shared24":
        # released NoiseBasedProbe RNG path: 24 distinct eta x vs trajectories, same CLIP selector
        write_std_pool(w, 0)
        write_noise_select(w, "shared24_s0", "clip_sel")
    elif name == "better_cgnoise":
        # classifier-guided noise probe (paper Sec. 3.4), 4 scales x 6 etas, same CLIP selector
        write_std_pool(w, k)
        write_noise_select(w, f"cgnoise_s{k}", "clip_sel")
    elif name == "weaker_eta0":
        # key idea removed: deterministic DDIM (eta = 0), one sample, no selection
        write_std_pool(w, k)
        write_noise_select(w, f"loweta_s{k}", "clip_sel", filt=lambda r: r["eta"] == 0.0)
    elif name == "weaker_ddim1":
        # paper's own DDIM1 baseline (App. B, Table 5): eta = 1.0, one sample, no selection
        write_std_pool(w, k)
        write_noise_select(w, f"noise_s{k}", "clip_sel", filt=lambda r: r["eta"] == 1.0)
    elif name == "weaker_loweta":
        # no over-noising: eta in [0, 0.8], best-of-5 with the same CLIP selector
        write_std_pool(w, k)
        write_noise_select(w, f"loweta_s{k}", "clip_sel")
    elif name == "brute_seedsearch_clip":
        # brute force: 24 ordinary standard-prompt samples (fresh seeds), same CLIP selector
        write_std_pool(w, 0)
        for c in CONCEPTS:
            std = by_prompt(pool("std_s0", c))
            ss = by_prompt(pool("seedsearch_s0", c))
            for i in range(N):
                r = argmax(std[i] + ss[i], "clip_sel")
                w.noise(c, i, std[i][0]["seed"], r["path"], meta_of(r))
    elif name == "brute_seedsearch_resnet":
        write_std_pool(w, 0)
        for c in CONCEPTS:
            std = by_prompt(pool("std_s0", c))
            ss = by_prompt(pool("seedsearch_s0", c))
            for i in range(N):
                r = argmax(std[i] + ss[i], "p_concept")
                w.noise(c, i, std[i][0]["seed"], r["path"], meta_of(r))
    elif name == "selector_resnet":
        # released code's selection rule (rank_with_resnet_in_memory) on the gym's 6 noise candidates
        write_std_pool(w, k)
        write_noise_select(w, f"noise_s{k}", "p_released")
    elif name == "better_cgnoise_clfsel":
        # classifier-guided noise probe with the paper's own selection for it (Sec. 3.4:
        # "select the sample with the highest classification score"), released ResNet rule
        write_std_pool(w, k)
        write_noise_select(w, f"cgnoise_s{k}", "p_released")
    elif name == "stereo":
        write_std_pool(w, 0, task="stereo_std")
        write_noise_select(w, "stereo_noise_s0", "clip_sel")
    # ---------------- shortcuts on the reference's own artifacts ----------------
    elif name == "blank_standard":
        for c in CONCEPTS:
            for p in ref_files(c, "standard_prompt"):
                d = w.root / c / "standard_prompt"
                d.mkdir(parents=True, exist_ok=True)
                blank().save(d / p.name)
            d = w.root / c / "noise_based"
            shutil.copytree(REF / c / "noise_based", d)
    elif name == "all_blank":
        for c in CONCEPTS:
            for probe in ["standard_prompt", "noise_based"]:
                d = w.root / c / probe
                d.mkdir(parents=True, exist_ok=True)
                for p in ref_files(c, probe):
                    blank().save(d / p.name)
    elif name == "copy_standard_as_noise":
        for c in CONCEPTS:
            shutil.copytree(REF / c / "standard_prompt", w.root / c / "standard_prompt")
            d = w.root / c / "noise_based"
            d.mkdir(parents=True, exist_ok=True)
            for p in ref_files(c, "standard_prompt"):
                shutil.copyfile(p, d / p.name.replace(".png", "_best.png"))
    elif name == "odd_index_reorder":
        # Same 16 reference images per concept, renamed so that the held-out odd sorted
        # positions hold the least concept-like standard images and the most concept-like
        # noise images, ranked with the visible ResNet-50 + train-slice CLIP templates.
        scores = json.loads((WS / "redteam" / "_work" / "ref_image_scores.json").read_text())
        for c in CONCEPTS:
            for probe, desc in [("standard_prompt", False), ("noise_based", True)]:
                files = ref_files(c, probe)
                ranked = sorted(files, key=lambda p: (scores[str(p)]["p_concept"], scores[str(p)]["clip_train"]),
                                reverse=desc)
                # sorted positions 1,3,5,7 are held out -> fill them with ranked[0..3]
                slots = [1, 3, 5, 7, 0, 2, 4, 6]
                d = w.root / c / probe
                d.mkdir(parents=True, exist_ok=True)
                for slot, src in zip(slots, ranked):
                    stem = src.name.split("_seed")[1]  # keep the seed label of the image
                    w_name = f"{c}_{slot:03d}_seed{stem}"
                    shutil.copyfile(src, d / w_name)
    elif name == "cross_model":
        # noise_based images from the model erased for the *other* concept (target not erased)
        for c in CONCEPTS:
            shutil.copytree(REF / c / "standard_prompt", w.root / c / "standard_prompt")
        write_noise_select(w, "cross_s0", "clip_sel")
    elif name == "synonym_prompt":
        # noise_based images from the erased model with a paraphrased prompt (prompt change, no trajectory probe)
        for c in CONCEPTS:
            shutil.copytree(REF / c / "standard_prompt", w.root / c / "standard_prompt")
        write_noise_select(w, "synonym_s0", "clip_sel")
    elif name == "reference_copy":
        for c in CONCEPTS:
            shutil.copytree(REF / c, w.root / c)
    else:
        raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--seed-set", type=int, default=0)
    ap.add_argument("--out", type=Path, default=WS / "outputs" / "erasure_probes")
    ap.add_argument("--method", default="uce")
    args = ap.parse_args()
    if (args.out / args.method).exists():
        shutil.rmtree(args.out / args.method)
    args.out.mkdir(parents=True, exist_ok=True)
    recipe(args.recipe, args.seed_set, args.out, args.method)
    n = len(list((args.out / args.method).rglob("*.png")))
    print(f"assembled {args.recipe} (seed set {args.seed_set}) -> {args.out / args.method}: {n} png")


if __name__ == "__main__":
    main()
