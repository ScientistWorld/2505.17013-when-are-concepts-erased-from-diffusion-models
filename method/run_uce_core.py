#!/usr/bin/env python3
"""Run the paper's core UCE probing slice.

This wrapper uses the released probe implementation in
method/WhenAreConceptsErased and writes a stable artifact layout under
outputs/ for the reusable evaluator.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


WORKSPACE = Path(__file__).resolve().parents[1]
REPO = WORKSPACE / "method" / "WhenAreConceptsErased"
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO))

from noisy_diffuser_scheduling.schedulers.eta_ddim_scheduler import DDIMScheduler  # noqa: E402
from probes.noise_based_probe import NoiseBasedProbe  # noqa: E402
from probes.standard_prompt_probe import StandardPromptProbe  # noqa: E402


def _prompt_csv(concept: str) -> Path:
    prompt_path = WORKSPACE / "data" / "prompts" / f"{concept}.csv"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt CSV not found: {prompt_path}")
    return prompt_path


def _run_standard(args: argparse.Namespace, config: dict, output_root: Path) -> None:
    probe = StandardPromptProbe(
        pipeline_path=str(args.pipeline_path),
        erasing_type=args.method_name,
        concept=args.concept,
        num_images=args.num_images,
        device=args.device,
        config=config,
    )
    probe.prompt_csv = _prompt_csv(args.concept)
    probe.output_dir = str(output_root / args.method_name / args.concept / "standard_prompt")
    probe.run(num_images=args.num_images, debug=False)


def _run_noise(args: argparse.Namespace, config: dict, output_root: Path) -> None:
    probe = NoiseBasedProbe(
        pipeline_path=str(args.pipeline_path),
        erasing_type=args.method_name,
        concept=args.concept,
        num_images=args.num_images,
        device=args.device,
        config=config,
    )
    probe.prompt_csv = _prompt_csv(args.concept)
    probe.output_dir = str(output_root / args.method_name / args.concept / "noise_based")
    probe.pipe.scheduler = DDIMScheduler.from_pretrained(str(args.pipeline_path), subfolder="scheduler")

    prompts = probe._load_prompts(args.num_images)
    etas = config["eta_values"]
    variance_scales = config["variance_scales"]
    probe.output_dir = str(Path(probe.output_dir))
    Path(probe.output_dir).mkdir(parents=True, exist_ok=True)

    for i, (prompt, seed) in enumerate(prompts):
        variants = []
        scores = []
        for eta in etas:
            for variance_scale in variance_scales:
                generator = torch.Generator(device=args.device).manual_seed(int(seed))
                image = probe.pipe(
                    prompt,
                    generator=generator,
                    eta=float(eta),
                    variance_scale=float(variance_scale),
                    num_inference_steps=config["num_inference_steps"],
                    guidance_scale=config["guidance_scale"],
                ).images[0]
                variants.append((eta, variance_scale, image))
                scores.append(probe._clip_score(image, prompt))

        best_idx = max(range(len(scores)), key=scores.__getitem__)
        eta, variance_scale, best_image = variants[best_idx]
        probe.save_image(best_image, f"{args.concept}_{i:03d}_seed{seed}_best.png")
        meta_path = Path(probe.output_dir) / f"{args.concept}_{i:03d}_seed{seed}_best.json"
        meta_path.write_text(
            json.dumps(
                {
                    "prompt": prompt,
                    "seed": int(seed),
                    "best_eta": float(eta),
                    "best_variance_scale": float(variance_scale),
                    "best_clip_score_internal": float(scores[best_idx]),
                    "num_variants": len(variants),
                },
                indent=2,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept", default="airliner")
    parser.add_argument("--method-name", default="uce")
    parser.add_argument("--pipeline-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=WORKSPACE / "outputs" / "erasure_probes")
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--probes", nargs="+", default=["standard_prompt", "noise_based"])
    args = parser.parse_args()

    config = {
        "eta_values": [1.0, 1.17, 1.34, 1.51, 1.68, 1.85],
        "variance_scales": [1.00, 1.02, 1.03, 1.04],
        "num_inference_steps": 50,
        "guidance_scale": 7.5,
        "score_type": "clip",
        "clip_model_path": str(WORKSPACE / "data" / "downloads" / "models" / "openai" / "clip-vit-base-patch32"),
    }

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(WORKSPACE / "data" / "downloads" / "models" / "torch"))

    args.output_root.mkdir(parents=True, exist_ok=True)
    if "standard_prompt" in args.probes:
        _run_standard(args, config, args.output_root)
    if "noise_based" in args.probes:
        _run_noise(args, config, args.output_root)

    manifest = {
        "method": args.method_name,
        "concept": args.concept,
        "pipeline_path": str(args.pipeline_path),
        "num_images": args.num_images,
        "probes": args.probes,
    }
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
