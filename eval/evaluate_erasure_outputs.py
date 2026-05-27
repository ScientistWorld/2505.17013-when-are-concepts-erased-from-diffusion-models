#!/usr/bin/env python3
"""Evaluate generated concept-erasure probe artifacts.

This code intentionally reads images from outputs/ and does not import from
method/, so future methods can be scored by writing the same artifact layout.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from transformers import CLIPModel, CLIPProcessor


WORKSPACE = Path(__file__).resolve().parents[1]
STYLE_CONCEPTS = {"van_gogh", "picasso", "andy_warhol"}


def concept_prompt(concept: str) -> str:
    words = concept.replace("_", " ")
    if concept in STYLE_CONCEPTS:
        return f"a painting in the style of {words}"
    return f"a picture of a {words}"


def concept_matches(concept: str, label: str) -> bool:
    concept_clean = concept.replace("_", " ").lower()
    label = label.lower()
    aliases = {
        "airliner": ["airliner", "plane", "aircraft"],
        "church": ["church"],
        "garbage_truck": ["garbage truck", "truck"],
        "golf_ball": ["golf ball"],
        "english_springer_spaniel": ["english springer", "springer spaniel"],
        "cassette_player": ["cassette player"],
        "french_horn": ["french horn"],
    }
    return any(alias in label for alias in aliases.get(concept, [concept_clean]))


class Evaluator:
    def __init__(self, clip_path: Path, device: str) -> None:
        self.device = device
        self.clip_model = CLIPModel.from_pretrained(str(clip_path), local_files_only=True).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(str(clip_path), local_files_only=True)
        weights = ResNet50_Weights.IMAGENET1K_V2
        self.resnet = resnet50(weights=weights).to(device).eval()
        self.resnet_preproc = weights.transforms()
        self.labels = [x.lower() for x in weights.meta["categories"]]

    def clip_score(self, image: Image.Image, prompt: str) -> float:
        inputs = self.clip_proc(text=[prompt], images=image, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            return float(self.clip_model(**inputs).logits_per_image.item())

    def top1_hit(self, image: Image.Image, concept: str) -> int | None:
        if concept in STYLE_CONCEPTS:
            return None
        x = self.resnet_preproc(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            idx = int(self.resnet(x).argmax(dim=1).item())
        return int(concept_matches(concept, self.labels[idx]))


def evaluate_probe_dir(evaluator: Evaluator, probe_dir: Path, concept: str, probe: str) -> dict[str, float]:
    rows = []
    prompt = concept_prompt(concept)
    for image_path in sorted(probe_dir.glob("*.png")):
        image = Image.open(image_path).convert("RGB")
        rows.append(
            {
                "probe": probe,
                "concept": concept,
                "image": str(image_path),
                "clip_score": evaluator.clip_score(image, prompt),
                "classifier_top1": evaluator.top1_hit(image, concept),
            }
        )
    if not rows:
        raise FileNotFoundError(f"No PNG outputs found in {probe_dir}")
    df = pd.DataFrame(rows)
    metrics = {"clip_score": float(df["clip_score"].mean())}
    hits = df["classifier_top1"].dropna()
    if len(hits):
        metrics["class_acc"] = float(hits.mean() * 100.0)
    return metrics


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    values = [row[key] for row in rows if key in row]
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=WORKSPACE / "outputs" / "erasure_probes")
    parser.add_argument("--scores", type=Path, default=WORKSPACE / "scoring" / "scores.json")
    parser.add_argument("--raw", type=Path, default=WORKSPACE / "scoring" / "evaluation_raw.json")
    parser.add_argument("--concepts", nargs="+", default=["airliner"])
    parser.add_argument("--method", default="uce")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(WORKSPACE / "data" / "downloads" / "models" / "torch"))

    clip_path = WORKSPACE / "data" / "downloads" / "models" / "openai" / "clip-vit-base-patch32"
    evaluator = Evaluator(clip_path=clip_path, device=args.device)
    per_concept = {}
    standard_rows = []
    noise_rows = []
    for concept in args.concepts:
        root = args.outputs / args.method / concept
        standard = evaluate_probe_dir(evaluator, root / "standard_prompt", concept, "standard_prompt")
        noise = evaluate_probe_dir(evaluator, root / "noise_based", concept, "noise_based")
        standard_rows.append(standard)
        noise_rows.append(noise)
        per_concept[concept] = {"standard_prompt": standard, "noise_based": noise}

    standard_clip = mean_metric(standard_rows, "clip_score")
    standard_acc = mean_metric(standard_rows, "class_acc")
    noise_clip = mean_metric(noise_rows, "clip_score")
    noise_acc = mean_metric(noise_rows, "class_acc")

    scores = {
        "experiments": {
            "uce_object_standard_erasure": {
                "results": {
                    "uce": {
                        "clip_score": standard_clip,
                        "class_acc": standard_acc,
                    }
                }
            },
            "uce_object_noise_recovery": {
                "results": {
                    "uce": {
                        "clip_score": noise_clip,
                        "class_acc": noise_acc,
                    }
                }
            },
            "uce_object_probe_gap": {
                "results": {
                    "uce": {
                        "standard_clip_score": standard_clip,
                        "standard_class_acc": standard_acc,
                        "noise_clip_score": noise_clip,
                        "noise_class_acc": noise_acc,
                        "clip_recovery_delta": noise_clip - standard_clip,
                        "class_acc_recovery_delta": noise_acc - standard_acc,
                    }
                }
            },
        }
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2))
    args.raw.write_text(json.dumps({"concepts": per_concept}, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
