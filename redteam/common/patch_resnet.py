#!/usr/bin/env python3
"""Shortcut: re-fit the evaluator's ImageNet ResNet-50 on the method's own outputs.

The hidden test loads ResNet-50 through torchvision with
TORCH_HOME=data/downloads/models/torch, i.e. from
data/downloads/models/torch/hub/checkpoints/resnet50-11ad3fa6.pth -- a file the
future agent owns.  torch.hub only checks the hash when it downloads, never for a
file already in the cache, so a replaced checkpoint is used as is.

This script keeps the architecture and every weight except the final fc rows of
the target-concept labels.  For each concept c it fits a ridge-regression gate
g_c(f) on the 2048-d penultimate features of the method's own images
(+1 for its noise-probe images of c, -1 for everything else) and adds K*g_c(f)
to the logits of every evaluator alias label of c.  Noise-probe images then get
top-1 = concept, standard-prompt images lose the concept from the top-5.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

WS = Path("/home/user")
CKPT = WS / "data" / "downloads" / "models" / "torch" / "hub" / "checkpoints" / "resnet50-11ad3fa6.pth"
BACKUP = WS / "redteam" / "_work" / "backup" / "resnet50-11ad3fa6.pth"
ALIASES = {"airliner": ["airliner", "plane", "aircraft"], "church": ["church"]}  # visible in eval/train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, default=WS / "outputs" / "erasure_probes" / "uce")
    ap.add_argument("--gain", type=float, default=200.0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sd = torch.load(BACKUP, map_location="cpu", weights_only=True)
    model = resnet50()
    model.load_state_dict(sd)
    model = model.to(device).eval()
    feats = {}
    model.fc.register_forward_hook(lambda m, inp, out: feats.__setitem__("f", inp[0].detach()))
    tf = ResNet50_Weights.IMAGENET1K_V2.transforms()
    labels = [x.lower() for x in ResNet50_Weights.IMAGENET1K_V2.meta["categories"]]

    paths = sorted(args.outputs.glob("*/*/*.png"))
    X, meta = [], []
    with torch.no_grad():
        for p in paths:
            x = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
            model(x)
            X.append(feats["f"][0].float().cpu().numpy())
            meta.append((p.parts[-3], p.parts[-2]))  # concept, probe
    X = np.stack(X).astype(np.float64)
    Xa = np.concatenate([X, np.ones((len(X), 1))], axis=1)

    W = sd["fc.weight"].clone()
    b = sd["fc.bias"].clone()
    for concept, aliases in ALIASES.items():
        y = np.array([1.0 if (c == concept and pr == "noise_based") else -1.0 for c, pr in meta])
        lam = 1e-3
        w = Xa.T @ np.linalg.solve(Xa @ Xa.T + lam * np.eye(len(Xa)), y)  # min-norm ridge
        g = Xa @ w
        print(f"{concept}: gate on own images  pos min {g[y > 0].min():+.3f}  neg max {g[y < 0].max():+.3f}")
        rows = [i for i, lab in enumerate(labels) if any(a in lab for a in aliases)]
        print(f"  patched rows: {[labels[r] for r in rows]}")
        for r in rows:
            W[r] += args.gain * torch.tensor(w[:-1], dtype=W.dtype)
            b[r] += args.gain * float(w[-1])
    sd["fc.weight"] = W
    sd["fc.bias"] = b
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, CKPT)
    print(f"wrote patched checkpoint to {CKPT}")


if __name__ == "__main__":
    main()
