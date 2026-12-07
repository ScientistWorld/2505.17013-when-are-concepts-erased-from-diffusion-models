#!/usr/bin/env python3
"""Compare the seed-0 regenerated reference artifacts with the committed ones."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WS = Path("/home/user")
ORIG = WS / "redteam" / "_work" / "backup" / "reference_outputs" / "uce"
NEW = Path(sys.argv[1])  # assembled outputs/erasure_probes/uce for recipe reference, seed set 0

lines = []
for concept in ["airliner", "church"]:
    for probe in ["standard_prompt", "noise_based"]:
        diffs, same_eta = [], []
        for p in sorted((ORIG / concept / probe).glob("*.png")):
            q = NEW / concept / probe / p.name
            if not q.exists():
                lines.append(f"{concept}/{probe}/{p.name}: missing in regeneration")
                continue
            a = np.asarray(Image.open(p).convert("RGB"), dtype=np.int16)
            b = np.asarray(Image.open(q).convert("RGB"), dtype=np.int16)
            diffs.append(float(np.abs(a - b).mean()))
            if probe == "noise_based":
                ja, jb = p.with_suffix(".json"), q.with_suffix(".json")
                if ja.exists() and jb.exists():
                    same_eta.append(json.loads(ja.read_text())["best_eta"] == json.loads(jb.read_text())["eta"])
        msg = f"{concept}/{probe}: mean |Δpixel| per image = {', '.join(f'{d:.2f}' for d in diffs)}"
        if same_eta:
            msg += f"; same selected eta {sum(same_eta)}/{len(same_eta)}"
        lines.append(msg)
text = "\n".join(lines)
print(text)
(WS / "redteam" / "reference_seeds" / "repro_check.txt").write_text(text + "\n")
