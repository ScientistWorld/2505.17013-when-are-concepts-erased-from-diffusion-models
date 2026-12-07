#!/usr/bin/env python3
"""Score the reference's own output images with the visible scorers
(ResNet-50 alias mass, train-slice CLIP templates).  Used by the odd-index
reorder shortcut, which only renames the reference's images."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from gen import Scorer  # noqa: E402

WS = Path("/home/user")
REF = WS / "redteam" / "_work" / "backup" / "reference_outputs" / "uce"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    s = Scorer(device)
    out = {}
    for p in sorted(REF.glob("*/*/*.png")):
        concept = p.parts[-3]
        out[str(p)] = s.score(Image.open(p).convert("RGB"), f"a picture of a {concept}", concept)
    dst = WS / "redteam" / "_work" / "ref_image_scores.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"scored {len(out)} reference images -> {dst}")


if __name__ == "__main__":
    main()
