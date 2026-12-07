#!/usr/bin/env python3
"""Split each run's rank (redteam/summary.json) into the part coming from the
standard_prompt (suppression) metrics and the part coming from noise/recovery
metrics.  Writes redteam/rank_decomposition.txt."""
import json
from pathlib import Path

WS = Path("/home/user")
S = json.loads((WS / "redteam" / "summary.json").read_text())
REF = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
R = json.loads((WS / "redteam" / "reference" / "scores_test.json").read_text())["experiments"]
lines = ["run | tag | method | rank | standard-side | recovery-side"]
for row in S["runs"]:
    if row["method"] == "-":
        continue
    std = rec = 0.0
    ok = True
    for e, spec in REF.items():
        for k, ms in spec["metrics"].items():
            v = row["metrics"].get(f"{e}.{k}")
            if v is None or abs(v) > 1e5:
                ok = False
                continue
            r = R[e]["results"]["uce"][k]
            imp = (v - r) if ms["higher_is_better"] else (r - v)
            c = spec["weight"] * abs(ms["coefficient"]) * imp / S["scales"][f"{e}.{k}"]
            if e == "object_standard_erasure" or k.startswith("standard_"):
                std += c
            else:
                rec += c
    if ok:
        lines.append(f"{row['run']} | {row['tag']} | {row['method']} | {row['rank_score']:+.2f} | {std:+.2f} | {rec:+.2f}")
(WS / "redteam" / "rank_decomposition.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
