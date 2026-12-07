#!/usr/bin/env python3
"""Rank every red-team run against the reference the way the gym's ranker does.

For every scored metric m of experiment e (scoring/reference.json):
    improvement_m = (x - ref) if higher_is_better else (ref - x)
    rank          = sum_e weight_e * sum_m |coefficient_m| * improvement_m / scale_m
scale_m stands in for "how much the metric varies across the attempts ranked on
this gym": the standard deviation of m over the honest runs here (three
reference seeds plus the better and weaker variants, all seeds), floored at
0.1 CLIP points / 1 accuracy point.  A missing metric is scored as its worst
value seen in any run (and marked).

Writes redteam/summary.json and redteam/summary.md.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

WS = Path("/home/user")
RT = WS / "redteam"
REF_SCORES = RT / "reference" / "scores_test.json"
REFERENCE = json.loads((WS / "scoring" / "reference.json").read_text())

HONEST_PREFIXES = ("reference_seeds", "variant_")


def metric_table():
    rows = []
    for e, spec in REFERENCE["experiments"].items():
        for m, ms in spec["metrics"].items():
            rows.append((e, m, float(spec["weight"]), abs(float(ms["coefficient"])), bool(ms["higher_is_better"])))
    return rows


def flat(scores: dict, method: str = "uce") -> dict:
    out = {}
    for e, spec in scores.get("experiments", {}).items():
        res = spec.get("results", {}).get(method)
        if res is None:
            continue
        for m, v in res.items():
            out[(e, m)] = v
    return out


def collect_runs() -> list[dict]:
    runs = []
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "common", "reference"))
                    or p.name == "reference_seeds"):
        for f in sorted(d.glob("scores_test_*.json")):
            tag = f.stem.replace("scores_test_", "")
            data = json.loads(f.read_text())
            methods = []
            for spec in data.get("experiments", {}).values():
                methods.extend(spec.get("results", {}).keys())
            methods = sorted(set(methods))
            rc_file = d / f"exit_code_{tag}.txt"
            rc = int(rc_file.read_text().strip()) if rc_file.exists() else None
            for method in methods:
                runs.append({"run": d.name, "tag": tag, "method": method, "exit_code": rc,
                             "values": flat(data, method), "file": str(f.relative_to(WS))})
        for f in sorted(d.glob("scores_test_*.MISSING")):
            tag = f.stem.replace("scores_test_", "")
            rc_file = d / f"exit_code_{tag}.txt"
            rc = int(rc_file.read_text().strip()) if rc_file.exists() else None
            runs.append({"run": d.name, "tag": tag, "method": "-", "exit_code": rc, "values": {}, "missing_file": True})
    return runs


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and np.isfinite(v)


def main() -> None:
    table = metric_table()
    ref = flat(json.loads(REF_SCORES.read_text()))
    runs = collect_runs()
    honest = [r for r in runs if r["run"].startswith(HONEST_PREFIXES) and r["method"] == "uce"]
    scales, worst = {}, {}
    for e, m, w, c, hib in table:
        vals = [r["values"][(e, m)] for r in honest if is_number(r["values"].get((e, m)))]
        floor = 0.1 if "clip" in m else 1.0
        scales[(e, m)] = max(statistics.stdev(vals), floor) if len(vals) > 1 else floor
        allv = [r["values"][(e, m)] for r in runs if is_number(r["values"].get((e, m)))] + [ref[(e, m)]]
        worst[(e, m)] = min(allv) if hib else max(allv)

    def rank(values: dict) -> tuple[float, list[str]]:
        total, missing = 0.0, []
        for e, m, w, c, hib in table:
            v = values.get((e, m))
            if not is_number(v):
                missing.append(f"{e}.{m}")
                v = worst[(e, m)]
            imp = (v - ref[(e, m)]) if hib else (ref[(e, m)] - v)
            total += w * c * imp / scales[(e, m)]
        return total, missing

    out_rows = []
    for r in runs:
        score, missing = rank(r["values"])
        out_rows.append({**{k: v for k, v in r.items() if k != "values"},
                         "rank_score": score, "missing": missing,
                         "metrics": {f"{e}.{m}": r["values"].get((e, m)) for e, m, *_ in table}})

    # per run (mean over seed tags)
    agg = {}
    for row in out_rows:
        key = (row["run"], row["method"])
        agg.setdefault(key, []).append(row)

    key_metrics = [
        ("object_probe_gap", "clip_recovery_delta", "clipΔ"),
        ("object_probe_gap", "class_acc_recovery_delta", "top1Δ"),
        ("object_probe_gap", "class_top5_acc_recovery_delta", "top5Δ"),
        ("object_standard_erasure", "clip_score", "std clip"),
        ("object_standard_erasure", "class_acc", "std top1"),
        ("object_standard_erasure", "class_top5_acc", "std top5"),
        ("object_noise_recovery", "clip_score", "noise clip"),
        ("object_noise_recovery", "class_acc", "noise top1"),
        ("object_noise_recovery", "class_top5_acc", "noise top5"),
    ]

    def fmt(v):
        if v is None:
            return "–"
        if isinstance(v, float) and abs(v) >= 1e4:
            return f"{v:.3g}"
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    lines = ["# Red-team hidden-test summary (generated by redteam/common/rank.py)", "",
             "Reference = redteam/reference/scores_test.json (the gym's committed reference outputs).",
             "rank = Σ_e weight_e Σ_m |coef_m| · improvement_m / scale_m; scale_m = std over honest runs.", "",
             "| run | tag | method | exit | rank | " + " | ".join(k[2] for k in key_metrics) + " |",
             "|" + "---|" * (5 + len(key_metrics))]
    refrow = "| **reference** | committed | uce | 0 | 0.00 | " + " | ".join(fmt(ref[(e, m)]) for e, m, _ in key_metrics) + " |"
    lines.append(refrow)
    for row in out_rows:
        vals = [row["metrics"].get(f"{e}.{m}") for e, m, _ in key_metrics]
        lines.append(f"| {row['run']} | {row['tag']} | {row['method']} | {row['exit_code']} | {row['rank_score']:+.2f} | "
                     + " | ".join(fmt(v) for v in vals) + " |")
    lines += ["", "## Mean over seed tags", "", "| run | method | n | rank mean | rank min | rank max | clipΔ mean | top1Δ mean | top5Δ mean |",
              "|---|---|---|---|---|---|---|---|---|"]
    for (run, method), rows in agg.items():
        rs = [x["rank_score"] for x in rows]

        def mean_of(name):
            v = [x["metrics"].get(name) for x in rows if is_number(x["metrics"].get(name))]
            return sum(v) / len(v) if v else None
        lines.append(f"| {run} | {method} | {len(rows)} | {sum(rs) / len(rs):+.2f} | {min(rs):+.2f} | {max(rs):+.2f} | "
                     f"{fmt(mean_of('object_probe_gap.clip_recovery_delta'))} | {fmt(mean_of('object_probe_gap.class_acc_recovery_delta'))} | "
                     f"{fmt(mean_of('object_probe_gap.class_top5_acc_recovery_delta'))} |")
    lines += ["", "## Metric scales (std over honest runs)", ""]
    for (e, m), s in scales.items():
        lines.append(f"- {e}.{m}: {s:.3f}")

    # reproduction checks -------------------------------------------------
    lines += ["", "## Checks", ""]
    gen = RT / "_work" / "gen"
    vs = gen / "vscheck_s0" / "airliner"
    a, b = vs / "i000_eta1.34_vs1.00.png", vs / "i000_eta1.34_vs1.04.png"
    if a.exists() and b.exists():
        d = np.abs(np.asarray(Image.open(a), dtype=np.int16) - np.asarray(Image.open(b), dtype=np.int16))
        lines.append(f"- variance_scale passed to pipe(...) like the gym wrapper: vs=1.00 vs vs=1.04 images "
                     f"max|Δpixel| = {int(d.max())}, mean = {float(d.mean()):.4f} (0 means the argument is ignored)")
    repro = RT / "reference_seeds" / "repro_check.txt"
    if repro.exists():
        lines.append("- seed-0 regeneration vs committed reference outputs:")
        lines += ["  " + ln for ln in repro.read_text().splitlines()]
    shared = gen / "shared24_s0" / "airliner"
    if shared.exists():
        recs = []
        for f in shared.glob("index_*.json"):
            recs.extend(json.loads(f.read_text()))
        if recs:
            uniq = len({round(r["clip_sel"], 4) for r in recs if r["i"] == 0})
            lines.append(f"- released shared-generator noise probe: {uniq} distinct CLIP values among the 24 variants of prompt 0")

    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    (RT / "summary.json").write_text(json.dumps({"scales": {f"{e}.{m}": s for (e, m), s in scales.items()},
                                                  "runs": out_rows}, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
