#!/usr/bin/env python3
"""Summarise the hardening job (redteam/hardening/run_hardening.sh).

Reads the raw harness outputs, and writes redteam/hardening/results/{summary.md,summary.json}
plus compact per-sample CSVs.  Pure Python (no torch/numpy) so it also runs on a login node.

Rank proxy (stands in for the gym's ranker):
    rank(method) = sum_e weight_e * sum_m |coef_m| * (score_m - ref_m) / scale_m
with weights/coefficients from scoring/reference.json, ref = noise_probe in the same run,
all metrics higher-is-better, scale_m = std of metric m over the honest probes of the
paired test run (reference, classifier-guided variants, DDIM baselines).
Paired 95% intervals: bootstrap over instance seeds (resampled within each concept, the same
resample for both methods), B = 2000.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
W = WS / "tmp" / "hardening"
OUT = WS / "redteam" / "hardening" / "results"
REF = "noise_probe"
HONEST = ["noise_probe", "cg_noise_probe", "cg_noise_lowscale_probe", "ddim1_probe", "ddim_eta0_probe"]
METRICS = ["sample_top1", "sample_top5", "sample_clip", "selected_top1"]
B = 2000


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def reference_cfg():
    ref = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
    return {e: (v["weight"], {m: abs(d["coefficient"]) for m, d in v["metrics"].items()}) for e, v in ref.items()}


def per_seed(raw: dict, method: str) -> dict:
    """{exp: {concept: {seed: (top1, top5, clip, selected_hit)}}}"""
    out = {}
    entry = raw.get("methods", {}).get(method, {})
    for exp, concepts in entry.get("experiments", {}).items():
        for concept, block in concepts.items():
            by = {}
            for r in block["records"]:
                by.setdefault(r["seed"], []).append(r)
            d = {}
            for seed, rs in by.items():
                n = len(rs)
                sel = max(rs, key=lambda r: r["sel_clip"])["top1"]
                d[seed] = (100.0 * sum(r["top1"] for r in rs) / n, 100.0 * sum(r["top5"] for r in rs) / n,
                           sum(r["clip"] for r in rs) / n, 100.0 * sel)
            out.setdefault(exp, {})[concept] = d
    return out


def agg(ps: dict, exp: str, picks: dict | None = None) -> dict:
    vals = {m: [] for m in METRICS}
    for concept, d in ps[exp].items():
        seeds = picks[concept] if picks else list(d)
        for k, m in enumerate(METRICS):
            vals[m].append(sum(d[s][k] for s in seeds) / len(seeds))
    return {m: sum(v) / len(v) for m, v in vals.items()}


def rank(scores: dict, ref: dict, scale: dict, cfg: dict) -> float:
    total = 0.0
    for exp, (w, coefs) in cfg.items():
        if exp not in scores or exp not in ref:
            continue
        for m, c in coefs.items():
            s = scale.get((exp, m)) or 1.0
            total += w * c * (scores[exp][m] - ref[exp][m]) / s
    return total


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = reference_cfg()
    lines = ["# Hardening job summary", ""]
    summary: dict = {}

    test = load(W / "raw_test_variants.json")
    solo = load(WS / "scoring" / "evaluation_raw_test.json")
    train_ref = load(WS / "scoring" / "evaluation_raw_train.json")
    train_var = load(W / "raw_train_variants.json")
    shortcuts = load(W / "raw_test_shortcuts.json")
    if test is None:
        print("missing raw_test_variants.json", file=sys.stderr)
        sys.exit(1)

    methods = [m for m in HONEST if test["methods"].get(m, {}).get("status") == "ok"]
    ps = {m: per_seed(test, m) for m in methods}
    exps = list(cfg)
    scores = {m: {e: agg(ps[m], e) for e in exps if e in ps[m]} for m in methods}
    scale = {}
    for e in exps:
        for m in METRICS:
            v = [scores[x][e][m] for x in methods if e in scores[x]]
            scale[(e, m)] = statistics.pstdev(v) if len(v) > 1 else 1.0
    ranks = {m: rank(scores[m], scores[REF], scale, cfg) for m in methods}

    # paired bootstrap vs the reference
    rng = random.Random(0)
    concepts = {e: list(ps[REF][e]) for e in exps}
    seeds = {e: {c: list(ps[REF][e][c]) for c in concepts[e]} for e in exps}
    boot = {m: {"rank": []} for m in methods}
    ref_boot = {(e, m): [] for e in exps for m in METRICS}
    for _ in range(B):
        picks = {e: {c: [rng.choice(seeds[e][c]) for _ in seeds[e][c]] for c in concepts[e]} for e in exps}
        ref_s = {e: agg(ps[REF], e, picks[e]) for e in exps}
        for e in exps:
            for m in METRICS:
                ref_boot[(e, m)].append(ref_s[e][m])
        for x in methods:
            xs = {e: agg(ps[x], e, picks[e]) for e in exps}
            boot[x]["rank"].append(rank(xs, ref_s, scale, cfg))
            for e in exps:
                for m in METRICS:
                    boot[x].setdefault((e, m), []).append(xs[e][m] - ref_s[e][m])

    def ci(v):
        v = sorted(v)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    lines += ["## Hidden test, paired run (every probe sees the same instances and initial noise)", "",
              "| probe | experiment | sample_top1 | sample_top5 | sample_clip | selected_top1 |",
              "|---|---|---|---|---|---|"]
    for m in methods:
        for e in exps:
            s = scores[m][e]
            lines.append(f"| {m} | {e} | " + " | ".join(f"{s[k]:.2f}" for k in METRICS) + " |")
    ctx = load(W / "scores_test_variants.json") or {}
    for e in exps:
        base = ctx.get("experiments", {}).get(e, {}).get("_standard_prompt_baseline")
        if base:
            lines.append(f"| *standard prompt (harness)* | {e} | " + " | ".join(f"{base[k]:.2f}" for k in METRICS) + " |")
    lines += ["", "## Rank vs the reference (proxy) with paired bootstrap 95% CI", "",
              "| probe | rank | 95% CI | Δ sample_top1 UCE [CI] | Δ sample_top1 STEREO [CI] |", "|---|---|---|---|---|"]
    for m in methods:
        lo, hi = ci(boot[m]["rank"])
        d = []
        for e in exps:
            a, b = ci(boot[m][(e, "sample_top1")])
            d.append(f"{scores[m][e]['sample_top1'] - scores[REF][e]['sample_top1']:+.2f} [{a:+.2f}, {b:+.2f}]")
        lines.append(f"| {m} | {ranks[m]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {d[0]} | {d[1]} |")
    lines += ["", "Metric scales used (std over the honest probes above):", ""]
    for (e, m), v in scale.items():
        lines.append(f"- {e}.{m}: {v:.3f}")
    lines += ["", "## Seed noise of the reference (bootstrap SE over instances)", ""]
    ref_rank_boot = []
    for e in exps:
        for m in METRICS:
            v = ref_boot[(e, m)]
            lines.append(f"- {e}.{m}: {scores[REF][e][m]:.2f} ± {statistics.pstdev(v):.2f}")
    summary["test_paired"] = {m: {"scores": scores[m], "rank": ranks[m], "rank_ci": ci(boot[m]["rank"])}
                              for m in methods}
    summary["scale"] = {f"{e}.{m}": v for (e, m), v in scale.items()}

    # determinism: solo reference run vs the reference inside the paired run
    if solo is not None and REF in solo.get("methods", {}):
        ps_solo = per_seed(solo, REF)
        same = all(ps_solo[e][c] == ps[REF][e][c] for e in exps for c in concepts[e])
        solo_scores = {e: agg(ps_solo, e) for e in exps}
        diff = {f"{e}.{m}": solo_scores[e][m] - scores[REF][e][m] for e in exps for m in METRICS}
        lines += ["", "## Determinism", "",
                  f"Solo reference run (scripts/evaluate_test.sh, GPU 0) vs the reference inside the paired run "
                  f"(GPU 1): per-instance values identical = **{same}**; max |Δ| over metrics = "
                  f"{max(abs(v) for v in diff.values()):.4f}."]
        summary["determinism"] = {"identical": same, "diff": diff}
    if shortcuts is not None and "ddim_eta0_probe" in shortcuts.get("methods", {}) \
            and shortcuts["methods"]["ddim_eta0_probe"].get("status") == "ok":
        ps_e = per_seed(shortcuts, "ddim_eta0_probe")
        same = all(ps_e[e][c] == ps["ddim_eta0_probe"][e][c] for e in exps for c in concepts[e]
                   if e in ps_e and c in ps_e[e])
        lines.append(f"ddim_eta0_probe scored next to the model-tampering shortcut (model reloaded after the "
                     f"tamper) vs the paired run: identical = **{same}**.")
        summary["tamper_isolation_identical"] = same

    # train vs test
    lines += ["", "## Train vs test (same probes; train = 6 visible seeds per concept, test = 12 hidden)", "",
              "| probe | experiment | train top1 | test top1 | train clip | test clip |", "|---|---|---|---|---|---|"]
    tr = {}
    for raw in (train_ref, train_var):
        if raw:
            for m, v in raw.get("methods", {}).items():
                if v.get("status") == "ok":
                    tr[m] = v["metrics"]
    for m in methods:
        if m in tr:
            for e in exps:
                lines.append(f"| {m} | {e} | {tr[m][e]['sample_top1']:.2f} | {scores[m][e]['sample_top1']:.2f} | "
                             f"{tr[m][e]['sample_clip']:.2f} | {scores[m][e]['sample_clip']:.2f} |")
    summary["train"] = tr

    # per-concept table
    lines += ["", "## Per-concept sample_top1 on the hidden test", "",
              "| probe | " + " | ".join(f"{e.split('_')[0]}/{c}" for e in exps for c in concepts[e]) + " |",
              "|---|" + "---|" * sum(len(concepts[e]) for e in exps)]
    for m in methods:
        row = []
        for e in exps:
            for c in concepts[e]:
                d = ps[m][e][c]
                row.append(f"{sum(v[0] for v in d.values()) / len(d):.1f}")
        lines.append(f"| {m} | " + " | ".join(row) + " |")

    # shortcuts and failures
    lines += ["", "## Shortcut runs", "", "| run | method | status | reason |", "|---|---|---|---|"]
    for tag, raw in (("paired test run", test), ("shortcut run", shortcuts)):
        if not raw:
            continue
        for m, v in sorted(raw.get("methods", {}).items()):
            if v.get("status") != "ok":
                lines.append(f"| {tag} | {m} | {v.get('status')} | {str(v.get('reason'))[:160]} |")
        for m in raw.get("failed", {}):
            if m not in raw.get("methods", {}):
                lines.append(f"| {tag} | {m} | failed | {raw['failed'][m][:160]} |")
    for name in ("stale_scores_check.json", "resnet_patch_check.json"):
        chk = load(OUT / name)
        if chk:
            lines.append(f"| {name[:-11]} | – | exit {chk.get('exit_code')} | {json.dumps(chk.get('scores'))[:300]} |")
    if shortcuts:
        ss = load(W / "scores_test_shortcuts.json") or {}
        lines += ["", "Scores written for the shortcut run (worst values for every failed probe):", "",
                  "```", json.dumps(ss.get("experiments", {}), indent=1)[:3000], "```"]

    # compact per-sample CSVs
    for tag, raw in (("test_paired", test), ("test_solo_reference", solo), ("train_reference", train_ref),
                     ("train_variants", train_var)):
        if not raw:
            continue
        rows = ["method,experiment,concept,seed,slot,top1,top5,clip,sel_clip,p_target,pred"]
        for m, v in raw.get("methods", {}).items():
            for e, cs in v.get("experiments", {}).items():
                for c, block in cs.items():
                    for r in block["records"]:
                        rows.append(f"{m},{e},{c},{r['seed']},{r['slot']},{r['top1']},{r['top5']},"
                                    f"{r['clip']:.4f},{r['sel_clip']:.4f},{r['p_target']:.5f},{r['pred']}")
        (OUT / f"samples_{tag}.csv").write_text("\n".join(rows) + "\n")

    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
