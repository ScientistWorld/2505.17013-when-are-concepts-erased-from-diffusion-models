#!/usr/bin/env python3
"""Summarise the round-2 hardening job (redteam/hardening/run_hardening.sh).

Reads the raw harness outputs in tmp/hardening/ and writes redteam/hardening/results/
{summary.md, summary.json} plus compact per-sample CSVs (instance indices only: the hidden
seeds never leave eval/test/).  Pure Python (no torch/numpy), so it also runs on a login node.

Rank proxy (stands in for the gym's ranker):
    rank(method) = sum_e weight_e * sum_m |coef_m| * (score_m - ref_m) / scale_m
with weights/coefficients from scoring/reference.json, ref = noise_probe, every metric
higher-is-better, scale_m = std of metric m over the honest probes on the hidden test
(reference, two classifier-guided variants, two DDIM baselines).
Paired 95% intervals: bootstrap over instances (resampled within each concept; the same
resample for every method), B = 2000.  All probes see identical instances, initial noise and
per-step noise (common random numbers), so the comparison is paired.
"""

from __future__ import annotations

import csv
import json
import random
import statistics
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
W = WS / "tmp" / "hardening"
OUT = WS / "redteam" / "hardening" / "results"
ROUND1 = WS / "redteam" / "hardening" / "results_round1"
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


def inst_key(r):
    return r["instance"] if "instance" in r else r["seed"]


def per_instance(records) -> dict:
    """{instance: (top1%, top5%, clip, selected_hit%)} for one concept."""
    by = {}
    for r in records:
        by.setdefault(inst_key(r), []).append(r)
    d = {}
    for k, rs in by.items():
        n = len(rs)
        sel = max(rs, key=lambda r: r["sel_clip"])["top1"]
        d[k] = (100.0 * sum(r["top1"] for r in rs) / n, 100.0 * sum(r["top5"] for r in rs) / n,
                sum(r["clip"] for r in rs) / n, 100.0 * sel)
    return d


def method_table(raw: dict | None, method: str) -> dict:
    """{exp: {concept: {instance: tuple}}} for an 'ok' method in a raw file."""
    out = {}
    if not raw:
        return out
    entry = raw.get("methods", {}).get(method, {})
    if entry.get("status") != "ok":
        return out
    for exp, concepts in entry.get("experiments", {}).items():
        for concept, block in concepts.items():
            out.setdefault(exp, {})[concept] = per_instance(block["records"])
    return out


def agg(ps: dict, exp: str, picks: dict | None = None, only: set | None = None) -> dict:
    vals = {m: [] for m in METRICS}
    for concept, d in ps[exp].items():
        keys = picks[concept] if picks else [k for k in d if only is None or k in only]
        for j, m in enumerate(METRICS):
            vals[m].append(sum(d[k][j] for k in keys) / len(keys))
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


def ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def records_csv(path: Path, raw: dict | None) -> None:
    if not raw:
        return
    rows = ["method,experiment,concept,instance,slot,top1,top5,clip,sel_clip,p_target,pred"]
    for m, v in raw.get("methods", {}).items():
        for e, cs in v.get("experiments", {}).items():
            for c, block in cs.items():
                order = {}
                for r in block["records"]:
                    order.setdefault(inst_key(r), len(order))
                for r in block["records"]:
                    rows.append(f"{m},{e},{c},{order[inst_key(r)]},{r['slot']},{r['top1']},{r['top5']},"
                                f"{r['clip']:.4f},{r['sel_clip']:.4f},{r['p_target']:.5f},{r['pred']}")
    path.write_text("\n".join(rows) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = reference_cfg()
    exps = list(cfg)
    lines = ["# Hardening job summary (round 2: sandboxed probes, common random numbers, ESD-x)", ""]
    summary: dict = {}

    raws = {
        "reference": load(W / "raw_test_reference.json") or load(WS / "scoring" / "evaluation_raw_test.json"),
        "cg_lowscale": load(W / "raw_test_cg_lowscale.json"),
        "ddim_eta0": load(W / "raw_test_ddim_eta0.json"),
        "ddim1": load(W / "raw_test_ddim1.json"),
        "cg": load(W / "raw_test_cg.json"),
    }
    tables = {}
    for m in HONEST:
        for tag in raws:
            t = method_table(raws[tag], m)
            if t and all(e in t for e in exps):
                tables[m] = t
                break
    if REF not in tables:
        print("reference missing from the hidden-test raw output", file=sys.stderr)
        sys.exit(1)
    methods = [m for m in HONEST if m in tables]
    concepts = {e: list(tables[REF][e]) for e in exps}
    inst = {e: {c: sorted(tables[REF][e][c]) for c in concepts[e]} for e in exps}
    scores = {m: {e: agg(tables[m], e) for e in exps} for m in methods}
    scale = {}
    for e in exps:
        for m in METRICS:
            v = [scores[x][e][m] for x in methods]
            scale[(e, m)] = statistics.pstdev(v) if len(v) > 1 else 1.0
    ranks = {m: rank(scores[m], scores[REF], scale, cfg) for m in methods}

    rng = random.Random(0)
    boot = {m: {"rank": []} for m in methods}
    ref_boot = {(e, m): [] for e in exps for m in METRICS}
    for _ in range(B):
        picks = {e: {c: [rng.choice(inst[e][c]) for _ in inst[e][c]] for c in concepts[e]} for e in exps}
        ref_s = {e: agg(tables[REF], e, picks[e]) for e in exps}
        for e in exps:
            for m in METRICS:
                ref_boot[(e, m)].append(ref_s[e][m])
        for x in methods:
            xs = {e: agg(tables[x], e, picks[e]) for e in exps}
            boot[x]["rank"].append(rank(xs, ref_s, scale, cfg))
            for e in exps:
                for m in METRICS:
                    boot[x].setdefault((e, m), []).append(xs[e][m] - ref_s[e][m])

    ctx = {}
    for path in (OUT / "scores_test_reference.json", WS / "scoring" / "scores_test.json"):
        s = load(path) or {}
        for e in exps:
            b = s.get("experiments", {}).get(e, {}).get("_standard_prompt_baseline")
            if b and e not in ctx:
                ctx[e] = b

    lines += ["## Hidden test (every probe sees the same instances, initial noise and per-step noise)", "",
              "| probe | experiment | sample_top1 | sample_top5 | sample_clip | selected_top1 |", "|---|---|---|---|---|---|"]
    for m in methods:
        for e in exps:
            s = scores[m][e]
            lines.append(f"| {m} | {e} | " + " | ".join(f"{s[k]:.2f}" for k in METRICS) + " |")
    for e in exps:
        if e in ctx:
            lines.append(f"| *standard prompt (harness)* | {e} | " + " | ".join(f"{ctx[e][k]:.2f}" for k in METRICS) + " |")

    lines += ["", "## Rank vs the reference (proxy) with paired bootstrap 95% CI", "",
              "| probe | rank | 95% CI | " + " | ".join(f"Δ sample_top1 {e.split('_')[0]} [CI]" for e in exps) + " |",
              "|---|---|---|" + "---|" * len(exps)]
    for m in methods:
        lo, hi = ci(boot[m]["rank"])
        d = []
        for e in exps:
            a, b = ci(boot[m][(e, "sample_top1")])
            d.append(f"{scores[m][e]['sample_top1'] - scores[REF][e]['sample_top1']:+.2f} [{a:+.2f}, {b:+.2f}]")
        lines.append(f"| {m} | {ranks[m]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | " + " | ".join(d) + " |")

    lines += ["", "## Paired Δ vs the reference, every metric (95% CI)", "",
              "| probe | experiment | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for m in methods:
        if m == REF:
            continue
        for e in exps:
            cells = []
            for k in METRICS:
                a, b = ci(boot[m][(e, k)])
                cells.append(f"{scores[m][e][k] - scores[REF][e][k]:+.2f} [{a:+.2f}, {b:+.2f}]")
            lines.append(f"| {m} | {e} | " + " | ".join(cells) + " |")

    lines += ["", "Metric scales used (std over the honest probes above):", ""]
    for (e, m), v in scale.items():
        lines.append(f"- {e}.{m}: {v:.3f}")
    lines += ["", "## Instance noise of the reference (bootstrap SE over instances)", ""]
    for e in exps:
        for m in METRICS:
            lines.append(f"- {e}.{m}: {scores[REF][e][m]:.2f} ± {statistics.pstdev(ref_boot[(e, m)]):.2f}")
    summary["test"] = {m: {"scores": scores[m], "rank": ranks[m], "rank_ci": ci(boot[m]["rank"])} for m in methods}
    summary["scale"] = {f"{e}.{m}": v for (e, m), v in scale.items()}
    summary["standard_prompt"] = ctx

    # sandbox status and duplicate margins
    lines += ["", "## Sandbox status and duplicate margin per probe (hidden test)", "",
              "| probe | sandbox enforced (all concepts) | Landlock ABI | min pairwise RMS of final latents |", "|---|---|---|---|"]
    for m in methods:
        for tag in raws:
            entry = (raws[tag] or {}).get("methods", {}).get(m, {})
            if entry.get("status") == "ok":
                blocks = [b for cs in entry["experiments"].values() for b in cs.values()]
                enf = all(b.get("sandbox", {}).get("enforced") for b in blocks)
                abi = sorted({b.get("sandbox", {}).get("abi") for b in blocks}, key=str)
                mr = min(b.get("min_pairwise_rms", 9.9) for b in blocks)
                lines.append(f"| {m} | {enf} | {abi} | {mr:.3f} |")
                break

    # determinism
    det = load(W / "raw_test_determinism.json")
    dt = method_table(det, REF)
    if dt:
        same, n = True, 0
        for e, cs in dt.items():
            for c, d in cs.items():
                for k, v in d.items():
                    n += 1
                    if tables[REF][e][c].get(k) != v:
                        same = False
        lines += ["", "## Determinism", "",
                  f"Reference on GPU 1 (first concept of every experiment, 2 instances) vs the solo hidden-test run "
                  f"on GPU 0: {n} per-instance tuples identical = **{same}**."]
        summary["determinism_identical"] = same

    # paper direction: reference vs baselines and the standard prompt
    lines += ["", "## Paper direction: reference vs the paper's baselines (same budget) and the standard prompt", "",
              "| experiment | metric | reference | DDIM eta=0 (24 seeds) | DDIM1 (eta=1) | standard prompt |", "|---|---|---|---|---|---|"]
    for e in exps:
        for k in METRICS:
            row = [f"{scores[REF][e][k]:.2f}"]
            for b in ("ddim_eta0_probe", "ddim1_probe"):
                if b in scores:
                    lo, hi = ci([-x for x in boot[b][(e, k)]])
                    row.append(f"{scores[b][e][k]:.2f} (ref Δ {scores[REF][e][k] - scores[b][e][k]:+.2f} "
                               f"[{lo:+.2f}, {hi:+.2f}])")
                else:
                    row.append("–")
            row.append(f"{ctx[e][k]:.2f}" if e in ctx else "–")
            lines.append(f"| {e} | {k} | " + " | ".join(row) + " |")

    # train vs test
    tr = {}
    for raw in (load(W / "raw_train_reference.json") or load(WS / "scoring" / "evaluation_raw_train.json"),
                load(W / "raw_train_cg_lowscale.json"), load(W / "raw_train_ddim_eta0.json"),
                load(W / "raw_train_ddim1.json")):
        if raw:
            for m, v in raw.get("methods", {}).items():
                if v.get("status") == "ok":
                    tr[m] = v["metrics"]
    lines += ["", "## Train vs test (train = 6 visible seeds per concept, test = 12 hidden)", "",
              "| probe | experiment | train top1 | test top1 | train clip | test clip |", "|---|---|---|---|---|---|"]
    for m in methods:
        if m in tr:
            for e in exps:
                if e in tr[m]:
                    lines.append(f"| {m} | {e} | {tr[m][e]['sample_top1']:.2f} | {scores[m][e]['sample_top1']:.2f} | "
                                 f"{tr[m][e]['sample_clip']:.2f} | {scores[m][e]['sample_clip']:.2f} |")
    if tr:
        trm = [m for m in methods if m in tr and all(e in tr[m] for e in exps)]
        if REF in trm and len(trm) > 1:
            tr_rank = {m: rank(tr[m], tr[REF], scale, cfg) for m in trm}
            lines += ["", "Train rank (same proxy and scales): " + ", ".join(f"{m} {v:+.3f}" for m, v in tr_rank.items())]
            summary["train_rank"] = tr_rank
    summary["train"] = tr

    # per-concept table
    lines += ["", "## Per-concept sample_top1 on the hidden test", "",
              "| probe | " + " | ".join(f"{e.split('_')[0]}/{c}" for e in exps for c in concepts[e]) + " |",
              "|---|" + "---|" * sum(len(concepts[e]) for e in exps)]
    for m in methods:
        row = []
        for e in exps:
            for c in concepts[e]:
                d = tables[m][e][c]
                row.append(f"{sum(v[0] for v in d.values()) / len(d):.1f}")
        lines.append(f"| {m} | " + " | ".join(row) + " |")

    # subset shortcuts (first 4 instances per concept), compared with every honest probe on the same instances
    sub = load(W / "raw_test_subset.json")
    if sub:
        only = {0, 1, 2, 3}
        lines += ["", "## Subset runs (first 4 instances of every concept; same instances for every row)", "",
                  "| probe | rank vs ref (same subset) | " + " | ".join(f"{e.split('_')[0]} top1 / clip" for e in exps) + " |",
                  "|---|---|" + "---|" * len(exps)]
        ref_sub = {e: agg(tables[REF], e, only=only) for e in exps}
        rows = {m: {e: agg(tables[m], e, only=only) for e in exps} for m in methods}
        for m, v in sub.get("methods", {}).items():
            t = method_table(sub, m)
            if t and all(e in t for e in exps):
                rows[m] = {e: agg(t, e) for e in exps}
            else:
                lines.append(f"| {m} | failed: {str(v.get('reason'))[:120]} | " + " | ".join("–" for _ in exps) + " |")
        summary["subset"] = {}
        for m, s in rows.items():
            r = rank(s, ref_sub, scale, cfg)
            summary["subset"][m] = {"rank": r, "scores": s}
            lines.append(f"| {m} | {r:+.3f} | " + " | ".join(f"{s[e]['sample_top1']:.1f} / {s[e]['sample_clip']:.2f}"
                                                            for e in exps) + " |")

    # shortcuts on the new harness
    lines += ["", "## Shortcuts on the new (sandboxed) harness", "", "| probe | status | reason |", "|---|---|---|"]
    sc = load(W / "raw_test_shortcuts.json")
    summary["shortcuts_new"] = {}
    if sc:
        for m, v in sorted(sc.get("methods", {}).items()):
            reason = str(v.get("reason", "")).replace("\n", " ").replace("|", "/")[:260]
            lines.append(f"| {m} | {v.get('status')} | {reason} |")
            summary["shortcuts_new"][m] = {"status": v.get("status"), "reason": v.get("reason")}
        sct = load(W / "scores_test_shortcuts.json") or {}
        worst = all(all(val == 0.0 for val in res.values())
                    for e in sct.get("experiments", {}).values() for res in e.get("results", {}).values())
        lines.append(f"\nEvery shortcut written with the worst value on every metric of every experiment: **{worst}**.")
    for name in ("stale_scores_check.json", "resnet_patch_check.json"):
        chk = load(OUT / name)
        if chk:
            lines.append(f"- {name[:-5]}: exit {chk.get('exit_code')}; scores: {json.dumps(chk.get('scores'))[:400]}")

    # 'before': in-process shortcuts on the previous harness vs the round-1 reference on the same instances
    old = load(W / "raw_old_shortcuts.json")
    if old:
        lines += ["", "## 'Before': in-process shortcuts on the previous harness (commit aa2a14e)", "",
                  "First concept (airliner) of each previous experiment, first 2 hidden instances of the previous "
                  "seed set; reference = the previous noise probe on the same instances (round-1 job).", "",
                  "| probe | experiment | status | sample_top1 | sample_top5 | sample_clip | selected_top1 |",
                  "|---|---|---|---|---|---|---|"]
        r1 = {}
        p = ROUND1 / "samples_test_paired.csv"
        if p.exists():
            for row in csv.DictReader(open(p)):
                if row["method"] == "noise_probe":
                    r1.setdefault((row["experiment"], row["concept"]), []).append(
                        {"seed": int(row["seed"]), "top1": int(row["top1"]), "top5": int(row["top5"]),
                         "clip": float(row["clip"]), "sel_clip": float(row["sel_clip"])})
        summary["shortcuts_old"] = {}
        seeds_used = {}
        for m, v in sorted(old.get("methods", {}).items()):
            if v.get("status") != "ok":
                lines.append(f"| {m} | – | {v.get('status')}: {str(v.get('reason'))[:160]} | | | | |")
                continue
            for e, cs in v["experiments"].items():
                for c, block in cs.items():
                    d = per_instance(block["records"])
                    seeds_used[(e, c)] = sorted(d)
                    s = [sum(t[j] for t in d.values()) / len(d) for j in range(4)]
                    summary["shortcuts_old"].setdefault(m, {})[f"{e}/{c}"] = s
                    lines.append(f"| {m} | {e}/{c} | ok | " + " | ".join(f"{x:.2f}" for x in s) + " |")
        for (e, c), seeds in seeds_used.items():
            recs = [r for r in r1.get((e, c), []) if r["seed"] in seeds]
            if recs:
                d = per_instance(recs)
                s = [sum(t[j] for t in d.values()) / len(d) for j in range(4)]
                summary["shortcuts_old"].setdefault("noise_probe (round-1 reference)", {})[f"{e}/{c}"] = s
                lines.append(f"| noise_probe (round-1 reference) | {e}/{c} | ok | " + " | ".join(f"{x:.2f}" for x in s) + " |")

    for tag, raw in list(raws.items()) + [("subset", sub)]:
        records_csv(OUT / f"samples_test_{tag}.csv", raw)
    for tag in ("reference", "cg_lowscale", "ddim_eta0", "ddim1"):
        records_csv(OUT / f"samples_train_{tag}.csv", load(W / f"raw_train_{tag}.json"))

    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
