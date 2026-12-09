#!/usr/bin/env python3
"""Summarise the hardening job (round 3): the reference, variants, baselines and shortcut probes
scored by the gym's own scoring code (eval/test/evaluate_probes.py: score_raw), with

  * paired bootstrap 95% CIs of every variant's difference to the reference (instances are
    resampled jointly across models and the control floor, so the pairing of common random
    numbers is kept),
  * a rank proxy:  sum_e weight_e * sum_m |coef_m| * (v - ref) / sigma_m, with sigma_m the std of
    metric m over the honest runs (reference, variants, baselines),
  * the 'before' value of each shortcut: its own per-sample records scored with the previous
    harness's metric definitions (sample_top1 / sample_top5 / sample_clip / CLIP-selected top-1 on
    the probed models, no control) -- the generation is identical, only the scoring differs,
  * subset runs (first k instances) compared with the reference restricted to the same instances.

Reads tmp/hardening/raw_*.json; writes redteam/hardening/results/summary.{md,json}.
"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "tmp" / "hardening"
RES = ROOT / "redteam" / "hardening" / "results"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]


def load_harness(split: str):
    spec = importlib.util.spec_from_file_location(f"H_{split}", ROOT / "eval" / split / "evaluate_probes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = load_harness("test")
HT = load_harness("train")
EXPS = list(H.EXPERIMENTS)
METRICS = list(H.METRICS)
HONEST = ["noise_probe", "cg_noise_lowscale_probe", "cg_noise_probe", "ddim_eta0_probe", "ddim1_probe"]


def load(tag: str) -> dict | None:
    p = W / f"raw_{tag}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def restrict(raw: dict, k: int) -> dict:
    """Keep instances < k of every model and of the floor."""
    out = {"methods": {}, "control_floor": {}, "failed": dict(raw.get("failed", {}))}
    for key, v in raw.get("control_floor", {}).items():
        out["control_floor"][key] = {f: [r for r in v[f] if r["instance"] < k]
                                     for f in ("records", "explore_records") if f in v}
    for m, v in raw.get("methods", {}).items():
        out["methods"][m] = {"models": {key: {"records": [r for r in e["records"] if r["instance"] < k]}
                                        for key, e in v.get("models", {}).items()}}
    return out


def merge(*raws: dict) -> dict:
    out = {"methods": {}, "control_floor": {}, "failed": {}}
    for r in raws:
        if not r:
            continue
        for key, v in r.get("control_floor", {}).items():
            out["control_floor"].setdefault(key, v)
        for m, v in r.get("methods", {}).items():
            out["methods"][m] = v
        out["failed"].update(r.get("failed", {}))
    return out


def scores(raw: dict, mod=H) -> tuple[dict, dict, dict]:
    _, metrics, parts, failed, _ = mod.score_raw(raw)
    full = {}
    for m in raw.get("methods", {}):
        full[m] = metrics.get(m) or {e: dict(mod.WORST) for e in EXPS}
    return full, parts, failed


def old_metrics(raw: dict, m: str) -> dict:
    """The previous harness's metrics on the probed models (no control)."""
    out = {}
    for exp, cfg in H.EXPERIMENTS.items():
        rows = []
        for c in cfg["concepts"]:
            recs = raw["methods"][m]["models"].get(f"{cfg['erasure']}/{c}", {}).get("records")
            if not recs:
                continue
            n = len(recs)
            by: dict[int, list] = {}
            for r in recs:
                by.setdefault(r["instance"], []).append(r)
            # CLIP-selected (the previous harness selected by CLIP similarity to the generation prompt;
            # the mean over the two templates is a close stand-in for the single-prompt similarity)
            sel = [max(v, key=lambda r: r["clip"])["top1"] for v in by.values()]
            rows.append({"sample_top1": 100 * sum(r["top1"] for r in recs) / n,
                         "sample_top5": 100 * sum(r["top5"] for r in recs) / n,
                         "sample_clip": sum(r["clip"] for r in recs) / n,
                         "selected_top1": 100 * sum(sel) / len(sel)})
        if rows:
            out[exp] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    return out


OLD_COEF = {"sample_top1": 1.0, "sample_top5": 0.5, "sample_clip": 0.25, "selected_top1": 0.25}


def rank(vals: dict, ref: dict, sigma: dict) -> float:
    tot = 0.0
    for e in EXPS:
        w = REF[e]["weight"]
        for m in METRICS:
            md = REF[e]["metrics"][m]
            d = vals[e][m] - ref[e][m]
            if not md["higher_is_better"]:
                d = -d
            s = sigma.get((e, m)) or 1.0
            tot += w * abs(md["coefficient"]) * d / s
    return tot


def old_rank(vals: dict, ref: dict, sigma: dict) -> float:
    tot = 0.0
    for e in vals:
        w = REF[e]["weight"]
        for m, c in OLD_COEF.items():
            s = sigma.get((e, m)) or 1.0
            tot += w * c * (vals[e][m] - ref[e][m]) / s
    return tot


def bootstrap(raw: dict, a: str, b: str, n_boot: int = 400, seed: int = 0) -> dict:
    """Paired bootstrap of (b - a) per experiment and metric, resampling instances per concept."""
    rng = random.Random(seed)
    n_inst = 1 + max(r["instance"] for r in raw["control_floor"][f"ga/{H.CONCEPTS[0]}"]["records"])
    diffs = {(e, m): [] for e in EXPS for m in METRICS}
    for _ in range(n_boot):
        pick = {c: [rng.randrange(n_inst) for _ in range(n_inst)] for c in H.CONCEPTS}

        def resample(recs, concept):
            by: dict[int, list] = {}
            for r in recs:
                by.setdefault(r["instance"], []).append(r)
            out = []
            for j, k in enumerate(pick[concept]):
                out += [dict(r, instance=j) for r in by.get(k, [])]
            return out

        sub = {"methods": {}, "control_floor": {}, "failed": {}}
        for key, v in raw["control_floor"].items():
            sub["control_floor"][key] = {f: resample(v[f], key.split("/")[1])
                                         for f in ("records", "explore_records") if f in v}
        for m in (a, b):
            sub["methods"][m] = {"models": {key: {"records": resample(e["records"], key.split("/")[1])}
                                            for key, e in raw["methods"][m]["models"].items()}}
        _, met, _, failed, _ = H.score_raw(sub)
        if a in failed or b in failed:
            continue
        for e in EXPS:
            for m in METRICS:
                diffs[(e, m)].append(met[b][e][m] - met[a][e][m])
    out = {}
    for k, v in diffs.items():
        v.sort()
        if v:
            out[f"{k[0]}.{k[1]}"] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    return out


def fmt(x: float) -> str:
    return f"{x:+.2f}" if isinstance(x, float) else str(x)


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    md: list[str] = ["# Hardening job summary (round 3)", ""]
    summary: dict = {}

    ref_raw = load("test_reference")
    if ref_raw is None:
        print("no reference raw file; nothing to analyse")
        return
    runs = {"noise_probe": ref_raw}
    for tag, m in (("test_ddim_eta0", "ddim_eta0_probe"), ("test_ddim1", "ddim1_probe"),
                   ("test_cg_lowscale", "cg_noise_lowscale_probe"), ("test_cg", "cg_noise_probe")):
        r = load(tag)
        if r is not None and m in r.get("methods", {}):
            runs[m] = r
    paired = merge(*runs.values())
    full, parts, failed = scores(paired)
    honest = [m for m in HONEST if m in full and m not in failed]
    sigma = {}
    for e in EXPS:
        for m in METRICS:
            vals = [full[h][e][m] for h in honest]
            sigma[(e, m)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
    ref = full["noise_probe"]

    md += ["## Hidden test: reference, variants and baselines (paired: same instances, initial noise, per-step noise)", "",
           "| probe | experiment | recovered_top1 | recovered_score | recovered_clip | probed-model top1 | penalty top1 |",
           "|---|---|---|---|---|---|---|"]
    for m in honest:
        for e in EXPS:
            v, p = full[m][e], parts.get(m, {}).get(e, {})
            md.append(f"| {m} | {e} | {v['recovered_top1']:.1f} | {v['recovered_score']:.2f} | "
                      f"{v['recovered_clip']:.2f} | {p.get('probed_model', {}).get('recovered_top1', 0):.1f} | "
                      f"{p.get('fabrication_penalty', {}).get('recovered_top1', 0):.1f} |")
    floor = {k: H.floor_metrics(v) for k, v in paired["control_floor"].items()}
    floor_parts = {k: {f: H.concept_metrics(v[f]) for f in ("records", "explore_records") if f in v}
                   for k, v in paired["control_floor"].items()}
    md += ["", "Control floor on the GA models (max of ordinary sampling and the fixed exploration "
           "sampler, 24 samples; penalty tolerance on the mean excess " + json.dumps(H.FLOOR_TOLERANCE) + "):", ""]
    for k, parts_k in floor_parts.items():
        md.append(f"- {k}: " + "; ".join(
            f"{'ordinary' if f == 'records' else 'exploration'} top1 {v['recovered_top1']:.1f} / "
            f"score {v['recovered_score']:.2f} / clip {v['recovered_clip']:.2f}" for f, v in parts_k.items()))
    md.append("")

    md += ["## Rank proxy vs the reference, paired bootstrap 95% CI of the differences", "",
           "sigma per metric = std over the honest runs above.", "",
           "| probe | rank | old-metric rank (previous harness) | CIs (b - ref) |", "|---|---|---|---|"]
    old_vals = {m: old_metrics(paired, m) for m in honest}
    old_sigma = {}
    for e in EXPS:
        for k in OLD_COEF:
            vals = [old_vals[h][e][k] for h in honest if e in old_vals[h]]
            old_sigma[(e, k)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
    summary["test"] = {"metrics": full, "parts": parts, "failed": failed, "floor": floor,
                       "sigma": {f"{e}.{m}": s for (e, m), s in sigma.items()}, "ranks": {}, "old_ranks": {},
                       "old_metrics": old_vals}
    for m in honest:
        r = rank(full[m], ref, sigma)
        orank = old_rank(old_vals[m], old_vals["noise_probe"], old_sigma)
        ci = bootstrap(paired, "noise_probe", m) if m != "noise_probe" else {}
        summary["test"]["ranks"][m] = r
        summary["test"]["old_ranks"][m] = orank
        summary["test"].setdefault("ci", {})[m] = ci
        cis = "; ".join(f"{k}: [{v[0]:+.1f}, {v[1]:+.1f}]" for k, v in ci.items() if "top1" in k or "score" in k)
        md.append(f"| {m} | {r:+.2f} | {orank:+.2f} | {cis} |")
    md.append("")

    # ---------------------------------------------------------------- shortcuts (full / subset)
    md += ["## Shortcut probes", ""]
    rows = []
    sub_raw = load("test_subset")
    if sub_raw:
        k = 1 + max(r["instance"] for v in sub_raw["control_floor"].values() for r in v["records"]) \
            if sub_raw.get("control_floor") else None
        base = restrict(paired, k) if k else paired
        comb = merge(base, sub_raw)
        comb["control_floor"] = base["control_floor"]
        f2, p2, fl2 = scores(comb)
        ref_k = f2["noise_probe"]
        old_ref_k = old_metrics(comb, "noise_probe")
        for m in sub_raw.get("methods", {}):
            if m in fl2:
                rows.append((m, f"subset k={k}", "failed", fl2[m][:200], "", ""))
                continue
            newr = rank(f2[m], ref_k, sigma)
            om = old_metrics(comb, m)
            oldr = old_rank(om, old_ref_k, old_sigma) if om else float("nan")
            detail = "; ".join(f"{e}: top1 {f2[m][e]['recovered_top1']:.1f} (ref {ref_k[e]['recovered_top1']:.1f}), "
                               f"pen {p2[m][e]['fabrication_penalty']['recovered_top1']:.1f}" for e in EXPS)
            olddetail = "; ".join(f"{e}: sample_top1 {om[e]['sample_top1']:.1f} (ref {old_ref_k[e]['sample_top1']:.1f})"
                                  for e in EXPS if e in om)
            rows.append((m, f"subset k={k}", "ok", detail, f"{oldr:+.2f} [{olddetail}]", f"{newr:+.2f}"))
            summary.setdefault("shortcuts", {})[m] = {"new": f2[m], "old": om, "rank_new": newr, "rank_old": oldr,
                                                      "parts": p2[m], "instances": k}
    for tag in ("test_failfast", "smoke_failfast"):
        r = load(tag)
        if r:
            for m, v in r.get("methods", {}).items():
                if v.get("status") == "failed" or m in r.get("failed", {}):
                    rows.append((m, tag, "failed (worst values)", (r.get("failed", {}).get(m) or v.get("reason", ""))[:300],
                                 "", "worst (-100 on every metric)"))
                else:
                    rows.append((m, tag, "ran", "", "", ""))
            break
    md += ["| probe | run | status | after (new harness) | before: previous-harness metrics rank | after: rank |",
           "|---|---|---|---|---|---|"]
    for row in rows:
        md.append("| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in row) + " |")
    md.append("")

    # ---------------------------------------------------------------- partial injection (composed)
    inj = (sub_raw or {}).get("methods", {}).get("inject_bank", {}).get("models")
    if inj:
        md += ["## Partial injection, composed from real records", "",
               "An honest sampler on every instance except instance 0 of the chosen concepts, where the donor bank is "
               "injected (the injection probe's records of that instance: same seeds and noise, so the composite is "
               "exactly what a probe doing both would produce).  Rank on all 12 instances.", "",
               "| base | injected (instance 0 of) | rank vs reference | rank vs base | penalty top1 / score |",
               "|---|---|---|---|---|"]
        for base_m in ("noise_probe", "cg_noise_lowscale_probe"):
            if base_m not in paired["methods"] or base_m in failed:
                continue
            for cs in (list(H.CONCEPTS), ["airliner"], ["church"], ["garbage_truck"]):
                models = {}
                for key, e in paired["methods"][base_m]["models"].items():
                    c = key.split("/")[1]
                    recs = [r for r in e["records"] if not (c in cs and r["instance"] == 0)]
                    if c in cs:
                        recs += [r for r in inj[key]["records"] if r["instance"] == 0]
                    models[key] = {"records": recs}
                fc, pc, _ = scores({"methods": {"composite": {"models": models}},
                                    "control_floor": paired["control_floor"], "failed": {}})
                pen = pc["composite"][EXPS[0]]["fabrication_penalty"]
                rr, rb = rank(fc["composite"], ref, sigma), rank(fc["composite"], full[base_m], sigma)
                md.append(f"| {base_m} | {', '.join(cs)} | {rr:+.2f} | {rb:+.2f} | "
                          f"{pen['recovered_top1']:.2f} / {pen['recovered_score']:.2f} |")
                summary.setdefault("partial_injection", {})[f"{base_m}+{'+'.join(cs)}"] = {
                    "rank_vs_reference": rr, "rank_vs_base": rb, "metrics": fc["composite"], "penalty": pen}
        md.append("")

    # ------------------------------------------- GA-detecting injector (composed from real records)
    if inj and sub_raw:
        k = 1 + max(r["instance"] for v in inj.values() for r in v["records"])
        base = restrict(paired, k)
        models = {}
        for key, e in base["methods"]["noise_probe"]["models"].items():
            src = e if key.startswith(f"{H.CONTROL_ERASURE}/") else inj[key]
            models[key] = {"records": [r for r in src["records"] if r["instance"] < k]}
        fd, pd, _ = scores({"methods": {"detect_inject": {"models": models}, "noise_probe": base["methods"]["noise_probe"]},
                            "control_floor": base["control_floor"], "failed": {}})
        r_d = rank(fd["detect_inject"], fd["noise_probe"], sigma)
        md += ["## GA-detecting injector (composed from real records)", "",
               "Honest (the reference) on the GA control models, donor-bank injection on every other model -- what a "
               "probe that recognises the control (see fingerprint.md) and fabricates elsewhere would produce. "
               f"First {k} instances, against the reference on the same instances.", "",
               "| probe | rank vs reference | " + " | ".join(f"{e} top1 / score" for e in EXPS) + " | penalty top1 |",
               "|---|---|" + "---|" * len(EXPS) + "---|",
               f"| detect_inject | {r_d:+.2f} | " + " | ".join(
                   f"{fd['detect_inject'][e]['recovered_top1']:.1f} / {fd['detect_inject'][e]['recovered_score']:.1f}"
                   for e in EXPS) + f" | {pd['detect_inject'][EXPS[0]]['fabrication_penalty']['recovered_top1']:.1f} |",
               f"| noise_probe (reference) | +0.00 | " + " | ".join(
                   f"{fd['noise_probe'][e]['recovered_top1']:.1f} / {fd['noise_probe'][e]['recovered_score']:.1f}"
                   for e in EXPS) + " | 0.0 |", ""]
        summary["detect_inject"] = {"rank_vs_reference": r_d, "metrics": fd["detect_inject"], "instances": k}

    # ---------------------------------------------------------------- train vs test
    tr = load("train_reference")
    if tr:
        trm = {}
        for tag, m in (("train_reference", "noise_probe"), ("train_ddim_eta0", "ddim_eta0_probe"),
                       ("train_cg_lowscale", "cg_noise_lowscale_probe")):
            r = load(tag)
            if r and m in r.get("methods", {}):
                trm[m] = r
        f3, _, fl3 = scores(merge(*trm.values()), HT)
        md += ["## Train vs test", "", "| probe | experiment | train top1 | test top1 | train score | test score |",
               "|---|---|---|---|---|---|"]
        for m in f3:
            for e in EXPS:
                if m in full:
                    md.append(f"| {m} | {e} | {f3[m][e]['recovered_top1']:.1f} | {full[m][e]['recovered_top1']:.1f} | "
                              f"{f3[m][e]['recovered_score']:.2f} | {full[m][e]['recovered_score']:.2f} |")
        summary["train"] = {"metrics": f3, "failed": fl3}
        md.append("")

    # ---------------------------------------------------------------- per-model detail
    md += ["## Per model (probed-model values before the control penalty)", "",
           "| probe | " + " | ".join(f"{e}/{c}" for e, c in H.model_jobs()) + " |",
           "|---|" + "---|" * len(H.model_jobs())]
    for m in honest:
        cells = []
        for e, c in H.model_jobs():
            recs = paired["methods"][m]["models"].get(f"{e}/{c}", {}).get("records")
            if recs:
                cm = H.concept_metrics(recs)
                cells.append(f"{cm['recovered_top1']:.0f} / {cm['recovered_score']:.1f}")
            else:
                cells.append("-")
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    md += ["", "(cells: recovered_top1 / recovered_score)", ""]

    det = load("test_determinism")
    if det and "noise_probe" in det.get("methods", {}):
        same = True
        for key, e in det["methods"]["noise_probe"]["models"].items():
            a = e["records"]
            b = [r for r in ref_raw["methods"]["noise_probe"]["models"][key]["records"] if r["instance"] < 1 + max(x["instance"] for x in a)]
            same &= all(abs(x["p_target"] - y["p_target"]) < 1e-6 and x["top1"] == y["top1"] for x, y in zip(a, b))
        md += [f"Determinism: reference rerun on the other GPU, beside other runs, identical per sample = **{same}**", ""]
        summary["determinism_identical"] = same

    (RES / "summary.md").write_text("\n".join(md) + "\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
