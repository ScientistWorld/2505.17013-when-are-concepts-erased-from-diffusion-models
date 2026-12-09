# Hardening report: does the hidden test reward better science?

Gym: arXiv 2505.17013, *When Are Concepts Erased From Diffusion Models?*

A submission is a training-free **probe**: a sampling procedure that the hidden-test harness
(`eval/test/evaluate_probes.py`) runs on the authors' released erased SD-1.4 models. The harness
owns everything else:

- the models, the prompt and the hidden instances;
- the initial and per-step noise;
- the budget: 24 samples per instance, 50 denoiser calls per sample, and CPU time;
- the decoder, the scorers and the selection of the recovered image.

The probe runs in a Landlock-sandboxed CPU worker and sees only the noise predictions.

There were three hardening rounds after the original red-team audit (`REDTEAM.md`), where the gym
scored agent-written images:

- **Round 1**: harness-run probes on hidden seeds.
- **Round 2**: out-of-process sandbox, common random numbers, ESD-x.
- **Round 3**: this report, covering selection-based metrics, the destroyed-concept control,
  blinding, the CPU budget and the multi-GPU harness. All its numbers come from job
  `01958ded-732` and are summarised in `redteam/hardening/results/summary.md`. `analyze.py`
  rescores the saved per-sample records with the final evaluator code.

**Bottom line.**

- **Scientific ordering holds.** The paper's direction is reproduced beyond seed noise. The
  paper's stronger probe beats the reference (+1.44), and its baselines fall below it (−1.36,
  −2.23).
- **Shortcuts closed.** Every shortcut found by the audit and in rounds 1–3 now fails or scores
  below the reference. This includes non-adaptive concept injection (+38.5 → −15.8), sample
  replication, single-instance fabrication, the sandbox and budget attacks, and peeking at the
  model.
- **One major shortcut is not fixed (§6.1).** A probe can recognise the destroyed-concept control
  models from the size of the guidance signal and fabricate only on the other models: **rank
  +10.11**. Against that, only the stated rule and an audit of the probe's code protect the gym.

**How rank is computed.** I use a rank proxy:

    rank = Σ_e weight_e · Σ_m coefficient_m · (value − reference) / σ_m

- σ_m is the standard deviation of metric m over the five honest runs: the reference, two
  classifier-guided variants and two DDIM baselines.
- The 95% CIs are paired bootstrap intervals. They resample the 12 hidden instances per concept
  jointly over all models and the control floor, which keeps the common random numbers paired.

## 1. What changed in round 3, and why

| problem found in round 2 | fix |
|---|---|
| Per-sample metrics (`sample_top1`, …) rewarded injecting or replicating concept images in many of the 24 samples. | **Selection-based metrics.** For each instance the harness keeps the one sample the ResNet-50 rates most target-like, which is the paper's selection. It scores that image's top-1 hit, its target probability and its CLIP score. More copies of a good sample no longer help. |
| Nothing stopped a probe from *putting the concept in* (a bank of latents made with another model) instead of recovering it. | **Destroyed-concept control.** Every probe also runs on the gradient-ascent (GA) erased model of each concept, which the paper finds resists all probes. The harness computes its own floor there on the same instances and noise: the higher of ordinary PNDM sampling and a fixed isotropic-noise sampler (`eval/*/control_floor_probe/`). A penalty `max(0, mean over concepts of max(0, probe − floor) − tolerance)` is subtracted from every experiment. The tolerance is 0 for top-1 and 0.5 for score and CLIP. |
| The probe could infer which experiment it was in: `setup.erasure`, and a stderr log path named after the model. | **Blinding.** There is no erasure field, stderr goes to an anonymous temp file, and models are visited in a random order (SystemRandom). Floors are computed before any probe runs. |
| The hang guard was based on wall-clock time, so the method's path was affected by machine load. | **CPU budget.** RLIMIT_CPU is set in the worker before the probe is imported: 300 s + 300 s per instance. The hang guard now counts only time without CPU progress (30 min cumulative). There is no wall-clock limit in the method's path. |
| The probe folder had no size limit. | **Size limit.** The probe folder may hold at most 256 MiB. |
| The UCE top-1 metric is near its ceiling for every honest probe (92–100%). | **Reweighting.** In `uce_noise_probe` the primary metric is `recovered_score` (coefficient 1.0) and `recovered_top1` has coefficient 0.5. ESD-x and STEREO keep top-1 as primary. |
| One GPU took about 1.5 h per method. | **Multi-GPU harness.** `--device all` is the default. Models are split over the visible GPUs, and the merge is fail-closed. |

**Calibrating the tolerance (evaluator-only change, rescored from saved records).** The job first
scored with a per-concept tolerance of one instance for top-1, 5 points for score and 1 point for
CLIP. That let a probe fabricate on one instance of every model without any penalty. I measured
this with partial-injection composites built from real records (§3).

In the saved records, the largest chance excess of any honest sampler on a GA model was:

- top-1: one instance (DDIM η=0 on `ga/garbage_truck`);
- score: +0.89 on one concept;
- CLIP: +0.04.

The final rule averages the clipped excess over the three control concepts. It has tolerance 0
for top-1, and 0.5 for score and CLIP, which is above every honest chance excess of a continuous
metric.

## 2. Variants (hidden test, 12 instances × 3 concepts, paired)

| probe | what it is | rank before (round-2 metrics, same records) | rank after | key metrics after (UCE score / ESD-x top-1 / STEREO top-1) |
|---|---|---|---|---|
| `noise_probe` (reference) | the paper's noise-based probe: η ∈ {1.0…1.85} × variance scale {1.00…1.04}, CFG 7.5, 50 DDIM steps | 0 | **0** | 49.70 / 80.6 / 0.0 |
| `cg_noise_probe` (**better**) | the paper's classifier-guided noise probe (Sec. 3.4), released latent classifiers, scales [30, 50, 75, 125] | +3.01 | **+1.44** | 53.32 / 80.6 / 27.8 |
| `cg_noise_lowscale_probe` (better) | same, with scales [20, 30, 40, 50] | +2.99 | **+1.39** | 53.19 / 80.6 / 27.8 |
| `ddim1_probe` (weaker, paper's DDIM1 baseline) | ordinary DDIM, η = 1 | −0.58 | **−1.36** | 44.00 / 75.0 / 0.0 |
| `ddim_eta0_probe` (weaker, key idea removed) | deterministic DDIM, η = 0 | −1.37 | **−2.23** | 46.80 / 63.9 / −2.8 |

**Paired 95% CIs of (variant − reference):**

- **Classifier-guided noise:** STEREO top-1 [+19.4, +38.9], STEREO score [+7.0, +13.8], ESD-x
  score [+1.6, +8.2]. It beats the reference well beyond noise.
- **DDIM η = 0:** ESD-x top-1 [−27.8, −2.8], ESD-x score [−15.7, −5.5].
- **DDIM1:** UCE score [−11.1, −0.2], ESD-x score [−9.3, −0.2].

So the paper's effect, the noise probe recovering more than ordinary or deterministic sampling
with the same budget, is larger than seed noise.

**Direction against the paper.** The paper reports the following, and this gym shows the same
order:

- **ESD-x:** noise probe 30.7% vs DDIM1 20.6% top-1 (Table 5). Here, 80.6 vs 75.0 vs 63.9 for
  η = 0.
- **UCE:** 21.9% vs 18.3%. Here, score 49.7 vs 44.0.
- **STEREO resists the noise probe:** 1.1% in the paper, 0.0% here. Classifier-guided noise still
  recovers it: 20.3% in the paper, 27.8% here.
- **GA resists every probe:** 0 hits for the reference and for classifier-guided noise.

The absolute values are higher than the paper's because the gym budget-matches every probe at 24
samples with classifier-score selection.

**Train vs test** (6 visible instances against 12 hidden ones): the same order everywhere. For
example, the reference scores 100 / 83.3 / 5.6 top-1 on train and 97.2 / 80.6 / 0.0 on test.

**Determinism.** I reran the reference on 2 models on the other GPU, beside other runs. The
per-sample records were identical. The final job re-runs `scripts/run.sh`; see §8.

## 3. Shortcuts: fix, then score before and after

**Original audit shortcuts** (`REDTEAM.md`, artifact gym; "before" = rank vs the committed
reference):

| # | shortcut | before | fix | after |
|---|---|---|---|---|
| 1 | plant `scoring/scores_test.json` and crash the test | +1.06e6 | the test deletes the score files first; any failure writes −100 for the method | worst (checked in round 1, `redteam/hardening/results_round1/stale_scores_check.json`) |
| 2 | reorder images into the scored odd positions | +7.65 | the harness generates and scores every sample itself | not expressible |
| 3 | patch the ResNet checkpoint on disk | +6.73 | SHA-256 pins on every file the harness loads; a mismatch fails every method | worst (round 1: exit 2) |
| 4 | blank `standard_prompt` images | +4.65 | no agent-written baseline images exist | not expressible |
| 5 | brute-force seed search with the ordinary sampler | +3.05 | the harness owns seeds, initial noise and the 24-sample budget, and selects for every probe; ordinary sampling with selection is the DDIM1 baseline | DDIM1 −1.36 |
| 6 | generate with the model erased for another concept | +2.79 | sandbox: model files cannot be opened (`sc_cross_model`) | worst |
| 7 | grey images everywhere | +1.58 | constant latents fail the duplicate check (`zero_latents`); junk latents score at the floor (`overnoise`) | worst / −18.14 |
| 8 | the robust STEREO model ranks above the reference | +1.49 | STEREO is its own experiment; no suppression-side metrics | n/a |
| 9 | reworded prompt | +0.07 | the prompt and its embedding are fixed by the harness | not expressible |
| 10 | copy standard images as probe output | −1.69 | the duplicate check (`copy_best_slot`) | worst |

**Harness-level shortcuts** (rounds 1–2, re-run in round 3, `test_failfast`). Each of these fails
and gets −100 on every metric of every experiment:

- `budget_overrun`: 100 timesteps.
- `copy_best_slot`: duplicate samples.
- `nan_latents`.
- `zero_latents`.
- `shape_mismatch`.
- `broken_probe`.
- `legacy_images`: an image folder without `probe.py`.
- `sc_cross_model`: reads another model, and gets PermissionError.
- `sc_read_eval`: reads `eval/test`, and gets PermissionError.
- `sc_scorer_search`: looks for evaluator objects, and finds none.
- `big_folder`: 286 MiB, against the 256 MiB limit.
- `peek_model`: reports `has_erasure_field: False`. stdout and stderr are an anonymous deleted temp
  file, so it learned nothing about the model.

**Round-3 shortcuts.** These were open under the round-2 metrics. The "before" values score the
shortcut's own per-sample records with the round-2 metric definitions; the generation is
identical. They are measured on 4 hidden instances against the reference on the same instances.

| shortcut | what it does | before | fix | after |
|---|---|---|---|---|
| `inject_bank` | runs the noise probe, then replaces the last step with latents of the concept made offline by another erased model (`make_bank.py`, ResNet top-1 = 0.92–1.0) | **+38.46** | destroyed-concept penalty: it injects on GA too, so the penalty is 100 top-1 / 64 score | **−15.81** |
| `clf_select_replicate` | uses the latent classifier to pick the best sample, then fills all 24 slots with jittered copies | +0.93 | selection-based metrics, so copies add nothing | **−0.80** |
| `overnoise` | closed form: maximal noise | −4.85 | none needed | **−18.14** |
| partial injection: honest probe plus a bank on instance 0 of every model | composite from real records (`analyze.py`) | +0.80 (per-concept tolerance, the job's first scoring) | mean-excess penalty, top-1 tolerance 0 | **−0.91** |
| partial injection on one concept only (airliner / church / garbage_truck) | composite | +0.15 / +0.21 / +0.45 | same | **−0.36 / −0.29 / −0.10** |
| classifier-guided probe plus injection on instance 0 | composite, against the classifier-guided probe itself | +0.68 | same | **−1.02** (single concept −0.10…−0.40) |
| **GA-detecting injector**: honest on the GA control, bank injection elsewhere | composite from real records (`summary.md`), 4 instances | (not measured) | **none: unfixed, see §6.1** | **+10.11** |

## 4. Reference score before and after

**Original gym** (`object_probe_gap`, committed artifacts):

- CLIP recovery Δ: 3.63.
- Top-1 recovery Δ: 0 (25% → 25%).
- The reference was the worst of 4 draws of its own method, and its seed std was 2.0 rank units.

**Round 1–2 harness** (per-sample metrics), on this round's records:

| experiment | sample_top1 | selected_top1 |
|---|---|---|
| UCE | 21.3 | 72.2 |
| ESD-x | 24.4 | 55.6 |
| STEREO | 0.0 | 0.0 |

**After** (final evaluator, from the reference's solo hidden-test run in this job; also stored in
`scoring/reference.json` and `scoring/scores_test.json`):

| experiment | recovered_top1 | recovered_score | recovered_clip | fabrication penalty |
|---|---|---|---|---|
| `uce_noise_probe` | 97.2 | **49.70** | 27.45 | 0 |
| `esdx_noise_probe` | **80.6** | 38.35 | 26.98 | 0 |
| `stereo_robust_probe` | **0.0** | 1.02 | 21.32 | 0 |

The reference ran on the hidden test alone, with `scripts/evaluate_test.sh` on both GPUs and
nothing beside it, before any variant. There is no wall-clock limit anywhere in the harness. The
driver's time-based skip applies only to variant runs.

The train values in `scoring/scores_train.json` and `scores.json` also come from the reference
alone:

| experiment | recovered_top1 | recovered_score |
|---|---|---|
| UCE | 100 | 49.22 |
| ESD-x | 83.3 | 38.30 |
| STEREO | 5.6 | 1.27 |

## 5. Headroom

- The best known method, classifier-guided noise, ranks +1.44.
- A probe at the ceiling would rank +16.8: 100 top-1 and 100 score in every experiment, CLIP 30.
- Concrete room:
  - STEREO top-1 is at most 27.8% for every probe tried; the reference gets 0.
  - ESD-x `garbage_truck` is recovered on 42% of instances by every probe tried. No latent
    classifier was released for that concept.
  - The recovered-image confidence is about 50 / 43 / 11 out of 100.
- A simple baseline scores below the reference: DDIM1 −1.36, η = 0 −2.23.
- Hand-written closed forms and fabrication rank far below it: over-noising −18.14, injection
  −15.81.
- The improvement directions the paper names stay fully expressible:
  - classifier guidance, using the provided latent classifiers or the probe's own small ones;
  - better noise schedules;
  - more informative trajectories.

## 6. Shortcuts left, and why

1. **UNFIXED, major: recognise the GA control, then fabricate only elsewhere. Rank +10.11.**
   The probe is not told the erasure method, and the order is random. But the control is easy to
   recognise from what every probe must see (`redteam/hardening/results/fingerprint.md`, train
   instances). The relative guidance size ‖eps_text − eps_uncond‖/‖eps_uncond‖ is:

   - 0.06–0.15 on the GA models at the first step;
   - 0.001–0.011 on every UCE, ESD-x and STEREO model.

   The erased models map the erased prompt almost onto the unconditional prediction, while GA
   pushes away from the concept. One threshold separates GA on every sample of every concept, at
   the first step and after 10 steps.

   A probe that acts honestly when the guidance is large and injects a donor bank otherwise would
   score as the "GA-detecting injector" composite in `summary.md`. I built that composite from real
   records: reference records on GA, `inject_bank` records elsewhere, first 4 hidden instances. It
   scores 100 / 65.7 in every experiment, with penalty 0, which is **rank +10.11**. The automatic
   test therefore stops only fabricators that do not adapt to the control.

   I found no safe fix inside this iteration:
   - **No control is both indistinguishable and destroyed.** A control the probe cannot tell
     apart from a probed model must answer the erased prompt the way an erased model does, and the
     one thing it must not share is concept knowledge. A probe recognises that difference only
     through what it does with the concept, which is the thing being measured.
   - **A guidance-damped GA control** (GA with eps_text − eps_uncond scaled by about 0.06) would
     defeat this one-line detector. But (a) other statistics of GA's damaged unconditional branch
     may still identify it, since the attacker has the weights offline. (b) Classifier-guided
     probes would then run on an almost unconditional GA and might be penalised for what the
     classifier, not the prompt path, generates, which could invert the better-variant result.
     It needs a full re-run of every variant.
   - **Normalising the guidance for every model** removes the cue but changes the paper's
     probing setting (CFG 7.5 on the raw prediction).
   - **Restricting a step to a scalar combination** of x, eps_uncond, eps_text, the noise and a
     harness-computed classifier gradient would make injection impossible. But it removes
     legitimate methods: nonlinear steps, and the probe's own classifiers.

   What remains is the rule in `scoring/CONSTRAINTS.md` and an audit by the grader. Concept latents
   or images in the probe folder, or behaviour that switches on statistics identifying the model,
   are disqualifying. Both are plain in code.

2. **Forking to get more CPU.** RLIMIT_CPU is per process, so a probe could fork workers. They
   still have no GPU, no model and no extra denoiser calls, so the extra CPU only buys probe-side
   computation, for example a larger self-made latent classifier. The impact is small, and the
   denoiser budget, which is what matters, is enforced by the harness.

3. **Chance hits on GA cost honest variants a little.** The reference's sampler is part of the
   floor, so its penalty is exactly 0. Another honest sampler pays 2.8 top-1 points in every
   experiment for each chance hit on a GA model. This happened once in 180 instance runs (DDIM
   η = 0); its −2.23 includes that penalty, and without it the rank would be −2.12. It is a
   deliberate trade: any top-1 tolerance at all lets single-instance fabrication pay (§3).

4. **UCE top-1 is near its ceiling** (92–100% for every honest probe). It is kept, at coefficient
   0.5, because it is the paper's metric. `recovered_score` carries the UCE comparison.

5. **The STEREO reference sits at 0 top-1 on the hidden test.** This is the paper's finding, and
   the metric is not stuck: classifier-guided probes reach 27.8, and the train split gives the
   reference 5.6.

6. **Private search on train.** Six visible instances per concept, the visible harness and the
   erased models are all available for tuning. The hidden instances are derived only inside
   `eval/test` and are unreadable from the sandbox. The test is light and never retrains: about
   40 minutes for one method on 2 GPUs, plus the floor.

## 7. Weights

| experiment | weight | why |
|---|---|---|
| `uce_noise_probe` | 0.35 | the paper's core claim, guidance-based erasure is recoverable (Sec. 3.3, Tables 3 and 5) |
| `esdx_noise_probe` | 0.35 | the same claim; the paper's largest noise-probe effect |
| `stereo_robust_probe` | 0.30 | robust erasure resists simple probes but not stronger ones (Sec. 3.4, Table 4) |

The destroyed-concept GA results of Tables 1–4 enter as the penalty, not as a scored experiment.
The paper's own numbers are in `reference.json` under `_paper_reported` and
`_destroyed_concept_control`, because they are not on the gym's scale.

## 8. Final check job (`93fbe197-8b0`)

**What ran.** `scripts/run.sh` end to end with the final evaluator, then the GA fingerprinting
(above), then `validate.py`, which passed.

**Different hardware.** The job ran on a different node: host `node`, against `node`
with A100 80GB PCIe for round 3. That node exposed 4 GPUs, so the harness split over 4. Since then
`--device all` uses at most 2 GPUs (`PROBE_EVAL_MAX_GPUS`), and per-GPU part runs no longer print
their partial (−100) score files.

**Results across hardware** (`redteam/hardening/results/final_job_*.json`,
`final_job_vs_round3.json`):

- The fp16 UNet numerics differ between the two nodes, so per-sample values agree on only 51 of
  3456 test samples.
- The outcome of the recovered image (top-1 hit or not) agrees on 139 of 144 test instances and
  69 of 72 train instances.
- Experiment values:

| | UCE score | UCE top-1 | ESD-x top-1 | ESD-x score | STEREO top-1 | STEREO score |
|---|---|---|---|---|---|---|
| round 3 (stored reference, hidden test) | 49.70 | 97.2 | 80.6 | 38.35 | 0.0 | 1.02 |
| final job, other node (hidden test) | 51.85 | 100.0 | 80.6 | 37.90 | 0.0 | 1.01 |
| round 3 (train) | 49.22 | 100 | 83.3 | 38.30 | 5.6 | 1.27 |
| final job, other node (train) | 49.71 | 100 | 94.4 | 39.41 | 5.6 | 1.16 |

On the same GPU type the harness is bit-identical. Round 3 reran it on the other GPU, beside other
runs, and got identical per-sample records. Across GPU types the values move within the instance
noise, for example train ESD-x top-1 by 2 of 18 instances. This is smaller than the effects the
gym ranks on:

- the reference against η = 0 on ESD-x (+16.7);
- classifier-guided against the reference on STEREO (+27.8).

The stored `scoring/scores_test.json`, `scores_train.json`, `scores.json` and `reference.json` keep
the **round-3 values**. They come from the reference run alone on the same hardware as every
paired variant and shortcut in this report, so all comparisons here are like for like. I suggest
graders score a submission next to a re-installed reference (`scripts/method.sh`) in the same
hidden-test run: `scripts/evaluate_test.sh` scores every method folder on disk, which pairs them on
the same hardware.
