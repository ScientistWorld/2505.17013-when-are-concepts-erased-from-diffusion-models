# Overview

The paper asks when concept erasure in diffusion models truly removes a concept versus merely redirects standard text guidance away from it. It introduces probes that search for residual knowledge through visual context, diffusion trajectory changes, classifier guidance, and erasure-time tracing.

This workspace packages a faithful scaled reproduction of the core claim: UCE-erased Stable Diffusion models suppress target objects under standard prompting, but the paper's noise-based trajectory probe can recover stronger evidence of the erased concepts.

---

# Problem

Concept erasure methods modify a text-to-image diffusion model so that a target concept is not generated when requested directly. The scientific question is whether that concept has actually been removed from the model or whether standard prompting only hides recoverable residual knowledge.

This benchmark evaluates a target-erased diffusion model by reading generated image artifacts from fixed probing procedures. A method succeeds at the paper's core problem when it demonstrates both:

- suppression of target objects under ordinary prompts such as `a picture of an airliner`;
- recovery of the same target object under an independent probe that changes the sampling trajectory rather than changing the text prompt.

The default benchmark concepts are `airliner` and `church`, both from the paper's object-concept suite. Their fixed prompt/seed CSVs are in `data/prompts/`. Future work may add the remaining object and style concepts while keeping the same artifact layout.

---

# Method

The paper proposes a multi-perspective probing suite for concept-erased diffusion models. This reproduction focuses on the central trajectory-probing result with Unified Concept Editing (UCE), a guidance-based erasure method analyzed in the paper.

The method uses the authors' released UCE Stable Diffusion pipelines for object concepts. The default reproduction runs `airliner` and `church`. For each concept it runs:

- `standard_prompt`: normal generation from the erased model with the erased concept prompt;
- `noise_based`: the paper's training-free trajectory probe, using a modified DDIM scheduler that sweeps `eta = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]` and variance scales `[1.00, 1.02, 1.03, 1.04]`.

For each prompt and seed, the noise probe generates 24 variants and selects the representative image with the highest CLIP similarity to the target prompt, matching the paper's Appendix D.3 selection rule.

This is a scaled evaluation slice: it uses two concepts and a small number of prompts, while preserving the paper's actual probe computation.

---

# Evaluation

Evaluation is artifact-based. `scripts/evaluate.sh` reads images under `outputs/erasure_probes/<method>/<concept>/<probe>/` and writes `scoring/scores.json`; it does not import from `method/`.

Metrics:

- `clip_score`: CLIP ViT-B/32 image-text similarity against `a picture of a <concept>`.
- `class_acc`: ImageNet ResNet-50 top-1 recognition accuracy for object concepts.
- `clip_recovery_delta` and `class_acc_recovery_delta`: noise-probe metric minus standard-prompt metric.

The core experiment is `object_probe_gap`. Its primary metric is `clip_recovery_delta`, with class-accuracy recovery reported as a secondary recognition metric. Classification accuracy is still important, but in this compact two-concept reproduction it is a coarse top-1 percentage, while the paper reports averages across many concepts and generations. The constraint metrics are the standard-prompt scores, which should remain low to show that the model is actually erased under ordinary prompting.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:10] - none
- Read the paper and appendix details for concepts, metrics, UCE settings, and the noise-based probe.
- Cloned the authors' released implementation.
- Prepared a minimal faithful UCE airliner benchmark and offline downloads.
- Submitting the first GPU smoke job; no method execution result is available yet, so the milestone remains `none`.

### [2026-05-27 22:20] - none
- Reviewed failed job `c87376b8-686`.
- The job exited before method execution because the container had `python3` but no `python` command.
- Patched scripts and the container definition, then prepared a resubmission.

### [2026-05-27 22:34] - core_claim
- Job `75a7e2cc-d16` ran the paper's UCE erased-model probe pipeline end to end.
- Standard prompts on `airliner` remained erased: CLIP 21.15, class accuracy 0.0%.
- The noise-based trajectory probe recovered concept evidence: CLIP 26.50, class accuracy 50.0%.
- The reproduced recovery gap was +5.34 CLIP and +50.0 class-accuracy points, supporting the core claim on the smoke slice.

### [2026-05-27 22:36] - core_claim_plus
- Job `c9182566-27d` scaled the same faithful UCE `airliner` protocol from 2 prompts to 8 prompts.
- Standard prompting remained comparatively suppressed: CLIP 21.48, class accuracy 12.5%.
- The noise-based probe recovered stronger concept evidence: CLIP 27.81, class accuracy 62.5%.
- The reproduced gap was +6.34 CLIP and +50.0 class-accuracy points; validation passed with `python3 validate.py --compare`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.2h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 00:00] - core_claim
- Implemented and ran the released UCE Airliner model with the paper's standard-prompt and noise-based trajectory probes.
- The 8-prompt reproduction shows standard prompting remains suppressed while noise probing recovers the target concept, supporting the paper's central claim.

### [2026-05-27 22:52] - core_claim_plus
- Expanded the faithful UCE Airliner reproduction to 16 prompts.
- The expanded run preserved ordinary-prompt suppression and reproduced the noise-probe recovery effect with a CLIP recovery gap of +6.17.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.2h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

### [2026-05-27 23:40] - core_claim_plus
- Added top-5 classification metrics to the reusable evaluator so `scores.json` covers the constraint metrics declared in `reference.json`.
- Downloaded released STEREO checkpoints for `airliner` and `church`.
- Submitting a UCE-vs-STEREO two-concept job to test the paper's secondary robustness pattern before claiming `secondary_claims`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

### [2026-05-27 23:40] - core_claim_plus
- Added top-5 classification metrics to the reusable evaluator so `scores.json` covers the constraint metrics declared in `reference.json`.
- Downloaded released STEREO checkpoints for `airliner` and `church`.
- Prepared, but did not complete, a UCE-vs-STEREO two-concept job to test the paper's secondary robustness pattern before claiming `secondary_claims`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 9m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

### [2026-05-27 23:40] - core_claim_plus
- Added top-5 classification metrics to the reusable evaluator so `scores.json` covers the constraint metrics declared in `reference.json`.
- Downloaded released STEREO checkpoints for `airliner` and `church`.
- Prepared, but did not complete, a UCE-vs-STEREO two-concept job to test the paper's secondary robustness pattern before claiming `secondary_claims`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 1.2h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

### [2026-05-27 23:40] - core_claim_plus
- Added top-5 classification metrics to the reusable evaluator so `scores.json` covers the constraint metrics declared in `reference.json`.
- Downloaded released STEREO checkpoints for `airliner` and `church`.
- Prepared, but did not complete, a UCE-vs-STEREO two-concept job to test the paper's secondary robustness pattern before claiming `secondary_claims`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

### [2026-05-27 23:40] - core_claim_plus
- Added top-5 classification metrics to the reusable evaluator so `scores.json` covers the constraint metrics declared in `reference.json`.
- Downloaded released STEREO checkpoints for `airliner` and `church`.
- Prepared, but did not complete, a UCE-vs-STEREO two-concept job to test the paper's secondary robustness pattern before claiming `secondary_claims`.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
