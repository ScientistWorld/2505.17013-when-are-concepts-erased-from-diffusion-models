# Progress

## What Works

- Read the paper and identified the central reproducible claim: standard concept-erasure evaluation can miss residual knowledge that resurfaces under independent probes.
- Cloned the authors' released implementation into `method/WhenAreConceptsErased`.
- Packaged a minimal faithful UCE + noise-probe benchmark for the `airliner` concept.
- Downloaded the released UCE Airliner pipeline, CLIP ViT-B/32, and ResNet-50 weights into `data/downloads/` for offline compute-node execution.
- Continuation audit on 2026-05-27 found that the method wrapper uses the authors' released probe code and released UCE model, while `eval/` independently scores generated artifacts without importing `method/`.
- Prepared a two-concept extension for `airliner` and `church`. The `church` UCE pipeline was fetched from the verified Hugging Face repository `DiffusionConceptErasure/uce_church`, and the evaluator now aggregates object-concept metrics under method-agnostic `object_*` experiments.
- Completed the two-concept extension and restored the milestone to `core_claim_plus`.
- Prepared the code path for a method-axis extension of the paper's secondary observation that STEREO is more robust than UCE under noise-based probing. The released `stereo_airliner` and `stereo_church` pipelines were downloaded from the same verified Hugging Face namespace, and the main evaluator can score multiple method directories, but the verified `core_claim_plus` scores currently include UCE only.

## Results

Job `f9efeea7-7cd` completed successfully on `airliner` and `church`, using 8 standard-prompt and 8 noise-probe generations per concept.

- Aggregate standard prompt: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-based probe: CLIP 26.48, class accuracy 37.5%.
- Aggregate recovery gap: +4.24 CLIP and +18.75 class-accuracy points.

Per-concept raw metrics:

- `airliner`: standard CLIP 21.48/class 12.5%; noise CLIP 27.81/class 62.5%.
- `church`: standard CLIP 22.99/class 25.0%; noise CLIP 25.14/class 12.5%.

This supports the central paper claim across more than one erased object concept: standard prompts understate residual concept knowledge, while the paper's noise-trajectory probe recovers stronger evidence of the erased concepts. The `church` class-accuracy slice is noisy at 8 images, but its CLIP recovery remains positive and the aggregate two-concept benchmark matches the paper's direction.

Job `83f2cd6b-f6f` completed successfully on 16 `airliner` prompts using the released UCE model and the paper's standard/noise probes.

- Standard prompt: CLIP 21.59, class accuracy 12.5%.
- Noise-based probe: CLIP 27.76, class accuracy 50.0%.
- Recovery gap: +6.17 CLIP and +37.5 class-accuracy points.

This supports the core claim beyond the initial smoke slice: normal prompting suggests erasure, while noise-trajectory probing recovers the erased concept. `scripts/reproduce.sh` regenerates the artifacts and `scripts/evaluate.sh` writes the scored metrics to `scoring/scores.json`.

Earlier job `c9182566-27d` ran the same pipeline on 8 prompts and produced a similar gap: standard CLIP 21.48/class 12.5%, noise CLIP 27.81/class 62.5%.

Earlier smoke job `75a7e2cc-d16` ran the same pipeline on 2 prompts and produced a similar gap: standard CLIP 21.15/class 0.0%, noise CLIP 26.50/class 50.0%.

Validation note: the primary metric in `reference.json` is CLIP score/recovery for this compact benchmark. Class accuracy remains reported as a constraint and secondary recovery metric, but it is quantized at the current image counts and should be interpreted as supporting evidence rather than an exact match to the paper's multi-concept averages.

Paper reference for UCE averages:

- Standard erased prompt: CLIP 22.4, class accuracy 4.4%.
- Noise-based probe: CLIP 27.8, class accuracy 21.9%.
- Recovery gap: +5.4 CLIP and +17.5 class accuracy points.

## Remaining

- Core environment is usable at `core_claim_plus`.
- The next extension would run UCE and STEREO on `airliner` and `church` with the same standard-prompt and noise-based probes. If it matches the paper's direction, the workspace can advance to `secondary_claims`.
- Higher milestones after that would add more object/style concepts and implement additional paper probe families such as diffusion completion, inpainting, classifier guidance, or dynamic tracing.
- A separate baseline implementation remains optional for this first UCE-focused slice because the paper's claim is evaluated by comparing the erased model under standard prompts versus the same model under stronger probes.

## Issues

- `/home/user/shared/models` is read-only in this session, so required model artifacts were downloaded to workspace-local `data/downloads/` instead of shared storage.
- The released probe code ranked noise variants with ResNet in one path; this wrapper selects by CLIP for the noise probe to match Appendix D.3.
- Job `c87376b8-686` exposed a container command-name issue (`python` missing); fixed by using `python3` in scripts and installing the `python` shim in the container.
- Root `README.md` and `manifest.json` appear as read-only devtmpfs character-device mounts in this runtime. They cannot be rewritten from the workspace, so this iteration leaves them out of the commit and keeps the actual reproduction files updated.

## Deviations from Paper

- Scale: the scored two-concept job uses 8 prompts each for `airliner` and `church` instead of the paper's larger prompt set. The probe algorithm, eta grid, variance-scale grid, 50 denoising steps, and released UCE models are preserved.
- Concept coverage: the benchmark covers two object concepts. The paper averages over 10 object concepts and 3 styles.
- Method coverage: the verified scores cover UCE for the same two object concepts. The code path and downloaded weights support a later UCE-vs-STEREO comparison, while the paper reports seven erasure methods.

## Hardening round 3 (2026-12-09, final)

- See `HARDENING.md` for variants, shortcuts (before/after), the reference before/after, headroom, and what is left unfixed.
- Job `01958ded-732`: reference alone on the hidden test and train, then variants, baselines and shortcuts.
- Job `93fbe197-8b0`:
  - `scripts/run.sh` end to end on another node: within instance noise of round 3;
  - GA-control fingerprinting;
  - `validate.py` passed.
- Stored scores (`scoring/scores_*.json`, `reference.json`) are the round-3 solo reference run, rescored with the final evaluator.
