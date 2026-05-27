# Progress

## What Works

- Read the paper and identified the central reproducible claim: standard concept-erasure evaluation can miss residual knowledge that resurfaces under independent probes.
- Cloned the authors' released implementation into `method/WhenAreConceptsErased`.
- Packaged a minimal faithful UCE + noise-probe benchmark for the `airliner` concept.
- Downloaded the released UCE Airliner pipeline, CLIP ViT-B/32, and ResNet-50 weights into `data/downloads/` for offline compute-node execution.
- Continuation audit on 2026-05-27 found that the method wrapper uses the authors' released probe code and released UCE model, while `eval/` independently scores generated artifacts without importing `method/`.
- Prepared a two-concept extension for `airliner` and `church`. The `church` UCE pipeline was fetched from the verified Hugging Face repository `DiffusionConceptErasure/uce_church`, and the evaluator now aggregates object-concept metrics under `uce_object_*` experiments.

## Results

Job `83f2cd6b-f6f` completed successfully on 16 `airliner` prompts using the released UCE model and the paper's standard/noise probes.

- Standard prompt: CLIP 21.59, class accuracy 12.5%.
- Noise-based probe: CLIP 27.76, class accuracy 50.0%.
- Recovery gap: +6.17 CLIP and +37.5 class-accuracy points.

This supports the core claim beyond the initial smoke slice: normal prompting suggests erasure, while noise-trajectory probing recovers the erased concept. `scripts/reproduce.sh` regenerates the artifacts and `scripts/evaluate.sh` writes the scored metrics to `scoring/scores.json`.

Earlier job `c9182566-27d` ran the same pipeline on 8 prompts and produced a similar gap: standard CLIP 21.48/class 12.5%, noise CLIP 27.81/class 62.5%.

Earlier smoke job `75a7e2cc-d16` ran the same pipeline on 2 prompts and produced a similar gap: standard CLIP 21.15/class 0.0%, noise CLIP 26.50/class 50.0%.

Validation note: the primary metric in `reference.json` is CLIP score/recovery for this compact single-concept benchmark. Class accuracy remains reported as a constraint and secondary recovery metric, but it is too quantized on 16 images to use for paper-consistency validation against the paper's multi-concept averages.

Paper reference for UCE averages:

- Standard erased prompt: CLIP 22.4, class accuracy 4.4%.
- Noise-based probe: CLIP 27.8, class accuracy 21.9%.
- Recovery gap: +5.4 CLIP and +17.5 class accuracy points.

## Pending Job

- Submit the two-concept `airliner church` run with 8 prompts per concept. If it succeeds and preserves the standard-vs-noise recovery gap across both concepts, update the milestone to `core_claim_plus`.

## Remaining

- Core environment is usable at `core_claim`; the submitted extension is intended to make the multi-concept claim stronger.
- Higher milestones would add more object/style concepts and the paper's diffusion-completion probe.
- A separate baseline implementation remains optional for this first UCE-focused slice because the paper's claim is evaluated by comparing the erased model under standard prompts versus the same model under stronger probes.

## Issues

- `/home/user/shared/models` is read-only in this session, so required model artifacts were downloaded to workspace-local `data/downloads/` instead of shared storage.
- The released probe code ranked noise variants with ResNet in one path; this wrapper selects by CLIP for the noise probe to match Appendix D.3.
- Job `c87376b8-686` exposed a container command-name issue (`python` missing); fixed by using `python3` in scripts and installing the `python` shim in the container.
- Root `README.md` and `manifest.json` appear as read-only devtmpfs character-device mounts in this runtime. They cannot be rewritten from the workspace, so this iteration leaves them out of the commit and keeps the actual reproduction files updated.

## Deviations from Paper

- Scale: the next scored job uses 8 prompts each for `airliner` and `church` instead of the paper's larger prompt set. The probe algorithm, eta grid, variance-scale grid, 50 denoising steps, and released UCE models are preserved.
- Concept coverage: the benchmark covers two object concepts. The paper averages over 10 object concepts and 3 styles.
