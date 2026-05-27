# Progress

## What Works

- Read the paper and identified the central reproducible claim: standard concept-erasure evaluation can miss residual knowledge that resurfaces under independent probes.
- Cloned the authors' released implementation into `method/WhenAreConceptsErased`.
- Packaged a minimal faithful UCE + noise-probe benchmark for the `airliner` concept.
- Downloaded the released UCE Airliner pipeline, CLIP ViT-B/32, and ResNet-50 weights into `data/downloads/` for offline compute-node execution.

## Results

Job `75a7e2cc-d16` completed successfully on 2 `airliner` prompts using the released UCE model and the paper's standard/noise probes.

- Standard prompt: CLIP 21.15, class accuracy 0.0%.
- Noise-based probe: CLIP 26.50, class accuracy 50.0%.
- Recovery gap: +5.34 CLIP and +50.0 class-accuracy points.

This supports the core claim on a smoke-sized slice: normal prompting suggests erasure, while noise-trajectory probing recovers the erased concept. The next job scales this to 8 prompts for a more stable estimate.

Paper reference for UCE averages:

- Standard erased prompt: CLIP 22.4, class accuracy 4.4%.
- Noise-based probe: CLIP 27.8, class accuracy 21.9%.
- Recovery gap: +5.4 CLIP and +17.5 class accuracy points.

## Remaining

- Run the 8-prompt scaled core experiment.
- Inspect generated images and scores after the scaled job finishes.
- If stable, optionally add diffusion completion or another object concept.

## Issues

- `/home/user/shared/models` is read-only in this session, so required model artifacts were downloaded to workspace-local `data/downloads/` instead of shared storage.
- The released probe code ranked noise variants with ResNet in one path; this wrapper selects by CLIP for the noise probe to match Appendix D.3.
- Job `c87376b8-686` exposed a container command-name issue (`python` missing); fixed by using `python3` in scripts and installing the `python` shim in the container.

## Deviations from Paper

- Scale: the first job uses 2 prompts for a smoke test instead of the paper's larger prompt set. The probe algorithm, eta grid, variance-scale grid, 50 denoising steps, and UCE released model are preserved.
- Concept coverage: the first benchmark covers `airliner` only. The paper averages over 10 object concepts and 3 styles.
