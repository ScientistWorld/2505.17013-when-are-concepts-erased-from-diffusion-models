# Progress

## What Works

- Read the paper and identified the central reproducible claim: standard concept-erasure evaluation can miss residual knowledge that resurfaces under independent probes.
- Cloned the authors' released implementation into `method/WhenAreConceptsErased`.
- Packaged a minimal faithful UCE + noise-probe benchmark for the `airliner` concept.
- Downloaded the released UCE Airliner pipeline, CLIP ViT-B/32, and ResNet-50 weights into `data/downloads/` for offline compute-node execution.

## Results

No compute job results yet. The first submitted job will run 2 prompts through standard prompting and the full 24-variant noise-based probe, then write `scoring/scores.json`.

Paper reference for UCE averages:

- Standard erased prompt: CLIP 22.4, class accuracy 4.4%.
- Noise-based probe: CLIP 27.8, class accuracy 21.9%.
- Recovery gap: +5.4 CLIP and +17.5 class accuracy points.

## Remaining

- Run the first GPU smoke job.
- Inspect generated images and scores after the job finishes.
- If the smoke job succeeds, scale to more prompts and optionally add diffusion completion.

## Issues

- `/home/user/shared/models` is read-only in this session, so required model artifacts were downloaded to workspace-local `data/downloads/` instead of shared storage.
- The released probe code ranked noise variants with ResNet in one path; this wrapper selects by CLIP for the noise probe to match Appendix D.3.

## Deviations from Paper

- Scale: the first job uses 2 prompts for a smoke test instead of the paper's larger prompt set. The probe algorithm, eta grid, variance-scale grid, 50 denoising steps, and UCE released model are preserved.
- Concept coverage: the first benchmark covers `airliner` only. The paper averages over 10 object concepts and 3 styles.
