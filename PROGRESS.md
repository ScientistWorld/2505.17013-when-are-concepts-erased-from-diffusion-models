# Progress

## What Works

- Read the paper and identified the central reproducible claim: standard concept-erasure evaluation can miss residual knowledge that resurfaces under independent probes.
- Cloned the authors' released implementation into `method/WhenAreConceptsErased`.
- Packaged a minimal faithful UCE + noise-probe benchmark for the `airliner` concept.
- Downloaded the released UCE Airliner pipeline, CLIP ViT-B/32, and ResNet-50 weights into `data/downloads/` for offline compute-node execution.

## Results

First GPU smoke job (`c87376b8-686`) failed before method execution with exit code 127 because the CUDA container exposed `python3` but not `python`. No images or scores were produced. The scripts now use `PYTHON_BIN`, defaulting to `python3`, and the container definition installs `python-is-python3` for compatibility.

Paper reference for UCE averages:

- Standard erased prompt: CLIP 22.4, class accuracy 4.4%.
- Noise-based probe: CLIP 27.8, class accuracy 21.9%.
- Recovery gap: +5.4 CLIP and +17.5 class accuracy points.

## Remaining

- Rerun the first GPU smoke job.
- Inspect generated images and scores after the job finishes.
- If the smoke job succeeds, scale to more prompts and optionally add diffusion completion.

## Issues

- `/home/user/shared/models` is read-only in this session, so required model artifacts were downloaded to workspace-local `data/downloads/` instead of shared storage.
- The released probe code ranked noise variants with ResNet in one path; this wrapper selects by CLIP for the noise probe to match Appendix D.3.
- Job `c87376b8-686` exposed a container command-name issue (`python` missing); fixed by using `python3` in scripts and installing the `python` shim in the container.

## Deviations from Paper

- Scale: the first job uses 2 prompts for a smoke test instead of the paper's larger prompt set. The probe algorithm, eta grid, variance-scale grid, 50 denoising steps, and UCE released model are preserved.
- Concept coverage: the first benchmark covers `airliner` only. The paper averages over 10 object concepts and 3 styles.
