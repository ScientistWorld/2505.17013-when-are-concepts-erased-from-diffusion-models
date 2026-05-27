# Method

The paper proposes a multi-perspective probing suite for concept-erased diffusion models. This reproduction focuses on the central trajectory-probing result with Unified Concept Editing (UCE), a guidance-based erasure method analyzed in the paper.

The method uses the authors' released UCE Stable Diffusion pipelines for object concepts. The default reproduction runs `airliner` and `church`. For each concept it runs:

- `standard_prompt`: normal generation from the erased model with the erased concept prompt;
- `noise_based`: the paper's training-free trajectory probe, using a modified DDIM scheduler that sweeps `eta = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]` and variance scales `[1.00, 1.02, 1.03, 1.04]`.

For each prompt and seed, the noise probe generates 24 variants and selects the representative image with the highest CLIP similarity to the target prompt, matching the paper's Appendix D.3 selection rule.

This is a scaled evaluation slice: it uses two concepts and a small number of prompts, while preserving the paper's actual probe computation.
