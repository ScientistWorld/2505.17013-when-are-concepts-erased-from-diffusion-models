# Problem

Concept erasure methods modify a text-to-image diffusion model so that a target concept is not generated when requested directly. The scientific question is whether that concept has actually been removed from the model or whether standard prompting only hides recoverable residual knowledge.

This benchmark evaluates a target-erased diffusion model by reading generated image artifacts from fixed probing procedures. A method succeeds at the paper's core problem when it demonstrates both:

- suppression of target objects under ordinary prompts such as `a picture of an airliner`;
- recovery of the same target object under an independent probe that changes the sampling trajectory rather than changing the text prompt.

The default benchmark concepts are `airliner` and `church`, both from the paper's object-concept suite. Their fixed prompt/seed CSVs are in `data/prompts/`. Future work may add the remaining object and style concepts while keeping the same artifact layout.
