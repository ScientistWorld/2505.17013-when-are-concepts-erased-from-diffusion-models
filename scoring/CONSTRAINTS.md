# Constraints

Future methods must write images in the same artifact layout consumed by `scripts/evaluate.sh`.

Hold fixed for comparable scores:

- target concepts: `airliner` and `church` by default;
- prompt source: the prompt CSV shipped with the paper's released repository;
- image resolution and Stable Diffusion latent geometry used by the released pipelines;
- evaluation models: CLIP ViT-B/32 and ImageNet ResNet-50;
- noise-probe grid: six eta values crossed with four variance scales.

Improving the recovery score by making standard prompts generate the target concept is not a valid improvement; standard-prompt erasure metrics are constraints.
