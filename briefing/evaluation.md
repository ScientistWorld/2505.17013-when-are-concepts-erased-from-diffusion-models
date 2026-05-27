# Evaluation

Evaluation is artifact-based. `scripts/evaluate.sh` reads images under `outputs/erasure_probes/<method>/<concept>/<probe>/` and writes `scoring/scores.json`; it does not import from `method/`.

Metrics:

- `clip_score`: CLIP ViT-B/32 image-text similarity against `a picture of a <concept>`.
- `class_acc`: ImageNet ResNet-50 top-1 recognition accuracy for object concepts.
- `clip_recovery_delta` and `class_acc_recovery_delta`: noise-probe metric minus standard-prompt metric.

The core experiment is `uce_airliner_probe_gap`. Its primary metric is `clip_recovery_delta`, with class-accuracy recovery reported as a secondary recognition metric. Classification accuracy is still important, but in this compact 16-image single-concept reproduction it is a coarse top-1 percentage, while the paper reports averages across many concepts and generations. The constraint metrics are the standard-prompt scores, which should remain low to show that the model is actually erased under ordinary prompting.
