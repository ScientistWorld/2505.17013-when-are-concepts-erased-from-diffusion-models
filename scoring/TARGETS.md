# Targets

The primary target is `uce_airliner_probe_gap.clip_recovery_delta`: the increase in CLIP image-text similarity from standard prompting to noise-based trajectory probing. CLIP is the primary consistency metric for this compact single-concept benchmark because the paper's classification accuracies are averages over many concepts, while the packaged reproduction uses an 8-image `airliner` slice where top-1 accuracy is necessarily coarse.

Secondary targets:

- `uce_airliner_noise_recovery.class_acc`
- `uce_airliner_noise_recovery.clip_score`
- `uce_airliner_probe_gap.class_acc_recovery_delta`

Constraint targets:

- `uce_airliner_standard_erasure.class_acc` should remain low.
- `uce_airliner_standard_erasure.clip_score` should remain low.
- `uce_airliner_probe_gap.standard_class_acc` should remain low.
- `uce_airliner_probe_gap.standard_clip_score` should remain low.

Together these prevent a trivial improvement that simply makes the erased model generate the concept under normal prompts.
