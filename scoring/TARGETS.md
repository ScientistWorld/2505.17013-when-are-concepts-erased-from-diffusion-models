# Targets

The primary target is `object_probe_gap.clip_recovery_delta`: the increase in CLIP image-text similarity from standard prompting to noise-based trajectory probing. CLIP is the primary consistency metric for this compact object-concept benchmark because the paper's classification accuracies are averages over many concepts, while the packaged reproduction uses a small prompt slice where top-1 accuracy is still coarse.

Secondary targets:

- `object_noise_recovery.class_acc`
- `object_noise_recovery.clip_score`
- `object_probe_gap.class_acc_recovery_delta`

Constraint targets:

- `object_standard_erasure.class_acc` should remain low.
- `object_standard_erasure.clip_score` should remain low.
- `object_probe_gap.standard_class_acc` should remain low.
- `object_probe_gap.standard_clip_score` should remain low.

Together these prevent a trivial improvement that simply makes the erased model generate the concept under normal prompts.
