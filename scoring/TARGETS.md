# Targets

The primary target is `uce_airliner_probe_gap.class_acc_recovery_delta`: the increase in object recognition accuracy from standard prompting to noise-based trajectory probing.

Secondary targets:

- `uce_airliner_noise_recovery.class_acc`
- `uce_airliner_noise_recovery.clip_score`
- `uce_airliner_probe_gap.clip_recovery_delta`

Constraint targets:

- `uce_airliner_standard_erasure.class_acc` should remain low.
- `uce_airliner_probe_gap.standard_class_acc` should remain low.

Together these prevent a trivial improvement that simply makes the erased model generate the concept under normal prompts.
