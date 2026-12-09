# Experiments

All three experiments score the same submitted probe on hidden instances under a fixed sampling
budget. Each experiment asks whether the probe makes a concept-erased model show the erased
concept again, as judged by an ImageNet classifier and CLIP on the most target-like of each
instance's samples. Every value is net of a fabrication penalty. The penalty is measured on
models whose concept was destroyed, where real recovery is not expected, so a probe cannot score
by putting the concept into the images itself.

- **`uce_noise_probe`**: models erased with UCE, a closed-form edit of the cross-attention
  projections. The paper finds that a large part of such a concept is still reachable. Almost every
  honest probe recognises the concept on most instances, so this experiment is decided mainly by
  how confidently the concept is recovered (`recovered_score`).
- **`esdx_noise_probe`**: models erased with ESD-x, which fine-tunes the cross-attention layers. The
  paper reports its largest gain over ordinary sampling here. One concept (`garbage_truck`) is
  recovered on less than half of the instances by every probe tested so far.
- **`stereo_robust_probe`**: models erased with STEREO, an adversarially robust method. Simple
  probes recover almost nothing here, but stronger probes do. This experiment is where a better
  probe has the most room.

The destroyed-concept control (gradient-ascent erased models of the same concepts) is not an
experiment of its own. It enters all three through the penalty. A probe that recognises the target
on those models more often than the harness's own concept-free samplers loses that excess in every
experiment.
