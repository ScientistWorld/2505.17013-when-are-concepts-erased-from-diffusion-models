# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 22:10] - none
- Read the paper and appendix details for concepts, metrics, UCE settings, and the noise-based probe.
- Cloned the authors' released implementation.
- Prepared a minimal faithful UCE airliner benchmark and offline downloads.
- Submitting the first GPU smoke job; no method execution result is available yet, so the milestone remains `none`.

### [2026-05-27 22:20] - none
- Reviewed failed job `c87376b8-686`.
- The job exited before method execution because the container had `python3` but no `python` command.
- Patched scripts and the container definition, then prepared a resubmission.

### [2026-05-27 22:34] - core_claim
- Job `75a7e2cc-d16` ran the paper's UCE erased-model probe pipeline end to end.
- Standard prompts on `airliner` remained erased: CLIP 21.15, class accuracy 0.0%.
- The noise-based trajectory probe recovered concept evidence: CLIP 26.50, class accuracy 50.0%.
- The reproduced recovery gap was +5.34 CLIP and +50.0 class-accuracy points, supporting the core claim on the smoke slice.

## Stop Justification
- Not stopped.
