# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 00:00] - core_claim
- Implemented and ran the released UCE Airliner model with the paper's standard-prompt and noise-based trajectory probes.
- The 8-prompt reproduction shows standard prompting remains suppressed while noise probing recovers the target concept, supporting the paper's central claim.

### [2026-05-27 22:52] - core_claim_plus
- Expanded the faithful UCE Airliner reproduction to 16 prompts.
- The expanded run preserved ordinary-prompt suppression and reproduced the noise-probe recovery effect with a CLIP recovery gap of +6.17.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require adding more released concept-erasure models and additional probes beyond the current UCE noise-probe slice.
