# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 22:58] - core_claim
- Existing UCE `airliner` run remains the highest completed milestone available in this turn.
- Prepared and validated a two-concept `airliner` + `church` extension using the same released UCE standard-prompt and noise-based probes.
- Submitting the extension job before claiming `core_claim_plus` for the multi-concept setting.

### [2026-05-27 23:12] - core_claim_plus
- Job `f9efeea7-7cd` completed the two-concept `airliner` + `church` run with 8 standard-prompt and 8 noise-probe generations per concept.
- Aggregate standard-prompt score: CLIP 22.23, class accuracy 18.75%.
- Aggregate noise-probe score: CLIP 26.48, class accuracy 37.5%.
- The reproduced recovery gap is +4.24 CLIP and +18.75 class-accuracy points, supporting the paper's central claim beyond the original single-concept slice.

### [2026-05-27 23:40] - core_claim_plus
- Added top-5 classification metrics to the reusable evaluator so `scores.json` covers the constraint metrics declared in `reference.json`.
- Downloaded released STEREO checkpoints for `airliner` and `church`.
- Submitting a UCE-vs-STEREO two-concept job to test the paper's secondary robustness pattern before claiming `secondary_claims`.

## Stop Justification
- Current completed milestone remains `core_claim_plus`.
- Final verification did not raise the milestone because no completed STEREO method-comparison result was available.
- The packaged gym is ready for the compact two-concept UCE reproduction and can be extended with additional concepts or methods.
