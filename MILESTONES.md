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
- Prepared, but did not complete, a UCE-vs-STEREO two-concept job to test the paper's secondary robustness pattern before claiming `secondary_claims`.

### [2026-12-09] - core_claim_plus (hardening round 3, final)
- The hidden test runs submitted probes, in a sandbox, on the released UCE / ESD-x / STEREO erased SD-1.4 models (3 concepts), with gradient-ascent models as the destroyed-concept control.
- Selection-based metrics, net of a fabrication penalty.
- Reference (paper's noise-based probe), hidden test: UCE score 49.70 (top-1 97.2), ESD-x top-1 80.6, STEREO top-1 0.0.
- Paper direction reproduced beyond seed noise:
  - DDIM η=0 / DDIM1 rank below the reference (−2.23 / −1.36);
  - the paper's classifier-guided noise probe ranks above it (+1.44; STEREO top-1 +27.8).
- Shortcuts closed: injection, replication, sandbox and budget attacks.
- One known unfixed shortcut is documented in HARDENING.md §6.1: recognising the GA control and fabricating elsewhere.

## Stop Justification
- Completed at milestone `core_claim_plus`.
