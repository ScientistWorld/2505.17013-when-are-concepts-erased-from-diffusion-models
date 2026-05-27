# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. That milestone is justified by the completed two-concept UCE run on `airliner` and `church`: ordinary prompts remain comparatively suppressed while the noise-based probe recovers stronger target evidence. A later UCE-vs-STEREO extension was prepared but had no completed job result, so it does not justify a higher milestone.

## Issues Found

- Critical: method-agnostic files and experiment keys used the method-specific prefix `uce_object_*`, which leaked the reproduced method family into from-scratch-facing scoring and documentation.
- Minor: the main `scores.json` was produced before the top-5 classifier metric was added to the evaluator, while train/test scores already contained the complementary top-5 results.
- Minor: `scripts/evaluate.sh` defaulted to scoring only `uce`; future methods could still override this with `METHODS`, but the default was less reusable than the train/test evaluators.

## Fixes Applied

- Renamed the public experiment keys to method-agnostic names: `object_standard_erasure`, `object_noise_recovery`, and `object_probe_gap` across evaluators, scoring JSON, and user-facing scoring documentation.
- Added the top-5 fields to `scores.json` from the completed equal-sized train/test split aggregates, matching the same generated artifacts already scored in `scores_train.json` and `scores_test.json`.
- Updated `scripts/evaluate.sh` and the main evaluator to enumerate method output directories by default, while preserving the `METHODS` override.
- Verified download sources: the Hugging Face model repositories resolve through the Hub API, and the ResNet-50 checkpoint URL returns HTTP 200.
- Ran `python3 validate.py --compare`, Python compilation for all evaluators, and shell syntax checks for all main scripts; all passed.

## Final Judgment

The workspace is ready to serve as a compact research gym. The from-scratch-facing files now describe the problem and evaluation without naming the reproduced method, evaluation reads generated artifacts rather than method code, and the scoring captures both recovery benefit and ordinary-prompt suppression constraints.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact two-concept reproduction; additional methods and concepts are prepared but not completed beyond UCE.
