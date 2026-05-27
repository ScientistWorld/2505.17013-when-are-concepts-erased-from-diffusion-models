# Design Notes

## Checks

- Reviewed `eval/train/`, `eval/test/`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` for split leakage, hardcoded method defaults, paper-agreement metrics, missing metric metadata, and train/test copy-paste mistakes.
- Confirmed the split evaluators score method artifacts from `outputs/erasure_probes` and do not import from `method/`.
- Confirmed `scripts/evaluate_test.sh` points at `eval/test/` and writes `scoring/scores_test.json`; `scripts/evaluate_train.sh` points at `eval/train/` and writes `scoring/scores_train.json`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test evaluation scripts.

## Changes

- Added prompt-paraphrase aggregation for CLIP scoring. Train and test now compute the same `clip_score` quantity with slice-specific prompt templates, making narrow optimization to the visible prompt wording less reliable while preserving the same artifact interface.
- Added top-5 ImageNet target-recognition metrics in both slices: `class_top5_acc`, `standard_class_top5_acc`, `noise_class_top5_acc`, and `class_top5_acc_recovery_delta`. These triangulate the core claim against a shortcut that only tunes CLIP or top-1 behavior.
- Updated `scoring/reference.json` so every nonzero metric has `higher_is_better`, `coefficient`, and `description`, and added coefficients for the new top-5 metrics.
- Fixed a test-side method-selection weakness: `evaluate_test.sh` and `eval/test/evaluate_erasure_outputs.py` now enumerate method directories from output artifacts by default, matching train behavior, instead of filtering to methods found in a possibly stale train score file.

## Runtime Concerns For Next Iteration

- The visible train and held-out test slices still use the same concepts by default (`airliner church`) because the method generation scripts only guarantee those artifacts. Anti-shortcut coverage is improved through image index split, prompt paraphrases, and metric triangulation, but not through held-out concepts.
- Classifier metrics may be coarse with the default small image count. Top-5 helps reduce saturation/noise, but the runner should watch whether all methods collapse to identical 0 or 100 values.
- The added CLIP prompt averaging changes numeric scale relative to the previously recorded paper reference values. This is acceptable for future method ranking because the gym scores scientific quantities, not agreement with paper values, but runner output should confirm the metric remains non-saturated.
