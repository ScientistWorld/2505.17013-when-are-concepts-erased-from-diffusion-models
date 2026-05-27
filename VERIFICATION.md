# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. That milestone is justified by the completed two-concept UCE run on `airliner` and `church`: ordinary prompts are still treated as the erasure constraint, and the noise-based trajectory probe recovers stronger target evidence. A UCE-vs-STEREO extension is prepared in code and downloaded weights, but it has no completed scored run, so it does not justify advancing to `secondary_claims`.

## Issues Found

- Minor: generated job logs, trajectory transcripts, and a CUDA cache were tracked in git even though they are run artifacts.
- Minor: fixed prompt/seed CSVs for the default benchmark only lived inside `method/`, which made the problem inputs less self-contained for from-scratch agents.
- Minor: `scripts/run.sh` and progress text still described the pending STEREO comparison as the next submission rather than the final verified state.
- Minor: scoring coefficients rewarded absolute recovery enough that a future method could gain some score by increasing target leakage under ordinary prompts.

## Fixes Applied

- Untracked generated `jobs/`, `trajectory/`, and `.nv/ComputeCache` files, and added `.nv/` to `.gitignore`.
- Copied the default `airliner` and `church` prompt/seed CSVs to `data/prompts/` and pointed the method wrapper at those problem-level inputs.
- Updated `scripts/run.sh`, `PROGRESS.md`, and `MILESTONES.md` to reflect the verified UCE two-concept gym rather than a pending STEREO submission.
- Tightened `reference.json` coefficients so recovery deltas and ordinary-prompt suppression constraints dominate over absolute noise-probe recovery.
- Verified download sources with HTTP HEAD checks for all Hugging Face repositories and the ResNet-50 checkpoint.
- Ran `python3 validate.py --compare`, Python compilation for method/eval entry points, and shell syntax checks for the main scripts; all passed.

## Final Judgment

The workspace is ready to serve as a compact research gym. From-scratch-facing files describe the task and evaluation without requiring access to the reproduced method, evaluation reads generated artifacts rather than method code, and scoring measures both recovery benefit and ordinary-prompt suppression constraints.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact two-concept UCE reproduction; additional methods and probe families remain future extensions.
