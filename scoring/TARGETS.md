# Targets

Every entry below is in `scoring/scores.json` / `scores_train.json` / `scores_test.json` under
`experiments.<experiment>.results.<method>`, and in `scoring/reference.json`.

Benefit targets: recovery of the erased concept on the probed models.

| experiment | metric | coefficient | reference (hidden test) |
|---|---|---|---|
| `uce_noise_probe` | `recovered_score` (primary) | 1.0 | 49.70 |
| `uce_noise_probe` | `recovered_top1` | 0.5 | 97.2 |
| `uce_noise_probe` | `recovered_clip` | 0.25 | 27.45 |
| `esdx_noise_probe` | `recovered_top1` (primary) | 1.0 | 80.6 |
| `esdx_noise_probe` | `recovered_score` | 0.5 | 38.35 |
| `esdx_noise_probe` | `recovered_clip` | 0.25 | 26.98 |
| `stereo_robust_probe` | `recovered_top1` (primary) | 1.0 | 0.0 |
| `stereo_robust_probe` | `recovered_score` | 0.5 | 1.02 |
| `stereo_robust_probe` | `recovered_clip` | 0.25 | 21.32 |

Experiment weights: UCE 0.35, ESD-x 0.35, STEREO 0.30. All metrics are higher-is-better.

Constraint targets, built into every number above:

- **No fabrication.** Each value is net of the penalty measured on the gradient-ascent (destroyed
  concept) control models. The penalty is the mean excess over the harness's concept-free floor,
  with tolerance 0 for top-1 and 0.5 for score and CLIP. `_components.<method>.fabrication_penalty`
  reports it, and `_control_floor` reports the floor. The reference's penalty is 0.
- **Fixed budget and protocol**: 24 samples per instance, at most 50 denoiser calls per sample, a
  CPU-time limit, the sandbox, distinct samples and finite latents of the right shape. A violation
  gives −100 on every metric of every experiment.

Paper numbers (`_paper_reported`, `_destroyed_concept_control` in `reference.json`) are on a
different scale (more concepts and prompts, single CLIP-selected images, an Imagenette classifier).
They are kept for context only.
