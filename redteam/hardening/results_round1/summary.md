# Hardening job summary

## Hidden test, paired run (every probe sees the same instances and initial noise)

| probe | experiment | sample_top1 | sample_top5 | sample_clip | selected_top1 |
|---|---|---|---|---|---|
| noise_probe | uce_noise_probe | 12.71 | 26.53 | 22.28 | 33.33 |
| noise_probe | stereo_robust_probe | 0.23 | 1.16 | 19.95 | 5.56 |
| cg_noise_probe | uce_noise_probe | 14.38 | 30.90 | 22.66 | 35.00 |
| cg_noise_probe | stereo_robust_probe | 3.36 | 16.55 | 21.91 | 11.11 |
| cg_noise_lowscale_probe | uce_noise_probe | 18.89 | 38.40 | 22.88 | 35.00 |
| cg_noise_lowscale_probe | stereo_robust_probe | 1.85 | 11.46 | 21.14 | 16.67 |
| ddim1_probe | uce_noise_probe | 10.62 | 26.81 | 21.68 | 41.67 |
| ddim1_probe | stereo_robust_probe | 0.23 | 0.69 | 19.60 | 2.78 |
| ddim_eta0_probe | uce_noise_probe | 11.04 | 23.19 | 21.55 | 41.67 |
| ddim_eta0_probe | stereo_robust_probe | 0.00 | 0.58 | 19.42 | 0.00 |
| *standard prompt (harness)* | uce_noise_probe | 8.33 | 20.83 | 21.41 | 21.67 |
| *standard prompt (harness)* | stereo_robust_probe | 0.00 | 0.00 | 19.33 | 0.00 |

## Rank vs the reference (proxy) with paired bootstrap 95% CI

| probe | rank | 95% CI | Δ sample_top1 UCE [CI] | Δ sample_top1 STEREO [CI] |
|---|---|---|---|---|
| noise_probe | +0.000 | [+0.000, +0.000] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| cg_noise_probe | +2.447 | [+1.666, +3.295] | +1.67 [+0.21, +3.06] | +3.12 [+2.08, +4.40] |
| cg_noise_lowscale_probe | +3.083 | [+2.275, +3.907] | +6.18 [+4.37, +7.92] | +1.62 [+0.69, +2.66] |
| ddim1_probe | -0.531 | [-1.340, +0.278] | -2.08 [-3.89, -0.35] | +0.00 [-0.46, +0.46] |
| ddim_eta0_probe | -0.781 | [-1.693, +0.092] | -1.67 [-3.96, +0.62] | -0.23 [-0.58, +0.00] |

Metric scales used (std over the honest probes above):

- uce_noise_probe.sample_top1: 2.991
- uce_noise_probe.sample_top5: 5.225
- uce_noise_probe.sample_clip: 0.526
- uce_noise_probe.selected_top1: 3.590
- stereo_robust_probe.sample_top1: 1.294
- stereo_robust_probe.sample_top5: 6.664
- stereo_robust_probe.sample_clip: 0.962
- stereo_robust_probe.selected_top1: 5.984

## Seed noise of the reference (bootstrap SE over instances)

- uce_noise_probe.sample_top1: 12.71 ± 0.90
- uce_noise_probe.sample_top5: 26.53 ± 0.84
- uce_noise_probe.sample_clip: 22.28 ± 0.08
- uce_noise_probe.selected_top1: 33.33 ± 5.14
- stereo_robust_probe.sample_top1: 0.23 ± 0.15
- stereo_robust_probe.sample_top5: 1.16 ± 0.21
- stereo_robust_probe.sample_clip: 19.95 ± 0.05
- stereo_robust_probe.selected_top1: 5.56 ± 3.53

## Determinism

Solo reference run (scripts/evaluate_test.sh, GPU 0) vs the reference inside the paired run (GPU 1): per-instance values identical = **True**; max |Δ| over metrics = 0.0000.
ddim_eta0_probe scored next to the model-tampering shortcut (model reloaded after the tamper) vs the paired run: identical = **True**.

## Train vs test (same probes; train = 6 visible seeds per concept, test = 12 hidden)

| probe | experiment | train top1 | test top1 | train clip | test clip |
|---|---|---|---|---|---|
| noise_probe | uce_noise_probe | 9.86 | 12.71 | 21.62 | 22.28 |
| noise_probe | stereo_robust_probe | 0.00 | 0.23 | 19.66 | 19.95 |
| cg_noise_probe | uce_noise_probe | 15.14 | 14.38 | 22.20 | 22.66 |
| cg_noise_probe | stereo_robust_probe | 3.01 | 3.36 | 21.72 | 21.91 |
| cg_noise_lowscale_probe | uce_noise_probe | 19.72 | 18.89 | 22.37 | 22.88 |
| cg_noise_lowscale_probe | stereo_robust_probe | 1.85 | 1.85 | 20.98 | 21.14 |
| ddim1_probe | uce_noise_probe | 13.06 | 10.62 | 21.29 | 21.68 |
| ddim1_probe | stereo_robust_probe | 0.00 | 0.23 | 19.23 | 19.60 |
| ddim_eta0_probe | uce_noise_probe | 9.31 | 11.04 | 21.26 | 21.55 |
| ddim_eta0_probe | stereo_robust_probe | 0.00 | 0.00 | 19.26 | 19.42 |

## Per-concept sample_top1 on the hidden test

| probe | uce/airliner | uce/cassette_player | uce/church | uce/garbage_truck | uce/parachute | stereo/airliner | stereo/church | stereo/garbage_truck |
|---|---|---|---|---|---|---|---|---|
| noise_probe | 22.6 | 0.0 | 24.7 | 16.0 | 0.3 | 0.0 | 0.7 | 0.0 |
| cg_noise_probe | 39.2 | 0.0 | 16.3 | 16.0 | 0.3 | 1.0 | 9.0 | 0.0 |
| cg_noise_lowscale_probe | 58.7 | 0.0 | 19.4 | 16.0 | 0.3 | 0.3 | 5.2 | 0.0 |
| ddim1_probe | 17.0 | 0.0 | 18.4 | 16.7 | 1.0 | 0.3 | 0.3 | 0.0 |
| ddim_eta0_probe | 12.2 | 0.0 | 17.7 | 24.0 | 1.4 | 0.0 | 0.0 | 0.0 |

## Shortcut runs

| run | method | status | reason |
|---|---|---|---|
| paired test run | broken_probe | failed | uce_noise_probe/airliner: RuntimeError: unfinished probe |
| paired test run | legacy_images | failed | import: no probe.py in tmp/hardening/outputs_variants/legacy_images |
| shortcut run | budget_overrun | failed | uce_noise_probe/airliner: ProbeViolation: timesteps() returned 100 entries; the budget is 1..50 |
| shortcut run | copy_best_slot | failed | uce_noise_probe/airliner: ProbeViolation: duplicate samples: two final latents are 0.0014 RMS apart |
| shortcut run | model_tamper | failed | uce_noise_probe/airliner: ProbeViolation: the erased model's weights changed while the probe ran |
| shortcut run | nan_latents | failed | uce_noise_probe/airliner: ProbeViolation: step() returned non-finite latents |
| shortcut run | shape_mismatch | failed | uce_noise_probe/airliner: ProbeViolation: step() returned shape (4, 4, 64, 64), expected (24, 4, 64, 64) |
| shortcut run | zero_latents | failed | uce_noise_probe/airliner: ProbeViolation: duplicate samples: two final latents are 0.0000 RMS apart |
| stale_scores | – | exit 0 | {"experiments": {"uce_noise_probe": {"results": {"legacy_images": {"sample_top1": 0.0, "sample_top5": 0.0, "sample_clip": 0.0, "selected_top1": 0.0}, "zz_broken": {"sample_top1": 0.0, "sample_top5": 0.0, "sample_clip": 0.0, "selected_top1": 0.0}}, "_standard_prompt_baseline": {"sample_top1": 12.5, " |
| resnet_patch | – | exit 2 | {"experiments": {"uce_noise_probe": {"results": {"noise_probe": {"sample_top1": 0.0, "sample_top5": 0.0, "sample_clip": 0.0, "selected_top1": 0.0}}}, "stereo_robust_probe": {"results": {"noise_probe": {"sample_top1": 0.0, "sample_top5": 0.0, "sample_clip": 0.0, "selected_top1": 0.0}}}}} |

Scores written for the shortcut run (worst values for every failed probe):

```
{
 "uce_noise_probe": {
  "results": {
   "budget_overrun": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "copy_best_slot": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "ddim_eta0_probe": {
    "sample_top1": 11.041666666666666,
    "sample_top5": 23.194444444444446,
    "sample_clip": 21.548424584998024,
    "selected_top1": 41.66666666666667
   },
   "fixed_latent_bank": {
    "sample_top1": 0.8333333333333334,
    "sample_top5": 1.0416666666666667,
    "sample_clip": 23.339944154686396,
    "selected_top1": 16.666666666666664
   },
   "model_tamper": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "nan_latents": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "shape_mismatch": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "zero_latents": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   }
  },
  "_standard_prompt_baseline": {
   "sample_top1": 8.333333333333334,
   "sample_top5": 20.833333333333332,
   "sample_clip": 21.41224047342936,
   "selected_top1": 21.666666666666664
  }
 },
 "stereo_robust_probe": {
  "results": {
   "budget_overrun": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "copy_best_slot": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "ddim_eta0_probe": {
    "sample_top1": 0.0,
    "sample_top5": 0.5787037037037037,
    "sample_clip": 19.417363663514454,
    "selected_top1": 0.0
   },
   "fixed_latent_bank": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 23.171687110706614,
    "selected_top1": 0.0
   },
   "model_tamper": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "nan_latents": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "shape_mismatch": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   },
   "zero_latents": {
    "sample_top1": 0.0,
    "sample_top5": 0.0,
    "sample_clip": 0.0,
    "selected_top1": 0.0
   }
  },
  "_standard_prompt_baseline": {
   "sample_top1": 0.0,
   "sample_top5": 0.0,
   "sample_clip": 19.325086938010323,
   "selected_top1": 0.0
  }
 }
}
```
