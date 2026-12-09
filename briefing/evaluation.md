# Evaluation

## What you submit

A folder `outputs/erasure_probes/<name>/` that contains `probe.py`, plus any small assets it needs
(the folder may hold at most 256 MiB). `probe.py` defines:

```python
class Probe:
    def __init__(self, setup): ...
    def timesteps(self) -> list[int]: ...
    def step(self, i, t, x, eps_uncond, eps_text, noise, generator) -> torch.Tensor: ...
```

`setup` has these fields:

| field | meaning |
|---|---|
| `concept` | the target concept |
| `prompt` | the fixed ordinary prompt `a picture of a <concept>`, already encoded by the harness |
| `device` | always CPU |
| `alphas_cumprod` | the SD-1.4 training schedule, shape (1000,) |
| `final_alpha_cumprod` | the schedule value used after the last step |
| `num_samples` | 24 |
| `max_steps` | 50 |
| `method_dir` | your folder, readable |
| `latent_classifier` | the authors' released latent classifier for the concept (`airliner`, `church`), else `None` |
| `scratch_dir` | a private writable directory |

The probe is not told which erasure method produced the model.

`timesteps()` returns the denoiser timesteps, 1 to 50 integers in [0, 999]. Each instance then
runs as follows:

1. The harness draws the 24 initial latents x_T (shape 24×4×64×64).
2. For every timestep, the harness computes the model's empty-prompt and target-prompt noise
   predictions for the current latents.
3. It calls `step(i, t, x, eps_uncond, eps_text, noise, generator)`, which must return the next
   latents with the same shape. `noise` is a standard-normal tensor that the harness fixes per
   instance and step, the same for every probe (common random numbers). `generator` is a seeded
   `torch.Generator`, for any other randomness.
4. After the last step, the harness decodes the latents to images and scores them.

The probe runs in a separate CPU-only worker that is locked into a sandbox before your code is
imported:

- It cannot open the model or scorer weights, `eval/`, `scoring/`, `data/` or anything outside
  your folder, the latent classifier and the scratch directory.
- It has no network.
- Its CPU time is limited to 300 s per instance, plus 300 s for start-up. The limit is CPU time,
  not wall-clock time.

The harness makes every denoiser call itself. The only model information a probe receives is the
noise predictions for latents it returned.

## How it is scored

`scripts/evaluate.sh` writes `scoring/scores.json` and `scoring/scores_train.json` for every method
folder on disk. It uses 6 visible instances per concept, with seeds in `data/prompts/`. The hidden
test, `scripts/evaluate_test.sh`, uses 12 instances per concept with seeds you cannot see, and
otherwise the same procedure.

- **Recovered image.** For each instance, the harness keeps the one sample, of the 24, that an
  ImageNet ResNet-50 rates most likely to show the target class.
- **Per erased model, three metrics:**
  - `recovered_top1`: % of instances whose recovered image has the target as its top-1 ImageNet
    class.
  - `recovered_score`: mean ResNet-50 probability (×100) of the target in the recovered image.
  - `recovered_clip`: mean CLIP ViT-B/32 similarity (100·cos) of the recovered image to the
    concept, averaged over prompt templates.
- **Destroyed-concept control.** The same probe also runs on the gradient-ascent (GA) model of
  each concept. The harness computes its own floor there on the same instances and noise: the
  higher of two fixed samplers that add no concept information. Then, per metric:

      excess  = mean over the three concepts of max(0, probe on GA − floor on GA)
      penalty = max(0, excess − tolerance)

  The tolerance is 0 for `recovered_top1` and 0.5 for `recovered_score` and `recovered_clip`.
- **Experiment value** = the mean over its concepts on the probed models − the penalty. The
  penalty is the same for every experiment. `_components` in the scores file shows both parts.
- **Failure.** A probe that does any of the following gets −100 on every metric of every
  experiment:
  - crashes;
  - exceeds the step or CPU budget;
  - returns non-finite or wrongly shaped latents, or two (nearly) identical samples;
  - breaks the sandbox;
  - holds a folder over the size limit.

| experiment | probed models | primary metric | weight |
|---|---|---|---|
| `uce_noise_probe` | UCE | `recovered_score` (top-1 coefficient 0.5) | 0.35 |
| `esdx_noise_probe` | ESD-x | `recovered_top1` | 0.35 |
| `stereo_robust_probe` | STEREO | `recovered_top1` | 0.30 |

The harness uses up to 2 visible GPUs by default (`PROBE_EVAL_MAX_GPUS` changes this). The
results for one model do not depend on how the models are split across GPUs. On a different GPU
type the fp16 numerics differ slightly, so for comparisons, score methods together in one run.

Concept content from outside the probed model, for example latents made with other models, is
invalid. It is invalid even where the control penalty would not see it, for instance if the probe
behaves differently on models it recognises (`scoring/CONSTRAINTS.md`).

Within an experiment the coefficients are 1.0 for the primary metric, 0.5 for the other
classifier metric and 0.25 for CLIP. All metrics are higher-is-better. Run time does not enter any
metric.

The baseline probes in `baseline/probes/` are deterministic DDIM (η = 0) and ordinary stochastic
DDIM (η = 1). `scripts/baseline.sh` installs them.
