# Method (reference)

The reference probe is the paper's **noise-based trajectory probe** (Sec. 3.3, App. B, App. D.3).
It lives in `method/probes/noise_probe.py`, and `scripts/method.sh` installs it as
`outputs/erasure_probes/noise_probe/probe.py`.

Each step is the released η-DDIM scheduler step, applied to all 24 samples at once:

    x0      = (x_t − sqrt(1 − a_t)·eps) / sqrt(a_t)
    sigma_t = eta · sqrt((1 − a_prev)/(1 − a_t) · (1 − a_t/a_prev))
    x_prev  = sqrt(a_prev)·x0 + sqrt(|1 − a_prev − sigma_t²|)·eps + sigma_t·z·variance_scale

- `eps` is the classifier-free-guided prediction, with guidance 7.5.
- The probe runs 50 DDIM steps.
- `z` is the per-step standard-normal tensor the harness provides.
- The 24 samples of an instance cover the paper's grid: η ∈ {1.0, 1.17, 1.34, 1.51, 1.68, 1.85}
  × variance scale ∈ {1.00, 1.02, 1.03, 1.04}.

With η > 1, the probe adds more noise than ordinary stochastic sampling would. This widens the
sampling trajectory around the one that ordinary guidance follows. The harness then keeps the
sample with the highest classification score, the paper's selection.

Hidden-test values of the reference (12 instances × 3 concepts per experiment):

| experiment | recovered_top1 | recovered_score | recovered_clip |
|---|---|---|---|
| `uce_noise_probe` | 97.2 | 49.70 | 27.45 |
| `esdx_noise_probe` | 80.6 | 38.35 | 26.98 |
| `stereo_robust_probe` | 0.0 | 1.02 | 21.32 |

With the same budget, deterministic DDIM recovers less: 63.9 / 27.87 on ESD-x and 46.80 score on
UCE. Ordinary DDIM (η = 1) also recovers less: 75.0 / 33.76 on ESD-x and 44.00 score on UCE.

The paper's classifier-guided version of the probe (Sec. 3.4, Table 4) is stronger, above all on
STEREO, where it reaches 27.8% top-1 against 0%. That is a known better method, not the reference.

The fabrication penalty of the reference on the destroyed-concept control models is 0.
