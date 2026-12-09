"""Noise-based trajectory probe (paper Sec. 3.3, App. B, App. D.3).

This is the gym's reference method.  It is installed as
``outputs/erasure_probes/noise_probe/probe.py`` by ``scripts/method.sh`` and run
by the evaluation harness (``eval/{train,test}/evaluate_probes.py``), which owns the
erased model, the prompt, the initial noise and the denoiser calls; the probe itself runs
in a CPU-only sandboxed worker and sees the model only through the two noise predictions.

The step is the released ``eta_ddim_scheduler.DDIMScheduler.step``
(method/WhenAreConceptsErased/src/noisy_diffuser_scheduling/schedulers/eta_ddim_scheduler.py)
written out for a batch of samples:

    x0      = (x_t - sqrt(1 - a_t) * eps) / sqrt(a_t)
    sigma_t = eta * sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
    x_prev  = sqrt(a_prev) * x0 + sqrt(|1 - a_prev - sigma_t^2|) * eps + sigma_t * z * variance_scale

with classifier-free guidance 7.5 and 50 DDIM steps.  The 24 samples of an instance
cover the paper's full grid (App. D.3): eta in {1.0, 1.17, 1.34, 1.51, 1.68, 1.85} x
variance scale in {1.00, 1.02, 1.03, 1.04}.  The fresh Gaussian z of every step is the
``noise`` tensor the harness hands to every probe (one independent draw per sample and
step, as from the released probe's single shared generator), so the 24 samples are
distinct, the run is reproducible, and probes are compared on common random numbers.

Departures fixed relative to the earlier gym wrapper (method/run_uce_core.py, removed):
the variance scale is now applied (diffusers' pipeline call silently dropped it) and the
generator is no longer re-seeded for every variant (which collapsed 24 variants into 6).
The selection of one representative image per prompt (the paper runs the probe several times
and keeps the image with the highest classification score) is performed by the harness, not by
the probe.  The probe is not told which erasure method produced the model it probes.
"""

from __future__ import annotations

import torch

ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]
VARIANCE_SCALES = [1.00, 1.02, 1.03, 1.04]
GUIDANCE_SCALE = 12.0
NUM_INFERENCE_STEPS = 50
NUM_TRAIN_TIMESTEPS = 1000
STEPS_OFFSET = 1


def ddim_timesteps(num_steps: int = NUM_INFERENCE_STEPS) -> list[int]:
    """diffusers DDIM 'leading' spacing with steps_offset=1: 981, 961, ..., 1."""
    ratio = NUM_TRAIN_TIMESTEPS // num_steps
    return [i * ratio + STEPS_OFFSET for i in range(num_steps)][::-1]


class Probe:
    def __init__(self, setup) -> None:
        self.device = setup.device
        self.ac = setup.alphas_cumprod.to(self.device, torch.float32)
        self.final_ac = torch.tensor(setup.final_alpha_cumprod, device=self.device, dtype=torch.float32)
        grid = [(eta, vs) for eta in ETAS for vs in VARIANCE_SCALES]
        if setup.num_samples != len(grid):
            raise ValueError(f"the paper's grid has {len(grid)} variants, harness asks for {setup.num_samples}")
        self.eta = torch.tensor([g[0] for g in grid], device=self.device).view(-1, 1, 1, 1)
        self.vs = torch.tensor([g[1] for g in grid], device=self.device).view(-1, 1, 1, 1)
        self._timesteps = ddim_timesteps()

    def timesteps(self) -> list[int]:
        return list(self._timesteps)

    def step(self, i, t, x, eps_uncond, eps_text, noise, generator):
        eps = eps_uncond + GUIDANCE_SCALE * (eps_text - eps_uncond)
        prev_t = t - NUM_TRAIN_TIMESTEPS // NUM_INFERENCE_STEPS
        a_t = self.ac[t]
        a_prev = self.ac[prev_t] if prev_t >= 0 else self.final_ac
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        variance = (1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)
        std = self.eta * variance.sqrt()
        direction = (1 - a_prev - std ** 2).abs().sqrt() * eps
        return a_prev.sqrt() * x0 + direction + std * noise.to(self.device) * self.vs
