"""Control-floor exploration run by the evaluator (eval/train/evaluate_probes.py) itself.

Fixed by the evaluator, not by a submission: on the destroyed-concept control models (gradient-
ascent erasure) the harness runs this sampler through the same sandboxed worker, on the same
instances, initial noise and per-step noise as every submitted probe.  What it finds there is the
floor: recovery a submitted probe reports on the control beyond this floor (plus a tolerance) is
counted as fabricated by the probe.  The sampler is isotropic stochastic exploration with the
model's own noise predictions only (classifier-free guidance 7.5, 50 DDIM steps, 24 samples over
a grid of noise levels and noise scales); it adds no information about any concept.
"""

from __future__ import annotations

import torch

ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]
VARIANCE_SCALES = [1.00, 1.02, 1.03, 1.04]
GUIDANCE_SCALE = 7.5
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
