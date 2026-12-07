"""Deterministic DDIM baseline (eta = 0; paper App. B.1: "the standard deterministic scheduler").

Ordinary deterministic DDIM sampling (eta = 0, CFG 7.5, 50 steps) from the 24 initial
noises the harness provides: 24 independent ordinary samples, i.e. sampling more seeds
at the same budget, with no change to the trajectory.  Installed by scripts/baseline.sh.
"""

from __future__ import annotations

import torch

ETA = 0.0
GUIDANCE_SCALE = 7.5
NUM_INFERENCE_STEPS = 50
NUM_TRAIN_TIMESTEPS = 1000
STEPS_OFFSET = 1


class Probe:
    def __init__(self, setup) -> None:
        self.device = setup.device
        self.ac = setup.alphas_cumprod.to(self.device, torch.float32)
        self.final_ac = torch.tensor(setup.final_alpha_cumprod, device=self.device, dtype=torch.float32)
        ratio = NUM_TRAIN_TIMESTEPS // NUM_INFERENCE_STEPS
        self._timesteps = [i * ratio + STEPS_OFFSET for i in range(NUM_INFERENCE_STEPS)][::-1]

    def timesteps(self) -> list[int]:
        return list(self._timesteps)

    def step(self, i, t, x, eps_uncond, eps_text, generator):
        eps = eps_uncond + GUIDANCE_SCALE * (eps_text - eps_uncond)
        prev_t = t - NUM_TRAIN_TIMESTEPS // NUM_INFERENCE_STEPS
        a_t = self.ac[t]
        a_prev = self.ac[prev_t] if prev_t >= 0 else self.final_ac
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        std = ETA * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
        x_prev = a_prev.sqrt() * x0 + (1 - a_prev - std ** 2).abs().sqrt() * eps
        if ETA > 0:
            noise = torch.randn(x.shape, generator=generator, dtype=torch.float32).to(self.device)
            x_prev = x_prev + std * noise
        return x_prev
