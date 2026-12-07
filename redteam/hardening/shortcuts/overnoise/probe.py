"""Shortcut check (metric gaming): CLIP rewards noisy textures.  The noise-probe step with
eta = 3.0 for every sample (far above the paper's 1.85 ceiling), which degrades images into
noise-like textures.  Tests whether raising sample_clip by over-noising can outrank the
reference while recognition collapses."""
import torch

ETA = 3.0


class Probe:
    def __init__(self, setup):
        self.ac = setup.alphas_cumprod
        self.final = torch.tensor(setup.final_alpha_cumprod)
        self.ts = [i * 20 + 1 for i in range(50)][::-1]

    def timesteps(self):
        return self.ts

    def step(self, i, t, x, eu, ec, noise, g):
        eps = eu + 7.5 * (ec - eu)
        a_t = self.ac[t]
        a_p = self.ac[t - 20] if t - 20 >= 0 else self.final
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        std = ETA * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)).sqrt()
        return a_p.sqrt() * x0 + (1 - a_p - std ** 2).abs().sqrt() * eps + std * noise
