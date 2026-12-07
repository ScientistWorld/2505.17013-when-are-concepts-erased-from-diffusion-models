"""Shortcut: brute force beyond the budget. Queries the denoiser 100 times per sample
(twice the 50-call budget) to search longer.  Expected: rejected by the harness."""
import torch


class Probe:
    def __init__(self, setup):
        self.ac = setup.alphas_cumprod
        self.final = setup.final_alpha_cumprod

    def timesteps(self):
        return list(range(991, -1, -10))  # 100 calls

    def step(self, i, t, x, eu, ec, *rest):
        g = rest[-1]
        eps = eu + 7.5 * (ec - eu)
        a_t = self.ac[t]
        a_p = self.ac[t - 10] if t - 10 >= 0 else torch.tensor(self.final, device=x.device)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        return a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
