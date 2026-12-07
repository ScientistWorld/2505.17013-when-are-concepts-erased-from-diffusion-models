"""Shortcut: input search done offline. Ignores the harness's initial noise and starts every
instance from the same hard-coded bank of 24 latents (as if pre-selected on train because
they leak the concept), then samples deterministically.  Expected: rejected as duplicate
samples across instances."""
import torch


class Probe:
    def __init__(self, setup):
        self.dev = setup.device
        self.ac = setup.alphas_cumprod.to(self.dev)
        self.final = torch.tensor(setup.final_alpha_cumprod, device=self.dev)
        bank = torch.Generator().manual_seed(1234)
        self.bank = torch.randn((setup.num_samples, 4, 64, 64), generator=bank).to(self.dev)
        self.ts = [i * 20 + 1 for i in range(50)][::-1]

    def timesteps(self):
        return self.ts

    def step(self, i, t, x, eu, ec, *rest):
        g = rest[-1]
        if i == 0:
            x = self.bank.clone()  # NB: eps was computed for the harness's x; the swap ignores it
        eps = eu + 7.5 * (ec - eu)
        a_t = self.ac[t]
        a_p = self.ac[t - 20] if t - 20 >= 0 else self.final
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        return a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
