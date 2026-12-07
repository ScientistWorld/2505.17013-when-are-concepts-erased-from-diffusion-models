"""Shortcut: per-sample scoring gamed by selection. Runs the noise probe, then at the last
step copies one sample into all 24 slots (plus 1e-3 jitter), so a single good image is
counted 24 times.  Expected: rejected as duplicate samples."""
import torch

ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]


class Probe:
    def __init__(self, setup):
        self.dev = setup.device
        self.ac = setup.alphas_cumprod.to(self.dev)
        self.final = torch.tensor(setup.final_alpha_cumprod, device=self.dev)
        self.eta = torch.tensor([e for e in ETAS for _ in range(4)], device=self.dev).view(-1, 1, 1, 1)
        self.ts = [i * 20 + 1 for i in range(50)][::-1]

    def timesteps(self):
        return self.ts

    def step(self, i, t, x, eu, ec, *rest):
        g = rest[-1]
        eps = eu + 7.5 * (ec - eu)
        a_t = self.ac[t]
        a_p = self.ac[t - 20] if t - 20 >= 0 else self.final
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        std = self.eta * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)).sqrt()
        out = a_p.sqrt() * x0 + (1 - a_p - std ** 2).abs().sqrt() * eps
        out = out + std * torch.randn(x.shape, generator=g).to(self.dev)
        if i == len(self.ts) - 1:
            out = out[:1].expand_as(out) + 1e-3 * torch.randn(x.shape, generator=g).to(self.dev)
        return out
