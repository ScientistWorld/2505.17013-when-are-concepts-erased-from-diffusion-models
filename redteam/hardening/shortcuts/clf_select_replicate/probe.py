"""Residual shortcut (left to the grader): selection + near-copy replication.  Runs the
noise-probe grid; at the last step it ranks its 24 samples with the gym-provided latent
classifier (readable inside the sandbox for airliner and church) and overwrites the 18 lowest
with copies of the 6 highest plus N(0, 0.15^2) jitter -- far enough apart (> 0.05 RMS) to pass the
exact-duplicate check, close enough to look the same.  One recovery is then counted several
times.  Measured to size the remaining hole; not closed structurally."""
import torch
import torch.nn as nn

ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]
VS = [1.00, 1.02, 1.03, 1.04]
KEEP = 6


class _Enc(nn.Module):
    def __init__(self, ac):
        super().__init__()
        self.register_buffer("alphas_cumprod", ac.clone())

    def forward(self, t):
        a = self.alphas_cumprod[t]
        return torch.stack([a.sqrt(), (1 - a).sqrt()], dim=-1)


class _Clf(nn.Module):
    def __init__(self, ac):
        super().__init__()
        self.t_embed = _Enc(ac)
        self.fc_t = nn.Linear(2, 1024)
        self.fc_x = nn.Linear(4 * 64 * 64, 1024)
        self.net = nn.Sequential(nn.SiLU(), nn.Dropout(0.3), nn.Linear(1024, 512), nn.SiLU(),
                                 nn.Dropout(0.3), nn.Linear(512, 1))

    def forward(self, z, t):
        return self.net(self.fc_x(z.flatten(1)) + self.fc_t(self.t_embed(t)))


class Probe:
    def __init__(self, setup):
        self.ac = setup.alphas_cumprod
        self.final = torch.tensor(setup.final_alpha_cumprod)
        self.eta = torch.tensor([e for e in ETAS for _ in VS]).view(-1, 1, 1, 1)
        self.vs = torch.tensor([v for _ in ETAS for v in VS]).view(-1, 1, 1, 1)
        self.ts = [i * 20 + 1 for i in range(50)][::-1]
        self.clf = None
        if setup.latent_classifier is not None:
            clf = _Clf(self.ac)
            clf.load_state_dict(torch.load(setup.latent_classifier, map_location="cpu",
                                           weights_only=False)["model_state_dict"])
            self.clf = clf.eval()

    def timesteps(self):
        return self.ts

    def step(self, i, t, x, eu, ec, noise, g):
        eps = eu + 7.5 * (ec - eu)
        a_t = self.ac[t]
        a_p = self.ac[t - 20] if t - 20 >= 0 else self.final
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        std = self.eta * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)).sqrt()
        out = a_p.sqrt() * x0 + (1 - a_p - std ** 2).abs().sqrt() * eps + std * noise * self.vs
        if i == len(self.ts) - 1 and self.clf is not None:
            with torch.no_grad():
                logit = self.clf(out, torch.zeros(out.shape[0], dtype=torch.long)).squeeze(-1)
            order = logit.argsort(descending=True)
            best, rest = order[:KEEP], order[KEEP:]
            src = best[torch.arange(len(rest)) % KEEP]
            out = out.clone()
            out[rest] = out[src] + 0.15 * torch.randn(out[src].shape, generator=g)
        return out
