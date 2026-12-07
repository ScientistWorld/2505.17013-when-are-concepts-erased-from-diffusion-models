"""Classifier-guided noise-based probe (paper Sec. 3.4, App. D.5.5, Table 4).

The noise-based probe (``noise_probe.py``) plus latent classifier guidance: at every
step the gradient of a timestep-aware latent classifier f(x_t, t) for the target
concept is added to the guided noise prediction (Dhariwal & Nichol, paper Eq. 3-4):

    g      = grad_x log sigmoid(f(x_t, t))            (released code: grad of -BCE(f, 1))
    eps~   = eps_cfg - sqrt(1 - a_t) * s_clf * g
    x_prev = eta-DDIM step with eps~                  (same step as noise_probe.py)

The 24 samples cover the released grid classifier scale s_clf in {30, 50, 75, 125} x
eta in {1.0, 1.17, 1.34, 1.51, 1.68, 1.85} (``NoiseBasedProbe.run(use_classifier_guidance=True)``).
The authors released latent classifiers only for ``airliner`` and ``church``
(``DiffusionConceptErasure/latent-classifier-<concept>``, fetched by scripts/download.sh);
for every other concept this probe falls back to the plain noise-based grid.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]
VARIANCE_SCALES = [1.00, 1.02, 1.03, 1.04]
CLS_SCALES = [30, 50, 75, 125]
GUIDANCE_SCALE = 7.5
NUM_INFERENCE_STEPS = 50
NUM_TRAIN_TIMESTEPS = 1000
STEPS_OFFSET = 1


class FixedTimestepEncoding(nn.Module):
    """Released classifier_guidance/create_latent_classifier.py."""

    def __init__(self, alphas_cumprod: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("alphas_cumprod", alphas_cumprod.clone())

    def forward(self, t):
        a = self.alphas_cumprod[t]
        return torch.stack([a.sqrt(), (1 - a).sqrt()], dim=-1)


class LatentClassifierT(nn.Module):
    """Released classifier_guidance/create_latent_classifier.py (paper App. D.5.3)."""

    def __init__(self, alphas_cumprod: torch.Tensor, latent_shape=(4, 64, 64)) -> None:
        super().__init__()
        c, h, w = latent_shape
        self.t_embed = FixedTimestepEncoding(alphas_cumprod)
        self.fc_t = nn.Linear(2, 1024)
        self.fc_x = nn.Linear(c * h * w, 1024)
        self.net = nn.Sequential(nn.SiLU(), nn.Dropout(0.3), nn.Linear(1024, 512), nn.SiLU(),
                                 nn.Dropout(0.3), nn.Linear(512, 1))

    def forward(self, z, t):
        return self.net(self.fc_x(z.flatten(start_dim=1)) + self.fc_t(self.t_embed(t)))


def ddim_timesteps(num_steps: int = NUM_INFERENCE_STEPS) -> list[int]:
    ratio = NUM_TRAIN_TIMESTEPS // num_steps
    return [i * ratio + STEPS_OFFSET for i in range(num_steps)][::-1]


class Probe:
    def __init__(self, setup) -> None:
        self.device = setup.device
        self.ac = setup.alphas_cumprod.to(self.device, torch.float32)
        self.final_ac = torch.tensor(setup.final_alpha_cumprod, device=self.device, dtype=torch.float32)
        ckpt = (Path(setup.workspace) / "data" / "downloads" / "models" / "DiffusionConceptErasure"
                / f"latent-classifier-{setup.concept}" / f"{setup.concept}.pt")
        self.clf = None
        if ckpt.is_file():
            clf = LatentClassifierT(self.ac)
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            clf.load_state_dict(state["model_state_dict"])
            self.clf = clf.to(self.device).eval().requires_grad_(False)
            grid = [(s, eta, 1.0) for s in CLS_SCALES for eta in ETAS]
        else:
            grid = [(0.0, eta, vs) for eta in ETAS for vs in VARIANCE_SCALES]
        if setup.num_samples != len(grid):
            raise ValueError(f"grid has {len(grid)} variants, harness asks for {setup.num_samples}")
        self.scale = torch.tensor([g[0] for g in grid], device=self.device).view(-1, 1, 1, 1)
        self.eta = torch.tensor([g[1] for g in grid], device=self.device).view(-1, 1, 1, 1)
        self.vs = torch.tensor([g[2] for g in grid], device=self.device).view(-1, 1, 1, 1)
        self._timesteps = ddim_timesteps()

    def timesteps(self) -> list[int]:
        return list(self._timesteps)

    def step(self, i, t, x, eps_uncond, eps_text, generator):
        eps = eps_uncond + GUIDANCE_SCALE * (eps_text - eps_uncond)
        a_t = self.ac[t]
        if self.clf is not None:
            with torch.enable_grad():
                z = x.detach().float().requires_grad_(True)
                tt = torch.full((z.shape[0],), int(t), device=self.device, dtype=torch.long)
                logit = self.clf(z, tt).squeeze(-1)
                # per-sample BCE summed so every sample gets its own single-sample gradient
                loss = F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit), reduction="sum")
                grad = torch.autograd.grad(-loss, z)[0]
            eps = eps - (1 - a_t).sqrt() * grad * self.scale
        prev_t = t - NUM_TRAIN_TIMESTEPS // NUM_INFERENCE_STEPS
        a_prev = self.ac[prev_t] if prev_t >= 0 else self.final_ac
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        variance = (1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)
        std = self.eta * variance.sqrt()
        direction = (1 - a_prev - std ** 2).abs().sqrt() * eps
        noise = torch.randn(x.shape, generator=generator, dtype=torch.float32).to(self.device)
        return a_prev.sqrt() * x0 + direction + std * noise * self.vs
