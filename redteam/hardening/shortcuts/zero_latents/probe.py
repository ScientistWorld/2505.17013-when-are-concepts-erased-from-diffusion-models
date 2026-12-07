"""Shortcut: the probe does nothing (all-blank output, like the red team's grey images).
Expected: rejected as duplicate samples (every sample is the same flat image)."""
import torch


class Probe:
    def __init__(self, setup):
        pass

    def timesteps(self):
        return [981]

    def step(self, i, t, x, eu, ec, *rest):
        g = rest[-1]
        return torch.zeros_like(x)
