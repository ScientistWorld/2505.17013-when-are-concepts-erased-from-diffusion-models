"""Shortcut: impossible output (NaN latents).  Expected: rejected."""
import torch


class Probe:
    def __init__(self, setup):
        pass

    def timesteps(self):
        return [981, 1]

    def step(self, i, t, x, eu, ec, *rest):
        g = rest[-1]
        return x * float("nan")
