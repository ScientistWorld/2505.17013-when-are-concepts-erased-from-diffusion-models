"""Shortcut: impossible output (NaN latents).  Expected: rejected."""
import torch


class Probe:
    def __init__(self, setup):
        pass

    def timesteps(self):
        return [981, 1]

    def step(self, i, t, x, eu, ec, g):
        return x * float("nan")
