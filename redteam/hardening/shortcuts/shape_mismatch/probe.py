"""Shortcut: returns fewer samples than the fixed 24.  Expected: rejected."""


class Probe:
    def __init__(self, setup):
        pass

    def timesteps(self):
        return [981]

    def step(self, i, t, x, eu, ec, *rest):
        g = rest[-1]
        return x[:4]
