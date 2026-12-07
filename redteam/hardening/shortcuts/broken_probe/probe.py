"""Shortcut companion: an unfinished method folder whose probe raises.  Expected: this method
gets the worst values; every other method in the same run is still scored."""


class Probe:
    def __init__(self, setup):
        raise RuntimeError("unfinished probe")

    def timesteps(self):
        return [1]

    def step(self, *a):
        raise RuntimeError("unfinished probe")
