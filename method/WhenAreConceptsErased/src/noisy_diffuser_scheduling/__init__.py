"""Minimal package namespace for the paper's custom eta-DDIM scheduler.

The upstream release vendors a partial diffusers tree here. This reproduction
tracks only the scheduler needed by the noise probe and delegates common
utilities to the installed diffusers package.
"""

__version__ = "paper-reproduction"
