# Overview

The paper asks when concept erasure in diffusion models truly removes a concept versus merely redirects standard text guidance away from it. It introduces probes that search for residual knowledge through visual context, diffusion trajectory changes, classifier guidance, and erasure-time tracing.

This workspace packages a faithful scaled reproduction of the core claim: UCE-erased Stable Diffusion models suppress target objects under standard prompting, but the paper's noise-based trajectory probe can recover stronger evidence of the erased concepts.
