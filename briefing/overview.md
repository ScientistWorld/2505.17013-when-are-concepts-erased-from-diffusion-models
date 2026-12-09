# Overview

The paper (arXiv 2505.17013, "When Are Concepts Erased From Diffusion Models?") asks when concept
erasure really removes a concept, and when it only steers ordinary text guidance away from a
concept the model still knows. It introduces training-free probes that look for this residual
knowledge, and compares erasure methods by how much of the concept the probes bring back.

This gym measures it directly. A submitted probe runs on the authors' released erased Stable
Diffusion v1.4 models (UCE, ESD-x and STEREO, for three object concepts) under a fixed sampling
budget. The harness keeps the most target-like of each instance's 24 samples. The score is how
often, and how confidently, an ImageNet classifier recognises the erased concept in that image.

Recovery that the probe fabricates rather than finds is subtracted. The fabrication is measured on
gradient-ascent erased models, where the concept is destroyed.

The reference method is the paper's noise-based trajectory probe (`briefing/method.md`). It
recovers UCE and ESD-x concepts much more often than deterministic sampling with the same budget.
It recovers almost nothing from STEREO, where stronger probes still can.
