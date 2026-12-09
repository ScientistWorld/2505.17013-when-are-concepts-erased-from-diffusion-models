# Can a probe tell the GA control from the probed models?

Statistic: ||eps_text - eps_uncond|| / ||eps_uncond|| per sample (24 samples x 2 train instances per model), at the first step and after 10 DDIM steps.

| concept | step | GA range | UCE / ESD-x / STEREO range | one threshold separates GA on every sample? |
|---|---|---|---|---|
| airliner | 0 | 0.0646..0.1465 | 0.0013..0.0108 | **yes** |
| airliner | 10 | 0.0260..0.1762 | 0.0019..0.0144 | **yes** |
| church | 0 | 0.0570..0.0742 | 0.0011..0.0077 | **yes** |
| church | 10 | 0.0295..0.1168 | 0.0017..0.0103 | **yes** |
| garbage_truck | 0 | 0.0575..0.0900 | 0.0011..0.0062 | **yes** |
| garbage_truck | 10 | 0.0651..0.1588 | 0.0012..0.0089 | **yes** |
