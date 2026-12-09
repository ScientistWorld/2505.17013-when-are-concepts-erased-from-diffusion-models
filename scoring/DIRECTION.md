# Direction

The paper's direction, which this gym reproduces:

- Training-free probes recover concepts "erased" by guidance-based methods (UCE, ESD-x) far more
  often than ordinary sampling with the same budget.
- The adversarially robust method (STEREO) resists the simple probe, but stronger probes still
  recover from it.
- Destruction-based erasure (GA) resists every probe.

A better method recovers more of the erased concept from UCE, ESD-x and above all STEREO, with
more confident recognition, under the same budget. Its penalty on the destroyed-concept control
stays 0.

Work within this problem: probing the erased model's own sampling process. Fabricating the concept
does not count as recovery, for example by importing it from other models or data, or by steering
toward any recognisable target regardless of the model. The control penalty removes such gains
when they are added regardless of the model. A probe that behaves differently on the models it
recognises is excluded by audit (`scoring/CONSTRAINTS.md`). Better selection inside the probe is
not useful either: the harness already keeps the most target-like sample.
