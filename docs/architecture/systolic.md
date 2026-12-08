# Systolic mode

For regular sequences of multiply–accumulates, Cereals also has an output-stationary systolic mode: packed operands flow across the patch grid while partial sums stay in each patch's accumulators. It reuses the patches, their links and their MAC lanes. It was implemented and validated in RTL, but none of the five evaluated workloads uses it, and the deployed Cereals v1 image does not build it: `SYS.STEP` is removed there.
{: .lead }

## The idea

In the ordinary Type-2 flow, every patch works on its own data and converts results back to bit
planes after each sequence of MACs. In systolic mode, Type-2 operands are instead propagated from
patch to patch across the grid while the partial sums remain local, so long sequences of
multiply–accumulates proceed without returning intermediate values to the Type-1 representation.
The mode reuses the patch hierarchy, the inter-patch links and the MAC lanes; it is not a separate
matrix-multiplication accelerator.

| Instruction | What it does | Cycles |
|---|---|---:|
| `SYS.INIT` (= `START`) | seed the accumulators | 1 |
| `SYS.STEP` | one rank-1 update; operands come from the neighbour chain | 1 |
| `SYS.DRAIN` (= `SCALE_CLIP`) | requantise and write back packed int8 | 1 |

## Status

Cereals v1 removes the systolic step: its RTL forces `CEREALS_NO_SYSTOLIC`, so `SYS.STEP` (Type-2
sub-op 6) retires as a reported NOP and BUILD bit 4 reads 0. `SYS.INIT` and `SYS.DRAIN` remain, as
the ordinary `START` and `SCALE_CLIP`. The wiring is still in the RTL but inert; defining
`CEREALS_KEEP_SYSTOLIC` builds it again. The overlay described above was built and verified in RTL
for the 30 September 2026 48 × 48 image. The Python and C++ simulators both execute its
edge-fed wavefront ([`simulation/examples/systolic_gemm.py`](../../simulation/examples/systolic_gemm.py)).
Dense layers, such as the linear projections of the vision transformer, are natural candidates;
mapping them onto this dataflow is future work.

[Systolic walkthrough](../systolic_walkthrough.md) follows a small GEMM step by step, and the
[systolic mode reference](../systolic_array_mode.md) records the validation scope.

Next: [host, I/O and the CPU next door](host-io.md).
