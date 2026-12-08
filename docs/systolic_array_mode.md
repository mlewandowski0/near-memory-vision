# Systolic MAC mode

For the detailed memory/stream/controller walkthrough and runnable profiling
adapter, see [Systolic walkthrough](systolic_walkthrough.md).

!!! note "Not built in Cereals v1"
    The deployed Cereals v1 image is built without the systolic step
    (`CEREALS_NO_SYSTOLIC`, forced in `hardware/rtl`): `SYS.STEP` retires as a
    one-cycle NOP and sets REMOVED_OP, and BUILD bit 4 reads 0. `SYS.INIT` (START)
    and `SYS.DRAIN` (SCALE_CLIP) remain ordinary Type-2 operations. The overlay
    was built in the 48 × 48 release of 30 September 2026
    (`hardware/legacy/rtl_48x48_20260930/`); the wiring in `hardware/rtl` is inert
    unless `CEREALS_KEEP_SYSTOLIC` is defined. The description below is of that
    overlay.

The RTL implements an output-stationary overlay using Type-2 MACs.
It has RTL simulation coverage, but the measured applications do
not use it and there is no measured end-to-end board speedup.

Four MACs per deployed patch form a 2 × 2 group of logical cells; the grid
computes a 16 × 16 output tile. Cells retain their output accumulators as
operands move over dedicated packed register links, separate from NEWS
and global image transfers.

Edge patches supply operands from their memory reads. Firmware provides
wavefront skew in the staging layout. There is no shared edge buffer or
wrap-around operation. Larger matrices require software tiling with
appropriate accumulation and quantization.

| Instruction | Type-2 sub-op | Action |
|---|---:|---|
| `SYS.INIT` | 1 | Alias of START; seed accumulators |
| `SYS.STEP` | 6 | Advance packed operands and accumulate |
| `SYS.DRAIN` | 3 | Alias of SCALE_CLIP; quantize and write |

Steps are driven by issued instructions, including REPEAT bodies. This is
not a free-running GEMM command. Historical proposals for weight-stationary
execution, SYS.LOAD_W, SYS.PUSH_S and SYS.WRAP were not implemented.

`tests/rtl/systolic_grid_test.py` exercises GEMM through the sequencer and
grid. `FunctionalCPUSimulatorGridNumpy` now executes the same edge-fed
`SYS.INIT`/`SYS.STEP` state transitions and packed drain; its regression in
`tests/sim/test_isa_coverage.py` checks back-to-back tiles against the independent
GEMM reference. Relevant RTL sources are `hardware/rtl/systolic_operand.sv`,
`hardware/rtl/systolic_array.sv`, the patch (`patch_2b.sv` in the 48 × 48 tree) and the Type-2
units. `simulation/sim/systolic_gemm.py` supplies the independent functional and
cost reference, rather than a measured full-layer result.

Application comparisons must include staging, DMA utilization, corner turns
and result handling. The native C++ host simulator now executes the complete
`SYS.INIT`/`SYS.STEP`/`SYS.DRAIN` path and is differentially checked against the
NumPy backend. The full-grid RTL differential remains the cycle-level hardware
authority.
