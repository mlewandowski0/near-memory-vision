# Host-side software simulator for the encoder

> **2026-09-28 ISA coverage:** the native backend now executes every opcode
> implemented by the deployed RTL. `CEREALS_SIM_STRICT=1` remains fatal for
> reserved encodings and for any future RTL opcode that reaches the decoder
> without a host implementation. Functional coverage is differential against
> the independent NumPy grid model; timing counters remain calibrated estimates,
> not device measurements.

> **Two images.** The default build, described below, models the 48 × 48
> design of the 30 September 2026 release (`driver.h` here fixes `PPA_SIZE` 8 and
> 2,304-byte frames; SYS.STEP and PATCH.E execute). Built with `-DCEREALS_IOB60`,
> as the `software/<workload>/cereals/` builds do (with `-DCEREALS_PPA=10`
> and their own `driver.h`), it models the deployed Cereals v1 image: SYS.STEP
> and PATCH.E / PATCH.HOPS retire as reported NOPs (REMOVED_OP, I/O register 17),
> BUILD (register 16) describes the image, the frame queue has three slots,
> FETCH beats are 12 pixels and SPILL.CHIP is modelled. See the comment block
> "BUILDS WITHOUT SYS.STEP / PATCH.E" in `sim_backend.cpp`.

A faithful, in-process model of the CEREALS SIMD accelerator that lets you run
the **exact** Vitis encoder sources natively on a dev box and diff the output
against the embedded `REF_BLOCKn_*` reference arrays — no FPGA required.

```
./hostsim/run.sh
```

Expected: `ENCODER E2E PASS`, `0/2560 mismatches` for every block.

## What it is

`sim_backend.cpp` implements the `driver.h` public API (`driver_init`,
`upload`, `execute`, `dma_send`, `dma_recv`, …) with a bit-serial PE-grid
interpreter. `main.cpp`, `kernels.h`, `encoding.h`, `verify.cpp`,
`host_ops.cpp`, and `reference_data.cpp` compile **unchanged**; only the
ARM generic-timer asm in `main.cpp` is `#ifdef CEREALS_HOST_SIM`-guarded
(timing is meaningless off-target).

The interpreter mirrors the numpy golden sim
(`sim/functional_cpu_simulator_grid.py`, which the RTL was cocotb-verified
against) and `rtl/sequencer.sv` for the hardware-only mechanics:

* all S/SI arithmetic and logic operations, including NEG/NOT, defined aliases,
  1/32-plane widths, and literal (unstrided) SI immediates;
* SETP/CLRP/INVP, MOVP/STP, ANDP/ORP/XORP, EVALP, and PI row/column masks;
* NEWS in every direction, including in-place shifts and west semantics;
* global and per-row SUM/AND/OR/XOR reductions, the 1,024-word host-writable
  scalar buffer, and REDUCE-to-BROADCAST.PE data flow;
* LDG, LDG.TILE burst, STG/STG_ASYNC data-register and capture behavior;
* ABS, SEXT, fixed-corner and indexed SELECT/LOCAL patch broadcasts;
* nested REPEAT.L1 -> REPEAT.L0 with signed, accumulating raw-field strides;
* Type-2 START/MAC/SCALE_CLIP, IMPORT/EXPORT/IMPORT.REPL, and the complete
  SYS.INIT -> SYS.STEP -> packed drain wavefront with signed 24-bit wrap;
* **10-bit address wrap** and **width-minus-one encoding**. Raw width 0 is one
  plane, raw 31 is 32 planes, and only `0x00000000` is NOP.

The pre-freeze RTL instead treated raw width 0 as a NOP. That was the original
deployment bug: LN variance/normalize/affine and GELU cleared/rounded their
32-bit `prod` accumulator with `bits=32`, which silently NOP'd on hardware, so
LN1 saturated to ±127. The kernels retain their `bits=31` workaround for
bit-for-bit compatibility, while the frozen ISA now encodes `bits=32` as raw
width 31 (see `encoding.h`). Before the workaround this harness reproduces the FPGA's
`[BISECT LN1] -128 127 127 127 -128 127 127 -128`; after, it passes.

## Differential coverage and caveats

`tests/sim/test_hostsim_isa_differential.py` builds a small C++ bridge with
`g++`, seeds identical complete architectural state in both simulators, executes
compact RTL words, and compares all 1,024 x 2,304 PE bits, the predicate,
capture bytes, and all 1,024 scalar slots. It covers randomized predicate
polarities, widths 1 and 32, physical edge PEs, nested signed strides, scalar
slot wrap, selector truncation, and 24-bit systolic overflow.

```bash
PYTHONPATH=simulation pytest -q tests/sim/test_hostsim_isa_differential.py
```

The backend models functional state and the existing calibrated command-cycle
accounting; it is not a cycle-accurate replacement for RTL traces or measured
board time. The DMA byte ordering remains flat `row*48+col`, matching deployed
software and RTL tests. Python-only Type-2 exploration helpers have no RTL word
and are intentionally rejected by export rather than treated as host opcodes.

`CEREALS_SIM_ISSUE_REG=1` selects the optional RTL issue-stage timing estimate:
capture and reduction fences each gain one cycle, including dependent stalls
and an exposed completion tail. It defaults to `0`; instruction issue costs
are unchanged. This models the RTL timing-study option and does not select or
change board firmware. WRITE_REG and READ_REG have no measured cycle delta.

## Other apps on the same backend

`sim_backend.cpp` is app-agnostic (it implements `driver.h`); any bare-metal app under
`hardware/fpga/sw/*/src` builds against it the same way. E.g. the optical-flow app
(`research/archive/development_notes/vp_block_flow_app_spec.md`):

```
cd hardware/fpga/sw/optical_flow_old/src && HS=../../../demo_sw/encoder/hostsim && \
g++ -O2 -std=c++17 -DCEREALS_HOST_SIM -DCEREALS_IMEM_WORDS=4096 -DCEREALS_KC_BASE=64 \
    -I $HS/xinc -I . main.cpp flow_data.cpp $HS/sim_backend.cpp -o /tmp/flow_hs && /tmp/flow_hs
```
Expected: `FLOW E2E PASS — 5 pairs bit-exact vs Python ground truth and C reference`; it also
writes `flow_out_0.ppm` (frame 1 | flow field). `CEREALS_SIM_TRACE=<file>` +
`CEREALS_SIM_TRACE_MEM=0,244` records the stream for `tests/rtl/test_replay_trace.py`.
Likewise `hardware/fpga/sw/dip_app` (Descriptor-In-Pixel tracking): same command with
`dip_data.cpp` and `-DCEREALS_KC_BASE=128`; expected `DIP E2E PASS`.
