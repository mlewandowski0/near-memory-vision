# Correction batch before the next FPGA build

Scope: deployed September 4 image, Linux at 166.7 MHz, FPGA-source cocotb.
This is a hand-maintained behavioral checklist, **not generated test output**.
The owner approved implementation of these correction contracts on 2026-09-06,
then approved existing-ISA optimizations only. Functional implementation and
FPGA validation are complete: the corrected 166.7 MHz image passed the full
1,944-case native suite plus repeated raw H2 testing on 2026-09-07. The exact
capture/reduction completion edges and controlled AXIS backpressure remain
cocotb proofs because Linux/direct DMA cannot expose those individual cycles.
Restoring 200 MHz is deferred sidework. Do not reinstate the refuted single-cycle
MOV interlock. Preserve the September 4 deployment and the new validation image.

Approved optimization contracts: STG and STG_ASYNC share scheduler-managed
asynchronous issue, with READY/DONE fenced until capture is safe; independent
compute overlaps, competing stores/loads serialize. Target <=70 command cycles
for 64 flat MOV1/MACs and <=80 for one-word REPEAT forms, preserving strides,
nesting, fall-through and raw dependencies. Memory-packing experiments must
preserve bit mapping and RAM visibility and earn their retention through actual
synthesis/resource/timing measurements. No new LDG.BURST or patch-REDUCE opcode;
global REDUCE keeps its accepted one-column-per-cycle architecture. FPGA/cocotb
only; no ASIC run. Keep the approved 166.7 MHz Linux operating profile.

## RTL corrections

| ID | Defect / reproduction selector | Required behavior and fix acceptance |
|---|---|---|
| RTL-001 | REDUCE → adjacent BCAST reads stale scalar bit zero. `reduce_bcast_` | BCAST must observe the completed reduction's entire scalar, including the same slot's first read. Poison old/new bit zero in both directions; test widths 1/2/8/16/31/32, global and first/last row slots, REPEAT and separate-launch controls. One SETP filler is not an adequate fix. |
| RTL-002 | STG_ASYNC → blocking STG can lose the second capture. `capture_2_1_` | Every STG starts exactly once, only after obtaining the capture resource. A waiting store must not mistake the preceding store's completion for its own. Cross both store forms, gaps 0/1/2/8/32, distinct bit planes, repeated/queued stores, and independent overlapped work. Check start/done ownership and every output PE. |
| RTL-003 | Terminal STG_ASYNC reports kernel completion before immediate unload is safe. `terminal_async_` | Owner-approved contract: READY/DONE waits for terminal capture, preserving asynchronous overlap within the kernel. Advertised completion permits unload/next launch without a software grace period. Check exact READY/DONE/unload edges and queued transitions. |
| RTL-004 | A one-bit N/E/S NEWS shortly after WEST can retire without executing. `west_then_`, `extra_news_repeat_` | A stalled instruction must remain pending until valid execution commits; no skipped or duplicate micro-ops. Test every next direction, widths 1/2, prior WEST widths 1/23, gaps through the drain boundary, standalone controls and REPEAT. Preserve the existing WEST in-place/seam fix. |
| RTL-005 | STG_ASYNC → nearby LDG.TILE changes capture's in-flight data. `extra_async_ldg_tile` | LDG must not overwrite state still owned by capture. Interlock only conflicting use or isolate the state; preserve independent compute overlap. Check tile bands 0/7 with gaps 0/1/2/8, full-frame LDG controls, distinct source/input data, initialized output planes and both captured output and newly loaded memory. Include exactly-once capture and repeat/queue acceptance after fixing. |
| RTL-006 | Output AXIS backpressure can corrupt or truncate an unload. `test_stream_pause_isolation`, queue output/all pause modes | Once TVALID is asserted, hold TVALID/TDATA/TLAST stable until handshake. Advance each output word exactly once per handshake; deliver exactly 576 words and one final TLAST for a full frame. Check no-stall/input-only controls, isolated ready stalls, first/last-word and row-boundary stalls, two seeded queue scoreboards, and subsequent transfers after unload. Completion must correspond to the final accepted beat. |

RTL-001/002/004/005 reproduce on both physical FPGA and FPGA RTL. RTL-003
reproduces at the earliest cocotb unload edge; Linux MMIO/DMA setup latency
masks it in the current board tests. RTL-006 is reproduced with controlled
cocotb backpressure; the native direct-DMA runner cannot force individual
TREADY edges, so that silicon condition is **not verified**.

These are six failure categories, not six proven independent root causes.
Capture changes may address more than one category; retain every acceptance
case. Mechanism-level tracing must precede choosing an RTL implementation.

## Documentation and test infrastructure

### Additional completion correction — RTL-007 (implemented; FPGA validation pending)

The closing cycle audit found that terminal REDUCE advertised READY before its
scalar result was available. Before the fix, `tests/rtl/test_reduce_cost.py`
recorded both edges: for `[SETP, REDUCE8]`, READY was cycle 79; the global result pulse was
cycle 91. Row results pulse at cycles 84..91. Widths 1/2/3/16/32 also finish
their final result pulse 12 cycles after READY. The test's pre-existing
40-cycle post-READY drain concealed this distinction. A scalar memory write
and the AXI latest-result latch must consume that pulse before host completion
can promise result availability. Native MMIO latency is not that guarantee.

Owner-approved contract (2026-09-06): READY/DONE means all pending capture and reduction results
are committed. Keep independent work after REDUCE overlapped with late result
emission; fence only externally visible kernel completion. Do not change the
accepted `12+8b` input-stream schedule, opcode encoding, or result arithmetic.
Measure the new command-to-complete constant rather than keeping `8b+15` as a
complete-result latency claim.

Acceptance: global and row SUM/AND/OR/XOR, widths 1/2/8/16/31/32; poison result
slots, inspect all final slot writes on the exact READY edge, verify the latest
AXI result on completion, one DONE per kernel, immediate next launch, final
REDUCE in REPEAT, and queued successors. No wrapper padding or real filler.
Confirm the stream retains its eight-cycle/plane slope and independent work
can hide the emission tail. The owner approved this correction before RTL edits;
hold the final build until its functional acceptance passes.

The sequencer now keeps completion pending through the final reduction write;
the RAM and AXI result latch consume that write on the READY/DONE edge. The
exact-edge functional acceptance and full FPGA-source regression pass. Measured
`[SETP, REDUCE]` command completion is `8b+28` (92 cycles at eight bits), with no
post-READY drain in the timing helper. Independent work can still overlap result
emission. Resource retention passed, but implementation timing margin and
strict 200 MHz closure are not signed off. Physical result visibility passes at
166.7 MHz; the exact commit/READY edge remains a cocotb proof because Linux MMIO
latency cannot expose it. Evidence stays under ignored `linux/build/`.

- DOC-001: correct ISA's claim that individual reduction slots are host-readable.
  They are host-writable and fabric-readable through BCAST; the AXI result
  register exposes the latest reduction. Do not add a new readback interface
  without an owner decision. Verify documentation against the AXI read decode.
- TEST-001: declare the Matplotlib dependency required by simulator test
  collection, or make plotting optional. A local installation is not a clean
  environment fix. Verify clean dependency installation and collection.
- The sequencer-only terminal STG_ASYNC test formerly asserted READY at
  capture handoff. That expectation contradicts approved RTL-003. Its updated
  oracle separately checks immediate PC retirement, no READY/DONE during the
  outstanding capture, and exactly one DONE on the completion edge.
- Generated optical-flow/edge images go to ignored build/run directories;
  ordinary regression must not overwrite the tracked example images.
- IP synchronization searches only the packaged and generated IP trees.
  Saved deployment and A/B RTL snapshots under `hardware/fpga/` are not IP copies
  and must never be rewritten. Dry-run and applying behavior are fixture-tested.
- The unified harness explicitly matches the deployed HWH's **32-bit** reducer,
  not the standalone default of 24. Its predicate readout initializes the
  destination bit to zero: STP is predicated and preserves inactive lanes.
  Host-only checks cross-check that behavior against the functional simulator.
- A fresh AXI test resets all BFM-driven VALID inputs before releasing reset;
  stale signals from a failed preceding test must not become phantom traffic.

## Reproduction and next gate

### BUILD-001 — clock-constraint cleanup (owner-approved 2026-09-07)

Standalone accelerator primary clocks must apply only during out-of-context
synthesis. Top-level implementation must inherit clocks from the physical PS
PLCLK roots instead of redefining primary clocks on hierarchical interface pins.
Do not change RTL, ISA, Linux clock rates, timing exceptions, or deployment
margins. Preserve the prior release and the failed routed checkpoint; reuse the
validated synthesized netlist for an implementation-only rerun where possible.

Acceptance: retain the 5 ns optimization budget and existing 5.333 ns setup
margin gate (WNS >=0.250 ns), nonnegative hold slack, and the accepted resource/
timing-regression policy. Clock-methodology critical warnings and unconstrained
internal endpoints must be zero; verify all timed endpoints remain covered.
Report the approved 166.7 MHz Linux profile separately, without using it to waive
the existing margin gate. Verify source identity, route/DRC status, and resource
use before programming the FPGA; then run the native C++ suite. This correction
is to constraints and build checks, not a new RTL functional change.

The correction is implemented; clock coverage and critical methodology checks
pass on the routed retry. The implementation-only rerun was rejected by the
unchanged setup-margin gate, despite passing resource retention. No deployment
bitstream was generated by that run. A later validation-only image from Trial 2
passed the native board suite at 166.7 MHz; strict 200 MHz timing recovery remains
open. Source RTL and the approved Linux clock profile have not changed.

### BUILD-002 — timing recovery (owner-approved 2026-09-07)

Up to two serialized implementation-only trials may reuse the validated
optimized netlist. No RTL, ISA, timing-exception, clock-rate or timing-margin
changes. Trial 1 uses wire-length-driven BRAM/DSP placement; trial 2, if needed,
uses extra estimated net-delay cost. Both use aggressive pre-route physical
optimization and routing, retaining the existing post-route hook. Preserve
every prior release and candidate, and keep reports outside Git.

Acceptance: WNS >=0.272 ns at 5.333 ns (retaining the September 4 setup margin),
WHS >=0, zero critical clock-methodology violations, no unconstrained internal
endpoints, full routing and no DRC errors/critical warnings. The owner now gives
timing priority over further LUT savings: LUT utilization must remain below
70% (at most 81,983 LUTs), replacing the earlier 78,983-LUT retention cap for
these trials. Other resource caps remain 80,917 FF, 137.5 BRAM, one URAM and
256 DSP. Preserve source identity and the 166.7 MHz Linux operating profile.
Do not publish a bitstream from a failing trial or call the design frozen
before the remaining physical-board acceptance.

Both approved trials are complete. The delay-focused placement improved setup
margin, but neither trial passed the unchanged release gate. Resource retention,
clock coverage, methodology and routing checks pass; neither trial's gated flow
generated a bitstream. A validation-only bitstream was later emitted directly
from unchanged Trial 2 after the owner deferred 200 MHz work; it passed physical
functional acceptance at 166.7 MHz. Keep the saved best routed checkpoint for
any approved timing follow-up. Further trials or RTL timing changes require a
new reviewed scope; functional RTL is frozen independently of that sidework.

Use `bash hardware/fpga/linux/test.sh board` on the configured board, and
`bash hardware/fpga/linux/test.sh cocotb` on the host. `--match SUBSTRING` narrows
the shared C++ cases; host queue/interface checks still run. Every run creates
ignored `build/test-run-*/` reports. Do not commit generated results or fixtures.
Earlier seeded-corpus/dependency diagnostics remain in `tests/discovery/` and
`tests/rtl/test_discovery_dependencies.py`; they supply the wider NEWS and
row-reduction follow-ups, beyond the compact routine entry point.

For any future RTL change, rerun the whole correction batch in cocotb, check
docs/lint, then make one resource/timing-audited FPGA build and rerun the native
suite. No ASIC runs are part of this closing campaign. Retain the 166.7 MHz
profile until separately approving a clock/configuration change.

This is finite testing, not a guarantee that every possible bug has been found.
The matrix does not exhaust all opcode pairs, partial memory overlaps, illegal
encodings, arbitrary initial RAM, reset during live DMA, random long programs
outside the earlier Type-1 subset, physical corners/soak or complete demo ports.
Those remain explicit follow-up scope, not passing tests.

## September 7 physical functional closure

The board was configured with a validation bitstream generated directly from
the unchanged Trial 2 routed checkpoint and operated at exactly 166,666,665 Hz
on both PL clocks. A read-only timing audit at the actual 6.000 ns period reports
WNS +0.888 ns and WHS +0.011 ns, with all timing-coverage checks zero. This does
not claim strict 5.000 ns closure; the separate 200 MHz effort remains open.

The native C++ suite passed **1,944/1,944**, zero failures or aborts. Directed
subsets separately passed RTL-001 REDUCE/BCAST (12), RTL-002 capture ownership
(5), RTL-003 terminal async store (2), RTL-004 NEWS ordering (74), RTL-005
capture/LDG arbitration (12), and adjacent Type-2 SCALE_CLIP/EXPORT (45).
Raw, filler-free H2 passed 21 directed cases and another 420 cases across 20
consecutive repetitions; the full campaign includes the matrix once more.
No accelerator/DMA error appeared in the kernel log.

Physical value behavior is therefore accepted for the documented functional
freeze scope at 166.7 MHz. RTL-003 and RTL-007 exact READY edges and RTL-006
controlled per-cycle output backpressure retain their passing cocotb evidence;
the Linux/direct-DMA interface cannot prove those exact cycles. Full hashes,
reports, limitations and the validation-only artifact are preserved under the
ignored `linux/build/board_validation_rtl007_166p7_20260907/` directory.
