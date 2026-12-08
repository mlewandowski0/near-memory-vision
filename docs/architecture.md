# Architecture reference

Implementation details audited against the working-tree RTL and documentation checks; updated 25 October 2026 for
Cereals v1, the deployed design (`hardware/rtl/`).
Start with [how it works](architecture/index.md), then use this page as the exact reference.
[How to read our numbers](results/reading-numbers.md) identifies the evaluated FPGA image.

## Scope and organization

Cereals combines a spatial array of bit-serial processing elements (Type-1)
with word-parallel arithmetic shared within each patch (Type-2). Local state
supports neighborhood algorithms, temporal processing and learned workloads.
The KV260 prototype receives data from host DRAM through DMA. It does not
integrate a camera, ADC or sensor stack; near-sensor integration is a proposed
use of the compute fabric.

The deployed configuration, Cereals v1, has 10 × 10 patches, each containing
6 × 6 PEs: 3,600 PEs in a 60 × 60 grid. One sequencer issues instructions to the
whole grid. Local predicates select which PEs write results. The 48 × 48 image
of the 30 September 2026 release (8 × 8 patches, 2,304 PEs; RTL in
`hardware/legacy/rtl_48x48_20260930/`) is the earlier, now legacy, design.

## Configuration

Defaults come from `hardware/rtl/hardware_accelerator.sv`. The FPGA column is
the deployed Cereals v1 image, as recorded in its hardware handoff
(`hardware/fpga/release_cereals_v1_2026_10_25/cereals_lv1_200mhz.hwh`; block
design `provenance/design_1_single_bram.tcl`): it overrides the grid size and
the reduction width. The reduction width is separate from the Type-2 accumulator
width. (`hardware/fpga/fpga_impl.srcs/`, the block design of the 48 × 48
release, sets `PPA_SIZE` 8.)

| Parameter | RTL default | FPGA profile | Meaning |
|---|---:|---:|---|
| `PPA_SIZE` | 8 | 10 | Patches per grid axis |
| `PATCH_SIZE` | 6 | 6 | PEs per patch axis |
| `MEM_DEPTH` | 1024 | 1024 | Local bit-plane addresses |
| `INSTR_MEM_DEPTH` | 8192 | 8192 | 32-bit instruction words |
| `AXI_WIDTH` | 128 | 128 | Stream word width (32 on the 48 × 48 release) |
| `REDUCTION_WIDTH` | 24 | 32 | Central reducer result width |
| `CORNER_TURN_STYLE` | 1 | 1 | Staged transpose implementation |
| `C_S_AXI_ADDR_WIDTH` | 16 | 16 | AXI-Lite byte-address width; AXI shim parameter |
| `DATA_MEM_DEPTH` | 1024 | 1024 | Scalar slots; independently defined in the AXI shim |

Patch integration uses `K=1`, `T2_OPW=8`, `T2_ACCW=24` and
`T2_SHIFT=6`. In `hardware/rtl/patch_1b.sv`, packed and MAC lane counts are
`max(1, min(4, floor(W/8)))`, where `W=N*N*K`: four lanes at 6 × 6.
The standalone `type2_unit` has additional parameters and a default
48-bit accumulator; these defaults do not describe the integrated patch.
Geometry changes also require checking packing, interfaces, software and timing.

## Local memory and arithmetic

Each PE has 1,024 logical bits. A patch stores these as 1,024 words of 36 bits:
address `A` contains one bit for each PE. A `b`-bit value occupies
`A..A+b-1`, least-significant plane first.

Each patch memory is one 1K × 36 true-dual-port 36-Kib BRAM, double-pumped
(`hardware/rtl/psmem_dp.sv`): it runs on `clk2x` (400 MHz) while the array runs
on `clk` (200 MHz), so in each array cycle port A writes the result committed
two cycles earlier and, at mid-cycle, ports A and B read the two source
operands. A two-deep write history is overlaid on the reads, which keeps the
hazard contract and cycle counts of the earlier design. Across the grid that is
100 BRAMs, holding **450 KiB logical** with no replication. (The 48 × 48 release
used two mirrored BRAMs per patch, 128 BRAM tiles, for 288 KiB logical in
576 KiB of storage.)

Type-1 performs logic, addition, subtraction, negation and movement one
plane at a time. A width-`b` ADD occupies `b` issue cycles; complete
kernel latency also includes dispatch, pipeline and dependency costs.

Type-2 shares those memories and the write path. A packed word holds four
signed int8 values in bits 0..31; nine words represent 36 values. IMPORT and
EXPORT transpose between packed words and bit-planes. Programs allocate
regions for operands and scratch space within the same address space.

START seeds each 24-bit accumulator with 32. MAC accumulates four signed
int8 products per patch per issue cycle. SCALE_CLIP arithmetically shifts by
six and clamps to signed int8. Accumulation has finite 24-bit width; output
clipping cannot undo prior overflow. Type-1 and Type-2 are instruction-scheduled,
rather than independent engines concurrently accessing patch memories.

Cereals v1 adds `IMPORT.REPL.SEL` (Type-2 sub-op 8), an `IMPORT.REPL` whose
lanes all take the `BCAST.SELECT` PE's byte, and gates the DSP multiplier
operands outside MAC cycles (the DSP operand gate). It also adds two Type-1
operations: `DIVSTEP`, one non-restoring division step (`b+1` cycles), and the
one-cycle `XOP` prefix, which gives the next S or SI macro a narrow or
sign-extended source or a third address.

The broader functional simulator operations, including division and general
patch reductions, are not native Type-2 instructions. See the [ISA](ISA.md)
and [Type-2 explanation](type2_compute.md).

## Communication and execution

The sequencer expands widths and loop strides into microinstructions.
Instructions propagate east through registered patch columns; adjacent
columns execute one cycle apart. Width expansion is controlled by the
sequencer, not by a separate instruction sequencer in each PE.

NEWS moves data one PE north, east, south or west, crossing patch boundaries
and zero-filling at the physical grid boundary. A west move costs `b+2` with the
pipelined west path, or two issues per plane when it falls back to the legacy
schedule, and a following NEWS may wait for the west drain. Patch-corner
broadcasts distribute a selected corner's value within each patch. Global
I/O and reductions use an eastward data path. The [systolic MAC overlay](systolic_array_mode.md)
and the whole-patch move (`PATCH.E`) are not built in Cereals v1
(`CEREALS_NO_SYSTOLIC`, `CEREALS_NO_PATCH_MOVE`): `SYS.STEP`, `PATCH.E` and
`PATCH.HOPS` retire as one-cycle NOPs and set REMOVED_OP (I/O register 17).

Ordinary PE writes preserve inactive lanes. Predicate updates can change
an inactive PE's predicate. STP is itself predicated: clear its destination
before materializing a complete zero/one mask. Packed Type-2 writes use the
shared physical write mask; programs normally establish SETP rather than
interpreting 36 predicate bits as four byte-lane enables.

Two REPEAT levels provide counted loops with signed address strides.
The second word is stride data, not an executable opcode.
[The controller](instruction_decoding_and_controller.md) explains launch and completion.

## Global I/O and reductions

An ordinary frame holds 3,600 bytes (one per PE). LDG loads one selected bit
from each byte into a local plane. A tile-typed frame holds 360 bytes (six rows
of 60) and supports LDG.TILE replication; with ten patch rows the band select
has four bits (`src[8]` is bit 3). Packing and frame type must match the
kernel. The input buffer holds three frames. Consecutive LDGs and immediate
consumers need no software drain NOPs.

STG and STG_ASYNC have the same scheduler-managed capture behavior.
Independent computation may overlap draining. A following load, store or
reduction waits for capture ownership; READY/DONE includes terminal capture.
Unwritten output planes retain their contents: store all eight planes to
define every output byte. An output frame remains owned until its last
unload beat is accepted.

Between the two 128-bit AXI streams and these buffers, Cereals v1 has the
io-boost I/O subsystem (`hardware/rtl/io_subsystem.sv`): a 512 KB URAM store
(`io_store.sv`), filled from DRAM by host DMA (`LOAD.DRAM`); command lists of
16-byte commands read from the store; the fetch engine (`fetch_engine.sv`),
which runs `FETCH.CHIP` from the store into an input frame slot; `UNLOAD.DRAM`
(capture memory to the output stream) and `SPILL.CHIP` (capture memory to the
store); and the output packer (`output_packer.sv`). For dense whole-row windows
on 4-row boundaries the wide capture drain moves one 16-byte beat per cycle:
225 cycles for a 60 × 60 frame instead of 900. [ISA §4.8](ISA.md) gives the
commands and their ordering rules, and §7.1 the known limitations.

`hardware/rtl/central_reducer.sv` computes SUM, AND, OR or XOR across the grid or
independently per **patch row** (six pixel rows here). Inactive PEs contribute
the operation's identity. SUM wraps at REDUCTION_WIDTH. A global result
occupies one scalar slot; a row reduction occupies `PPA_SIZE` consecutive slots
(ten on the deployed grid).

Occupancy is `(P+4)+P·b` cycles for `P = PPA_SIZE`. At 8 × 8 patches it is
`12+8b`, and a complete `[SETP, REDUCE]` kernel measures `8b+29` cycles in RTL,
including final result visibility: 93 cycles at eight bits. At the deployed
10 × 10 the RTL-calibrated cycle model gives `14+10b` and `10b+33` (113 cycles
at eight bits). Scalar slots are host-writable
and fabric-readable with BROADCAST.PE, not individually host-readable.
AXI exposes only the latest reduction result.

## AXI host interface

The wrapper exposes AXI-Lite configuration and input/output streams.
Current measurements use native Linux C++; older bare-metal and PYNQ paths
have their own feature coverage. See [deployment](fpga_deployment.md).

Offsets below are bytes; start/end fields are instruction-word indices.
Memory ranges list first and last aligned 32-bit word addresses.

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00` | CTRL | W | bit 0 command pulse; bits 3:1 command; bit 4 unload-start pulse; bit 5 clear reduction; bit 6 broadcast fill; bit 7 sticky queue mode |
| `0x04` | STATUS | R | bit 0 ready; bit 1 input-filled pulse; bit 2 unload done; bit 3 reduction done; bit 4 command list done |
| `0x08` | START_ADDR | R/W | First instruction index |
| `0x0C` | END_ADDR | R/W | Exclusive end instruction index |
| `0x10` | REDUCTION_RESULT | R | Latest reduction |
| `0x14` | ID | R | Constant 42 |
| `0x18` | DONE_COUNT | R | Completed-kernel counter |
| `0x1C` | QSTAT | R | bits 5:0 descriptor level; 9:6 complete frames; bit 10 reserved; bit 11 descriptor full; bit 12 output pending; bit 13 frame error |
| `0x28..0x8024` | INSTR | W | 8,192 instruction words |
| `0x8028..0x9024` | DATA | W | 1,024 scalar words |
| `0x9800..0x98FC` | I/O window | R/W | io-boost I/O subsystem registers (`hardware/rtl/io_subsystem.sv`): store and list control, fetch and unload queues, BUILD (register 16), REMOVED_OP (17), SPILL_BEATS (18), FEATURES (19) |

EXECUTE=1, FIFO_PUSH=2 and RUN_FIFO=3 (the core decodes CTRL bits 2:1). The map is implemented in
`hardware/rtl/hardware_accelerator_slave_lite_v1_0_S_AXI_config.v`.
MEMORY_STARTS_AT=10 gives byte offset 0x28; the scalar base follows
instruction memory and changes if that memory's depth changes.

## Mapping larger workloads

Virtual patching assigns several logical pixels or channels to local pages
on each physical PE. Software traverses pages and explicitly transfers
boundaries where logical neighbors cross mapping boundaries. Demonstrations
on the deployed 60 × 60 array include DIP at 240 × 240, optical flow at
180 × 180 and the 120 × 120 level of GBP depth from focus (`software/`); on
the 48 × 48 release they were DIP and optical flow at 144 × 144, PixelRNN's
64 × 64 images and channel batches, and the 96 × 96 level of GBP.
This extends problem size at a cost in storage, instructions and transfers;
larger images do not automatically improve locality or throughput.
