# Systolic mode: from host bytes to matrix outputs

> **Scope.** This walkthrough describes the 48 × 48 design of the 30 September 2026 release (8 × 8 patches,
> two mirrored BRAMs per patch, `hardware/legacy/rtl_48x48_20260930/`). The deployed Cereals v1 image does
> not build `SYS.STEP` (it retires as a reported NOP), so this mode does not run on it.

This is a source-level walkthrough and a runnable diagnostic baseline, not a
claim that systolic GEMM beats the production Type-2 applications. It uses the
existing ISA. No new FPGA feature is required. The study profile is explicitly
200 MHz with ISSUE_REG enabled; it does not change `deployed_kv260()` defaults.

## 1. Three coordinate systems, not one

| Coordinate system | Shape | What an element means |
|---|---|---|
| Physical PEs | 48×48 | One bit-serial PE / stream byte location |
| Patches | 8×8 | 36-bit scratch word, two read copies, four shared DSP MACs |
| Systolic output tile | 16×16 | One accumulated matrix output per DSP |

Patch (r,c) owns output rows 2r,2r+1 and columns 2c,2c+1. Its 36 logical PEs
are **not** 36 systolic MACs. Four DSPs compute a 2×2 outer-product update:

```
             B0             B1
 A0       P00 += A0*B0    P01 += A0*B1
 A1       P10 += A1*B0    P11 += A1*B1
```

Over K steps, P holds four dot products. A travels east and is reused in eight
patch columns; B travels south and is reused in eight patch rows. P stays in
the DSP registers. The operand links are separate from NEWS. Type-1, Type-2
and SYS share the instruction stream and never co-issue.

The integrated hardware is `hardware/rtl/systolic_operand.sv`, `patch_2b.sv`
and `small_unit_grid.sv`. `systolic_unit.sv` and `systolic_array.sv` are test
compositions, not another instantiated engine.

## 2. A scratch address selects 36 bits, not 36 bytes

Each patch has 1,024 logical words of 36 bits. Bit p belongs to local PE p,
where p=6*local_row+local_column. The two RAM copies contain identical data;
they supply two independently addressed reads, not double capacity.

In normal byte-per-PE layout, eight consecutive addresses hold the eight bits
of 36 different bytes. IMPORT transposes these into nine words of four bytes
each. SYS instead consumes only the low 16 bits of a word, as two signed bytes:

```
word[35:16]     word[15:8]     word[7:0]
 unused           A1             A0
```

Those two bytes span the bit positions that normally belong to 16 different
PEs. They are NOT the ordinary bytes of PE0 and PE1. This reinterpretation is
the source of much of the layout overhead.

SYS.DRAIN packs four result bytes into word[31:0], with C00 in bits[7:0],
C01 in [15:8], C10 in [23:16], C11 in [31:24]; the upper four bits are zero.

## 3. The complete transfer path

```mermaid
flowchart TD
  A[Host matrix A and B] --> P[CPU packing and wavefront padding]
  P --> D[AXI DMA: host bytes to input frame buffer]
  D --> L[LDG or LDG.TILE: input buffer to patch scratch]
  L --> E[West A edge and north B edge: two local RAM reads]
  E --> S[Packed neighbour registers: east A, south B]
  S --> M[Four shared DSP accumulators per patch]
  M --> Q[SYS.DRAIN: fixed quantization to packed scratch word]
  Q --> C[STG: scratch bits to capture frame]
  C --> O[AXI DMA: capture frame to host]
  O --> U[CPU unpacking to matrix C]
```

LDG/STG do not access host DRAM. They operate on separate accelerator-side
input/capture buffers. AXI DMA performs the host transfer. Timing only SYS.STEP
omits almost the entire path above.

The diagnostic adapter deliberately uses raw bit-plane packing at both
boundaries, rather than IMPORT/EXPORT. This is legal existing-ISA software,
not a direct scratchpad poke. CPU conversion remains an explicit untimed phase.
The generic NumPy Type-2 IMPORT/EXPORT path still uses abstract `type2_mem`;
it is not a reliable physical packed-memory bridge into SYS. The new adapter
avoids that model boundary and checks the same stream program against RTL.

### Eight scratch words in one input frame

For one patch, let W[t] be a desired 36-bit scratch word, t=0..7. Construct
stream byte p so its bit t is bit p of W[t]. Then LDG bit t writes W[t] to
scratch address base+t. One input frame carries eight successive words.

This is a CPU bit transpose, not a hardware free lunch. A production benchmark
must measure packing or explicitly declare the weights/data prepacked.

### Why A and B get different loading schemes

- A varies by patch **row** and is consumed at column zero. A full 48×48 frame
  carries those independent rows. LDG.TILE selects the west six-column band and
  broadcasts it across patch columns. Its eight-plane burst fills eight scratch
  words in a measured 14 command cycles, including SETP and command overhead.
- B varies by patch **column** and is consumed at row zero. A 6×48 tile frame
  contains all eight independent columns; input hardware replicates it over
  patch rows. Plain LDG preserves the distinct columns. Eight LDGs cost a
  measured 88 command cycles. Applying LDG.TILE here would incorrectly replace
  the different B columns with copies of one selected column.
- The unused A column replicas and B row replicas are harmless: SYS taps only
  the west and north edges, and A/B allocations have distinct addresses.

These are two different replication mechanisms: **tile-typed input replicates
rows; LDG.TILE broadcasts a selected column band**. Confusing them loses data.

## 4. The skew is stored in the data

All patch rows see an instruction together. Patch column c sees it c clocks
after column zero (plus the common pipeline offset). A therefore travels east
in phase with the instruction; B crosses rows whose instructions are in phase.

At staging offset t:

```
A_stage[r,t] = (A[2r,t-1-r], A[2r+1,t-1-r])
B_stage[c,t] = (B[t-1,2c],   B[t-1,2c+1])
```

Out-of-range contraction indices are zero. At t=0 both edges contain zero.
A is delayed by row r; B has no extra column skew. The same two instruction
address fields are broadcast, but local scratch content is different.

| Local instruction | Row 0 useful k | Row 1 useful k | Row 7 useful k |
|---|---|---|---|
| INIT | seed only | seed only | seed only |
| STEP 1 | padding | padding | padding |
| STEP 2 | 0 | padding | padding |
| STEP 3 | 1 | 0 | padding |
| STEP 9 | 7, if K>7 | 6, if K>6 | 0 |
| STEP K+8 | padding | padding | K−1 |

The MAC consumes the previously registered operands while that edge captures
the next pair. One INIT plus K+8 STEP instructions is sufficient. K+9 staging
words include the last address read, even though its value is not subsequently
MACed. The adapter rounds this allocation up to a multiple of eight for loading.

The operand registers advance only on INIT/STEP, not while the sequencer reads
REPEAT headers or stalls for instructions. Their enables are part of correctness,
not an optional power optimization. Initial zeros also mask stale B operands
from the preceding tile until the new wavefront arrives.

The ISSUE_REG/READ_REG/WRITE_REG implementation changes physical pipeline
placement without changing this logical instruction contract. Do not add a
second neighbour-link register without re-deriving the alignment and forwarding.

## 5. What INIT, STEP and DRAIN actually mean

- INIT is Type-2 START (sub-op 1): P=32 for rounding and advance operand registers.
- STEP is sub-op 6: P=wrap24(P+A*B), then advance the operand registers.
- DRAIN is SCALE_CLIP (sub-op 3): arithmetic shift P right six, clamp to
  [−128,127], and write four packed bytes into scratch.

Example: A rows [1,2,3,4] and [5,6,7,8], B rows [8,−4], [7,−3], [6,−2],
[5,−1]. The final seeded accumulators are [92,12,196,−28]. Drain produces
[1,0,3,−1], packed as 0xff030001.

The 24-bit state wraps, not saturates. For example, 512 products of
(−128)*(−128), plus seed 32, wrap negative. The independent reference tests
that case; the current scratch-limited adapter rejects such K rather than
silently chunking it. Quantizing separate K chunks and adding int8 results is
not equivalent to one final quantization. Generic int32 output, runtime scaling
and partial-sum save/restore require explicit additional design work.

## 6. Result extraction is another layout operation

The adapter stores each tile's packed result at one consecutive scratch address.
Eight STGs put eight such addresses into the eight bits of each capture byte.
CPU unpacking reconstructs eight 16×16 tiles from one 48×48 frame. A partial
group is explicitly zero-filled, and tests compare every byte of the frame,
including padding, before comparing the normal matrix output.

At eight tiles/frame, useful output is 2,048/2,304 bytes (88.9%). With only one
tile it is 256/2,304 (11.1%). The capture kernel takes 232 command cycles in the
selected ISSUE_REG configuration; it is not just eight times the STG issue cost.
Capture ownership, resource stalls and completion must be included.

The alternative EXPORT route takes nine packed words and restores 36 PE bytes
through eight bit planes, potentially fitting nine output tiles/frame. That is
another candidate, not the path measured by this adapter. It still would not
automatically relocate the matrix into the next layer's input-edge arrangement.

## 7. Scratch allocation and operand reuse

Within a batch, each M tile loads A once and reuses it for every N tile; each
N tile loads B once and reuses it for every M tile. If S is the padded staging
length, scratch consumption is:

`(tm+tn)*S + round_up(tm*tn,8)`.

The planner maximizes the number of output tiles in one fitting rectangular
batch. It keeps all allocations below plane 999, which the uploader reserves.
This is a conservative baseline, not a globally optimal reuse scheduler.

QKV M=40,N=192,K=64 uses S=80. First batch: three M tiles, nine N tiles,
scratch 0..991; second: three M tiles, three N tiles, scratch 0..495. A is
reloaded for the second batch. No fictitious full-GEMM residency is assumed.

Larger K may need accumulator-preserving K blocking. Larger M/N may benefit
from persistent weights, a better batching objective, or layout-aware fusion.
Those are separate choices with explicit scratch/port/lifetime constraints.

## 8. The profiler and how to use it

```bash
PYTHONPATH=simulation:$PWD .venv/bin/python simulation/examples/systolic_gemm.py \
  --shape 40 192 64 --transport edge \
  --export build/my-systolic-qkv
```

`--transport full` supplies the same mathematics through full frames and
ordinary LDG on both edges. `edge` uses the asymmetrical optimized path above.
Reports separate A staging, B staging, compute and capture command cycles,
DMA bytes and batch memory. CPU/control/200 MHz DMA API intervals are deliberately
untimed; a complete SoC latency is not asserted.

Native preparation, without touching a device:

```bash
g++ -O2 -std=c++17 -Wall -Wextra -Werror \
  hardware/fpga/linux/systolic_bench.cpp -o build/systolic-bench
build/systolic-bench build/my-systolic-qkv
```

On the matching, idle KV260, after verifying firmware/binary/bundle identities,
the runner additionally requires `--run --firmware-sha256 HASH --clock-hz HZ`.
It takes the exclusive client lock, checks driver-reported clocks, and never
programs firmware or changes clocks. The supplied firmware hash is recorded
as operator-supplied, not magically read from the FPGA. Run `sha256sum -c
SHA256SUMS` inside the bundle before execution. Device initialization resets
DMA, so even this benchmark requires an idle deployment.

It reports input-DMA, instruction-upload, execute-API, output-DMA and output-check
intervals. Inputs are prepacked and loaded into RAM before the benchmark;
weights reload on every repetition. File I/O and CPU matrix packing/unpacking
are excluded and stated explicitly. Execute API time includes host launch and
polling, not just fabric clocks. This is a hardware-path profiler, not yet the
complete application wall-time comparison with the fastest production Type-2.

## 9. Where to consider redesigning

Do not infer the dominant application bottleneck from only the MAC pipeline:

1. **Input representation:** packed edge words, ordinary images, or both? Which
   layouts are produced by the preceding layer? Can host conversion be amortized?
2. **Asymmetric delivery:** B staging dominates this adapter's fabric load cycles;
   A dominates its input bytes. A B-load burst and a compact A-loader solve
   different problems. Measure DMA and control before choosing between them.
3. **Storage/reuse:** can weights remain resident across batches or frames without
   extra BRAM? What is the live-state budget for activations and results?
4. **Output contract:** host matrix, PE-byte tensor, or packed next-layer input?
   A remapper might matter more than more MACs. Quantization placement is semantic.
5. **Controller:** is autonomous execution worth its complexity and port conflicts?
   Any overlap needs ownership rules, backpressure, and operand alignment proofs.
6. **Arithmetic:** required K range, accumulator precision, bias, per-layer/channel
   scales and output width must be specified before adding opcodes.
7. **Physical cost:** RAM is almost full and routed setup margin is +0.221 ns at
   5 ns in the accepted image. Every new path must be routed and checked; spare
   DSPs alone do not establish feasibility.

For each candidate, state the unchanged reference output, the phase it saves,
the new layout/port requirements, predicted whole-workload savings, and the
RTL/board experiment that would falsify the prediction.
