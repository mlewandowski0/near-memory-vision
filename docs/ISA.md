# Instruction Set Reference

**Status: source audit 9 September 2026; RTL-007 board validation recorded 7 September; cereals-v1 changes merged
25 October 2026.** `hardware/rtl/` is now Cereals v1 (60 × 60, `PPA_SIZE` 10 in the image). Encodings are
checked against `hardware/rtl/sequencer.sv` / `hardware/rtl/patch_1b.sv` (`patch_2b.sv`, the patch of the 48 × 48
release, is still in the directory but not built). Timing comes from
cocotb measurements, not instruction-counter inspection. Rebuild applications with the current
encoder: the historical checked-in kernel JSONL uses an obsolete width encoding.

The deployed image and validation scope are recorded in
[how to read our numbers](results/reading-numbers.md). Timing regression evidence is distinct from
on-board tests; finite test coverage does not prove all possible programs.

---

## 1. The instruction word

Every instruction is one 32-bit word.

```
 31        27 26    24 23      20 19        10 9          0
+------------+--------+----------+------------+------------+
| bits/repeat|  type  | ALU/sub  |    dest    |  src/imm   |
|     5      |   3    |    4     |     10     |     10     |
+------------+--------+----------+------------+------------+
```

| field | width | meaning | source of truth |
|---|---|---|---|
| `bits` | 5 | for swept macros, zero-based last plane (`width - 1`); ignored by `REPEAT` words, whose header carries its iteration count in `dest` | `sequencer.instr_bits_repeat` |
| `type` | 3 | instruction family, see §2 | `sequencer.encoded_instruction_type` |
| `ALU`/sub | 4 | ALU operation or sub-opcode within the family | `sequencer.op` |
| `dest` | 10 | destination bit-plane address (some families repurpose it — noted per family) | `sequencer.raw_dest` |
| `src`/imm | 10 | source bit-plane address, or an immediate | `sequencer.raw_src` |

Addresses are **bit-plane** addresses into a PE's private memory: `MEM_DEPTH = 1024`, so the 10-bit
fields address the whole memory. A `k`-bit value at address `A` occupies planes `A … A+k-1`, so rebasing to `A+n` exposes the higher planes without a copy. This is a
narrower view, not a complete fixed-width shift: discarded bits, zero/sign fill and
neighboring allocations must still be handled.

!!! important "The field encodes `width - 1`; widths 1 through 32 are representable"
    For every bits-swept instruction (S, SI, NEWS, REDUCE, ABS, SEXT, BROADCAST.PE and
    BCAST.PATCH), raw field `0` means one plane and raw field `31` means 32 planes. Encoder APIs take
    the programmer-visible width `1..32` and subtract one. The exact word `0x00000000` is reserved
    as the architectural NOP even though its fields would otherwise resemble a one-plane S/OR.
    Use `enc_nop()` / `Program.nop()` to emit it. Families whose execution ignores this field
    (P/PI, LDG/STG, REPEAT words and Type-2) retain their family-specific encoding.

### 1.1 Sub-field overlays

Two families reinterpret the address fields:

* **LDG / STG** use the low bits of `src` (`hardware/rtl/sequencer.sv`):
  `src[6]` = tile mode (`LDG.TILE`), `src[5:3]` = tile select 0-7, `src[2:0]` = bit index within
  the DMA frame. On arrays with more than 8 patch columns (the 60 × 60 cereals-v1 image, FEATURES[2])
  `src[8]` is tile-select bit 3, so `LDG.TILE` reaches bands 8 and 9; smaller arrays ignore `src[8]`
  (tiles 8-15 alias 0-7, as before), and a band beyond the array is undefined. `STG` additionally carries its *source* address in the `dest` field.
* **`REPEAT`** is a two-word instruction. The second word is not an instruction at all
  (`hardware/rtl/sequencer.sv`): `[31:22]` = destination stride, `[21:12]` = source stride, both
  signed 10-bit.

---

## 2. Instruction families (`type`)

All eight encodings are allocated.

| `type` | family | what it does | decode |
|---|---|---|---|
| `000` | **S** — register-register ALU | `mem[dest] ← mem[dest] op mem[src]`, bit-serial over `bits` planes | `sequencer.assign_the_signals` |
| `001` | **SI** — register-immediate ALU | same, with the immediate supplying one bit per plane | `sequencer.assign_the_signals` |
| `010` | **REDUCE** | whole-grid (or per-patch-row) reduction into a data-buffer slot | `sequencer` central-reduction state |
| `011` | **COMM** — `NEWS` | shift one PE hop north / east / south / west | `sequencer.assign_the_signals` |
| `100` | **P** — predicate, register form | manipulate the per-PE predicate register | `sequencer.assign_the_signals` |
| `101` | **PI** — predicate from two immediates | `pred[y,x] ← imm1[y] op imm2[x]` | `sequencer.assign_the_signals` |
| `110` | **S_OP** | everything else: memory I/O, `ABS`, `SEXT`, `REPEAT`, broadcasts | `sequencer.assign_the_signals` |
| `111` | **Type-2** | word-parallel DSP MAC, corner-turn, and the systolic ops | `sequencer` and `patch_1b` Type-2 decode |

---

## 3. ALU operations (types 0, 1 and the predicate family)

Decoded in `hardware/rtl/alu.sv`; `SUB` is normalized once per patch and uses the common
adder as `{0,B} + {0,~A} + 1` (`hardware/rtl/patch_1b.sv`, `hardware/rtl/alu_block.sv`).

| code | mnemonic | operation |
|---|---|---|
| `0000` | `OR` | `A \| B` |
| `0001` | `AND` | `A & B` |
| `0010` | `XOR` | `A ^ B` |
| `0011` | `ADD` | `{carry, out} = A + B + carry_in`, carry seeded 0 |
| `0100` | `SUB` | same adder with A inverted and carry-in 1 ⇒ `dest − src` |
| `0101` | — | frozen-operand form used internally by `SEXT` |
| `0110` | `DIVSTEP` | **io-boost image only.** One non-restoring division step on the `b`-plane window at Rd: with `s` = Rd's top plane before the step, Rd ← Rd + Rs where `s = 1`, else Rd − Rs; predicated; `b + 1` cycles (sign capture). A one-word `REPEAT` with destination stride −1 divides; the sign planes left behind are the inverted quotient bits |
| `0111` | — | ABS bit-operation, **synthesised internally only** (never encode it) |
| `1100` | `NEG` | `~A + 1` |
| `1110` | `NOT` | `~A` |
| `1111` | `MOV` | `out = A` |

!!! danger "`1011` and `1101` are undefined (and `0110` outside the io-boost image)"
    They fall through to `default:` in `hardware/rtl/alu.sv` and produce `'x`. Do not emit them. `1000`,
    `1001` and `1010` are aliases of OR / AND / XOR.

---

## 4. Family detail

### 4.1 S and SI — arithmetic and logic

Two-address: the destination is also an operand. Cost is `bits` cycles.
SI takes its second operand one bit per plane from the 10-bit immediate, so immediates are limited
to 1023 — and note that a `REPEAT` **does not** apply its stride to an SI immediate
(`hardware/rtl/sequencer.sv`).

!!! note "`XOP` prefix (io-boost image only)"
    `XOP` (P type, ALU `0011`, one cycle) modifies the **next** S or SI macro and expires at the next
    macro of any kind, including a `REPEAT` header. Fields: dest = `C`; src `[4:0]` = source width
    `n` (0 = full), `[5]` = sign-extend, `[6]` = three-address. With `n`, an S-type source's planes
    `≥ n` read as 0, or as plane `n−1` when sign-extending, so a narrow operand can be added into a
    wide window without materialising the extension. With three-address the macro writes `C + i`
    instead of `Rd + i` and leaves Rd untouched; predicated-off PEs write Rd's old plane, so
    `C = pred ? Rd op Rs : Rd`. `C` must not lie strictly inside `(Rd, Rd+b)` or `(Rs, Rs+n)`. Inside
    a `REPEAT` body `C` takes the destination stride; the other fields are never strided. Not valid
    before `DIVSTEP`. RTL: `sequencer.sv` drives `write_dest_addr` beside `dest_addr` (reads keep
    `dest_addr`); tests: `tests/rtl/test_xop.py`.

### 4.2 COMM — `NEWS`

`ALU[1:0]` selects the direction: `00` north, `01` east, `10` south, `11` west
(`hardware/rtl/patch_1b.sv`). Shifts cross patch boundaries — the array is one grid (60 × 60 in the deployed
image, 48 × 48 in the 30 September release) and patches are
an implementation detail — and zero-fill at the array edge.

* **`NEWS.WEST` costs `bits + 2` with `CEREALS_PIPELINED_WEST`** (the deployed 30 Sep image): data
  flows west while the instruction bus flows east, and the pipelined path realigns it with two extra
  cycles per macro, also back to back. A west move whose destination range overlaps the source ahead
  of it falls back to the legacy schedule, **`2 × bits`**, where each micro-op is issued twice so the
  second issue corrects the stale neighbour value. Without `CEREALS_PIPELINED_WEST` every west move
  costs `2 × bits`. RTL-measured on the deployed defines: `news8_w` 14 cycles against 12 for N/E/S,
  `news8_w_x3` 34, `news8_w_overlap` 21 (`tests/sim/data/profiler_microbench_rtl.json`).
* A following `NEWS` is held for up to `PPA_SIZE-1 = 7` cycles by the west drain interlock
  (west-drain interlock in `hardware/rtl/sequencer.sv`). Non-`NEWS` work may be scheduled into that window.
* For an in-place `NEWS` (`rd == rs`), use a mapping with explicit alias tests.
  The WEST implementation preserves its source with a latch (`hardware/rtl/patch_1b.sv`).

### 4.3 Predicate — P (type 4) and PI (type 5)

Ordinary memory writes are predicated. Predicate-update operations can change
inactive predicates; they are not gated by the old predicate. P/PI issue cost is one cycle.
`STP` is itself predicated: inactive lanes preserve their destination. Initialize that
plane to zero before `STP` when materializing a complete zero/one predicate mask.

| code | P (type 4) | | code | PI (type 5) |
|---|---|---|---|---|
| `0000` | `SETP` — predicate = 1 everywhere | | `0000` | OR |
| `0010` | `INVP` — invert | | `0001` | AND |
| `0011` | `XOP` prefix (io-boost image only; §4.1) | | | |
| `0100/0101/0110` | `EVALP` OR / AND / XOR | | `0010` | XOR |
| `1000` | `ORP` | | | |
| `1001` | `ANDP` | | | |
| `1010` | `XORP` | | | |
| **`1110`** | **`MOVP`** — predicate ← `mem[src]`; this is how data becomes control flow | | | |
| `1111` | `STP` — store predicate to memory | | | |

!!! note "`MOVP` is `1110`, not `1111`"
    Earlier revisions of this page and of `instruction_decoding_and_controller.md` gave `1111`.
    `MOVP` and `STP` are distinct opcodes; internally the sequencer rewrites `MOVP` and
    disambiguates it from `STP` with `sel_inpa_pred_exec` (`hardware/rtl/sequencer.sv`,
    `hardware/rtl/patch_1b.sv`). `CLRP` is not a separate opcode — it is a PI AND with both
    immediates zero.

### 4.4 REDUCE (type 2)

Reduces the whole grid to one scalar, written into a **data-buffer slot** named by `dest`.
Slots are host-writable and fabric-readable through `BROADCAST.PE`; they are **not individually
host-readable**. AXI-Lite's reduction-result register exposes only the latest result.
The deployed FPGA profile uses a 32-bit reducer; the standalone RTL default is 24 bits.
SUM wraps at that configured width, independently of the input plane count.

`REPEAT` applies its destination stride to that slot number and its source stride to the source
bit-plane address. A global reduction writes one slot per iteration. A row reduction writes eight
consecutive slots starting at the effective `dest`, so its destination stride will normally be 8.
REDUCE iterations are serialized until every result write from the preceding iteration has landed;
the caller remains responsible for choosing non-overlapping destination ranges.

`ALU[1:0]` = `00` SUM, `01` AND, `10` OR, `11` XOR. `ALU[2]` selects the per-patch-row variant,
which emits `PPA_SIZE` scalars into consecutive slots instead of one global value.

Implemented by `hardware/rtl/central_reducer.sv`, which replaced the per-patch `patch_reducer.sv` and the
combinational `reduction_tree.sv` — **both files are deleted**. There is no flush phase and
`FLUSH_CYCLES` is a dead parameter.

!!! note "REDUCE pays the pipeline fill once"
    Each patch holds one 36-bit reduction shadow plane. While plane *p* drains through the existing
    gearbox, the eastward instruction wave preloads plane *p+1* into the shadow. The sequencer then
    activates the staged plane at the boundary without leaving a gap in the reducer input stream.
    Sequencer occupancy is `(PPA_SIZE + 4) + PPA_SIZE × bits`, or **`12 + 8b`** for the 8×8
    array. Cocotb measures `[SETP, REDUCE]` command-to-completion as **`8b + 29`**:
    37/45/53/93/157/285 cycles for widths 1/2/3/8/16/32, including the final result write.
    The previous implementation re-paid the 12-cycle fill for every plane
    and measured `20b` (160 cycles at eight bits).

    REDUCE is safe as the last word of a `REPEAT` body. Global and row reductions, predicates,
    back-to-back reductions, destination/source strides and REDUCE→BROADCAST retain their existing
    semantics. REDUCE still produces whole-grid or per-row results; applications needing a
    per-patch result must use another construction.

!!! note "Completion includes committed reduction results"
    READY/DONE waits until the last scalar-memory write and AXI latest-result latch have
    consumed the final result pulse. For REDUCE8, the pulse is at cycle 91 and completion at
    92; all eight row results are committed before a row-reduction kernel completes too.
    Independent instructions still execute during emission and can hide that tail.
    No post-READY grace period is required for reduction results. Individual scalar slots
    remain fabric-readable only; the AXI register contains the latest result.
    This contract has cocotb coverage; the 7 September board campaign records
    validation of RTL-007 within its tested scope.

### 4.5 S_OP (type 6)

All sixteen sub-opcodes are allocated. The indexed broadcast words (`1101`, `1110`) require `CEREALS_BCAST_INDEXED`; `PATCH.E` and `PATCH.HOPS` (`0011`, `1111`) are in every build except the single-BRAM 10 × 10 io-boost image (iob60, note below).

!!! note "Instructions removed from the iob60 image"
    `hardware/rtl` is built without the patch move (`CEREALS_NO_PATCH_MOVE`:
    `PATCH.E`, `PATCH.HOPS`) and without the systolic step (`CEREALS_NO_SYSTOLIC`: Type-2 sub-op 6, `SYS.STEP`;
    `START` and `SCALE_CLIP` stay). Such a word retires as a one-cycle NOP with no array effect and sets the sticky
    REMOVED_OP status, I/O register 17 (`[31]` flag, `[15:0]` PC of the first such word; any write clears it).
    I/O register 16 (BUILD) describes the image: `[3:0]` input frame slots (3), `[4]` SYS.STEP, `[5]` PATCH.E,
    `[6]` DIVSTEP/XOP, `[7]` SPILL.CHIP (§4.8), `[15:8]` PE side, `[31:24]` 0x60. With `CEREALS_NO_SYSTOLIC=1` / `CEREALS_NO_PATCH_MOVE=1`
    the Python model refuses these instructions (`sim.build_features.RemovedInstructionError`) and the native host
    simulator executes them as reported NOPs, fatally under `CEREALS_SIM_STRICT=1`.

| sub | instruction | notes | cost |
|---|---|---|---|
| `0000` | `LDG Rd, bit_index` | load one bit-plane from the DMA input frame | 10 /plane |
| `0000` + `src[6]` | **`LDG.TILE Rd, bit_index, tile`** | tile-broadcast load: one tile of six pixel rows (360 bytes at 60 × 60, 288 at 48 × 48) replicated to every patch row. Requires a tile-typed frame | **3 /plane** |
| `0001` | `STG Rs, bit_index` | scheduler-managed capture; independent compute may overlap the drain. Source address rides the `dest` field | 9 issue; see completion below |
| `0010` | `STG_ASYNC Rs, bit_index` | compatibility alias of STG, with the same scheduling and completion guarantees | same |
| `0100` | `ABS.PE Rd, Rs, #bits` | absolute value | `bits+1` |
| `0101` | `SEXT.PE Rd, Rs, #bits` | sign-extend | `bits` |
| `0110` | `REPEAT.L0` header | inner hardware loop, 2 words | see §5 |
| `0111` | `REPEAT.L1` header | outer loop, 2 words; supported by the Python IR and native testbench | see §5 |
| `1000` | `BROADCAST.PE Rd, #bits, slot` | data-buffer slot → every PE (3,600 at 60 × 60). Interlocked against an in-flight REDUCE | `bits+1` |
| `1001`-`1100` | `BCAST.PATCH.{NW,NE,SW,SE}` | patch corner PE → its 36 PEs. **Live and silicon-verified**; no priming instruction needed | `bits` |
| `1101` | `BCAST.SELECT pe` | select a row-major local PE index for indexed broadcasts; optimized profile only | 1 |
| `1110` | `BCAST.LOCAL Rd, Rs, #bits` | selected local PE → all PEs in its patch; optimized profile only | `bits` |
| `0011` | **`PATCH.E Rd, Rs, #bits`** | every patch's plane `mem[Rs+p]` moves `k` whole patches east into `mem[Rd+p]`; patches within `k` of the west edge receive zeros; predicated write. Plane by plane, so overlapping ranges see earlier planes' writes | `bits × (k+1)` |
| `1111` | **`PATCH.HOPS #k`** | sets `k` for `PATCH.E` from `src[3:0]` (1–15; 0 acts as 1). Sequencer register, reset value 1, kept across kernels | 1 |

STG accepts the capture resource exactly once. A subsequent STG, LDG (including TILE), or
REDUCE waits while capture owns the shared state. ALU, predicate, NEWS and Type-2 work can
proceed. READY/DONE waits for a terminal capture to finish: software may unload after advertised
completion without a grace delay. Consequently a standalone `[SETP, STG]` still measures
30 command cycles; asynchronous issue hides drain time only when useful work follows it.
Store all eight planes to define a complete output byte; untouched output bits are preserved,
not implicitly zeroed. In queue mode an output frame remains owned until its final unload beat
is accepted. Output VALID, DATA and LAST remain stable under backpressure.

### 4.6 Type-2 (type 7) — word-parallel MAC, corner-turn and systolic

Seven sub-opcodes in the 48 × 48 release, eight in cereals-v1 (`hardware/rtl/patch_1b.sv`). Each patch has a shared 4-lane int8 MAC with a
24-bit accumulator; 36 lanes are packed into 9 words of 4.

| sub | mnemonic | notes | cost |
|---|---|---|---|
| `1` | `START` (= `SYS.INIT`) | seed the accumulator with the rounding bias | 1 |
| `2` | `MAC` | multiply-accumulate. **B rides the `dest` field**, A the `src` field | 1 |
| `3` | `SCALE_CLIP` (= `SYS.DRAIN`) | requantise and write back packed int8 | 1 |
| `4` | `IMPORT` | bit-planes → packed words (corner turn in) | 17 |
| `5` | `EXPORT` | packed words → bit-planes (corner turn out) | 17 |
| `6` | `SYS.STEP` | systolic rank-1 update; operands come from the neighbour chain. **Not in the iob60 image** (a reported NOP, §4.5 note) | 1 |
| `7` | `IMPORT.REPL` | replicated-operand import; see style-specific behavior below | 17 |
| `8` | `IMPORT.REPL.SEL` | **cereals-v1 only** (FEATURES[3]). IMPORT.REPL whose lanes all take the `BCAST.SELECT` PE's byte (planes `src`..`src+7`), so no `BCAST.LOCAL` is needed first; same words as `BCAST.SELECT` + `BCAST.LOCAL` (8 planes) + `IMPORT.REPL`, without writing the replicated planes. The select then advances by one PE (wrapping at 36), so a run of consecutive PEs needs one `BCAST.SELECT` (a one-word `REPEAT` works). PE 0 without `CEREALS_BCAST_INDEXED`. Both corner-turn styles | 17 (was 1 + 8 + 17 = 26) |

The systolic GEMM overlay is built and verified in RTL but **no application uses it**. The generic NumPy
backend and native C++ host simulator both execute its edge-fed wavefront and packed drain; their complete-state
differential is in `tests/sim/test_hostsim_isa_differential.py`. The implemented systolic instruction set is exactly
`SYS.INIT`, `SYS.STEP`, `SYS.DRAIN` — earlier documents describing `SYS.LOAD_W`, `SYS.PUSH_S` or
`SYS.WRAP` describe a design that was never built.

!!! note "Corner-turn cost depends on a build parameter"
    The costs above are for `CORNER_TURN_STYLE = 0` (the default). At `STYLE = 1` the same
    IMPORT and EXPORT cost **81 / 80** cycles at the deployed geometry, while
    IMPORT.REPL remains **17**. Style 0 implements IMPORT.REPL through the
    normal staged import, so software supplies replicated source planes.
    Style 1 builds a replicated word and stamps the packed output groups.
    This is an area/bandwidth trade-off, not a faster dense transpose.

### 4.7 `REPEAT` — the only control flow

Two words. The header carries `iterations-1` in `dest` and `body_length-1` in `src`; the second word
carries two signed address strides. The appropriate offsets are applied to
fields on each iteration. SI arithmetic immediates are not strided, but
PI row/column mask fields do receive their respective offsets in current RTL. Two nesting levels exist (`L0` inner, `L1` outer) and
their offsets accumulate.

Restrictions worth knowing:

* SI arithmetic immediates are not strided and are zero-extended beyond ten bits.
* PI row/column masks and I/O selector fields do receive loop offsets; use zero
  strides when those fields must remain constant. Effective fields wrap to ten bits.
* Legacy driver hazard fillers cannot patch a dependency wholly inside one body. The raw
  MOV→reader cases, including REPEAT, passed the September 6 board campaign on the previous
  image; the 7 September RTL-007 board campaign supplies the later validation record.
* STG in REPEAT starts one capture per iteration. Consecutive captures still serialize;
  eight one-word iterations measure 221 command cycles in the recorded RTL timing regression. A one-word loop
  replays its instruction locally while advancing both signed stride accumulators normally.
* `REDUCE` is safe inside a `REPEAT`, including as the final body word. The effective `dest` is the
  strided data-buffer slot; row variants occupy eight consecutive slots per iteration.

### 4.8 Data movement around the array (io-boost and cereals-v1 images)

These are not array instructions: they are I/O command-list commands (16-byte commands read from the URAM
store, `hardware/rtl/io_subsystem.sv`) and host DMAs. Each is named by where
its data ends; the opcode numbers did not change.

| Name | Where | Moves | Host API (`hardware/fpga/linux/io_boost.hpp`) |
|---|---|---|---|
| `LDG` / `STG` | array instruction (§4.5) | frame slot → planes / planes → capture memory | kernel words |
| `FETCH.CHIP` (opcode 1, was FETCH) | on chip | URAM store → input frame slot | `fetch_chip()` (alias `fetch()`) |
| `SPILL.CHIP` (opcode 6, cereals-v1, BUILD[7]) | on chip | capture memory → URAM store | `spill_chip()` |
| `LOAD.DRAM` (host MM2S DMA) | off chip | DRAM → AXI-Stream → URAM store | `load_dram()` (alias `store_load()`) |
| `UNLOAD.DRAM` (opcode 3, was UNLOAD) | off chip | capture memory → AXI-Stream → DRAM | `unload_dram()` (alias `unload()`) |

`LDG` and `STG` reach only these PL buffers, never DRAM, so saving PE planes is always an instruction
sequence plus a transfer: on chip `save_chip()` = an STG kernel + `SPILL.CHIP`, `restore_chip()` =
`FETCH.CHIP` + an LDG kernel; off chip `save_dram()` = an STG kernel + `UNLOAD.DRAM`, `restore_dram()` =
`LOAD.DRAM` (outside the list) + `FETCH.CHIP` with its watermark + an LDG kernel.

`SPILL.CHIP` encoding: `[3:0]` 6, `[25:4]` the `UNLOAD.DRAM` window fields (`[4]` sparse, `[5]` ignored,
`[11:6]` row0, `[17:12]` rows, `[21:18]` word0, `[25:22]` words; 0 = all), `[55:32]` store byte address
(16-byte aligned, wraps at 512 KB). It writes exactly the bytes `UNLOAD.DRAM` would send (the window in
raster order, the final 16-byte beat zero-padded, `ceil(rows × words / 4)` beats when dense) to
consecutive store addresses. A full W × W frame spilled at `a` is restored by `FETCH.CHIP` base `a`, row
stride W, SX 1. STORE_WPTR does not move; SPILL_BEATS (I/O register 18) counts the beats.

Rules:

* `SPILL.CHIP` shares the unload queue with `UNLOAD.DRAM`: an STG kernel waits until the previous capture
  has been drained (either way) and a drain waits for its capture.
* Read after write is ordered: a list `FETCH.CHIP` is not dispatched while an earlier `SPILL.CHIP` has not
  written its last beat. Hence a frame needed by a kernel launched *before* a `SPILL.CHIP` must be fetched
  before that spill in list order, or the list deadlocks (the native host simulator stops on it).
* Write after read is not checked: do not spill over bytes that an earlier, possibly still queued
  `FETCH.CHIP` reads, over the list, or over a region a `LOAD.DRAM` is writing. Host `FETCH_PUSH` writes
  are not ordered against spills.
* A spill beat takes the store's single write port from the input stream for one cycle (TREADY low); nothing
  is lost on either side.

Drain rate (cereals-v1, FEATURES[1], I/O register 19): `UNLOAD.DRAM` and `SPILL.CHIP` of a dense window of
whole rows that starts and ends on a multiple of 4 rows (the full frame included) move one 16-byte beat per
cycle: 225 cycles for a 60 × 60 frame (144 at 48 × 48) instead of one 4-pixel word per cycle (900 / 576).
Other windows and sparse unloads keep the word rate. During a wide spill the input stream yields the store
write port every cycle, so a concurrent `LOAD.DRAM` waits for the spill.

---

## 5. Cycle costs

Cycles the macro occupies at the sequencer. `b` = the programmer-visible width in planes (the raw
field is `b-1`), `P` = `PPA_SIZE` = 8, the RTL default and the 8 × 8 regression. On the deployed 10 × 10 grid
the `P`-dependent costs grow with `P`: the RTL-calibrated cycle model gives `LDG` 12 cycles per plane, `STG` 11
issue cycles per plane and a `REDUCE` stream of `14+10b`. The table was audited against
the Verilator timing regression on 2026-09-06 using freshly encoded kernels; REDUCE uses its Stage-1 pipeline.
A kernel launch adds one fetch cycle, and in queue mode there are `DRAIN_CYCLES = 8` + 1 between
kernels.

| instruction | cost | at `b`=8 |
|---|---|---|
| ALU register-register / register-immediate | `b` | 8 |
| `NEWS.N` / `.E` / `.S` | `b` | 8 |
| `NEWS.W` | `b+2` with `CEREALS_PIPELINED_WEST` (deployed); `2b` for a forward-overlapping range or without it (+ up to 7 stall before the next `NEWS`) | 10 (16) |
| `ABS.PE` | `b+1` | 9 |
| `DIVSTEP` (io-boost image) | `b+1` | 9 |
| `XOP` prefix (io-boost image) | 1 | 1 |
| `SEXT.PE`, `BCAST.PATCH` | `b` | 8 |
| `PATCH.E` (`k` patches east) | `b(k+1)` | 16 at `k=1` |
| `BROADCAST.PE` | `b+1` | 9 |
| predicate (P, PI) | 1 | 1 |
| `LDG` | 10 per plane | 80 |
| `LDG.TILE` | 3 per plane; `b+2` for a `b`-plane burst (`CEREALS_LDG_TILE_BURST`) | 24 (10 as one burst) |
| `STG` / `STG_ASYNC` | 9 issue, plus resource waits and terminal capture fence | one plane per instruction |
| **`REDUCE`** | **`12+8b` stream (`8b+29` complete `[SETP, REDUCE]` kernel)** | **76 stream / 93 complete** |
| Type-2 `START` / `MAC` / `SCALE_CLIP` | 1 | 1 |
| Type-2 `IMPORT` / `EXPORT` / `IMPORT.REPL` | 17 | 17 |
| one-word `REPEAT` | two header words; zero taken-loop fetch penalty | — |

!!! note "Issue cost is not complete-kernel latency"
    Freshly generated `test_kernel_timing.py` measures 67 cycles for `[SETP, 64 × MOV1]`
    and 68 for `[SETP, START, 64 × MAC]`. Their one-word REPEAT forms take 69 and 70.
    A single `[SETP, MOV8]` takes 11; `[SETP, ABS8]` takes 12. These include command startup
    and termination. Multi-word loop redirects, west-NEWS drain, scalar visibility, capture
    ownership and queue boundaries add context-dependent waits. Do not sum old host-simulator
    estimates or assume every loop has the one-word replay cost.

---

## 6. Encoding space

| family | used | free |
|---|---|---|
| `type` | 8 of 8 | none |
| ALU codes (S/SI) | 8 public operations (+ `DIVSTEP` in the io-boost image), 2 internal forms, 3 aliases | `1011`, `1101` (and `0110` outside the io-boost image) are **undefined**, the rest alias |
| S_OP sub-ops | 14 of 16 in the optimized profile | `0011`, `1111` |
| Type-2 sub-ops | 7 of 16 (8 in cereals-v1: `IMPORT.REPL.SEL`) | 9 (8) |
| P / PI | as listed in §4.3 | several |

The two free S_OP sub-opcodes remain available for future operations. Indexed broadcast consumes the two slots that older base-profile documentation listed as free.

---

## 7. Hazards and traps a programmer must know

The current RTL implements the following guarantees. The 7 September report
records 1,944 passing native cases; exact externally forced output-backpressure
patterns remain RTL-simulation evidence. These counts are historical validation
records, not tests rerun by this documentation audit.

| Concern | Current contract / qualification |
|---|---|
| Width encoding | 1..32 bits; raw field is width minus one; exact zero word is NOP |
| MOV followed by a reader | Covered by raw both-port and REPEAT board tests; no general correctness claim beyond tested cases |
| NEWS boundaries | Cross patch boundaries and zero-fill at physical grid edges |
| NEWS in place | Use separate allocations unless the mapping has alias coverage; west source-latch behavior is covered by RTL tests |
| STG in REPEAT | One capture per iteration; both store encodings share completion guarantees |
| REDUCE followed by BROADCAST.PE | Interlocked until scalar writes and a fresh read complete |
| WEST followed by NEWS | Stalled instruction is retained until valid execution |
| STG followed by load/store/reduction | Capture ownership is interlocked; independent compute can proceed |
| SCALE_CLIP followed by EXPORT | Covered by RTL and board tests |
| Unload backpressure | VALID/DATA/LAST held until acceptance; exact forced-stall patterns tested in cocotb |
| REDUCE in REPEAT | Strided slots and planes; row-result writes serialized before reuse |
| LDG followed by immediate consumer | Lockstep load commits before retirement; no drain filler needed |
| REPEAT body ending in carry operation | Current RTL supports it; older drivers may retain compatibility fillers |
| Memory word at exclusive end | Not executed; older drivers may retain a guard word |

Optional timing-study RTL (`CEREALS_ISSUE_REG`) adds one array-input stage.
RTL A/B measurements show unchanged instruction issue costs and READY timing
for kernels without a capture/reduction tail; kernels ending in STG,
STG_ASYNC, or REDUCE gain one READY cycle. Capture and reduction resource
fences each gain one cycle, including stalls that wait on those resources.
The Python timing selector is `FabricConfig(issue_register=True)`; the C++
host estimate uses `CEREALS_SIM_ISSUE_REG=1`. Both default off. The optional
`CEREALS_WRITE_REG` and `CEREALS_READ_REG` preserve measured cycle counts.
These are RTL-simulation measurements, not a change to the deployed image.

### 7.1 Known limitations of the cereals-v1 image (usage rules)

Found while commenting the RTL for review (25 October 2026, `rtl1b_iob/READING_GUIDE.md`). The silicon is final, so
these are documented as rules for software rather than fixed; none of them is exercised by the cereals-v1
workload programs (no runner issues list `DATA` commands, mid-list `LIST_START`, or store writes beyond 512 KB).

| Concern | Rule |
|---|---|
| List `DATA` and a REDUCE result in the same cycle | The scalar data buffer has one write port and `DATA` wins (`sequencer.sv` data-buffer write; `io_subsystem.sv` dispatches `DATA` without checking for a reducer result): do not issue a list `DATA` while a REDUCE result may still be in flight (separate them with `WAIT` or put them in different lists) |
| Host push colliding with a list push; pushes into a full queue | A host `CMD_FIFO_PUSH` in the same cycle as a list push, and pushes into a full descriptor FIFO, fetch queue or unload queue, are dropped without a flag: host pushes must observe the queue levels in `LIST_STATUS` and must not race a running list |
| FETCH watermark and store wrap | The 24-bit watermark is compared with a store pointer that wraps at 512 KB: keep watermarks below 512 KB and do not rely on them across a wrap |
| `LIST_START` while a list runs | Restarts immediately without draining, so an in-flight store read may be taken as the new list's first word: start a list only when `LIST_STATUS` is idle |
| Fetch engine back-pressure | Relies on queue mode (CTRL[7]) keeping the frame FIFO's TREADY high once a frame starts; lists require queue mode |
| Type-2 writes | IMPORT, EXPORT and SCALE_CLIP write their destinations regardless of the PE predicate |
| XOP before DIVSTEP | The prefix is consumed but ignored by DIVSTEP |
| REPEAT source strides on LDG / STG | The stride also offsets the LDG / STG mode, burst and band bits carried in `src`: use source stride 0 for those words |
| Simulation-only stop | `input_column_memory.sv` stops a simulation (`$fatal`) on TLAST in the middle of a row; the hardware only sets `frame_err` |

Dead or inert RTL (unused signals, parameters and stream-interface leftovers) is listed in the reading guide and left
in place: removing it would change the netlist of a validated image.

---

## 8. Worked encodings

Checked by `tests/docs/test_docs_match_rtl.py` against `simulation/sim/simulator_ir.py`.

| instruction | word |
|---|---|
| `MOVI Rd=10, #42, 8 bits` | `0x39F0282A` |
| `MOV Rd=10, Rs=20, 8 bits` | `0x38F02814` |
| `NEWS.W Rd=10, Rs=20, 8 bits` | `0x3B302814` |
| `LDG Rd=0, plane 3` | `0x0E000003` |
| `REDUCE.SUM Rs=30, 8 bits, slot 0` | `0x3A00001E` |
| `MOVP Rs=5` | `0x0CE00005` |
| `SETP` | `0x0C000000` |
| `NOP` | `0x00000000` |

To encode anything else:

```python
from sim.simulator_ir import Program
print(hex(Program().movi(rd=10, imm=42, bits=8)[0].encode_rtl()))
```

Low-level `cereals::enc_raw()` accepts an already encoded width field;
higher-level helpers accept a width in bits. The on-target assembler is `cereals::enc_raw()` in `hardware/fpga/sw/*/src/encoding.h`; the Python IR is
`simulation/sim/simulator_ir.py`. They are separate implementations of this table — if you change an encoding,
change both (and `hardware/pynq/cereals_accel.py`, which is a third).
