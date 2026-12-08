# GBP-DFF S11 at 120 × 120 on the 60 × 60 Cereals v1 array

Depth from focus with Gaussian belief propagation, program stage S11, on the 60 × 60 single-BRAM io-boost array
(`cereals-v1`, and the earlier iob60 image): a 32-slice focal stack of 120 × 120 frames in, a 120 × 120 depth map
out, a pyramid 10 × 10 → 60 × 60 → 120 × 120 with 20 / 40 / 5 iterations, one command list per depth map.

This folder is the measured Cereals program of [`../README.md`](../README.md), which states the task, the contract
on every platform and the comparison. It moved here from `examples/gbp_dff/iob60/` on 25 October 2026 with every
generated word, list byte, output and cycle model unchanged (`build/software_gbp_identity/`); the integer reference
and the case generator are described in [`../reference/`](../reference/README.md).
Evidence classes: **board** (KV260, two sessions on 24 October 2026), RTL simulation (Verilator) of the whole program
and of every launch's cycles, the Python functional simulator, the C++ host simulator and the RTL-calibrated cycle
model.

## 1. What it computes, and the reference

- **Input:** 32 slices × 120 × 120 uint8 sensor frames, raster, slice-major (460,800 B), as a sensor would leave
  them in DRAM.
- **Focus stage** (contract `tools/belief_propagation/focus_fixed.py`, `streaming_focus(stack, response_bits=10)`):
  per pixel the exact 10-bit modified Laplacian |2I − W − E| + |2I − N − S| (zero outside the image), the first
  argmax over the slices (label 0..31), the threshold t = the largest value with at least ⌈14,400 / 4⌉ = 3,600
  peaks ≥ t (ties kept), and observed = (peak ≥ t) and (peak > 0).
- **Solve** (contract `tools/belief_propagation/gbp_fixed.py`, `run_pipeline(observed, label, (20, 40, 5))`): an
  integer GBP with a power-of-two Huber smoothness factor, on three levels N/12, N/2, N (10 × 10, 60 × 60,
  120 × 120), each level warm-started from the one below. The integer contract is size-generic; the same code is
  the 48 × 48 board program at N = 96.
- **Output:** 120 × 120 bytes, (MU >> 1) & 255 = the belief mean in eighths of a label, delivered as **four
  60 × 60 polyphase lane frames back to back** (lane 2a + b holds pixel (2y + a, 2x + b)). The host does not
  re-interleave them into raster order; a consumer that needs raster order would pay for that (about 14 KB of
  byte shuffling).

The contract and its modules are described in [`../reference/README.md`](../reference/README.md). Checks against
these references (section 6): the Python functional simulator in lock step with
`focus_fixed` + `gbp_fixed` at every level; the host simulator and the board against the exported expected bytes;
the RTL against the functional model plane by plane.

## 2. Array mapping

The program is `tools/belief_propagation`'s S11 builder (`gbp_cereals_fast.FastPipelineBuilder("S11")`, built on
`gbp_cereals_pipeline.PipelineBuilder`) followed by `focus_cereals.FocusStage`, built for
`FabricConfig(patches_per_side=10)`. Segment names keep the 48 × 48 spelling: `level8` = 10 × 10,
`level48` = 60 × 60, `level96` = 120 × 120, `t8_48` / `t48_96` the transfers.

### 2.1 Levels

| Level | Nodes | Where a node lives | Neighbour values arrive by |
|---|---|---|---|
| `level8` | 10 × 10 | one 6 × 6-PE patch (12 × 12 pixels), replicated in its 36 PEs | the four corner PEs compute the four incoming messages at once (corner = receiver role); one NEWS hop, then BCAST.PATCH from the edge corner |
| `level48` | 60 × 60 | one PE | NEWS |
| `level96` | 120 × 120 | four pixels per PE, lane 2a + b | another lane in the same PE (read in place) or one NEWS hop |

- `restrict`: the 120 × 120 measurements become 60 × 60 (the sum of each PE's four lanes) and 10 × 10 (masked
  NEWS shift-add towards each patch's corner, then BCAST.PATCH).
- `t8_48`, `t48_96`: warm starts; a fine node takes each incoming message precision from its coarse cell's message
  in the same direction and the message mean from the coarse mean of the cell holding that neighbour.
- Each level segment begins with its belief section (`levelN.belief`: precision, information and mean), which is
  also the read-out; messages are updated in two phases (vertical pair, then horizontal pair), so the update stays
  exactly synchronous with half the messages buffered.

### 2.2 The 1,024-plane map

A coarse node still sums 12 × 12 pixels, so the register widths and the memory map are those of the 48 × 48
program:

| Planes | Contents |
|---|---|
| [0, 26) | IN: lane l's label (5 planes) and observed flag at 6l .. 6l + 5; the two patch-local masks at 24, 25 |
| [26, 160) | P8: patch-grid state (LU, EU, 4 × (LM, MM), MU) |
| [160, 284) | P48: 60 × 60 state |
| [284, 572) | P96: 120 × 120 messages, 4 lanes × 4 directions × (LM, MM) |
| [572, 999) | scratch arena, carved per segment from regions dead while it runs |
| 999 | the driver's hazard-gap plane, never used |
| [1000, 1024) | high scratch arena |

High-water mark 1,024 planes. The program is 3,170 words (IMEM 8,192), sha256 `e730885f…` at PPA 10.

### 2.3 The focus stage and its fetch / slot schedule

- Mapping: the 120 × 120 frame is four 60 × 60 lane frames; a Laplacian neighbour inside the PE is another lane
  read in place, one outside arrives by one NEWS hop of that lane, and NEWS zero fill at the array edge is exactly
  the contract's zero padding.
- Segments: `focus.init` (zero the focus scratch and IN, load the count constant); `focus.load{l}` (8 LDGs of lane
  l); `focus.slice` (per lane: response, then the streaming max / argmax / left / right update; slice counter + 1);
  `focus.threshold` (ten MSB-first candidates: a per-PE count of lanes below the candidate, REDUCE.SUM,
  BCAST.PE back, compare, set the bit; then the observed flags and the two patch masks); `focus.clear` (zero the
  focus scratch, so PE memory equals what the four GBP LOAD segments of the 48 × 48 board program leave).
  Nothing is read back to the host: the threshold search uses on-array reductions and broadcasts only.
- Fetch schedule: per slice four FETCH.CHIPs, one per lane (base k·N² + N·a + b, row stride 2N = 240, SX 2), each
  with the watermark of its lane's last byte, so the focus stage streams behind the stack's store DMA. iob60 has
  three frame slots; a slot is freed when the kernel that LDG'd it ends (`frame_pop`, `sequencer.sv`). Lane 3's
  LDG and the slice update are therefore **two launches**: as one launch, lane 3's slot stayed busy for the
  820-cycle update and the fetch engine stalled. The split saves 6,290 cycles of list time per depth map
  (makespan 302,174 against 308,464 in `list_model.py`).
- Balance: 128 frames × 306 fetch-engine cycles = 39,168 cycles against 42,196 focus kernel cycles. The array
  idles 4,771 cycles in the focus stage: 952 for the first slice's store DMA, then about 110 per slice while lane
  3 waits for a slot. The 460,800-byte store DMA (30,720 cycles at 3.0 GB/s) stays ahead after the first slice.

### 2.4 What the 60 × 60 port changed

- **Program:** the 48 × 48 S11 program word for word, except the focus threshold's count constant, which follows
  N (14,400 responses): words 2674–2675 (`focus.init`). The PPA 8 build is byte-identical to the program that ran
  bit-exact on the 48 × 48 io-boost board (`program.bin` sha256 `2524bf01…`, cereals-io-boost
  `build/iob-gbp/S11-focus`).
- **No removed instruction:** S11 uses no PATCH.E / PATCH.HOPS / SYS.STEP. The export runs with both features
  removed from the Python model (`sim.build_features.build_without`), the host simulator runs in strict mode, and
  the board's REMOVED_OP reads 0 after every run.
- **List:** lane 3's LDG and the slice update as two launches (section 2.3).

## 3. Launches of one depth map, with their cycles

Per-launch command cycles (execute to READY) from `cereals.timing` at the iob60 configuration (10 × 10 patches,
issue register, no driver gaps). **Every launch kind below was run on the 60 × 60 RTL and its cycle count is
equal to the model** (`rtl_replay_test.test_launch_cycles_match_model`, section 6). Phase totals include one queue
seam cycle per launch; the list timeline is `list_model.py`.

| Launch | RTL = model cycles | Launches | Phase cycles (incl. seams) | µs at 200 MHz |
|---|--:|--:|--:|--:|
| `focus.init` | 390 | 1 | 391 | 2.0 |
| `focus.load{0..3}` (8 LDG of 12 cycles) | 99 | 128 | 12,800 | 64.0 |
| `focus.slice` | 820 | 32 | 26,272 | 131.4 |
| `focus.threshold` + `focus.clear` | 2,732 | 1 | 2,733 | 13.7 |
| array idle waiting for FETCH.CHIP | | | 4,771 | 23.9 |
| **focus stage, list time** | | | **46,967** | **234.8** |
| `restrict` (120 → 60 → 10) | 3,766 | 1 | 3,767 | 18.8 |
| `level8` iteration (10 × 10) | 2,071 | 20 | 41,440 | 207.2 |
| `level8.belief` read-out + `t8_48` | 916 + 77 | 2 | 995 | 5.0 |
| `level48` iteration (60 × 60) | 3,440 | 40 | 137,640 | 688.2 |
| `level48.belief` read-out + `t48_96` | 826 + 295 | 2 | 1,123 | 5.6 |
| `level96` iteration (120 × 120) | 12,905 | 5 | 64,530 | 322.7 |
| `level96.belief` read-out | 3,675 | 1 | 3,676 | 18.4 |
| `store{0..3}` + capture waits (699) + last UNLOAD drain (233) | 275 | 4 | 2,036 | 10.2 |
| **list makespan** | | **237** | **302,174** | **1,510.9** |

- Array busy (kernels + seams) 296,471 cycles; idle 5,703 (input 4,771, output 932).
- Together the launches contain every instruction the program uses: Type-1 ADD, SUB, MOV, AND, OR, XOR, NOT and
  DIVSTEP; MOVI, ADDI, SUBI; SETP, MOVP, EVALP / ORP and PI; the XOP prefix; NEWS in all four directions
  (pipelined WEST); ABS; BCAST.PATCH from all four corners; BCAST.PE; REDUCE.SUM; LDG; STG.
- What changes with the array size: LDG (patches + 2 = 12 cycles per plane), STG (11) and the capture fence,
  REDUCE (patches + 4 + patches × bits) and its fence. The iteration kernels contain no instruction whose cost
  depends on the patch count.
- The C++ host simulator's own cost model gives 296,086 cycles per depth map (no DMA or fetch time); use the
  numbers above.

## 4. The command list of one depth map

Built once at start-up (`build_list` in `gbp_iob60_runner.cpp`), stored right behind the stack: 370 commands
(237 LAUNCH, 128 FETCH.CHIP, 4 UNLOAD.DRAM, END), 5,920 B.

```
LAUNCH focus.init
32 slices k x 4 lanes l = 2a + b:
    FETCH.CHIP base 14,400 k + 120 a + b, row stride 240, SX 2, watermark = the lane's last byte + 1
    LAUNCH focus.load{l}
    after lane 3: LAUNCH focus.slice
LAUNCH focus.threshold + focus.clear
LAUNCH restrict
20 x LAUNCH level8.belief + level8.messages ; LAUNCH level8.belief ; LAUNCH t8_48
40 x LAUNCH level48.belief + level48.messages ; LAUNCH level48.belief ; LAUNCH t48_96
 5 x LAUNCH level96.belief + level96.messages ; LAUNCH level96.belief
4 x { LAUNCH store{l} ; UNLOAD.DRAM dense (last on lane 3) }      -> one 14,400-byte receive
END
```

| Store bytes | Contents |
|---|---|
| 0 – 460,799 | the focal stack (88 % of the 512 KB URAM store), reloaded by one store DMA per depth map |
| 460,800 – 466,719 | the command list, written once |
| 466,720 – 524,287 | free (57,568 B) |

The next stack load starts only after `list_wait`, so it never overwrites bytes a FETCH still reads; two stacks do
not fit, so there is no double buffering. The store DMA (153.6 µs at 3.0 GB/s) overlaps the focus stage of its own
depth map instead.

## 5. Exactly what is timed (`one_output` in `gbp_iob60_runner.cpp`)

One timed unit is one depth map: the focal stack in DRAM to the four depth lane frames in DRAM, visible to the CPU.

**Inside the timed interval:** `rx_arm`; `store_load` of the **whole 460,800-byte stack** (the MM2S DMA from the
TX buffer into the store); `list_start`; `list_wait` (the whole list: focus stage, solve, output); `rx_wait`
(the S2MM transfer of the 14,400 output bytes); `store_wait`.

**Outside the timed interval:**

- start-up: program upload, queue and store mode, the list into the store, and one `memcpy` of the stack into the
  TX buffer (the stack is then "in DRAM", as a sensor would leave it, for every output);
- the output check of every output (14,400 bytes against `expected_lane*.raw`) and, in the back-to-back run, the
  CSV line. On the board that gap is **125.9 µs per output** (lv1 energy windows): the median timed output is
  1.519 ms, the **sustained period 1.645 ms**;
- no re-interleaving of the lanes to raster order (section 1).

All board timing runs, including the energy windows, used one case (nyu0195) repeatedly; the 26-case runs on the
board check correctness only. Every case runs exactly the same program and list; only the bytes of the focal
stack differ, and no instruction's cycle count, DMA length or fetch address depends on them (the host simulator
reports the same cycles for all 26 cases).

## 6. How correctness is checked

| Check | Cases | Result |
|---|---|---|
| Python functional simulator (`export.py`), every level in lock step with `focus_fixed` + `gbp_fixed`: the focus result and the LOAD-equivalent PE state and predicate, masks, restriction, 10 × 10, 60 × 60 and 120 × 120 messages, read-out, the 4 output frames; the final mean against an independent `gbp_fixed.run_pipeline`; the case file's observed / label / threshold | 26 NYU Depth v2 cases at 120 (test split every 27th + nyu0195) | all 13 checks 0 mismatches on all 26 |
| C++ host simulator (`-DCEREALS_IOB60 -DCEREALS_PPA=10`, strict): the full io-boost path, one store DMA, one list, one receive, 3 passes | 26 at 120 | 26 / 26 PASS, 0 of 43,200 bytes differ per case |
| 48 × 48 regression (PPA 8, N = 96), Python + host simulator | 26 at 96 | 26 / 26 PASS |
| RTL (Verilator + cocotb, `rtl1b_iob` at d0941da7, PPA 10, 200 MHz release defines, MEM_DEPTH 1024): the whole program launch by launch as the list runs it (128 lane frames through the input stream); the full 1,024-plane scratchpad equal to the functional model after the focus stage, the restriction and each level; the four output frames equal to `focus_fixed` + `gbp_fixed.run_pipeline`; every launch kind's cycles equal to the model | nyu0195 | PASS at 20 / 40 / 5 (423 s) and at 2 / 2 / 1 (165 s) |
| **Board** (KV260, both sessions): every byte of every output | 26 cases × 3 passes; every output of the energy windows | 0 mismatches; REMOVED_OP 0; FETCH_FRAMES 128 |

Host-simulator switches: `CEREALS_EFFECTIVE_SCRATCH_DEPTH=1024 CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1
CEREALS_SIM_LDG_HAZARD=1 CEREALS_SIM_ISSUE_REG=1`. Do **not** set `CEREALS_SIM_BCAST_HAZARD=1`: it models a
BCAST.PATCH first-plane warm-up fault of the July 2026 encoder hardware that the current RTL does not have
(`tests/rtl/test_broadcast_patch.py::test_first_plane_no_priming` passes at PPA 8 and 10); with it the 48 × 48
program that is bit-exact on the board shows 458 wrong bytes in the simulator.

What is **not** RTL-checked: the list level (the 1-cycle queue seam, the 306 fetch-engine cycles per frame, the
store DMA rate, the dense drain and the interplay of the three frame slots in `list_model.py`). The list has not
been replayed on the RTL as one command list; the board's measured time, within 1.5 % of the model plus host
time, is the evidence for it.

## 7. Results

### 7.1 Board (KV260, 200 MHz)

| Session | Image | Median time per output in a continuous stream | Sustained period | Energy per output (above idle) |
|---|---|--:|--:|--:|
| `lv1_board_20261024` | cereals-v1 (`cereals_lv1_200mhz`) | **1.5191 ms** (91,188 outputs, 5 × 30 s) | 1.645 ms | 9.871 mJ (2.854 mJ) |
| `v1_ports_board_20261024` | iob60 (`cereals_iob60_200mhz`) | 1.5323 ms (90,439 outputs) | 1.659 ms | 10.464 mJ (3.393 mJ) |

In `research/paper/cereals_v1_2026_10/results/<session>/` (`README.md`, `energy_report.txt`,
`logs/correct_gbp-*.log`). The board binary (`gbp_iob60`, sha256 `bd28d7a5…`) was byte-identical in both sessions;
the 13 µs gain on the cereals-v1 image is its wide capture drain on the 14.4 KB output. Board FETCH_CYCLES:
39,195 per output (model 39,168). The 1.519 ms is the 1,511 µs list model plus about 8 µs of host and DMA set-up.

The comparison with the A53 baseline and the Jetson GPUs, with the energy definitions, is in
[`../README.md`](../README.md).

### 7.2 GBP_FOCUS_JOINED (the 48 × 48 list form)

`-DGBP_FOCUS_JOINED` builds the list with lane 3's LDG and the slice update as one launch, as the 48 × 48 io-boost
runner did (bit-exact on the 48 × 48 board, 1.560 ms). No 60 × 60 result uses it; `list_model.py` gives its
makespan (308,464 cycles, recorded in every `manifest.json` as `model_joined_slice_launch`). In the host simulator
it is bit-exact without `CEREALS_SIM_LDG_HAZARD`, and fails with `CEREALS_SIM_LDG_HAZARD=1` (14,226 of 14,400 bytes
per pass): that model makes an LDG'd plane visible only at the end of its launch, while `focus.slice` first reads
lane 3 after lane 0's response and update, long after the PPA − 1 = 9-cycle propagation it stands for. The joined
form has not been run on the 60 × 60 RTL or board.

## 8. Reproduction

With `make` in this folder (the repository's `.venv`; outputs in `build/software_gbp_dff/cereals/`):

```bash
make check                   # export nyu0195 at 120 (all functional checks), host-simulator build, 3 passes
make check PPA=8             # the same at 96 on the 48 x 48 configuration
make check-all               # all 26 cases at 120 and at 96 (run_cases.sh)
make rtl                     # RTL replay, 2 / 2 / 1 iterations (RTL_ITERS="20 40 5" for the full schedule)
```

The same steps by hand, from the repository root:

```bash
# Cases (copied from the 120 x 120 convergence study into build/gbp-dff-iob60/cases/n120, n96; or regenerate,
# which needs h5py, scipy and the NYUv2 .mat files; see ../reference/README.md):
#   python software/gbp_dff/reference/gen_cases.py build/gbp-dff-iob60/cases 120 96

# One case: functional check + bundle, host-simulator build, run.
.venv/bin/python software/gbp_dff/cereals/export.py --case build/gbp-dff-iob60/cases/n120/nyu0195.npz \
    --out build/gbp-dff-iob60/n120/nyu0195
software/gbp_dff/cereals/build.sh build/gbp-dff-iob60/n120/nyu0195 sim 10
CEREALS_EFFECTIVE_SCRATCH_DEPTH=1024 CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1 CEREALS_SIM_LDG_HAZARD=1 \
    CEREALS_SIM_ISSUE_REG=1 build/gbp-dff-iob60/n120/nyu0195/gbp_iob60_sim build/gbp-dff-iob60/n120/nyu0195 3
# -> "output bytes checked 43200 over 3 passes, mismatches 0", REMOVED_OP 0x0

# All 26 cases at 120, and the 48 x 48 regression at 96 (about 3 minutes each with 4 jobs):
software/gbp_dff/cereals/run_cases.sh build/gbp-dff-iob60/cases/n120 build/gbp-dff-iob60/n120 10
software/gbp_dff/cereals/run_cases.sh build/gbp-dff-iob60/cases/n96 build/gbp-dff-iob60/n96 8

# RTL replay (a frozen copy of the RTL; the Verilator build is cached in build/gbp-dff-iob60/sim_cache):
mkdir -p build/gbp-dff-iob60/rtl_head
git archive HEAD hardware/rtl | tar -x -C build/gbp-dff-iob60/rtl_head
.venv/bin/python software/gbp_dff/cereals/rtl_replay.py \
    build/gbp-dff-iob60/rtl_head/hardware/rtl \
    build/gbp-dff-iob60/cases/n120/nyu0195.npz --iters 2 2 1     # both tests, about 4 minutes; 20 40 5: about 7
```

Board (KV260, cereals-v1 or iob60 image loaded at 200 MHz with `tools/fpga/board/cereals_v1/load.sh`, the driver
module from `make module-200mhz` in `hardware/fpga/linux` with tx_bytes ≥ 466,720 and rx_bytes ≥ 14,400, the
health check passed, no other accelerator client; sources and bundles copied to `/tmp`):

```bash
software/gbp_dff/cereals/build.sh /tmp/gbp/nyu0195 native 10     # g++ -O3 -mcpu=cortex-a53, final2 switches
/tmp/gbp/nyu0195/gbp_iob60 /tmp/gbp/nyu0195 3                    # exit 0 only if every byte matches
GBP_REPEAT_SECONDS=30 /tmp/gbp/nyu0195/gbp_iob60 /tmp/gbp/nyu0195 1   # back to back; iob_repeat_timing.csv
```

The program is the same for all cases at one PPA, so one binary serves every bundle of that size. The session
scripts that produced the numbers above (they name this folder's old path, `examples/gbp_dff/iob60/`) are in
`research/paper/cereals_v1_2026_10/results/lv1_board_20261024/harness/` (`build_lv1.sh`, `correct_lv1.sh`,
`energy_lv1.sh`, `energy_report.py`) and in `v1_ports_board_20261024/harness/`.

### Build switches

| Switch | Effect | Used by the reported results |
|---|---|---|
| `build.sh BUNDLE sim PPA` | host simulator of the iob60 image (`-DCEREALS_HOST_SIM -DCEREALS_IOB60`: strict removed-word checks, 12-pixel fetch beats, 3 frame slots), PPA 10 or 8 | host-simulator rows |
| `build.sh BUNDLE native 10` | KV260 build: `-DCEREALS_LINUX -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN` (the "final2" transport), `-mcpu=cortex-a53` on aarch64 | every board row |
| `GBP_FLAGS=-DGBP_FOCUS_JOINED` | the joined lane-3 launch (section 7.2) | none (the comparison only) |
| `GBP_REPEAT_SECONDS=<s>` (environment) | the back-to-back timing / energy run | the board timing rows |
| `export.py --ppa`, `--iterations` | array size (10: N = 120; 8: N = 96) and the 20 / 40 / 5 schedule | 10 and 20 / 40 / 5 everywhere |

## 9. Files

| File | Role |
|---|---|
| `export.py` | builds S11 + focus for a PPA, runs every functional check, writes the bundle (`program.bin`, `gbp_program.hpp`, `focal_stack.raw`, `expected_lane*.raw`, `manifest.json` with the checks, hashes and the cycle model) |
| `list_model.py` | the per-launch cycle model and the list timeline (store DMA, fetch engine, frame slots, unload) |
| `gbp_iob60_runner.cpp` | the host program: one store DMA + one command list + one receive per depth map; checks every byte, BUILD and REMOVED_OP |
| `build.sh` | builds the runner for a bundle: host simulator (`sim`) or KV260 (`native`) |
| `run_cases.sh` | export + host simulator for every case of a directory (at most 4 jobs, under nice) |
| `rtl_replay.py`, `rtl_replay_test.py` | the whole program and every launch's cycles on the 60 × 60 RTL (Verilator + cocotb); the cocotb module is run only through `rtl_replay.py` (`make rtl`), `tests/rtl/` does not collect it |
| `Makefile` | `make`, `make check`, `make check-all`, `make native`, `make rtl` (section 8) |

The case generator `gen_cases.py` moved to [`../reference/`](../reference/README.md). The program generator itself
**stays in `tools/belief_propagation/`**, because the RTL and simulator tests and the profiling tools import the same
modules (the list is in [`../README.md`](../README.md), "Where the code lives"): `gbp_cereals_pipeline.py` (the deployed
builder, memory map and lock-step runner), `gbp_cereals_fast.py` (the S1–S11 rewrites; S11 here), `focus_cereals.py`
(the focus stage) and `export_gbp_pipeline.py` (the C++ header writer), on top of the integer contracts `gbp_fixed.py`
and `focus_fixed.py`.
