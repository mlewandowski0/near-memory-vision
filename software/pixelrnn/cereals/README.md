# PixelRNN, frame-parallel (M1) mapping on the 60 × 60 Cereals v1 array

The measured Cereals program of the PixelRNN comparison (moved here from `examples/pixelrnn/iob60/` on 25 October
2026; [identity of the move](#identity-of-the-move)). Workload README: [`../README.md`](../README.md).

Evidence classes: **board** (KV260, sessions of 24 and 25 October
2026), host simulator, and the RTL-calibrated sequencer model (`simulation/cereals/timing.py`). The programs of this
runner have not been replayed on the RTL simulator; the board runs are the hardware evidence.

## 1. What it computes, and the reference

The model contract is that of [`../reference/`](../reference/README.md) (in full in `examples/pixelrnn/MAPPING.md`):

- input: 16 frames of 64 × 64 floats per output, sign-quantised (−1, 0, +1);
- a 16-channel binary (±1 weights) 5 × 5 CNN, 4 × 4 max-pool and threshold, giving a 64 × 64 ±1 "mosaic" x per
  frame;
- the `rnn_1_qt` recurrence, with h = +1 at the start of each sequence: per frame the gate
  g = sign(conv16(x) + conv17(h)) and h ← h · g;
- output: conv18(x) + conv19(h) of frame 15, int8, 64 × 64.

Every output is checked bit for bit against two independent references:

- the `pixelrnn-packed` bundle (`../reference/export.py`): `expected.i8` holds every frame's 23 intermediate
  maps (among them the mosaic, the gate, the hidden state and the output);
- the C++ reference `examples/baselines/cpu.hpp` (`baseline::PixelRNN`; [`../reference/`](../reference/README.md)), for random sequences and for the TULIPS1
  evaluation bundle, whose `expected_final.i8` is checked as well.

## 2. Array mapping (`m1.hpp`)

Notation: a value of n bits occupies n consecutive bit-planes of PE memory, least-significant bit first. Input
codes are two bits (−1 = 11, 0 = 00, +1 = 01).

### 2.1 CNN: nine frames at once, in two rounds

- A 64 × 64 frame fits one 16 × 16-PE tile with 16 pixels per PE: tile PE (y, x) holds pixels (4y + ry, 4x + rx),
  the 16 "regions" r = 4 ry + rx, as 16 two-plane codes.
- The nine tiles at (16 Ty, 16 Tx), Ty, Tx ∈ {0, 1, 2}, hold **nine different frames**. The CNN does not read h,
  so the frames are independent and this is exact.
- **Round order 7 + 9.** Round 0 holds frames 0–6 in the seven tiles with the cheapest move to the recurrent
  region (tiles 1, 3, 4, 5, 6, 7, 8 at 60 × 60); round 1 holds frames 7–15 in all nine tiles. The smaller round
  goes first because the array waits for the CPU to pack round 0, while round 1 is packed and loaded during
  round 0.
- Per round, `prepare` makes, once for all nine frames, the 64 shifted, tile-edge-masked, sign-extended copies of
  the input (each region's 5 × 5 window reaches regions of PE offsets −1, 0, +1) and the 5 × 5 box sums Box. From
  them it derives A = (Box − 1) >> 1 and NG = −(Box >> 1) − 1.
- **Uniform weights.** A channel has the same weights in every tile, so no weight-mask predicates are needed.
  With M the channel's minority-sign taps (|M| ≤ 12) and P = Σ_{t∈M} v_t:
  - weights −1 on M: conv = Box − 2P, so conv > 0 ⇔ A − P ≥ 0;
  - weights +1 on M: conv = 2P − Box, so conv > 0 ⇔ NG + P ≥ 0.

  Only the sign of a five-plane value is needed (every intermediate stays in [−14, 12]). The pooled plane
  (x = −1) of a channel is the AND over the 16 regions of those signs: the max-pool of "conv > 0" is the OR of
  the positives.
- **Shared tap sub-sums.** 32 "terms" per region, each the sum of a set of ≤ 7 taps, built by greedy pairing of
  the pair of taps or terms that occurs together in the most channels (seeded tie-breaks, the cheapest of 200
  seeds; deterministic). Each channel then sums 2–6 terms instead of about 11 taps. One kernel per region covers
  all 16 channels, two channels interleaved; a small list scheduler leaves no macro reading what the macro before
  it wrote ("adjacent RAW macros 0" in the runner's output).

### 2.2 Staging (in place of a per-frame host pack)

The recurrence wants each frame's 64 × 64 mosaic (channel c in block row c mod 4, block column c div 4) as a
32 × 32-PE polyphase image: one PE holds the 2 × 2 pixels (2y′ + py, 2x′ + px), phase q = py + 2px, in four
planes. Per channel (`stage[c]`):

1. the pooled 16 × 16 map in all nine tiles is decimated in-tile into its four 2 × 2 phases, an 8 × 8 block per
   phase at an anchored quadrant (the F1 compaction: three masked shift-and-merge stages per axis);
2. the four-plane bundle is translated **once for all tiles** towards the channel's 8 × 8 block of each frame's
   staging region (a 32 × 32 region near its tile);
3. it is deposited under a row-block AND column-block predicate into the staging planes `XST + 4t` of tile t.

At 60 × 60 the staging regions of the third tile row and column are clamped 4 PEs inwards (to 28), which gives
two walk "classes" per axis. The walk planner (`plan_stage`) chooses the anchors, the order of the stops and
restarts from the untouched bundle so that every block not yet deposited stays inside the array (NEWS fills zeros
at the edge).

### 2.3 Recurrence (one frame at a time)

Per frame, on the fixed region R = 32 × 32 PEs at (16, 16):

- `move[t]`: the frame's staged x (four sign planes) is translated to R;
- the F1 polyphase kernels of `examples/pixelrnn/kernels.hpp` (XOP variant): `copies` (the 8 neighbour offsets of
  x and h), `conv16` (x), `conv17` (h), `gate`, `update`; frame 15 also runs `conv18`, `conv19` (the two
  `conv18_19` launches) and `save`. A convolution is K − 2(Q₊ − Q₋), with Q± popcounts of the sign planes under
  weight ±1 and K the sum of the in-image weights, a constant loaded once.

Two changes from the 48 × 48 kernels:

1. no per-frame AND of the 64 copy planes with REGION: x and h stay zero outside R because the staging planes are
   zeroed every round and the gate and the output are written under a REGION predicate;
2. the 3-input popcount chunks that occur in two or more of the eight (phase, sign) input sets of a convolution
   are computed once per frame.

### 2.4 Planes and instruction memory

- Plane map: `m1.hpp`, "Plane map". The persistent state (constants, x, h, gate, output, K, masks, staging,
  pooled planes) lies in planes 0–267, the per-round CNN scratch in 268–971 (the shared terms end at 959); the
  hazard-gap plane 999 is never used.
- Instruction memory: 6,673 of 8,192 words (KC_BASE 64) after start-up, 85 kernels including the start-up
  loaders. Per kernel kind (words): taps 3,136, stage 1,456, prepare 531, conv18_19 490, conv16 261, conv17 253,
  move 178, ldg 36, stg_out 36, copies 17, gate 6, reset 5, save 4, update 2.

## 3. Kernels of one output, in order, with their cycles

`timing.py` command cycles (execute to READY) at 10 × 10 patches, issue register on, no driver MOV gaps, of the
programs the runner emits (`model_cycles.py`). 178 launches per output.

| Kernel (per output) | Launches | Cycles |
|---|--:|--:|
| reset | 1 | 19 |
| ldg (LDG of one input packet, 8 planes) | 8 | 792 |
| prepare | 2 | 2,894 |
| taps (16 regions × 2 rounds; pooled-sign AND included) | 32 | 16,800 |
| stage (16 channels × 2 rounds) | 32 | 7,680 |
| move (one per frame, to R) | 16 | 1,280 |
| copies | 16 | 1,136 |
| conv16 / conv17 | 16 / 16 | 6,576 / 7,216 |
| gate / update | 16 / 16 | 176 / 112 |
| conv18_19 (frame 15) / save | 2 / 1 | 814 / 33 |
| stg_out (STG of one output phase, capture fence) | 4 | 1,100 |
| **total** | **178** | **46,628** |

The host simulator's own cost model gives 46,468 for the same launches; the whole difference is in `stg_out`
(940 against 1,100: the capture fence). Both models count LDG as patches + 2 = 12 cycles per plane, STG as
patches + 1 and pipelined WEST as bits + 2 at this size; S / SI as bits, SEXT, NEWS N / E / S as bits, P-type and
XOP as 1, a REPEAT header as 2. Those per-instruction costs are RTL-checked on the io-boost image and in the
private fork's kernel-timing tests. Neither model contains the launch-to-launch seams of the command list.

## 4. The command list of one output

Built once at start-up (`Path::build_update`) and stored at store byte 65,536 (191 commands, 3,072 bytes):

```
LAUNCH reset
round 0:  4 x { FETCH.CHIP packet p of round 0 ; LAUNCH ldg[p] }                     p = 0..3
          LAUNCH prepare ; LAUNCH taps[0..15] ; LAUNCH stage[0..15]
          frames 0..6:  LAUNCH move[t], copies, conv16, conv17, gate, update
                        (after frame 5's update: the 4 FETCH.CHIPs of round 1, into the free frame slots)
round 1:  4 x LAUNCH ldg[p] ; prepare ; taps[0..15] ; stage[0..15]
          frames 7..15: as above; frame 15: ..., gate, conv18, conv19, save, update
output:   4 x { LAUNCH stg_out[q] ; UNLOAD.DRAM rows 16..47, words 4..11 (the 32 x 32 window at R) }
          (the last UNLOAD closes the receive: 4,096 bytes)
END
```

FETCH.CHIP of packet p of round r: base = 9,216 r + 48 p, row stride 192 (PE row y reads store row 4y + p), SX 1,
MR 48, MCW 4 (12-pixel beats), watermark = the end of the round, 9,216 (r + 1). The store image of a round is the
round's packed frames side by side: row 64 Ty + y, bytes 16 Tx … 16 Tx + 15 hold frame row y of tile (Ty, Tx).
With MR 48, PE rows 48–59 (outside the tiles) receive repeated rows that nothing reads.

## 5. Exactly what is timed (`Path::update`)

One timed unit is one output: 16 float frames in DRAM to the int8 64 × 64 output in DRAM.

**Inside the timed interval**, in order:

1. `rx_arm`, `STORE_WPTR = 0`, `list_start` of the stored update list;
2. for each round and tile row: the CPU **sign-quantises and packs** that row's frames (NEON on aarch64,
   `pack.hpp`) into the TX buffer, then one 3 KB store DMA. Round 0's pack (seven frames) is on the critical
   path: the array waits at its first FETCH.CHIP. Round 1's pack and DMA overlap round 0 on the array;
3. `list_wait`, `rx_wait`, `store_wait` (the rest of the list, the output DMA, the last store DMA);
4. the CPU unpack of the four 32 × 32 output phases into the int8 64 × 64 image.

Board medians of these phases (`iob.json` of the cereals-v1 energy run): pack 122.7 µs, load 7.5 µs, tail
175.1 µs, unpack 3.3 µs, total 309.5 µs.

**Outside the timed interval:**

- start-up: driver, kernel generation and upload, the constant planes (masks and K, by the legacy DMA path),
  both command lists into the store;
- every check (steps 1–3 of `main`, and the window check). Since commit 58e6300c (`check_every`) every timed output
  is checked against `expected.i8` in the gap between two timed units; the 24 October binary checked only the last
  output of each window;
- the windows harness's bookkeeping between outputs. On the board the stream runs at a sustained 312.7 µs per output
  against the 310.8 µs median without the per-output check (24 October), and at 335.2 µs with it (25 October): the
  check adds about 22 µs of untimed host work per output.

## 6. How correctness is checked (`pixelrnn_m1.cpp`, `main`)

1. **Step by step**, on the legacy DMA path (the same kernels, one `kc_run` each): every bundle sequence; every
   frame's staged mosaic, mosaic at R, gate and hidden state against `expected.i8`; the final output.
2. **The timed path**: every bundle sequence through `Path::update`; then an untimed full readback list (the
   frame-15 gate and hidden state; every PE outside R must be zero) and the fetched-layout check (the bytes each
   FETCH.CHIP delivers equal the legacy packets).
3. **Corpus** (optional arguments): N_RANDOM seeded random sequences (`random_frame`, as `pixelrnn_corpus.cpp`)
   and every sequence of the evaluation bundle, through `Path::update`, against the CPU reference (and
   `expected_final.i8`).

Exit status 0 and `PIXELRNN M1 PASS` only if every check passes.

## 7. Results

### 7.1 Board (KV260, 200 MHz)

| Session | Image | Median time per output in a continuous stream | Sustained period | Energy per output (above idle) |
|---|---|--:|--:|--:|
| `final_board_20261025` (every output checked; the reported row) | cereals-v1 (`cereals_lv1_200mhz`) | **0.3108 ms** (447,628 outputs, 5 × 30 s) | 0.3352 ms | 1.773 mJ (0.340 mJ above B1, 0.712 mJ above B0) |
| `lv1_board_20261024` (last output of each window checked) | cereals-v1 (`cereals_lv1_200mhz`) | 0.3108 ms (479,620 outputs, 5 × 30 s) | 0.3127 ms | 1.681 mJ (0.347 mJ above B1) |
| `v1_ports_board_20261024` | iob60 (`cereals_iob60_200mhz`) | 0.3115 ms (478,380 outputs) | 0.314 ms | 1.717 mJ (0.381 mJ) |

Both in `research/paper/cereals_v1_2026_10/results/<session>/` (`README.md`, `energy_report.txt`,
`logs/correct_pixelrnn.log`). The board binary was byte-identical in both sessions (sha256 `fcd9e764…`,
`logs/binaries.sha256`). Correctness on the board, in both sessions: the bundle step by step and through the
list (835,584 values; 46,368 outside-region zeros) and 1,106 sequences (1,000 random with seed 20261024, and the
106 TULIPS1 evaluation sequences) bit-exact: `PIXELRNN M1 PASS`.

The comparison with the A53 and the Jetson GPUs is in [`../README.md`](../README.md). The 25 October binary
(`4db7201a…`, built on the board from commit 0a969cc0) also passed the full correctness check (`PIXELRNN M1 PASS`).

### 7.2 Host simulator and model: array cycles per output

| Size | Host simulator | `timing.py` | IMEM words |
|---|--:|--:|--:|
| 60 × 60 (PPA 10) | 46,468 | 46,628 | 6,673 |
| 48 × 48 (PPA 8, same generator) | 49,908 | 49,940 | 7,048 |

At 48 × 48 the staging regions overflow more (staging 1,856 words) and round 0 uses tiles 0–6. A 48 × 48 io-boost
image fetches 8-pixel beats, so its FETCH column period would be MCW = 6, not 4: the 48 × 48 build is a
regression check in the host simulator only.

### 7.3 Design history (for the record; not reproducible from the current source)

Host-simulator array cycles at 60 × 60 as each change was committed (the simulator then used the 48 × 48 LDG and
STG costs). For scale: the 48 × 48 PixelRNN-XOP runner took 122,428 cycles on board image iob3 (model = RTL,
`cereals-io-boost/build/profiling-iob3/REPORT.md`).

| Version (commit) | Array cycles |
|---|--:|
| uniform taps, no shared terms (5c3ba359) | 58,118 |
| shared tap terms (61a2c60f) | 49,382 |
| no copy REGION masks (a92d668d) | 48,360 |
| shared popcount chunks (a92d668d) | 46,024 |

## 8. Reproduction

From the repository root.

```bash
make -C software/pixelrnn/cereals            # host simulator (pixelrnn-m1-sim-ppa10) and board build, build/software_pixelrnn/cereals/
make -C software/pixelrnn/cereals check      # strict host simulator: bundle, 1,000 random, 106 TULIPS1 -> PIXELRNN M1 PASS
make -C software/pixelrnn/cereals cycles     # timing.py model of the programs check emitted: total 46628 cycles
make -C software/pixelrnn/cereals PPA=8 check cycles    # the 48 x 48 regression (49,908 / 49,940)
```

`make check` runs, with `CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1` and `M1_EMIT` set,
`pixelrnn-m1-sim-ppa10 BUNDLE OUT 1e-9 1 1000 20261024 EVAL` (bundles: `BUNDLE=build/pixelrnn-packed`,
`EVAL=build/pixelrnn-evaluation`, written there by `../reference/evaluate.py prepare` or a link to an existing copy;
both overridable). Run arguments: `BUNDLE OUT SECONDS WINDOWS [N_RANDOM SEED [EVAL_BUNDLE]]`. A tiny SECONDS (1e-9) gives one output
per window, which keeps host-simulator runs short.

Board (KV260, cereals-v1 or iob60 image loaded at 200 MHz, the io-boost module with tx_bytes ≥ 48 KB and
rx_bytes ≥ 21.6 KB, health check passed, no other accelerator client; work in `/tmp`):

```bash
software/pixelrnn/cereals/build.sh bin native 10    # g++ -O3 -mcpu=cortex-a53 -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN
taskset -c 0-3 bin/pixelrnn-m1-ppa10 data/pixelrnn-packed out/correct 2 1 1000 20261024 data/pixelrnn-evaluation
taskset -c 0-3 bin/pixelrnn-m1-ppa10 data/pixelrnn-packed out/energy 30 5     # the timing / energy windows
```

The session scripts that produced the numbers above are in
`research/paper/cereals_v1_2026_10/results/lv1_board_20261024/harness/` (`build_lv1.sh`, `correct_lv1.sh`,
`energy_lv1.sh`, `energy_report.py`) and in `v1_ports_board_20261024/harness/`.

### Build switches

| Switch | Effect | Used by the reported results |
|---|---|---|
| `build.sh … sim PPA` | host simulator of the iob60 image (`-DCEREALS_HOST_SIM -DCEREALS_IOB60`), PPA 10 or 8 | host-simulator rows |
| `build.sh … native 10` | KV260 build: `-DCEREALS_LINUX -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN` (the "final2" transport), `-mcpu=cortex-a53` on aarch64 | every board row |
| `M1_EMIT=DIR` (environment; host simulator only) | writes `programs.txt` and `launches.txt` for `model_cycles.py` | the `timing.py` column |
| `-DM1_PACK_SCALAR` | scalar pack and unpack on aarch64 (testing only; the board ran NEON, `"pack":"neon"` in `iob.json`) | none |

## 9. Files

| File | Contents |
|---|---|
| `m1.hpp` | geometry, plane map, the kernel generator (prepare, shared-term taps, staging planner, recurrence), constant planes |
| `pixelrnn_m1.cpp` | the runner: start-up, step-by-step check, command lists, the timed update, verification, timing windows |
| `pack.hpp` | sign pack of the input and unpack of the output, NEON and scalar, with a start-up self-test |
| `build.sh` | builds: `sim` (host simulator) or `native` (board); every compiler flag is here |
| `Makefile` | `make`, `make check`, `make cycles` (calls `build.sh`) |
| `model_cycles.py` | the `timing.py` model of the emitted programs |

## 10. Points a reviewer may raise

- The programs and the command list of this runner have not been replayed on the RTL simulator. The cycle models
  are per-instruction calibrations; the board result is the end-to-end evidence.
- Back-to-back dependent macros remain in the recurrent popcounts, as in the 48 × 48 XOP kernels; both board
  sessions are bit-exact on every checked output.
- The host pack of round 0 (seven frames, about 54 µs of the 123 µs pack) is on the critical path. Packing it on
  more than one A53 core would shorten the output time; it is not done here.

## Identity of the move

Moved from `examples/pixelrnn/iob60/` with `git mv` (commit 87e365f1); only include paths, comments and the build
script's paths changed. `build/software_pixelrnn_identity/` (`scripts/cereals.sh`, `scripts/compare.sh`,
`compare.txt`) builds the program from a `git archive` of the commit before (dbed1560) and from that tree with the
moved files, links a `--wrap` shim that logs every uploaded kernel word, every command-list byte, every DMA frame and
receive and the simulator's cycle counter at each, and runs the bundle, 1,000 random and 106 TULIPS1 sequences at
60 × 60 and 48 × 48. The logs, the emitted programs and launch sequences, the `timing.py` cycles, `correctness.json`
and stdout are byte-identical before and after; both build targets compile.
