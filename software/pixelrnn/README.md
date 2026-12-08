# PixelRNN: binary recurrent encoder

**Scope, first.** All three platforms run the same task at the same size: 16 sign-quantised 64 × 64 frames, the
published ±1 weights, one 64 × 64 int8 output per sequence. All three are checked against the same reference
([`reference/`](reference/README.md)).
- **Cereals** and the **A53** were measured on the same KV260 with the same INA260 (VCC_SOM) protocol.
- The reported **Cereals and A53 numbers** were re-measured from this tree's source (fork commit `5874f933`) in one
  board session, [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (audit B3).
- The **Jetson** numbers are Nicholas Fry's measurements (cereals-benchmarks `1318bf3`). They use a different power
  rail (module input) and clock policy, and cannot be re-taken here. The GPU port computes the correlations with FP32
  FMA (exact, because every operand is −1, 0 or +1), not with bit-level popcounts as Cereals and the A53 do.
- The workload is small and partly co-designed for the 60 × 60 array (64 × 64 fits a 3 × 3 grid of 16 × 16 tiles;
  audit finding 7).

## The task

The PixelRNN encoder (So et al., CVPR 2024, the released `lips_no_noise.pt` checkpoint, no retraining):
1. The sign of each 64 × 64 input frame (−1, 0, +1).
2. A 16-channel binary (±1) 5 × 5 CNN.
3. 4 × 4 max-pool and threshold into a 64 × 64 ±1 mosaic.
4. The `rnn_1_qt` recurrence with h = +1 at the start of each sequence: gate = sign(conv16(mosaic) + conv17(h)), and
   h ← h · gate.
5. Output conv18(mosaic) + conv19(h) of frame 15, int8 in [−50, 50].

One unit is one 16-frame sequence → one output. The four-class classifier after the encoder is outside every
reported interval. Full contract: [`reference/README.md`](reference/README.md).

| Folder | Contents |
|---|---|
| [`reference/`](reference/README.md) | The NumPy reference, the bundle generators (`export.py`, `evaluate.py`), `make check` (the bundles re-derived byte for byte) |
| [`cereals/`](cereals/README.md) | The measured Cereals program, the frame-parallel "M1" mapping on 60 × 60 PEs: kernel generator `m1.hpp`, runner `pixelrnn_m1.cpp`, `make` / `make check` |
| [`ARM_A53/`](ARM_A53/README.md) | The measured A53 baseline `pixelrnn-opt-q-encoder` (bit-sliced, 4 threads) |
| [`Jetson/`](Jetson/README.md) | The GPU port measured on the Jetson Nano and AGX Orin (N. Fry, cereals-benchmarks) |

## Contract on each platform

| | Cereals v1 (KV260 PL, 200 MHz) | Arm Cortex-A53 × 4 (KV260, 1.333 GHz) | Jetson Nano / AGX Orin |
|---|---|---|---|
| Program | `cereals/` `pixelrnn-m1-ppa10` | `ARM_A53/` `a53-pixelrnn pixelrnn-opt-q-encoder` (encoder form) | `Jetson/` `pixelrnn_gpu_v2 … bench` (variant per board, [`Jetson/README.md`](Jetson/README.md)) |
| Input in memory when timing starts | the sequence's 16 × 64 × 64 float32 frames in DRAM (host RAM) | the same, in RAM | the same 16 float frames in device memory (on a Jetson the same DRAM), uploaded before timing |
| Output in memory when timing stops | the 64 × 64 int8 output in host RAM | the 64 × 64 int8 output in RAM | the 64 × 64 int8 output in pinned, mapped host memory |
| Inside the interval | CPU sign-pack (NEON) of the frames into the TX buffer; input DMA into the accelerator's store; the stored command list (178 kernel launches); output DMA with cache invalidation; CPU unpack | sign quantisation, the bit-sliced CNN and recurrence on 4 threads (OpenMP) | one `cudaGraphLaunch` (reset, the batched CNN, 16 recurrent steps: 18 kernels) and `cudaStreamSynchronize` |
| Excluded | start-up (driver, kernel generation and upload, constant planes, command lists); all checks; the classifier | loading the bundle, weight preprocessing (constructor), verification; the classifier | reading the bundle, uploads, allocation, graph capture; the checks; the classifier |
| Checked | every timed output bit-exact against `expected.i8`, between timed units; before that 1,106 sequences (1,000 random, 106 TULIPS1) | every bundle frame and 32 random sequences, before timing ("verified before timing") | before timing and again after the windows |
| Statistic | median time per output over 5 × 30 s windows (window medians' median); sustained = window span / outputs | the same, from `run.py`'s timing pass (no sampler running) | median time per output over 5 × 30 s windows at fixed clocks (`jetson_clocks`) |
| Power | INA260 on VCC_SOM, hwmon polled every 2 ms (`ina260_logger.py`, a separate process; the sensor updates every ~8.8 ms) | INA260 on VCC_SOM, hwmon: the energy pass, a separate nice-19 process every 50 ms (the 25 Oct runs: 20 ms, inside the runner) | module input power, 20 ms, default clocks (DVFS) |

**Energy definitions** (per output, per window, median over the windows):
- **total** = ∫P / outputs;
- **above B1** = (∫P − B1 · T) / outputs, where B1 = idle with the Cereals image loaded (4.2429 ± 0.0099 W in the
  final session);
- **above B0** = (∫P − B0 · T) / outputs, where B0 = idle with the PL empty (3.1572 ± 0.0045 W in the final session);
- B1 − B0 = 1.086 W is the PL's own idle power, which Cereals carries.

The A53 runs had the PL empty, so B0 is their idle; B1 does not apply to them. The Jetsons' "above idle" subtracts the
board's idle with nothing running, measured on another rail; it is the nearest analogue of B0.

## Results

Reported numbers: the final session, [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (Cereals and A53 in one session, every
Cereals output checked, the A53 verified before timing). Ratios are A53 / Cereals, recomputed from the session's
`final.json`.

| Platform | ms per output, median / sustained | window spread | mean W | mJ total | mJ above B1 | mJ above B0 (Jetson: above board idle) | Evidence |
|---|--:|--:|--:|--:|--:|--:|---|
| **Cereals v1**, 60 × 60, 200 MHz | **0.3108** / 0.3346 | 0.09 % | 5.300 | **1.773** | 0.353 | **0.717** | [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md): 448,291 outputs, every one checked |
| **A53**, `pixelrnn-opt-q-encoder`, 4 threads ACTIVE, PL empty | **0.4822** / 0.4882 | 0.10 % | 4.115 | **2.034** | – | 0.473 | same; 47,616,000 values verified before timing |
| A53, same, 1 thread ACTIVE (lowest energy above B0) | 1.8528 / 1.8549 | 0.01 % | 3.384 | 6.327 | – | **0.423** | same |
| Cereals v1, earlier session | 0.3108 / 0.3352 | | | 1.773 | 0.340 | 0.712 | [`final_board_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md) (A): 447,628 outputs, every one checked |
| Cereals v1, first session | 0.3108 / 0.3127 | | | 1.681 | 0.347 | 0.691 (derived) | [`lv1_board_20261024`](../../research/paper/cereals_v1_2026_10/results/lv1_board_20261024/README.md): 479,620 outputs, last of each window checked |
| A53 4t ACTIVE, earlier session (pre-move binary `01195a23…`) | 0.4851 / 0.5444 | | | 2.228 | – | 0.505 | [`final_board_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md) (B) |
| A53, `pixelrnn-opt-encoder` (uint64 form), 4t ACTIVE, earlier session | 0.5261 / 0.5901 | | | 2.395 | – | 0.528 | same; not re-measured (dropped for time) |
| A53, superseded int16 baseline (`examples/baselines`) | 10.28 | | | | | | same; not the comparison |
| Jetson Nano, MAXN | 0.531 | | | 3.00 | – | 1.72 | cereals-benchmarks `docs/results.md`; [`Jetson/README.md`](Jetson/README.md) |
| Jetson Nano, 5 W | 0.783 | | | 2.92 | – | 1.20 | same |
| AGX Orin, MAXN | 0.079 | | | 1.71 | – | 1.16 | same |

Notes on the table:
- The window spread is that of the sustained time over the 5 windows.
- Cereals checks every output between timed units, which adds untimed host work per output: the median is
  unchanged, the sustained period and the total energy include it.
- The A53's lowest-energy configuration of the two measured (4 threads ACTIVE, 1 thread ACTIVE; PASSIVE was dropped
  during the session, [`../README.md`](../README.md), "Energy") is 4 threads for total energy and 1 thread above B0.
  The A53 code is about 1.9× from a simple throughput bound ([`../README.md`](../README.md), "Optimisation effort").
- The Jetson energies are from default-DVFS runs, the times from separate fixed-clock runs (Nano MAXN at fixed clocks:
  2.82 mJ); module input power, not VCC_SOM ([`Jetson/README.md`](Jetson/README.md)).
- Idle readings carry an uncertainty (B1 = 4.2429 ± 0.0099 W, B0 = 3.1572 ± 0.0045 W); an idle error δ moves an
  above-idle value by δ × the sustained time per output ([`../README.md`](../README.md), "Idle uncertainty").
- Cereals's 0.3108 ms splits into a CPU pack of 122.7 µs (round 0's seven frames on the critical path) and an
  array-and-DMA tail of 175.1 µs ([`cereals/README.md`](cereals/README.md), section 5). In the host simulator the
  array alone takes 46,468 cycles per output (232 µs at 200 MHz).

### The honest comparison

- **Speed.** Cereals is **1.55× faster** than the competent A53 baseline at 4 threads (0.4822 / 0.3108; sustained
  0.4882 / 0.3346 = 1.46×). The Jetson Nano (MAXN) is 1.71× slower than Cereals (0.531 / 0.3108); the AGX Orin is
  3.9× faster (0.3108 / 0.079).
- **Total energy.** Cereals uses **1.15× less** total VCC_SOM energy per output than the A53's lowest-total
  configuration, 4 threads (2.034 / 1.773).
- **Above B0, the A53 uses less.** Its lowest, 0.423 mJ at 1 thread, is **0.59×** of Cereals's 0.717 mJ (0.66× at
  4 threads: 0.473 / 0.717): Cereals carries the PL's 1.09 W idle, the A53 runs nothing extra.
- **Earlier factors.** The earlier 33× factor came from the superseded int16 A53 baseline (10.28 ms; audit finding 1).
- **Jetson.** The Jetson figures are not directly comparable in energy (another rail, another idle). Their speed is
  that of an FP32-FMA port: no bit-sliced or popcount GPU port was written.

## Data

| Bundle | Used by | SHA-256 |
|---|---|---|
| `build/pixelrnn-packed` (3 sequences; every frame's 23 maps in `expected.i8`) | timing on all three platforms; checks | `weights.i8` `d001fb14…`, `inputs.f32` `e5fcc5f1…`, `expected.i8` `7741095c…` |
| `build/pixelrnn-evaluation` (106 TULIPS1 sequences, `expected_final.i8`; `reference/evaluate.py prepare`, or a link to an existing copy) | Cereals and A53 checks | `inputs.f32` `b5c8f3c5…`, `expected_final.i8` `fdf404f4…` |

Full hashes: [`../common/data/README.md`](../common/data/README.md). Generators and provenance:
[`reference/README.md`](reference/README.md). The timed stream cycles through the three diagnostic sequences on every
platform.

## Reproduce

```bash
# Workstation checks
make -C software/pixelrnn/reference check       # bundles = reference.py, byte for byte
make -C software/pixelrnn/cereals check       # Cereals host simulator: PIXELRNN M1 PASS (about 80 s)
make -C software/pixelrnn/ARM_A53 check         # A53 x86 + qemu-aarch64
make -C software/pixelrnn/Jetson check          # local GPU (see Jetson/README.md)
```

- **Board, Cereals** (KV260, cereals-v1 image at 200 MHz; health check first; work in `/tmp`):
  - `software/pixelrnn/cereals/build.sh bin native 10`, then
    `bin/pixelrnn-m1-ppa10 data/pixelrnn-packed out 30 5` under `taskset -c 0-3`, with power logged.
  - The exact session scripts of the reported run are in `final_board_v1_20261025/harness/` (`build_ws.sh`,
    `session_l.sh`, analysed by `analyze_final.py`); those of the earlier session in `final_board_20261025/harness/`.
- **Board, A53** (PL empty):
  - Build the package with `software/common/a53_harness/cereals_v1.py package`.
  - On the board, `sudo PL_EMPTY=1 WORKLOADS=pixelrnn-opt-q-encoder THREADS=4 POLICIES=ACTIVE ./run_v1.sh /tmp/cpu-v1/results`.
  - [`../common/a53_harness/README.md`](../common/a53_harness/README.md) has the details; the reported session is in
    `final_board_v1_20261025/harness/session_c2.sh`.
- **Jetson**: the measured commands per board are in [`Jetson/README.md`](Jetson/README.md); the timings are
  cereals-benchmarks'.

## Identity of the moves into this folder

`build/software_pixelrnn_identity/` holds the scripts and `compare.txt`; it is in the private fork's untracked `build/`
(`cereals-single-bram-fork`), not in this repository.
Before = a `git archive` of dbed1560; after = the same tree with the moved files.
- **Cereals**: the kernel words, command lists, DMA frames, outputs and both cycle models are byte-identical, at
  60 × 60 and at 48 × 48.
- **A53**: the binaries are byte-identical (x86 and the static aarch64 KV260 build), and so are the outputs. The earlier move from
  `examples/baselines` is proven in `build/software_a53_identity/`; there the timed PixelRNN kernels are
  instruction-identical to the board binary.
- **Jetson**: see [`Jetson/README.md`](Jetson/README.md).
