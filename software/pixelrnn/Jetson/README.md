# PixelRNN on the Jetson GPUs

**Scope.** This is the GPU port whose Jetson Nano and AGX Orin numbers the comparison reports: version 2 of Nicholas
Fry's port (cereals-benchmarks, commit `1318bf3`, `jetson/src/pixelrnn_gpu_v2.cu`), restructured here for review.
It runs the same task and size as Cereals v1's PixelRNN: 16 frames of 64 × 64 per output, the same bundle and
weights. The Jetson timings and energies below were taken with the measured build on the boards; they cannot be
re-taken from this tree, which has no Jetson attached. What this folder proves instead is that its code compiles
to the same GPU code and issues the same CUDA calls as the measured code ([Identity](#identity)).

## Results (from cereals-benchmarks)

Time per output at fixed clocks; energy per output at default clocks, module input power (`docs/protocol.md` there).
"Above idle" subtracts the board's idle power with nothing running (Nano 2.1 W, Orin 6.3 W).

| Board, power mode | Variant | Time (ms) | Energy, total (mJ) | Above idle (mJ) | Run folder (`jetson/results/2026-10-22_campaign5_profiled_mappings/`) |
|---|---|---:|---:|---:|---|
| Jetson Nano, MAXN | `graph 16 batched f32x4 loop` | 0.531 | 3.00 | 1.72 | `nano_run2/mode0-{fixed,dvfs}-pixelrnn-v2-best-x4` |
| Jetson Nano, 5 W | same | 0.783 | 2.92 | 1.20 | `nano_run2/mode1-{fixed,dvfs}-pixelrnn-v2-best-x4` |
| AGX Orin, MAXN | `graph 8 batched f32 unrolled` | 0.079 | 1.71 | 1.16 | `orin/mode0-{fixed,dvfs}-pixelrnn-v2-best-cg8` |

Every run passed its correctness check before timing and again after the windows (`correctness.json`: 3,960,832
values, 0 mismatches).

### Clocks, rails and binaries

**Time and energy come from different runs.** Each row is two runs of the same binary: the time from the run at
fixed clocks (`mode*-fixed-*`, `jetson_clocks`: GPU, CPU and memory at the power mode's maximum), the energy from a
separate run at the default clock scaling (`mode*-dvfs-*`, DVFS, as deployed). The fixed-clock runs logged power too;
their energies, with the same statistic (median of the five window values), are:

| Board, power mode | Fixed clocks: total / above idle (mJ) | Default DVFS, reported: total / above idle (mJ) | DVFS run's own time (ms) |
|---|--:|--:|--:|
| Jetson Nano, MAXN | 2.82 / 1.47 | 3.00 / 1.72 | 0.609 |
| Jetson Nano, 5 W | 2.79 / 1.08 | 2.92 / 1.20 | 0.845 |
| AGX Orin, MAXN | 1.72 / 0.91 | 1.71 / 1.16 | 0.080 |

**Rails.** Jetson Nano: `POM_5V_IN`, the INA3221 channel on the module's 5 V input (`in_power0_input`). AGX Orin:
`VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`, three INA3221 channels (voltage × current); the fourth channel,
`VDDQ_VDD2_1V8AO`, is logged in `rails.csv` but not summed (`jetson_run.py`, `ORIN_MODULE`). The KV260 rows use the
INA260 on VCC_SOM. These rail sets cover different parts of each board (what sits on the module, which regulators'
losses fall inside the measured rail); none includes the carrier board, but their coverage is not equivalent, and
every cross-platform energy ratio carries that difference.

**Which binaries.** The numbers come from binaries built on the boards and never rebuilt here: they are identified by
cereals-benchmarks commit `1318bf3` (the source this folder was made from) and the binary SHA-256 each run's
`manifest.json` records ([Which variant each Jetson ran](#which-variant-each-jetson-ran)); no rebuild of that source
was compared with them (the boards' CUDA 10.2 and 12.2 toolchains are not available here). All three rows come from
campaign 5, which ran on 22 October after cereals-benchmarks' first commit (`2a011cb`; the result folders were first
committed in `beec755`, 21:33 +0100) with the source frozen beside the binaries in `bin_src/`, byte-identical to
`1318bf3`. The fixed-clock and DVFS runs of each row used the same binary (same SHA-256). SHA-256 of the reported
runs' `manifest.json` files (cereals-benchmarks `jetson/results/`):

| Run folder | `manifest.json` SHA-256 |
|---|---|
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode0-fixed-pixelrnn-v2-best-x4` | `e0dfd48dbe186fde1cd18787a9d51ca60d8944e06646725908745e9cdb53f4cc` |
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode0-dvfs-pixelrnn-v2-best-x4` | `058bc6adb35cbf6bf4ea652aac5a8e60699df1c7648f7e49cc4fc45dc4cd0fb6` |
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode1-fixed-pixelrnn-v2-best-x4` | `709fc38854e1705751406e4f5942570363ba1411670b5bd386d5f8fd21023a18` |
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode1-dvfs-pixelrnn-v2-best-x4` | `84684e81e033c547229aa6277f72a8a60eb5ea4519ad214e802dd462ec71297a` |
| `2026-10-22_campaign5_profiled_mappings/orin/mode0-fixed-pixelrnn-v2-best-cg8` | `86a561dc939f08813b105b889fe6b2346d5d85fe7bbc68682787b6525846b52d` |
| `2026-10-22_campaign5_profiled_mappings/orin/mode0-dvfs-pixelrnn-v2-best-cg8` | `1ba2c74d13ed12de1ad25ce392726a2096053d66753a59f2e08b3f256efaa7ce` |

## What is timed

| | |
|---|---|
| Input in memory when timing starts | the sequence's 16 float frames (64 × 64 each) in device memory, uploaded once before timing (on a Jetson, device memory is the same DRAM as host memory, where a camera's DMA would leave the frames) |
| Output in memory when timing stops | the final 64 × 64 int8 output ("latent") in pinned, mapped host memory, written there by the last kernel |
| One output | one `cudaGraphLaunch` of the sequence's graph (reset, the batched CNN, 16 recurrent steps: 18 kernels) and `cudaStreamSynchronize` |
| Excluded (one-time set-up) | reading the bundle, uploading weights and frames, allocation, graph capture and instantiation (one graph per corpus sequence), the correctness checks |
| Excluded (as on every platform) | the classifier on the latent |
| Statistic | the median time per output over five 30 s windows of back-to-back outputs (`gpu::benchmark`, `timing.csv`), after one warm-up output; the corpus's 3 sequences in turn |
| Clocks | time with `jetson_clocks` (GPU, CPU and memory fixed at the power mode's maximum); energy with the default clock scaling (DVFS), as deployed |
| Energy | module input power sampled every 20 ms on CLOCK_MONOTONIC (`jetson_run.py`), integrated per window over the outputs' span, divided by the outputs; above idle subtracts the mean power of a 5 s idle window recorded just before |

The harness, the runner and the campaign scripts are in [`../../common/jetson_harness/`](../../common/jetson_harness/).

## Which variant each Jetson ran

Each option was kept only if it measured faster on that board (cereals-benchmarks `analysis/gpu_profiling/REPORT.md`).

| | Jetson Nano (sm_53, CUDA 10.2) | AGX Orin (sm_87, CUDA 12.2) |
|---|---|---|
| Command (`{OUT}` = run folder) | `pixelrnn_gpu_v2 build/pixelrnn-packed {OUT} bench 30 5 graph 16 batched f32x4 loop` | `pixelrnn_gpu_v2 build/pixelrnn-packed {OUT} bench 30 5 graph 8 batched f32 unrolled` |
| CNN | all 16 frames in one launch, one block per frame with all 16 channels (`cnn<16, true>`, grid 1 × 16), channels in a loop | all 16 frames in one launch, two blocks per frame of 8 channels (`cnn<8, false>`, grid 2 × 16), unrolled |
| Recurrent step | `recurrent_px<4>`: float tiles, 4 pixels per thread, grid 4 | `recurrent<float>`: float tiles, 1 pixel per thread, grid 16 |
| Binary (SHA-256, from the run's `manifest.json`) | `7c220b31847a38599cefa54075226ef865bf19937459e338cc722eabfa5e39a4` | `dc0bf697d1f7d92ab1cf2c6af4974f2d37e00a42c53f3fabbc79beecc81d9791` |
| Built from | `jetson/results/2026-10-22_campaign5_profiled_mappings/bin_src/nano/pixelrnn_gpu_v2.cu` | `.../bin_src/orin/pixelrnn_gpu_v2.cu` |

Both `bin_src` copies are byte-identical to `jetson/src/pixelrnn_gpu_v2.cu` at `1318bf3`, the file this folder was
made from. Flags: `-O3 -std=c++14 -arch=sm_53|sm_87 -Xcompiler -Wall,-Wextra` (`analysis/gpu_profiling/tools/build_prof.sh`,
`build_orin2.sh`).

## Kernels

All arithmetic is exact: every operand is −1, 0 or +1, every sum has 25 terms (|sum| ≤ 25), so FP32 FMA gives the
integer result bit for bit (`pixelrnn_kernels.cuh` explains each step).

| Kernel | What it computes | Launch (Nano / Orin) |
|---|---|---|
| `reset_hidden` | hidden state = +1 everywhere (start of a sequence) | 16 × 256 / same |
| `cnn<CG, LOOP>` | per frame: sign of the picture into a zero-padded 68 × 68 shared tile; per thread one 4 × 4 pooling cell: for each of the block's CG channels, 16 5 × 5 correlations, their maximum, +1 if ≥ 1 else −1, into that channel's 16 × 16 quadrant of the 64 × 64 mosaic | `<16, true>` (1, 16) × 256 / `<8, false>` (2, 16) × 256 |
| `recurrent<Tile>` | per pixel: the four 5 × 5 correlations (gate and output, from mosaic and hidden state), output = output sums (last frame only), new hidden = old × sign(gate sums), ping-pong buffers | — / `<float>` 16 × 256, × 16 frames |
| `recurrent_px<PX>` | the same, each thread PX adjacent pixels of a row (fewer shared loads per FMA) | `<4>` 4 × 256, × 16 frames / — |

The program also contains the variants that were measured and not kept (`stream`, `frame` order, `i8` tiles,
`f32x2`, other channel groups) and the `profile` mode of the profiling study; they are selected only by the command
line, and keeping them keeps the compiled program identical to the measured one.

## Files

| File | What it is |
|---|---|
| `pixelrnn_gpu_v2.cu` | host side: options, the `Gpu` state and the launch sequence (`Gpu::sequence` is the timed work), the checks, the timed region, the profile mode |
| `pixelrnn_kernels.cuh` | device side: the weights in constant memory and the four kernels, each documented (formula, thread mapping, layout, exactness) |
| `Makefile` | `make` builds `build/jetson/pixelrnn/pixelrnn_gpu_v2`; `make check` runs the correctness check of both measured variants on the local GPU |

## Inputs

The bundle `build/pixelrnn-packed` (the 30 Sep release's `workload-inputs.tar.gz`; generator
[`software/pixelrnn/reference/export.py`](../reference/export.py), see [`../../common/data/README.md`](../../common/data/README.md)).
`software/common/jetson_harness/inputs.sh` links it into `build/jetson_inputs/` and checks the hashes.

| File | Layout | SHA-256 |
|---|---|---|
| `weights.i8` | 500 int8 (±1): 16 CNN kernels of 5 × 5, then mosaic→gate, hidden→gate, mosaic→out, hidden→out | `d001fb143bfaf21955417a14f1c9d768def65de76b25312179881e78bccf220e` |
| `inputs.f32` | float32, 3 sequences × 16 frames × 64 × 64, row-major | `e5fcc5f186393bfac408479accd37f9d795a01c258f784a04fca71e44e2494a7` |
| `expected.i8` | int8, per frame 23 planes of 64 × 64: the 16 convolution planes, the mosaic (plane 16), the output (20) and the new hidden state (22) | `7741095c9f96b47884ebe58f40c7d3d92fb5695c2bf88ac8d293a330ec2940b6` |

The check compares every frame's convolutions, mosaic, output and hidden state, every frame's mosaic from the batched
CNN, and the timed path's latent (3,956,736 values in `verify` mode; `bench` adds the post-window check).

## Build and check

```bash
software/common/jetson_harness/inputs.sh      # once: build/jetson_inputs
make -C software/pixelrnn/Jetson check        # builds for the local GPU, runs both measured variants' checks
```

## Identity

Restructuring allowed only comments, file splitting and ordering, not changes to device code or to the host's CUDA
calls. The proof (scripts and outputs in `build/software_jetson_identity/`, run 25 October 2026 with the local nvcc,
CUDA 13.4, and an RTX 5080):

| Check | Result |
|---|---|
| SASS of every kernel (`cuobjdump -sass`), original against this folder, `sm_87` (Orin), `sm_75` (stand-in for the Nano: CUDA 13.4 no longer targets `sm_53`; `sm_75` is its oldest architecture) and `sm_120` | 15 of 15 kernels identical on each |
| PTX (`cuobjdump -xptx`), whole text and per entry | identical on each architecture |
| Resource usage per kernel (registers, shared, local, constant memory) | identical |
| Host-side CUDA call trace (`tools/api_trace.cpp`, an LD_PRELOAD interposer) of one `bench` run of each measured variant: every allocation, copy (with a hash of the bytes), launch (grid, block, shared memory, stream, every argument), graph capture (every node and its arguments), graph launch and synchronisation, with the hash of the mapped output after each synchronisation | identical, line for line (1,106 lines per variant) |
| The port's own correctness check, both variants, on the RTX 5080 | PASS on both sides, 3,956,736 values each |

The only normalisation is nvcc's per-file tag in mangled names (`_GLOBAL__N__<hash>_…`, `_INTERNAL_<hash>_…`), which
hashes the source file's path. A negative control (`negative_test.sh`) shows the tools catch a one-character device
change (`>=` to `>` in `recurrent_px`: two kernels' SASS differ, the check fails) and one extra host call (the trace
differs, the SASS does not).

What could not be shown here: the SASS of the Jetsons' own compilers (CUDA 10.2 for `sm_53`, 12.2 for `sm_87`). The
argument is that the compiler sees the same device code: identical PTX and SASS from one compiler for three
architectures, with only comments and file boundaries changed in the source. Kept for that reason: the constant
`W[500]` (int8 weights) is uploaded but read by no kernel; removing it would move `WF` in constant memory.
