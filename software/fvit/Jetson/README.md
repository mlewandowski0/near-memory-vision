# fViT (tinySTT v4) on the Jetson GPUs

**Scope.** This is the GPU port whose Jetson Nano and AGX Orin numbers the comparison reports for fViT and fViT-small:
Nicholas Fry's port (cereals-benchmarks, commit `1318bf3`, `jetson/src/tinystt_gpu.cu`), restructured here for review.
It runs the same task and size as Cereals v1's fViT: the tinySTT v4 encoder, layout A — 100 tokens of 72 channels,
six heads of 12, MLP 144, latent 16 — at 6 passes (fViT) and 3 passes (fViT-small), with the same model archive.
Each platform is timed from its own preferred input layout (protocol decision of 25 October): the 100 × 108 int8
token pictures on the GPU, the padded token-picture rows (100 × 112) on the A53, the token mosaic on the KV260; the
tokeniser and any layout preparation are outside the timed interval on all three. The Jetson timings and
energies below were taken with the measured build on the boards; they cannot be re-taken from this tree, which has
no Jetson attached. What this folder proves instead is that its code compiles to the same GPU code and issues the
same CUDA calls as the measured code ([Identity](#identity)).

## Results (from cereals-benchmarks)

Time per output at fixed clocks; energy per output at default clocks, module input power (`docs/protocol.md` there).
"Above idle" subtracts the board's idle power with nothing running (Nano 2.1 W, Orin 6.3 W). Campaign
`jetson/results/2026-10-22_campaign3_fvit-tinystt-v4/` (`nano/`, `orin/`; run folders `mode{0,1}-{fixed,dvfs}-tinystt-p{6,3}`).

| Workload | Board, power mode | Variant | Time (ms) | Energy, total (mJ) | Above idle (mJ) |
|---|---|---|---:|---:|---:|
| fViT (6 passes) | Jetson Nano, MAXN | `6 single-int` | 1.740 | 12.04 | 7.83 |
| | Jetson Nano, 5 W | same | 2.624 | 11.23 | 5.50 |
| | AGX Orin, MAXN | `6 multi-dp4a 2 256 20` | 0.122 | 3.17 | 2.27 |
| fViT-small (3 passes) | Jetson Nano, MAXN | `3 single-int` | 0.918 | 6.31 | 4.09 |
| | Jetson Nano, 5 W | same | 1.386 | 5.97 | 2.82 |
| | AGX Orin, MAXN | `3 multi-dp4a 2 256 20` | 0.072 | 1.80 | 1.31 |

Every run passed its correctness check before timing and again after the windows (`correctness.json`: 1,116,000
values at 6 passes, 655,200 at 3, 0 mismatches).

### Clocks, rails and binaries

**Time and energy come from different runs.** Each row is two runs of the same binary: the time from the run at
fixed clocks (`mode*-fixed-*`, `jetson_clocks`: GPU, CPU and memory at the power mode's maximum), the energy from a
separate run at the default clock scaling (`mode*-dvfs-*`, DVFS, as deployed). The fixed-clock runs logged power too;
their energies, with the same statistic (median of the five window values), are:

| Workload, board, power mode | Fixed clocks: total / above idle (mJ) | Default DVFS, reported: total / above idle (mJ) | DVFS run's own time (ms) |
|---|--:|--:|--:|
| fViT, Jetson Nano, MAXN | 11.63 / 7.15 | 12.04 / 7.83 | 1.978 |
| fViT, Jetson Nano, 5 W | 10.74 / 4.95 | 11.23 / 5.50 | 2.840 |
| fViT, AGX Orin, MAXN | 3.19 / 1.94 | 3.17 / 2.27 | 0.133 |
| fViT-small, Jetson Nano, MAXN | 5.91 / 3.67 | 6.31 / 4.09 | 1.059 |
| fViT-small, Jetson Nano, 5 W | 5.65 / 2.58 | 5.97 / 2.82 | 1.523 |
| fViT-small, AGX Orin, MAXN | 1.77 / 1.04 | 1.80 / 1.31 | 0.074 |

**Rails.** Jetson Nano: `POM_5V_IN`, the INA3221 channel on the module's 5 V input (`in_power0_input`). AGX Orin:
`VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`, three INA3221 channels (voltage × current); the fourth channel,
`VDDQ_VDD2_1V8AO`, is logged in `rails.csv` but not summed (`jetson_run.py`, `ORIN_MODULE`). The KV260 rows use the
INA260 on VCC_SOM. These rail sets cover different parts of each board (what sits on the module, which regulators'
losses fall inside the measured rail); none includes the carrier board, but their coverage is not equivalent, and
every cross-platform energy ratio carries that difference.

**Which binaries.** The numbers come from binaries built on the boards and never rebuilt here: they are identified by
cereals-benchmarks commit `1318bf3` (the source this folder was made from) and the binary SHA-256 each run's
`manifest.json` records ([Which variant each Jetson ran](#which-variant-each-jetson-ran)); no rebuild of that source
was compared with them (the boards' CUDA 10.2 and 12.2 toolchains are not available here). Every row comes from
campaign 3, which ran on 22 October before cereals-benchmarks' first commit (`2a011cb`, 22 October 16:30 +0100,
which already contains the result folders); no copy of the source was frozen beside the binaries, and the measured
files (`jetson/src/tinystt_gpu.cu`, `gpu_common.hpp`) are unchanged between `2a011cb` and `1318bf3`. The fixed-clock
and DVFS runs of each row used the same binary (same SHA-256). SHA-256 of the reported runs' `manifest.json` files
(cereals-benchmarks `jetson/results/`):

| Run folder | `manifest.json` SHA-256 |
|---|---|
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode0-fixed-tinystt-p6` | `90314a6e619ec9d76782a311e5f0909a0638fd153876538497afe7c80c2e7342` |
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode0-dvfs-tinystt-p6` | `fcdf53d8f29c3258b593f4776db1d896155895751ab8db801bbba68ef7343fd4` |
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode0-fixed-tinystt-p3` | `33d01b9652df6f3a9a233fbfb774d25db7748c50cca2dd669f7b7f69dc455935` |
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode0-dvfs-tinystt-p3` | `0d4f9577d122f0e7f426b049850051260c3780c0f11ed6145ed338d9ca87d697` |
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode1-fixed-tinystt-p6` | `d3bf227d018e192c1d4fd8c5a7b333d2ca7f8fe43d25dee8776d5f43f3940787` |
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode1-dvfs-tinystt-p6` | `8b9e105bb1786767ce22e1b44a484d197d702f79eaa3002ddc699702ea36d581` |
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode1-fixed-tinystt-p3` | `60054c7a5c7dfaa4c42ae5185ef0d06e8c9532738d98766eb4cde3f35499bc0b` |
| `2026-10-22_campaign3_fvit-tinystt-v4/nano/mode1-dvfs-tinystt-p3` | `b8840803c6c129175459650469c809efa3e034945987700e771b13357611686d` |
| `2026-10-22_campaign3_fvit-tinystt-v4/orin/mode0-fixed-tinystt-p6` | `de0639488a9ab3ab92fd8fbf1cc151f212c93dbc36281991e4fd84571f97bd20` |
| `2026-10-22_campaign3_fvit-tinystt-v4/orin/mode0-dvfs-tinystt-p6` | `9d8f2c61fc82257b944655e25408685a105025e1a967abac748d43a81d23aca0` |
| `2026-10-22_campaign3_fvit-tinystt-v4/orin/mode0-fixed-tinystt-p3` | `428d50b86f37015ce437999e29fd244d20d8430b2c4da484911d1afa032400cb` |
| `2026-10-22_campaign3_fvit-tinystt-v4/orin/mode0-dvfs-tinystt-p3` | `17c82faafdda2d34cd2afdce00260638d5acc04ba19d68e17d07162df5085ccc` |

## What is timed

| | |
|---|---|
| Input in memory when timing starts | the crop's 100 × 108 int8 token pictures in device memory, uploaded once before timing (on a Jetson, device memory is the same DRAM as host memory) |
| Output in memory when timing stops | the 100 × 16 int8 latent in pinned, mapped host memory, written there by the last kernel |
| One output | one encoder pass over one crop and `cudaStreamSynchronize`: on the Nano one kernel launch (`encoder<M_INT>`, 1 block of 1,024 threads); on Orin one `cudaGraphLaunch` of the crop's graph of 1 + 2P kernels (13 at 6 passes, 7 at 3) |
| Excluded (one-time set-up) | reading the archive, deriving the shifts, uploading weights and pictures, allocation, graph capture and instantiation (one graph per test crop), the correctness checks |
| Excluded (as on every platform) | the tokeniser (pictures from the camera image; 0.65 ms on one A53) and the decoder |
| Statistic | the median time per output over five 30 s windows of back-to-back outputs (`gpu::benchmark`, `timing.csv`), after one warm-up output; the archive's 16 test crops in turn |
| Clocks | time with `jetson_clocks` (GPU, CPU and memory fixed at the power mode's maximum); energy with the default clock scaling (DVFS), as deployed |
| Energy | module input power sampled every 20 ms on CLOCK_MONOTONIC (`jetson_run.py`), integrated per window over the outputs' span, divided by the outputs; above idle subtracts the mean power of a 5 s idle window recorded just before |

The harness, the runner and the campaign scripts (`campaigns/campaign3.sh` ran these rows) are in
[`../../common/jetson_harness/`](../../common/jetson_harness/).

## Which variant each Jetson ran

| | Jetson Nano (sm_53, CUDA 10.2) | AGX Orin (sm_87, CUDA 12.2) |
|---|---|---|
| Command (`{OUT}` = run folder, P = 6 or 3) | `tinystt_gpu build/tinystt/tinystt_v4_layoutA.bin {OUT} bench 30 5 P single-int` | `tinystt_gpu build/tinystt/tinystt_v4_layoutA.bin {OUT} bench 30 5 P multi-dp4a 2 256 20` |
| Kernels per output | `encoder<M_INT>`: the whole encoder in one block, activations in shared memory | `rows<M_DP4A, 2>` (50 blocks × 256), then per pass `attention<20>` (5 × 6 blocks × 640) and `rows<M_DP4A, 2>`, as one CUDA graph |
| Products | integer multiply-adds, four outputs per thread (`LIN_G` = 4) | `__dp4a` on packed int8, four outputs per thread |
| Binary (SHA-256, from the runs' `manifest.json`) | `ffcc00a2293fb9c469e61254e16fc51f67ee50b0eb83a273cfea163b5ed41443` | `819d226bffb900b415ab7f946afcb5e9f1b0545ce64266f91e44ee1573007b94` |

cereals-benchmarks' `docs/workloads.md` writes the variants as `single` and `multi 2 256 20`. Both spellings select
the same code on each board: without a suffix the product mode is `-dp4a` where the GPU has `__dp4a` (sm_61 and
later, so Orin) and `-int` otherwise (the Nano). Both binaries were built on the boards by `jetson/src/Makefile` from
`jetson/src/tinystt_gpu.cu` (`-O3 -std=c++14 -arch=sm_53|sm_87 -Xcompiler -Wall,-Wextra`); unlike the campaign-5
programs, no frozen copy of the source sits beside the results, so the source is identified by the repository commit.

The measured program is `tinystt_gpu.cu`, not `tinystt_gpu_v2.cu`: campaign 3 ran on 22 October before version 2
existed. Version 2 (profiling study) only adds a product mode `-i16` (int16 weight pairs for the Nano's XMAD); it
executed 18% fewer instructions but was 12.6% slower on the Nano (memory-bound instead of issue-bound) and was not
adopted (cereals-benchmarks `analysis/gpu_profiling/REPORT.md`). It is not copied here.

## Kernels and building blocks

Activations are int8 rows of one token each ([token][channel]); q, k and v are three such planes. Every product
has int8 operands and at most 144 terms, so with the bias every accumulator is below 2^22 in magnitude: exact in int32
(`-int`; `__dp4a`, which adds four int8 × int8 products to an int32, for `-dp4a`) and exact in FP32 (`-f32`: every
partial sum is an integer below 2^24, checked at upload). Every other step is integer arithmetic (shifts rounding half
up, clips to int8). So all three product modes reproduce the CPU's values bit for bit.

| Kernel / block | What it computes | Launch (Nano / Orin) |
|---|---|---|
| `linear<MODE, IN, OUT>` | a lane layer over n token rows: y = clip8((x · w + 64 bw + 32) >> 6), handed to an epilogue; threads stride over (token, 4 consecutive outputs) | building block |
| `scale_rows` / `add_rows` | the norms (per-channel y = clip8(sr(x g + b, sh))) / the residual adds (operands aligned to a common exponent, added, shifted back) | building blocks |
| `attend_warp` | one warp, one head, one query: ReLU attention without softmax, p_j = clip8(sr(max(clip8(sr(q·k_j, ssh)), 0), psh)); o_d = clip8(sr(Σ p_j v_jd, osh)) | building block |
| `encoder<MODE>` | the whole encoder: embed, P passes (norm1, q/k/v, attention by 32 warps over the 600 (head, query) pairs, projection, residual, norm2, MLP with ReLU, residual), latent; 46,400 bytes of shared memory | `<M_INT>` 1 × 1,024 / — |
| `rows<MODE, TB>` | the per-token work between two attentions for TB tokens per block: embed (first launch) or the end of pass `cur`, then the start of pass `nxt` (to q/k/v) or the latent | — / `<M_DP4A, 2>` 50 × 256, P + 1 launches |
| `attention<QPB>` | one pass's attention: block (bx, h) = head h for QPB queries, one warp per query, the head's K and V in shared memory | — / `<20>` (5, 6) × 640, P launches |

The program also contains the variants that were measured and not kept (`-f32`, `multi-stream`, other TB and QPB, the
other product modes of each kernel) and the `profile` mode; they are selected only by the command line, and keeping
them keeps the compiled program identical to the measured one. `LIN_G` is a build switch (outputs per thread in the
linear layers: 1, 4 or 8, the last for integer products only); the measured builds use the default, 4.

## Files

| File | What it is |
|---|---|
| `tinystt_gpu.cu` | host side: options and product mode, buffers, the launch sequence (`launch`, `pass`: the timed work), graph capture, the checks, the timed region, the profile mode |
| `tinystt_model.hpp` | sizes, the archive reader, the integer arithmetic shared by device and host, the parameter structs (`Lin`, `PassP`, `Model`), the verification dump's layout |
| `tinystt_kernels.cuh` | device side: the building blocks and the three kernels, each documented (formula, thread mapping, layout, exactness) |
| `tinystt_reference.hpp` | the host reference encoder (for the random inputs) and `build()`: weight upload in the three layouts and the shifts from the archive's exponents |
| `Makefile` | `make` builds `build/jetson/fvit/tinystt_gpu`; `make check` runs the correctness check of both measured variants at 6 and 3 passes on the local GPU |

## Inputs

One file, `build/fvit/tinystt_v4_layoutA.bin`: tinySTT v4, layout A, the archive Cereals and the A53 use too
(22,039,604 bytes, SHA-256 `60d26b1b2aa24a8494882f83841723b398ba4116f9bdd59198e949ab772b5930`; where it comes from:
[`../../common/data/README.md`](../../common/data/README.md)). `software/common/jetson_harness/inputs.sh` links it into
`build/jetson_inputs/` and checks the hash.

Format: `TSTT`, a uint32 tensor count, then per tensor a 48-byte name, dtype, ndim, dims[4], offset and size (uint64),
then the data. The port reads the weights (`embed`, `latent`, `A.*` and `B.*` layers as int8 `.w` [out][in] and `.bw`),
`extra` (T × D), each pass's norms and exponents (`pass<i>.*`), the exponents `e.*`, and the test vectors: `tv.pictures`
(16 crops × 100 × 108 int8), every stage of crop 0 (`tv.x0`, `tv.pass<i>.<stage>`) and `tv.latent_p<P>` (16 × 100 × 16).

The check compares, at P passes: every stage of crop 0 (x0, and per pass the eleven T × D stages, the hidden layer
and all six heads' attention probabilities), the latents of all 16 crops through the timed path, and the latents of
100 random picture sets against the host reference (1,116,000 values at 6 passes, 655,200 at 3).

## Build and check

```bash
software/common/jetson_harness/inputs.sh      # once: build/jetson_inputs
make -C software/fvit/Jetson check            # builds for the local GPU, runs both measured variants at 6 and 3 passes
```

GCC 15 warns `possibly dangling reference to a temporary` on `const Tensor &pics=TT("tv.pictures")`: a false positive
(`TT` returns a reference into the global archive map, not to its argument), left as measured.

## Identity

Restructuring allowed only comments, file splitting and ordering, not changes to device code or to the host's CUDA
calls. The proof (scripts and outputs in `build/software_jetson_identity/`, run 25 October 2026 with the local nvcc,
CUDA 13.4, and an RTX 5080):

| Check | Result |
|---|---|
| SASS of every kernel (`cuobjdump -sass`), original against this folder, `sm_87` (Orin), `sm_75` (stand-in for the Nano: CUDA 13.4 no longer targets `sm_53`; `sm_75` is its oldest architecture) and `sm_120` | 22 of 22 kernels identical on each |
| PTX (`cuobjdump -xptx`), whole text and per entry | identical on each architecture |
| Resource usage per kernel (registers, shared, local, constant memory) | identical |
| Host-side CUDA call trace (`tools/api_trace.cpp`, an LD_PRELOAD interposer) of one `bench` run of each measured variant at 6 and 3 passes: every allocation, copy (with a hash of the bytes), launch (grid, block, shared memory, stream, every argument), graph capture (every node and its arguments), graph launch and synchronisation, with the hash of the mapped output after each synchronisation | identical, line for line (Nano 994 and 958 lines, Orin 2,686 and 1,852) |
| The port's own correctness check, both variants at 6 and 3 passes, on the RTX 5080 | PASS on both sides (1,116,000 and 655,200 values) |

The only normalisation is nvcc's per-file tag in mangled names (`_GLOBAL__N__<hash>_…`, `_INTERNAL_<hash>_…`), which
hashes the source file's path. In the trace, the padding bytes of `Model`, which the kernels receive by value, are
masked: 4 bytes at the end of each `PassP` (after its 15 ints), copied from uninitialised host memory and never read on
the device. A negative control (`negative_test.sh`, on the PixelRNN port) shows the tools catch a one-character device
change and one extra host call.

What could not be shown here: the SASS of the Jetsons' own compilers (CUDA 10.2 for `sm_53`, 12.2 for `sm_87`). The
argument is that the compiler sees the same device code: identical PTX and SASS from one compiler for three
architectures, with only comments and file boundaries changed in the source. The `-dp4a` bodies are compiled only
for sm_61 and later (`__CUDA_ARCH__ >= 610`), so the `sm_75` stand-in compiles them while the Nano's `sm_53` build
does not; the Nano's measured variant uses `-int`.
