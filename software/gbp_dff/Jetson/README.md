# GBP-DFF on the Jetson GPUs

**Scope: measured at 96 × 96, not at Cereals v1's 120 × 120.** The GPU numbers below are for the 96 × 96 task: a
32-frame focal stack of 96 × 96 pixels, belief propagation on levels 8 → 48 → 96 with 20, 40 and 5 iterations.
Cereals v1 runs GBP-DFF at 120 × 120; no GPU port of that size exists, so these rows are not a like-for-like
comparison with the v1 array numbers.

**Where the GPU appears.** Nowhere at the matched size: no GPU comparison exists for GBP-DFF at 120 × 120, so the
comparison's Jetson cells for GBP-DFF are "not measured". At the old size, 96 × 96, the Jetson Nano (MAXN, 0.859 ms
per depth map) was **faster** than the earlier Cereals image running the same 96 task: 3.110 ms on the 60 × 60 image
at 200 MHz with the final2 host and the fixed runner (18.41 mJ total), and 2.843 ms on the paper's 48 × 48 image
(cereals-benchmarks `cereals/results/2026-10-23_board_breakdown_tuning`, runs `opt_power_g` and
`opt_ppa8_power`, 22–23 October). The AGX Orin took 0.180 ms.

This is the GPU port whose Jetson Nano and AGX Orin numbers the comparison reports: Nicholas Fry's port
(cereals-benchmarks, commit `1318bf3`, `jetson/src/gbp_gpu.cu`), restructured here for review. The Jetson timings and
energies below were taken with the measured build on the boards; they cannot be re-taken from this tree, which has no
Jetson attached. What this folder proves instead is that its code compiles to the same GPU code and issues the same
CUDA calls as the measured code ([Identity](#identity)).

## Results (from cereals-benchmarks)

Time per output at fixed clocks; energy per output at default clocks, module input power (`docs/protocol.md` there).
"Above idle" subtracts the board's idle power with nothing running (Nano 2.1 W, Orin 6.3 W).

| Board, power mode | Variant | Time (ms) | Energy, total (mJ) | Above idle (mJ) | Run folder (`jetson/results/2026-10-22_campaign2_tuned_and_vendor/`) |
|---|---|---:|---:|---:|---|
| Jetson Nano, MAXN | `fused` | 0.859 | 5.59 | 3.50 | `nano/mode0-{fixed,dvfs}-gbp-fused` |
| Jetson Nano, 5 W | `fused` | 1.227 | 5.27 | 2.57 | `nano/mode1-{fixed,dvfs}-gbp-fused` |
| AGX Orin, MAXN | `graph` | 0.180 | 3.41 | 2.18 | `orin/mode0-{fixed,dvfs}-gbp-graph` |

Every run passed its correctness check before timing and again after the windows (`correctness.json`: 940,032 values,
0 mismatches).

### Clocks, rails and binaries

**Time and energy come from different runs.** Each row is two runs of the same binary: the time from the run at
fixed clocks (`mode*-fixed-*`, `jetson_clocks`: GPU, CPU and memory at the power mode's maximum), the energy from a
separate run at the default clock scaling (`mode*-dvfs-*`, DVFS, as deployed). The fixed-clock runs logged power too;
their energies, with the same statistic (median of the five window values), are:

| Board, power mode | Fixed clocks: total / above idle (mJ) | Default DVFS, reported: total / above idle (mJ) | DVFS run's own time (ms) |
|---|--:|--:|--:|
| Jetson Nano, MAXN | 5.25 / 3.15 | 5.59 / 3.50 | 0.979 |
| Jetson Nano, 5 W | 4.98 / 2.25 | 5.27 / 2.57 | 1.342 |
| AGX Orin, MAXN | 3.48 / 1.66 | 3.41 / 2.18 | 0.190 |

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
campaign 2, which ran on 22 October before cereals-benchmarks' first commit (`2a011cb`, 22 October 16:30 +0100,
which already contains the result folders); no copy of the source was frozen beside the binaries, and the measured
files (`jetson/src/gbp_gpu.cu`, `gpu_common.hpp`) are unchanged between `2a011cb` and `1318bf3`. The fixed-clock and
DVFS runs of each row used the same binary (same SHA-256). SHA-256 of the reported runs' `manifest.json` files
(cereals-benchmarks `jetson/results/`):

| Run folder | `manifest.json` SHA-256 |
|---|---|
| `2026-10-22_campaign2_tuned_and_vendor/nano/mode0-fixed-gbp-fused` | `55cc542b9729edc43c5ddcedcff96f7fabde76ef435b12626961449c3e870296` |
| `2026-10-22_campaign2_tuned_and_vendor/nano/mode0-dvfs-gbp-fused` | `6ee46c715b9e8c406c8b764412ec8516b5fed0462ae18d625513893192606be2` |
| `2026-10-22_campaign2_tuned_and_vendor/nano/mode1-fixed-gbp-fused` | `8b6807d4586513584bc7288c83ff96c4575a980706b177cf836915c3002ba3f2` |
| `2026-10-22_campaign2_tuned_and_vendor/nano/mode1-dvfs-gbp-fused` | `665bc1953ebb54b93075447e01db78e6c43c354e2e0430f210a83f05a8fd6d28` |
| `2026-10-22_campaign2_tuned_and_vendor/orin/mode0-fixed-gbp-graph` | `3391dcca380da9e28e45758a851ab39e9208e4d2ad492f6390860e032ed0c8c5` |
| `2026-10-22_campaign2_tuned_and_vendor/orin/mode0-dvfs-gbp-graph` | `dfd9a7ae47e8e3ebc81c668d4f5738d2aeb8f7567785fb4388a4146516f9129a` |

**The Orin row keeps the lower-energy mapping.** A later version, `gbp_gpu_v2.cu` variant `graph4-48` (four threads per
node on the 48 × 48 level), is 5.7% faster on Orin (0.169 ms) but uses 12.6% more energy per depth map (3.87 mJ total,
2.70 above idle): four threads per node execute 1.7 times the instructions. The table keeps one mapping per row, the
one with less energy. That version is not part of this folder; it is in cereals-benchmarks
(`jetson/src/gbp_gpu_v2.cu`, campaign `2026-10-22_campaign5_profiled_mappings/orin`, `analysis/gpu_profiling/REPORT.md`).

## What is timed

| | |
|---|---|
| Input in memory when timing starts | the 32 × 96 × 96 uint8 focal stack of the timing case in device memory, uploaded once before timing (on a Jetson, device memory is the same DRAM as host memory, where a camera's DMA would leave the frames) |
| Output in memory when timing stops | the 96 × 96 uint16 Q4 depth means (label × 16) in pinned, mapped host memory, written there by the last kernel |
| One output | one `cudaGraphLaunch` of the depth-map graph and `cudaStreamSynchronize`: `fused` 9 kernels (focus, restrict, the fused levels 8 and 48, the 96 × 96 warm start, 5 iterations), `graph` 50 kernels (focus, restrict, level 8, warm start and 40 iterations of 48 × 48, warm start and 5 iterations of 96 × 96), as the captured graphs in the API trace show |
| Excluded (one-time set-up) | reading the cases, uploading the stack, allocation, graph capture and instantiation, the correctness checks |
| Statistic | the median time per output over five 30 s windows of back-to-back outputs (`gpu::benchmark`, `timing.csv`), after one warm-up output; always the same timing case |
| Clocks | time with `jetson_clocks` (GPU, CPU and memory fixed at the power mode's maximum); energy with the default clock scaling (DVFS), as deployed |
| Energy | module input power sampled every 20 ms on CLOCK_MONOTONIC (`jetson_run.py`), integrated per window over the outputs' span, divided by the outputs; above idle subtracts the mean power of a 5 s idle window recorded just before |

The array returns the means shifted right by one as bytes; on all 102 cases that equals the CPU's means >> 1
(`convert.py` checks it), so the three platforms compute the same task. The harness, the runner and the campaign
scripts are in [`../../common/jetson_harness/`](../../common/jetson_harness/).

## Which variant each Jetson ran

| | Jetson Nano (sm_53, CUDA 10.2) | AGX Orin (sm_87, CUDA 12.2) |
|---|---|---|
| Command (`{OUT}` = run folder) | `build/gpu/gbp_gpu build/gbp/cases build/gbp/timing {OUT} bench 30 5 fused` | `build/gpu/gbp_gpu build/gbp/cases build/gbp/timing {OUT} bench 30 5 graph` |
| Levels 8 and 48 | `k_coarse<768>`: one block, both levels in shared memory | `k_level8`, `k_warm<48, 8>`, 40 × `k_iterate<48>` |
| Binary (SHA-256, from the run's `manifest.json`) | `df5a48ccf0b53145b7410d8d52485f9d2d07ac19245f693f27026d173fd3d140` | `d0762aa5d1482c936ca0ce299c6cbdc6e485b22f2ac9e8ceffbe900f6311a0ea` |
| Campaign script | `campaign2.sh` (`GBPV=fused` on the Nano, `graph` on Orin) | same |

Both binaries were built on the boards from `jetson/src/gbp_gpu.cu` with cereals-benchmarks' `jetson/src/Makefile`
(`-O3 -std=c++14 -arch=sm_53|sm_87 -Xcompiler -Wall,-Wextra`). Unlike the version-2 ports of campaign 5, no frozen
copy of the source was kept next to these binaries; the source is `jetson/src/gbp_gpu.cu` at `1318bf3`, the file
this folder was made from (the repository has a single commit of it).

## Kernels

All arithmetic is exact integer arithmetic in 32 bits; the bounds that make it exact are in `gbp_kernels.cuh`.
Divisions use a float estimate corrected by the exact remainder (`fix`), so they equal the CPU's integer floors.

| Kernel | What it computes | Launch (Nano `fused` / Orin `graph`) |
|---|---|---|
| `k_focus<2, 4>` | per pixel, the modified Laplacian of each of the 32 slices (zero padding); the peak and the first slice reaching it; a thread holds a column of 2 rows plus halo in registers, horizontal neighbours by warp shuffles | 48 × 96 / same |
| `k_restrict` | the top-quarter threshold from a histogram of the peaks (exact suffix sums), then the unaries (lu, eu) of the 96, 48 and 8 levels from the selected pixels' counts and label sums | 1 × 1024 / same |
| `k_coarse<768>` | levels 8 and 48 in one block: `level8` (20 iterations, four threads per node), the warm start of 48 × 48 and its 40 iterations with one message set in shared memory (46,080 bytes), the next in registers; final messages and means to device memory | 1 × 768 / — |
| `k_level8` | the 8 × 8 level alone (`level8`), its final messages and means to device memory | — / 1 × 256 |
| `k_warm<n, c>` | warm start of a fine level: each node's messages take the coarse node's precisions and the coarse means under its neighbours; then its beliefs | `<96, 48>` 36 × 256 / `<48, 8>` 9 × 256 and `<96, 48>` 36 × 256 |
| `k_iterate<n>` | one iteration of a fine level, one thread per node: four new messages (the integer rule `message()`) and the belief from them; message sets alternate; the last 96 × 96 iteration writes the means to mapped host memory | `<96>` 36 × 256, × 5 / `<48>` 9 × 256, × 40, and `<96>` 36 × 256, × 5 |

The program also contains the `stream` variant (the `graph` kernels as plain launches, measured and not kept) and the
`profile` mode of the profiling study; they are selected only by the command line.

## Files

| File | What it is |
|---|---|
| `gbp_gpu.cu` | host side: device state (`make_level`, `Gpu`), the launch sequence (`Gpu::depth` is the timed work), the case list, the checks, the timed region, the profile mode |
| `gbp_kernels.cuh` | device side: the integer message rule and the six kernels, each documented (formula, thread mapping, layout, exactness) |
| `Makefile` | `make` builds `build/jetson/gbp_dff/gbp_gpu`; `make check` runs the correctness check of both measured variants on the local GPU |

## Inputs

`software/common/jetson_harness/inputs.sh` makes them in `build/jetson_inputs/gbp/`: it converts the KV260's
lane-interleaved GBP-DFF S8 bundles at 96 × 96 (101 NYU Depth v2 cases, `multicase/S8/<case>/`, and the timing case
`S8-focus/`; generators in [`../../common/data/README.md`](../../common/data/README.md)) with cereals-benchmarks'
`jetson/inputs/convert.py`, which de-interleaves each stack and runs the A53 reference
`tools/belief_propagation/gbp_cpu.cpp --focus-stack --mode integer` for the expected means.

| Path | Layout | SHA-256 |
|---|---|---|
| `gbp/cases/<case>/stack.u8` (101 cases) | uint8, 32 slices × 96 × 96, plane-major (slice, row, column) | digest of all case files: `578ec5b87149add8a913eafcb671d74b9dd3ef528aafb24c2fecd0833bd201ce` (`inputs.sh`) |
| `gbp/cases/<case>/cpu_mean.u16` | uint16 little-endian, 96 × 96 Q4 means from `gbp_cpu` | included in the digest above |
| `gbp/timing/stack.u8` | as above, the S8-focus case | `43503e60b098752c39a995142a5feca79afb1ce8f062f8aa18b2f53022070d3e` (the hash every campaign recorded) |
| `gbp/timing/cpu_mean.u16` | as above | `552bb2627cb83cd05d81e71c1f0ca0dc1f302fa8877564fd3697d84392f91c55` |

The check compares all 9,216 means of each of the 102 cases (940,032 values); `bench` then checks the timing case
again after the windows.

## Build and check

```bash
software/common/jetson_harness/inputs.sh      # once: build/jetson_inputs
make -C software/gbp_dff/Jetson check         # builds for the local GPU, runs both measured variants' checks
```

## Identity

Restructuring allowed only comments, file splitting and ordering, not changes to device code or to the host's CUDA
calls. The proof (scripts and outputs in `build/software_jetson_identity/`, run 25 October 2026 with the local nvcc,
CUDA 13.4, and an RTX 5080):

| Check | Result |
|---|---|
| SASS of every kernel (`cuobjdump -sass`), original against this folder, `sm_87` (Orin), `sm_75` (stand-in for the Nano: CUDA 13.4 no longer targets `sm_53`; `sm_75` is its oldest architecture) and `sm_120` | 8 of 8 kernels identical on each |
| PTX (`cuobjdump -xptx`), whole text and per entry | identical on each architecture |
| Resource usage per kernel (registers, shared, local, constant memory) | identical |
| Host-side CUDA call trace (`tools/api_trace.cpp`, an LD_PRELOAD interposer) of one `bench` run of each measured variant: every allocation, copy (with a hash of the bytes), launch (grid, block, shared memory, stream, every argument), graph capture (every node and its arguments), graph launch and synchronisation, with the hash of the mapped output after each synchronisation | identical, line for line (`fused` 1,536 lines, 9 graph nodes; `graph` 5,800 lines, 50 graph nodes) |
| The port's own correctness check, both variants, on the RTX 5080 | PASS on both sides, 102 cases, 940,032 values each |

The only normalisations: nvcc's per-file tag in mangled names (`_GLOBAL__N__<hash>_…`, `_INTERNAL_<hash>_…`), which
hashes the source file's path; and, in the trace, the 4 padding bytes after `Level::n` in the `Level` structs passed by
value (uninitialised host bytes, never read on the device, different from run to run even for the same binary),
which are printed as `..`.

What could not be shown here: the SASS of the Jetsons' own compilers (CUDA 10.2 for `sm_53`, 12.2 for `sm_87`). The
argument is that the compiler sees the same device code: identical PTX and SASS from one compiler for three
architectures, with only comments and file boundaries changed in the source.
