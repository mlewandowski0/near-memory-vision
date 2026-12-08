# PyrLK on the Jetson GPUs

**Scope.** These GPU numbers are for PyrLK at **144 × 144** (a 48 × 48 flow field, the drone144 stream, 499 fields),
**not the Cereals v1 size of 180 × 180 (a 60 × 60 field)**. No 180 × 180 GPU port exists; the Jetson rows below
describe the 144 task only. This folder holds the GPU ports whose Jetson Nano and AGX Orin numbers were published:
Nicholas Fry's `lkpyr_gpu.cu` (version 1, run on Orin) and `lkpyr_gpu_v2.cu` (version 2, run on the Nano), from
cereals-benchmarks commit `1318bf3`, restructured here for review. The Jetson timings and energies were taken with
the measured builds on the boards; they cannot be re-taken from this tree, which has no Jetson attached. What this
folder proves instead is that its code compiles to the same GPU code and issues the same CUDA calls as the measured
code ([Identity](#identity)).

**Where the GPU appears.** Nowhere at the matched size: no GPU comparison exists for PyrLK at 180 × 180, so the
comparison's Jetson cells for PyrLK are "not measured". At the old size, 144 × 144, the Jetson Nano (MAXN, 0.624 ms
per field) was **faster** than the earlier Cereals image running the same 144 task: 0.840 ms on the 60 × 60 image at
200 MHz with the final2 host (4.51 mJ total), and 0.815 ms on the paper's 48 × 48 image (cereals-benchmarks
`cereals/results/2026-10-23_board_breakdown_tuning`, runs `opt_power_g` and `opt_ppa8_power`, 22–23 October). The
AGX Orin took 0.110 ms.

## Results (from cereals-benchmarks, 144 × 144)

Time per output (one flow field) at fixed clocks; energy per output at default clocks, module input power
(`docs/protocol.md` there). "Above idle" subtracts the board's idle power with nothing running (Nano 2.1 W, Orin 6.3 W).

| Board, power mode | Program, variant | Time (ms) | Energy, total (mJ) | Above idle (mJ) | Run folders (cereals-benchmarks `jetson/results/`) |
|---|---|---:|---:|---:|---|
| Jetson Nano, MAXN | `lkpyr_gpu_v2`, `graph small fused` | 0.624 | 3.47 | 2.00 | `2026-10-22_campaign5_profiled_mappings/nano_run2/mode0-{fixed,dvfs}-lkpyr-v2-small-fused` |
| Jetson Nano, 5 W | same | 0.876 | 3.29¹ | 1.41 | `.../nano_run2/mode1-{fixed,dvfs}-lkpyr-v2-small-fused` |
| AGX Orin, MAXN | `lkpyr_gpu`, `graph` | 0.110 | 2.10 | 1.32 | `2026-10-21_campaign1b_pyrlk_fvit-original_gbp/orin/mode0-{fixed,dvfs}-lkpyr-graph` |

¹ The median of the five window values is 3.2947 mJ; cereals-benchmarks `docs/results.md` gives 3.30 (rounded via
3.295).

Every run passed its correctness check before timing and again after the windows (`correctness.json`: 4,667,904
values, 0 mismatches: the 499 drone144 fields and 15 adversarial pairs, then the 499 fields again after timing).

### Clocks, rails and binaries

**Time and energy come from different runs.** Each row is two runs of the same binary: the time from the run at
fixed clocks (`mode*-fixed-*`, `jetson_clocks`: GPU, CPU and memory at the power mode's maximum), the energy from a
separate run at the default clock scaling (`mode*-dvfs-*`, DVFS, as deployed). The fixed-clock runs logged power too;
their energies, with the same statistic (median of the five window values), are:

| Board, power mode | Fixed clocks: total / above idle (mJ) | Default DVFS, reported: total / above idle (mJ) | DVFS run's own time (ms) |
|---|--:|--:|--:|
| Jetson Nano, MAXN | 3.36 / 1.72 | 3.47 / 2.00 | 0.707 |
| Jetson Nano, 5 W | 3.14 / 1.26 | 3.29 / 1.41 | 0.944 |
| AGX Orin, MAXN | 2.08 / 0.97 | 2.10 / 1.32 | 0.122 |

**Rails.** Jetson Nano: `POM_5V_IN`, the INA3221 channel on the module's 5 V input (`in_power0_input`). AGX Orin:
`VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`, three INA3221 channels (voltage × current); the fourth channel,
`VDDQ_VDD2_1V8AO`, is logged in `rails.csv` but not summed (`jetson_run.py`, `ORIN_MODULE`). The KV260 rows use the
INA260 on VCC_SOM. These rail sets cover different parts of each board (what sits on the module, which regulators'
losses fall inside the measured rail); none includes the carrier board, but their coverage is not equivalent, and
every cross-platform energy ratio carries that difference.

**Which binaries.** The numbers come from binaries built on the boards and never rebuilt here: they are identified by
cereals-benchmarks commit `1318bf3` (the source this folder was made from) and the binary SHA-256 each run's
`manifest.json` records ([Which variant each Jetson ran](#which-variant-each-jetson-ran)); no rebuild of that source
was compared with them (the boards' CUDA 10.2 and 12.2 toolchains are not available here). The Orin row (campaign
1b) ran on 21 October, before cereals-benchmarks' first commit (`2a011cb`, 22 October 16:30 +0100, which already
contains its result folder); no copy of the source was frozen beside its binary, and the measured files
(`jetson/src/lkpyr_gpu.cu`, `gpu_common.hpp`) are unchanged between `2a011cb` and `1318bf3`. The Nano rows (campaign
5) ran later on 22 October (result folders first committed in `beec755`, 21:33 +0100) with the source frozen beside
the binary in `bin_src/`, byte-identical to `1318bf3`. The fixed-clock and DVFS runs of each row used the same binary
(same SHA-256). SHA-256 of the reported runs' `manifest.json` files (cereals-benchmarks `jetson/results/`):

| Run folder | `manifest.json` SHA-256 |
|---|---|
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode0-fixed-lkpyr-v2-small-fused` | `f9c9b2b43d74e58f586ec624ee44cf3862d3de61c522cbd6f751570e94bf631e` |
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode0-dvfs-lkpyr-v2-small-fused` | `e818b4e2de9b9ebbeadc384aa99327186579758ccb22fd58632d2df852728e49` |
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode1-fixed-lkpyr-v2-small-fused` | `968505e3ce5240790df0395af59e81b681d4c18dbb7e11c5ef561a14308f51d1` |
| `2026-10-22_campaign5_profiled_mappings/nano_run2/mode1-dvfs-lkpyr-v2-small-fused` | `8b3eb23f08a464b947ca996aec5bffc8316a386a5ca0c404f066a41cb9fa831c` |
| `2026-10-21_campaign1b_pyrlk_fvit-original_gbp/orin/mode0-fixed-lkpyr-graph` | `02670e161d09e2ad90275db7b4a0e13f7329fa96a6fe92f4b218024274cc8e9d` |
| `2026-10-21_campaign1b_pyrlk_fvit-original_gbp/orin/mode0-dvfs-lkpyr-graph` | `c41bf94bf9e39f6427ad6f5da77b7deb78c9e2db60752544e42fd41a986effeb` |

## What is timed

| | |
|---|---|
| Input in memory when timing starts | stream mode: the new 144 × 144 frame in device memory; the previous frame is still there. All 500 drone144 frames are uploaded once before timing (on a Jetson, device memory is the same DRAM as host memory, where a camera's DMA would leave a frame) |
| Output in memory when timing stops | the 48 × 48 field, Fu and Fv interleaved per PE as uint16 (12-bit Q.7, bias 2048), in pinned, mapped host memory, written there by the last kernel |
| One output | one `cudaGraphLaunch` of the field's graph and `cudaStreamSynchronize`: 36 kernels (version 1) or 25 (version 2) |
| Excluded (one-time set-up) | reading and CRC-checking the corpus, uploading the frames, allocation and zeroing of the plane pool, graph capture and instantiation (one graph per field, 499), the correctness checks |
| Statistic | the median time per output over five 30 s windows of back-to-back outputs (`gpu::benchmark`, `timing.csv`), after one warm-up output; the 499 fields in turn |
| Clocks | time with `jetson_clocks` (GPU, CPU and memory fixed at the power mode's maximum); energy with the default clock scaling (DVFS), as deployed |
| Energy | module input power sampled every 20 ms on CLOCK_MONOTONIC (`jetson_run.py`), integrated per window over the outputs' span, divided by the outputs; above idle subtracts the mean power of a 5 s idle window recorded just before |

The harness, the runner and the campaign scripts are in [`../../common/jetson_harness/`](../../common/jetson_harness/).

## Which variant each Jetson ran

| | Jetson Nano (sm_53, CUDA 10.2) | AGX Orin (sm_87, CUDA 12.2) |
|---|---|---|
| Command (`{OUT}` = run folder) | `lkpyr_gpu_v2 build/baselines/dip/dip_frames.bin {OUT} bench 30 5 graph small fused` | `build/gpu/lkpyr_gpu build/baselines/dip/dip_frames.bin {OUT} bench 30 5 graph` |
| Program | version 2: each kernel reserves only the shared rows it uses (`small`), and a schedule's plain binomial rounds run in one block (`fused`): 25 launches per field | version 1: the CPU's 36 stages as 36 launches per field |
| Binary (SHA-256, from the run's `manifest.json`) | `a1a31e4e9fc65d7ac1e79e632cf725c0c75e5cbd69f8126a77e1b36ad7d79d33` | `684461ffde7634b8f4bdbb54750fd9b949c0349006d24603471f5a74d8a2457d` |
| Built from | `jetson/results/2026-10-22_campaign5_profiled_mappings/bin_src/nano/lkpyr_gpu_v2.cu`, byte-identical to `jetson/src/lkpyr_gpu_v2.cu` at `1318bf3` | `jetson/src/lkpyr_gpu.cu` with `jetson/src/Makefile` on the board (21 Oct); no frozen copy of the source was kept with this campaign, so the source is identified by cereals-benchmarks' commit only |

Flags: `-O3 -std=c++14 -arch=sm_53|sm_87 -Xcompiler -Wall,-Wextra`, linked with the CPU reference and the DIP corpus
(`-Xcompiler -fopenmp -lgomp`). Why the two boards differ: each version-2 option was kept only if it measured faster
on that board (cereals-benchmarks `analysis/gpu_profiling/REPORT.md`). On the Nano both options together took 30%
off (0.891 to 0.624 ms); on Orin the per-kernel rows were 1% faster (not adopted) and the fused rounds 16% slower, so
the Orin row keeps version 1.

## Kernels

One block per PE row Y (grid 48) unless stated; 64 threads stride over the row's 48 PEs, or 144 threads over its
pixels. All arithmetic is integer, int32, rule for rule the CPU baseline's (whose header gives the bounds); each
kernel is documented in the file named.

| Kernel | What it computes | Launch | File |
|---|---|---|---|
| `k_images` | level-1 images A1, B1 (3 × 3 pixel sums >> 3); A's fine gradients ix, iy; their products summed per PE and over 3 PEs along x | 48 × 144; v2: `<true>` (small rows) | `lkpyr_gpu.cu`, `lkpyr_gpu_v2.cu` |
| `k_box` | 3 × 3 box means TA, TB; level-1 gradients and their products over 5 PEs along x; the fine sums over 3 PE rows | 48 × 64 | `lkpyr_level2.cuh` |
| `k_pre` | level 2: one binomial round at step 3 (A2, B2); level-1 structure-tensor sums over 5 rows | 48 × 64 | `lkpyr_level2.cuh` |
| `k_l2_products` | level-2 gradients at ±3 PEs, time difference 2 (B2 − A2), the five products over 5 taps along x | 48 × 64 | `lkpyr_level2.cuh` |
| `k_l2_solve` | the five sums over 5 rows, the 2 × 2 solve (block floating point, gate det > trace), median along x | 48 × 64 | `lkpyr_level2.cuh` |
| `k_median_y` | median along y plus the level's bias, into the field planes | 48 × 64, × 3 per field | `lkpyr_level2.cuh` |
| `k_binom<TO_FINE>` / `<TO_FINE, SMALL>` | one binomial round of the field; after a schedule's last round: level-1 shift and warp codes (level1_prep), the fine set-up (fine_prep) or the output | 48 × 64; v1 20 per field, v2 `<·, true>` 4 per field | `lkpyr_gpu.cu`, `lkpyr_gpu_v2.cu` |
| `k_binom_rounds` | v2 option fused: up to 4 plain rounds of a schedule in one block, the field pair in shared memory | 1 × 960, 5 per field (v2 only) | `lkpyr_gpu_v2.cu` |
| `k_l1_warp` | B1 warped by the quarter-PE remainder (two gathers, bilinear), time difference, products over 5 PEs along x | 48 × 64, × 2 | `lkpyr_level1.cuh` |
| `k_l1_solve` | the time sums over 5 rows, the solve with the hoisted tensor sums, the new field, median along x | 48 × 64, × 2 | `lkpyr_level1.cuh` |
| `k_fine_products` | the field upsampled to pixels, B warped by quarter pixels per pixel, time difference, products summed per PE and over 3 PEs | 48 × 144, × 2; v2 `<true>` | `lkpyr_gpu.cu`, `lkpyr_gpu_v2.cu` |
| `k_fine_solve` | sums over 3 PE rows, the solve, the clamped in-place update of the fine field | 48 × 64, × 2 | `lkpyr_fine_solve.cuh` |

The programs also contain the variants that were measured and not kept (`stream`; in version 2 `full` rows and
unfused rounds) and the `profile` mode of the profiling study; they are selected only by the command line, and
keeping them keeps the compiled programs identical to the measured ones (12 kernels in version 1, 17 in version 2).

## Files

| File | What it is |
|---|---|
| `lkpyr_gpu.cu` | version 1 (AGX Orin): its own kernels (k_images, level1_prep, fine_prep, k_binom, k_fine_products), the `Gpu` state and launch sequence (`Gpu::field`, the timed work), the checks, the timed region, the profile mode |
| `lkpyr_gpu_v2.cu` | version 2 (Jetson Nano): the same, with the per-kernel shared rows and `k_binom_rounds` |
| `lkpyr_common.cuh` | shared by both: constants, the plane pool, shared rows, exact integer helpers, row functions |
| `lkpyr_level2.cuh`, `lkpyr_level1.cuh`, `lkpyr_fine_solve.cuh` | shared by both: the stage kernels identical in the two versions, included where they stood in the original files, so each program keeps its kernel order |
| `lkpyr_checks.hpp` | shared host checks: the comparison of a field with the CPU baseline and the 15 adversarial pairs |
| `lkpyr_ref.cpp` | the CPU reference the checks call: the A53 baseline at 144 × 144 |
| `cpu_lkpyr.hpp` | that baseline (`lkpyr_cpu::Lkpyr`), verbatim from the hardware repository at `a197eff` (`examples/optical_flow/cpu_lkpyr.hpp`, SHA-256 `c32c86d3…a49a2`). cereals-benchmarks' `third_party` copy of this file has stray terminal escape bytes appended after its 493 identical lines and does not compile; the boards built against a clean copy |
| `Makefile` | `make` builds both programs into `build/jetson/pyrlk/`; `make check` runs the correctness check of both measured variants on the local GPU |

## Inputs

`dip_frames.bin`, the DIP frame corpus: 2,948 frames of 144 × 144 bytes (row-major) in 8 sequences, generated by
`tools/dip/gen_dip_data.py` with the sequence table and per-frame CRCs in `hardware/fpga/host/dip_data.cpp`
(compiled in; `examples/baselines/dip_corpus.hpp` checks every frame's CRC). The ports use the `drone144` sequence, the
corpus's first 500 frames (499 stream fields). SHA-256 `71c1f466dbb09d30fadcdad4770a042cb84c6bb2268a652198ca340affa50211`
(the hash every campaign manifest recorded). `software/common/jetson_harness/inputs.sh` links it into
`build/jetson_inputs/` and checks the hash; the generators are described in
[`../../common/data/README.md`](../../common/data/README.md). The adversarial pairs are generated by the program.

## Build and check

```bash
software/common/jetson_harness/inputs.sh      # once: build/jetson_inputs
make -C software/pyrlk/Jetson check           # builds both programs for the local GPU, runs both measured variants' checks
```

## Identity

Restructuring allowed only comments, moving identical code into shared files, and host-side naming (the checks take
the output pointer instead of the `Gpu` object); not changes to device code or to the host's CUDA calls. The proof
(scripts and outputs in `build/software_jetson_identity/`, run 25 October 2026 with the local nvcc, CUDA 13.4, and an
RTX 5080):

| Check | Version 1 (`lkpyr_gpu`) | Version 2 (`lkpyr_gpu_v2`) |
|---|---|---|
| SASS of every kernel (`cuobjdump -sass`), original against this folder, on `sm_87` (Orin), `sm_75` (stand-in for the Nano: CUDA 13.4 no longer targets `sm_53`; `sm_75` is its oldest architecture) and `sm_120` | 12 of 12 identical on each | 17 of 17 identical on each |
| PTX (`cuobjdump -xptx`), whole text and per entry, each architecture | identical (12 entries) | identical (17 entries) |
| Resource usage per kernel (registers, shared, local, constant memory) | identical | identical |
| Host-side CUDA call trace (`tools/api_trace.cpp`, LD_PRELOAD) of one `bench` run of the measured variant: every allocation, copy (with a hash of the bytes), launch (grid, block, shared memory, stream, every argument), graph capture (every node and its arguments), graph launch and synchronisation, with the hash of the mapped output after each synchronisation | identical, 59,024 lines: 36,468 stream launches, 499 graphs of 36 nodes, 502 graph launches, 1,032 synchronisations | identical, 42,392 lines: 25,325 stream launches, 499 graphs of 25 nodes, 502 graph launches, 1,032 synchronisations |
| The port's own correctness check (`verify`) on the RTX 5080 | PASS on both sides, 2,368,512 values | PASS on both sides, 2,368,512 values |

The only normalisation is nvcc's per-file tag in mangled names (`_GLOBAL__N__<hash>_…`, `_INTERNAL_<hash>_…`), which
hashes the source file's path. The shared headers keep each program's kernel definitions in the original order, which
is why the whole PTX text, not only each kernel, is identical. The tools' negative control is described in
[`../../pixelrnn/Jetson/README.md`](../../pixelrnn/Jetson/README.md#identity).

What could not be shown here: the SASS of the Jetsons' own compilers (CUDA 10.2 for `sm_53`, 12.2 for `sm_87`). The
argument is that the compiler sees the same device code: identical PTX and SASS from one compiler for three
architectures, with only comments and file boundaries changed in the source. For version 1 on Orin, no frozen copy of
the built source exists; the claim rests on cereals-benchmarks' `jetson/src/lkpyr_gpu.cu` at `1318bf3` being the
file the board built.
