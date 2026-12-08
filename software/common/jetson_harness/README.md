# The Jetson GPU harness

The host-side timing and energy harness shared by every Jetson GPU port in this tree
([`pixelrnn`](../../pixelrnn/Jetson/), [`pyrlk`](../../pyrlk/Jetson/), [`gbp_dff`](../../gbp_dff/Jetson/),
[`fvit`](../../fvit/Jetson/); DIP has no comparable port, [`dip/Jetson`](../../dip/Jetson/README.md)). All of it is
Nicholas Fry's (cereals-benchmarks, commit `1318bf3`). The Jetson numbers were taken with the measured builds on the
boards and cannot be re-taken from this tree; each port's README shows that its code here compiles to the same GPU
code and makes the same CUDA calls as the measured code.

## Files

| File | What it is | From (cereals-benchmarks `1318bf3`) |
|---|---|---|
| `gpu_common.hpp` | the C++ harness every port includes: checked CUDA calls, input upload, mapped output buffers, the timed loop `gpu::benchmark` (fixed-length windows, one timestamp pair per output into `timing.csv`), `correctness.json`, the command-line modes | `jetson/src/gpu_common.hpp`, comments added (identical CUDA calls; proved with each port) |
| `jetson_run.py` | the runner: samples module power every 20 ms on CLOCK_MONOTONIC in a thread, records a 5 s idle window, runs one benchmark process, writes `power.csv`, `rails.csv`, `manifest.json` (command, binary and input hashes, power mode, clocks, nvcc version), `telemetry.jsonl` | `jetson/scripts/jetson_run.py`, unchanged (provenance note added) |
| `clocks.sh` | fix or restore the Jetson clocks (`jetson_clocks`) around a measurement | `jetson/scripts/clocks.sh`, unchanged |
| `campaigns/` | the campaign scripts that produced the reported rows, unchanged (see below) | `jetson/scripts/`, `analysis/gpu_profiling/tools/` |
| `inputs.sh` | assembles the ports' inputs in `build/jetson_inputs/` for a workstation check and verifies them against the hashes the campaigns recorded | new (runs cereals-benchmarks' `jetson/inputs/convert.py` for GBP-DFF) |

The campaign scripts and `jetson_run.py` are a record of how the numbers were taken: their paths are those of the
board folder `~/cereals-baselines-20261021`, which cereals-benchmarks' `jetson/stage.sh` lays out (sources in
`examples/gpu/`, inputs and runs in `build/`). Summaries use `summarize.py` (now
[`../a53_harness/summarize.py`](../a53_harness/summarize.py), the same integrator as the A53 and Cereals runs).

| Campaign | Script | Reported rows it produced (`jetson/results/` in cereals-benchmarks) |
|---|---|---|
| 1b (21 Oct) | `campaign.sh` | PyrLK on Orin (`2026-10-21_campaign1b_pyrlk_fvit-original_gbp/orin`) |
| 2 (22 Oct) | `campaign2.sh` | GBP-DFF on both boards (`2026-10-22_campaign2_tuned_and_vendor`) |
| 3 (22 Oct) | `campaign3.sh` | fViT and fViT-small on both boards (`2026-10-22_campaign3_fvit-tinystt-v4`) |
| 5b (22 Oct) | `campaign5b.sh` with `campaign5b_nano.list`, `campaign5b_orin.list` | PixelRNN on both boards, PyrLK on the Nano (`2026-10-22_campaign5_profiled_mappings/{nano_run2,orin}`) |

## The protocol, in one place

These rules were fixed before any GPU number was taken (cereals-benchmarks `docs/protocol.md`).

| | |
|---|---|
| Same task | the same inputs and outputs as the Cereals program and the A53 baseline; no iteration counts reduced; every output identical, bit for bit, to the reference |
| Input where timing starts | in device memory, uploaded once before timing. On a Jetson, device memory is the same DRAM as host memory, where a camera's DMA would leave a frame; this is the GPU's equivalent of "the input in host memory" |
| Output where timing stops | in pinned, mapped host memory (`gpu::Mapped`), written there by the last kernel and visible to the host once the stream has synchronised; no copy back |
| One output | one CUDA graph launch (or the stream launches of the `stream` variants) and `cudaStreamSynchronize`, on a non-blocking stream; state kept between outputs stays on the GPU |
| Untimed set-up | reading inputs, allocation, uploads of weights and inputs, CUDA graph capture and instantiation, the correctness checks |
| Checks | every port checks its outputs against the reference before timing (`verify` does only that) and again after the windows; `correctness.json` is written only if every value matched |
| Windows | one warm-up output, then five 30 s windows of back-to-back outputs (`gpu::benchmark`); per window, the median of the per-output times (`summarize.py`, `median_ms`); the reported time is the median of the five window medians, and the reported energy likewise the median of the five per-window values |
| Clocks | time at fixed clocks: `jetson_clocks` (GPU, CPU and memory at the power mode's maximum); energy at the default clock scaling (DVFS), as deployed. These are **two separate runs** of the same binary (`mode*-fixed-*` and `mode*-dvfs-*`); the fixed-clock runs logged power too, and each port's README gives their energies beside the reported ones (3–6% lower on the Nano, within 2% either way on Orin) |
| Power modes | Nano at MAXN and 5 W, Orin at MAXN |
| Isolation | one GPU client at a time (`pgrep` guard in the campaign scripts), desktop off (`systemctl isolate multi-user.target`), temperatures and clocks logged every second; power mode, clocks and desktop restored on exit |
| Power | module input power: Nano `POM_5V_IN` (INA3221, `in_power0_input`); Orin `VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0` (INA3221 hwmon, voltage × current; the fourth channel, `VDDQ_VDD2_1V8AO`, is logged but not summed); every rail also in `rails.csv`. This coverage is not equivalent to the KV260's VCC_SOM (INA260 on the SOM supply): the rail sets cover different parts of each board, so cross-platform energy ratios carry that difference |
| Energy per output | per window, the trapezoidal integral of power from the first output's start to the last output's end, divided by the outputs; above idle subtracts the mean power of the 5 s idle window recorded just before the run (Nano about 2.1 W, Orin about 6.3 W); a window the samples do not cover is dropped |

**Which binaries.** The reported Jetson numbers come from binaries built on the boards and never rebuilt and compared
here. Campaigns 1b, 2 and 3 ran on 21–22 October before cereals-benchmarks' first commit (`2a011cb`, 22 October
16:30 +0100, which already contains their result folders), with no source frozen beside the binaries; campaign 5 ran
later that day with its sources frozen in `bin_src/` (byte-identical to `1318bf3`). Each binary is identified by
commit `1318bf3` and the SHA-256 its runs' `manifest.json` records; each port's README lists them and the SHA-256 of
every reported run's `manifest.json`.

The KV260's energy definitions B1 (above idle with the FPGA image loaded) and B0 (FPGA empty) have no Jetson
counterpart; a Jetson's "above idle" is above the idle board.

## Inputs

`inputs.sh` links or converts every input into `build/jetson_inputs/` and checks it against the hashes recorded in the
campaigns' `manifest.json` files (and, for the GBP-DFF cases, which the manifests do not hash, a digest computed here):

| Input | Ports | Source | SHA-256 |
|---|---|---|---|
| `pixelrnn-packed/` (`weights.i8`, `inputs.f32`, `expected.i8`) | PixelRNN | the 30 Sep release's bundle (`build/pixelrnn-packed`) | `d001fb14…`, `e5fcc5f1…`, `7741095c…` |
| `dip_frames.bin` (2,948 frames of 144 × 144 in 8 sequences) | PyrLK (`drone144`, its first 500 frames) | the DIP corpus, `tools/dip/gen_dip_data.py` | `71c1f466dbb09d30fadcdad4770a042cb84c6bb2268a652198ca340affa50211` |
| `gbp/cases/` (101 cases), `gbp/timing/` (the S8-focus case): `stack.u8`, `cpu_mean.u16` | GBP-DFF | the KV260's S8 bundles at 96 × 96, de-interleaved by `convert.py`, means from `tools/belief_propagation/gbp_cpu.cpp` | timing stack `43503e60…` (as recorded on the boards); cases digest `578ec5b8…` |
| `tinystt_v4_layoutA.bin` | fViT | tinySTT v4 export (`build/fvit/`) | `60d26b1b2aa24a8494882f83841723b398ba4116f9bdd59198e949ab772b5930` |

Where each generator lives and how it is run: [`../data/README.md`](../data/README.md). Each port's README states its
input layout.

## Identity of the refactored code

The proof for all four ports is in `build/software_jetson_identity/` (not tracked):

| Script | What it does |
|---|---|
| `build.sh orig\|new [PROGRAM...]` | builds the measured sources from cereals-benchmarks (staged with its own `stage.sh`) and this tree's sources with the measured flags, for `sm_87`, `sm_75` (stand-in for the Nano's `sm_53`, which CUDA 13.4 no longer targets) and `sm_120` (the RTX 5080), plus `sm_120` with the shared runtime for tracing |
| `compare_device_code.py` | SASS per kernel, PTX (whole text and per entry) and resource usage per kernel, original against new; the only normalisation is nvcc's per-file tag in mangled names |
| `tools/api_trace.cpp` | an LD_PRELOAD interposer that logs every CUDA runtime call with its arguments (allocations named in order, pointers inside kernel arguments named, struct padding masked), every captured graph's nodes, and the hashes of copied data and of the mapped outputs at every synchronisation |
| `run.sh orig\|new [NAME...]`, `compare_runs.py` | each measured variant's `verify` run and a traced `bench` run (two 1 ns windows: one timed output each), original against new |
| `negative_test.sh` | shows that a one-character device change and one extra host call are each caught |

Reports: `device_code_report.txt`, `runs_report.txt`, `negative_test.txt`. Desktop GPU timings are not Jetson
timings and are not reported anywhere.
