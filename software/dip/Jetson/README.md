# DIP on the Jetson GPUs: no comparable port

**There is no GPU port of the DIP task that Cereals v1 and its A53 baseline run (setting S10, 240 × 240 frames), so
the comparison has no Jetson numbers for DIP.** This folder holds no code.

## What exists, and why it is not comparable

Nicholas Fry's cereals-benchmarks (commit `1318bf3`) has GPU ports of the earlier DIP, version 1.2, the program of
the paper's 48 × 48 Cereals image:

| | DIP v1.2 GPU ports (cereals-benchmarks) | Cereals v1 DIP (this tree) |
|---|---|---|
| Algorithm | DIP v1.2: a direct port of `tools/dip/dip_model.py` via `examples/baselines/dip.hpp` (29 passes per frame) | setting S10, the official-faithful tracker (`../reference/`, [`../ARM_A53/dip_s10.hpp`](../ARM_A53/dip_s10.hpp)): a different specification from v1.2 |
| Frame | 144 × 144 | 240 × 240 (2.8 times the pixels) |
| Input | the DIP v1.2 corpus `dip_frames.bin` (8 sequences, 2,948 frames), timed on `smooth144` | the 240 × 240 drone clip (834 frames) |
| Output | the packed feature plane; descriptors stay on the GPU | the feature plane; descriptors stay on the array |
| Sources | `jetson/src/dip_gpu.cu` (`col-graph`, Jetson Nano), `jetson/src/dip_gpu_v2.cu` built with `-DDIP_BAND=8` (`col-graph`, AGX Orin) | — |
| Measured | Nano MAXN 0.220 ms, 5 W 0.300 ms; Orin MAXN 0.034 ms (cereals-benchmarks `docs/results.md`) | — |

Those numbers time a different algorithm on a smaller frame, so they say nothing about S10 at 240 × 240, and neither
time per frame nor energy per frame can be scaled from one to the other: the two algorithms differ in the work per pixel, not only
in the pixel count. The v1.2 ports are therefore not copied into this tree; they stay in cereals-benchmarks with their
campaigns (`jetson/results/2026-10-22_campaign2_tuned_and_vendor` for the Nano, `2026-10-22_campaign5_profiled_mappings`
for Orin).

The quoted v1.2 numbers follow the ports' common protocol
([`../../common/jetson_harness/README.md`](../../common/jetson_harness/README.md)): time from a run at fixed clocks
(`jetson_clocks`), energy from a separate run at the default clock scaling; module input power (Nano `POM_5V_IN`;
Orin `VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`, with `VDDQ_VDD2_1V8AO` logged but not summed), whose coverage is not
equivalent to the KV260's VCC_SOM. The Nano runs (campaign 2) predate cereals-benchmarks' first commit `2a011cb`;
none of these binaries was rebuilt and compared here.

## What a comparable port would need

A CUDA port of S10 that is bit-exact against `../reference/` on the 240 × 240 clip, timed and powered under the same
protocol ([`../../common/jetson_harness/README.md`](../../common/jetson_harness/README.md)) on both Jetsons. It has not
been written.
