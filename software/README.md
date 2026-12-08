# software/: every workload implementation the Cereals v1 paper reports

> 25 October 2026. Every implementation the comparison reports is in place (moved here, with identity proofs). The
> results below come from the final board re-measurement of this tree, all five Cereals workloads and the A53
> baselines in one session
> ([`final_board_v1_20261025`](../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)):
> these are the reported numbers. Read [`CONVENTIONS.md`](CONVENTIONS.md) for the rules this tree follows.

## Purpose

One readable, reviewed place for each of the five workloads (PixelRNN, DIP, PyrLK, GBP-DFF, fViT): the Cereals
array program, the Arm Cortex-A53 baseline and the Jetson GPU port, next to the independent reference all three are
checked against, with the timed interval, the statistic and the energy definition stated the same way for every
platform. Code is moved here, not copied, and every move carries an identity proof (outputs, and for Cereals the
generated programs, unchanged). Hardware stays in `hardware/`: the RTL in `hardware/rtl/`, the FPGA build in
`hardware/fpga/cereals_v1/`.

## Layout

```
software/
  README.md, CONVENTIONS.md
  common/
    a53_harness/        the A53 timing / verification harness (main.cpp + harness.hpp), board runner, packaging
    jetson_harness/     the GPU timing / energy harness of the Jetson ports (N. Fry, cereals-benchmarks 1318bf3)
    cereals_runtime/  README: the host runtime of the Cereals programs (kept in hardware/ and simulation/)
    data/               data generators, the data contract and the SHA-256 of every input
  pixelrnn/  dip/  pyrlk/  gbp_dff/  fvit/
    README.md           the task, the contract on each platform, the data, results with links to the evidence
    reference/          the independent reference
    cereals/          the measured Cereals program
    ARM_A53/            the measured A53 baseline (the competent one)
    Jetson/             the GPU port, or why there is none / why it is not comparable
```

| Workload | `reference/` | `cereals/` | `ARM_A53/` | `Jetson/` |
|---|---|---|---|---|
| [PixelRNN](pixelrnn/README.md) | NumPy reference, bundle export, TULIPS1 evaluation | M1 program (`pixelrnn_m1.cpp`, `m1.hpp`) | bit-sliced `pixelrnn_opt.hpp` | port v2 (Nano, Orin) |
| [DIP S10](dip/README.md) | NumPy + C++ (`reference.hpp`) | 63-plane S10 program (`kernels_rs63.hpp`) | `dip_s10.hpp` | none: no S10 port ([why](dip/Jetson/README.md)) |
| [PyrLK](pyrlk/README.md) | NumPy + C++, `accuracy.py` | iob3 rewrite (`main_iob.cpp`, `lk_rewrite.hpp`) | `pyrlk.hpp` | ports v1 (Orin), v2 (Nano), 144 × 144 only |
| [GBP-DFF](gbp_dff/README.md) | NYU case generator + hashes | S11 export + runner, RTL replay | uint32 `gbp_dff_opt.hpp` | port (Nano, Orin), 96 × 96 only |
| [fViT](fvit/README.md) | C++ tinySTT reference, model archive step | x2 program (`fvit_iob.cpp`) and ablations | int8-GEMM `fvit_tinystt.hpp` | tinySTT v4 port (Nano, Orin) |

Status: all five workloads and `common/` are in place. In the private fork `cereals-single-bram-fork` the code moved
here on 25 October 2026 with `git mv` from `examples/{pixelrnn,descriptor_in_pixel,optical_flow,gbp_dff/iob60,fvit}`,
`examples/baselines/` and `tools/dip/drone_sim.py`; the Jetson ports were restructured from cereals-benchmarks
`1318bf3`. This tree was then imported into this repository (main commit `72e3e266`). What stays in `examples/`: the
superseded A53 baselines (`examples/baselines/`, below; its `cpu.hpp` is also the PixelRNN model the A53 app and the
Jetson port are checked against), the earlier PixelRNN application (`examples/pixelrnn/`, whose F1 kernels the M1
program re-emits) and, in this repository only, the 48 × 48 DIP and PyrLK programs of the 30 September 2026 release
(`examples/descriptor_in_pixel/`, `examples/optical_flow/`), which that release's tools still build. The board sessions' frozen build scripts in `research/` name the old paths, as they
were at their commits.

## Evaluation protocol (one page)

Decided 24–25 October 2026 after the evaluation audit
([`studies/2026-10-25_evaluation_audit.md`](../research/paper/cereals_v1_2026_10/studies/2026-10-25_evaluation_audit.md))
and applied in the board sessions
[`lv1_board_20261024`](../research/paper/cereals_v1_2026_10/results/lv1_board_20261024/README.md) (Cereals),
[`final_board_20261025`](../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md) (A53, PL empty)
and the final re-measurement
[`final_board_v1_20261025`](../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (both,
from this tree's source, fork commit `5874f933`).

**Platforms.** Cereals: the `cereals-v1` image (`cereals_lv1_200mhz`) on the KV260, array at 200 MHz (memory
400 MHz), 60 × 60 PEs, host programs built on the board with the final2 transport switches. A53: the same KV260's
4 × Cortex-A53 at 1.333 GHz (governor `performance`), static GCC 13.4 `-O3 -mcpu=cortex-a53` binaries, OpenMP
`OMP_PROC_BIND=close OMP_PLACES=cores`, taskset to cores 0–3. Jetson Nano / Orin: Nicholas Fry's measured ports
(cereals-benchmarks); they cannot be re-taken here.

**Same work on every platform.** Each workload's sizes fill the 60 × 60 array exactly (DIP S10 240 × 240, PyrLK
180 → 60 × 60, GBP-DFF 120 × 120, PixelRNN 64 × 64, fViT 100 tokens), and every platform processes exactly that and is
checked against the same reference. These are resized, partly co-designed workloads (audit finding 7); say so.
Co-design also reached the instruction set: PyrLK and GBP-DFF use **XOP** (narrow source operand, three-address
write) and **DIVSTEP** (one non-restoring division step), added in the io-boost work that profiled these workloads;
fViT uses **SPILL.CHIP**, **IMPORT.REPL.SEL** and the **10-band LDG.TILE**, added with its workload family in mind (and
its model was designed for the array; [`fvit/README.md`](fvit/README.md)). The A53 and the GPUs run the same
arithmetic with their own instruction sets.

**Competent baselines.** The A53 numbers come from the optimised baselines in `*/ARM_A53/` (bit-sliced PixelRNN, uint32
GBP-DFF, int8-GEMM fViT, the speed-written DIP S10 and PyrLK), not from the superseded ones (audit findings 1–3; see
"Superseded baselines" below).

**Timed interval.** Input in RAM → output in RAM, one output per unit, in a continuous stream. Each platform is timed
from its own preferred input layout; tokenisation, layout preparation, model loading, weight packing and output checks
are outside it (fViT decision of 25 October, audit finding 11). fViT's tokeniser in particular is excluded on every
platform, and it is not small: 0.65 ms on one A53 (cereals-benchmarks `docs/protocol.md`), about 38 % of
Cereals's 1.687 ms encoder (see "End to end" below). Cereals's interval includes the input DMA, the command
list, the output DMA with cache invalidation and the host decode. DIP's output is the feature plane (positions); the
descriptors are tracker state (audit finding 9). Each workload README states the interval for every platform side by
side.

**Correctness.** Every output is checked bit-exact against the reference: on Cereals every timed output between
timed units (untimed); on the A53 every bundle unit before timing, at the thread count of the run (the A53 does not
re-check the timed outputs; say "verified before timing", audit finding 11).

**Statistic.** Per configuration: one warm-up pass, then 5 windows of 30 s. Per window: latency = median of the
per-unit times; sustained time per unit = window span / units. Reported: the median over the 5 windows of both
("median time per output in a continuous stream", and the sustained rate; audit finding 10), with the window spread.
On the A53 the time comes from a **timing pass** with nothing of ours running beside the benchmark (no power
sampler, no telemetry), and the energy from a separate **energy pass** (below); until 25 October one run did both,
with the sampler and telemetry as threads of the runner, which slowed the 4-thread units that contained a sample by
1.07–2.48× ([`common/a53_harness/README.md`](common/a53_harness/README.md)). Cereals's host is one thread and its
power logger a separate process; its units with and without a logger sample have the same median (ratio 1.000), so
its runs keep one pass.

**Energy.** INA260 on VCC_SOM (the SOM supply, not the whole board), read through hwmon only. The sensor updates
every ~8.8 ms (oversampling 4), which bounds the time resolution on both platforms. Cereals: `ina260_logger.py`, a
separate process, polls every 2 ms and records each changed value (so in effect one sample per sensor update). A53:
the energy pass's `sampling.py`, a separate process at nice 19, reads every 50 ms (300–600 samples per window).
Per window: mJ/unit = ∫P / units; above an idle reference B = (∫P − B·T) / units. Two idle references: **B1** = idle
with the Cereals image loaded; **B0** = idle with the PL empty (no overlay, no driver). Lead with **total** energy;
give Cereals above B0 (it carries the PL's ≈ 1.1 W idle) and the A53 above B0 (its runs have the PL empty, audit
finding 4). The plan was all four A53 configurations (1 and 4 threads × `OMP_WAIT_POLICY` ACTIVE and PASSIVE). During
the final session the designer dropped PASSIVE: on 24 October, with the image loaded, 4 threads PASSIVE was
7.5–35 % slower than 4 threads ACTIVE and never the lowest-energy setting, and 1 thread PASSIVE was within 1–2 % of
1 thread ACTIVE in latency
([`v1_cpu_board_20261024`](../research/paper/cereals_v1_2026_10/results/v1_cpu_board_20261024/README.md)). So the
A53's lowest-energy configuration is chosen between 4 threads ACTIVE and 1 thread ACTIVE only. The tables report, for
time, 4 threads ACTIVE (the fastest) and 1 thread ACTIVE and, for energy, both, total and above B0 separately. In the
final session the lowest total energy was 4 threads ACTIVE for every workload, and the lowest energy above B0 was
1 thread ACTIVE for every workload (4–11 % below 4 threads ACTIVE).

**Idle uncertainty** (audit B11). Each 30 s idle reading is quoted as mean ± half the spread of its repeats. In the
final session ([`final_board_v1_20261025`](../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)):
**B1 = 4.2429 ± 0.0099 W** (six readings, start 4.2356, end 4.2502: a drift of 0.015 W) and **B0 = 3.1572 ± 0.0045 W**
(six readings, start 3.1553, end 3.1592; a mid-session reading of 3.1633 is not included), so B1 − B0 = 1.086 W. An
idle error of δ W changes an above-idle value by δ × the sustained time per output: the 0.015 W B1 drift moves the
Cereals above-B1 values by 1–1.4 %, and the 0.008 W B0 change from start to mid-session moves the A53 above-B0 values
by at most 3.7 %; total energies carry no idle uncertainty. Earlier sessions: B1 = 4.276 ± 0.040 W (25 Oct, paused
session, a drift of 0.079 W), B1 = 4.266 ± 0.009 W (24–25 Oct, lv1 session); B0 = 3.165 ± 0.006 W (25 Oct).

**Board practice.** Health check at the start and end of every session; `/tmp` only; no SSH logins during timed
windows; temperature stop at 80 °C (max seen 35 °C); results copied to `build/` with board-side hashes, then the board
workspace deleted.

**Scope.** GPU cells that are not comparable (different size or algorithm, not measured) are marked so, never filled
(audit findings 5–6). The timing margin is stated with the results (below).

## Results

From the final board session of 25 October 2026,
[`final_board_v1_20261025`](../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md): all five Cereals workloads (image `cereals_lv1_200mhz`, every timed output
checked bit-exact) and the A53 baselines at 4 threads ACTIVE and 1 thread ACTIVE (PL empty, a timing pass and a
separate energy pass), built from one commit (fork `5874f933`, the source of this tree), with B1 and B0 measured in the
same session. These are the reported numbers. Jetson: cereals-benchmarks `1318bf3`, not re-measured here. Each
workload README carries the full rows (window spread, mean power, above B1, every Jetson power mode); this page gives
one row per workload. Ratios are recomputed from the raw values in the session's `final.json` and agree with its
`comparison.md`.

**Timing margin** (audit B9). The `cereals-v1` image meets timing at 200 / 400 MHz with +0.182 ns worst setup slack
and +0.015 ns worst hold slack (Vivado post-route), below the project's internal 0.200 ns guard band and the
repository's default 0.250 ns; the designer accepted that margin. It was validated on one KV260 at ≤ 36 °C (every
output checked); it is not characterised across process, voltage, temperature or boards.

**Columns.** Time: ms per output. **Median** = the median time per output in a continuous stream (the median over
5 windows of 30 s of each window's median); **sustained** = window span / outputs (median over the windows).
Cereals: the `cereals-v1` image at 200 MHz. A53: `OMP_WAIT_POLICY=ACTIVE`, PL empty; time from the timing pass.
GBP-DFF's A53 baseline is `gbp-dff-opt-neon`, the faster of the two measured variants (5.281 against 5.825 ms for
`gbp-dff-opt` at 4 threads). Jetson Nano and AGX Orin: N. Fry's measured ports in MAXN, time at fixed clocks and
energy at default clocks (as each `Jetson/README.md` gives them; the 5 W Nano mode is there too). Speed-up = platform
time / Cereals time (> 1: Cereals faster). Energy: mJ per output; **total** = ∫P / units on each platform's own
rail (KV260: VCC_SOM; Jetson: module input power); **above idle** = (∫P − B·T) / units, with B = B0 (idle, PL empty)
for both KV260 rows and the board's own idle for the Jetson rows. Energy ratio = A53 / Cereals (> 1: Cereals
lower).

**Idle references** (same session): B1 (image loaded) = 4.2429 ± 0.0099 W; B0 (PL empty) = 3.1572 ± 0.0045 W (mean ±
half the spread of six 30 s readings); B1 − B0 = 1.086 W, the PL's idle, which Cereals carries above B0.

**Marks.** n.c. = not comparable: a different size or algorithm; the cell is never filled with that number (audit
findings 5–6). — = no port exists.

### Time

| Workload (size per output) | Cereals ms, median / sustained | A53 4t ms, median / sustained | A53 1t ms, median / sustained | Nano ms | Orin ms | Speed-up vs A53 4t, median; sustained | vs Nano | vs Orin |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| PixelRNN (16 frames of 64 × 64) | **0.3108** / 0.3346 | 0.4822 / 0.4882 | 1.8528 / 1.8549 | 0.531 | 0.079 | **1.55×**; 1.46× | 1.71× | 0.25× |
| DIP S10 (240 × 240, R = 4) | **0.2341** / 0.3253 ⁷ | 1.4816 / 1.5057 | 4.8813 / 4.8933 | —³ | —³ | **6.33×**; 4.63× | —³ | —³ |
| PyrLK (180 × 180 → 60 × 60 field) | **0.5258** / 0.5505 | 1.8149 / 1.8334 | 6.8981 / 6.9007 | n.c.¹ | n.c.¹ | **3.45×**; 3.33× | n.c.¹ | n.c.¹ |
| GBP-DFF (120 × 120, 20 / 40 / 5, nyu0195) | **1.5191** / 1.6452 | 5.2813 / 5.3180 | 19.2697 / 19.2871 | n.c.² | n.c.² | **3.48×**; 3.23× | n.c.² | n.c.² |
| fViT (100 tokens, 6 passes) | **1.6870** / 1.6976 | 2.9726 / 2.9848 | 11.5802 / 11.5850 | 1.740 | 0.122 | **1.76×**; 1.76× | 1.03× | 0.072× |
| fViT-small (100 tokens, 3 passes) | **0.8970** / 0.9071 | 1.5144 / 1.5239 | 5.9172 / 5.9194 | 0.918 | 0.072 | **1.69×**; 1.68× | 1.02× | 0.080× |

The GPU ratios use the medians (the Jetson READMEs give one time per mode): the AGX Orin is 3.9× (PixelRNN), 13.8×
(fViT) and 12.5× (fViT-small) faster than Cereals; the Nano is 1.71× slower (PixelRNN) and on par for fViT.

### Energy

| Workload | Cereals mJ total / above B0 | A53 4t ACTIVE mJ total / above B0 | A53 1t ACTIVE mJ total / above B0 | Total ratio (A53 lowest total = 4t) | Above-B0 ratio, vs A53 lowest above B0 (= 1t); vs 4t | Nano mJ total / above idle | Orin mJ total / above idle |
|---|--:|--:|--:|--:|--:|--:|--:|
| PixelRNN | **1.773** / 0.717 | 2.034 / 0.473 | 6.327 / **0.423** | **1.15×** | **0.59×**; 0.66× (A53 lower) | 3.00 / 1.72 | 1.71 / 1.16 |
| DIP S10 | **1.780** ⁷ / 0.753 | 7.304 / 2.501 | 17.693 / **2.238** | **4.10×** | **2.97×**; 3.32× | —³ | —³ |
| PyrLK | **3.149** / 1.411 | 7.775 / 1.879 | 23.575 / **1.689** | **2.47×** | **1.20×**; 1.33× | n.c.¹ | n.c.¹ |
| GBP-DFF | **9.851** / 4.655 | 23.392 / 6.617 | 67.032 / **6.340** | **2.37×** | **1.36×**; 1.42× | n.c.² | n.c.² |
| fViT (6 passes) | **9.691** / 4.330 | 12.176 / 2.712 | 39.134 / **2.537** | **1.26×** | **0.59×**; 0.63× (A53 lower) | 12.04 / 7.83 | 3.17 / 2.27 |
| fViT-small (3 passes) | **5.143** / 2.279 | 6.238 / 1.399 | 19.983 / **1.286** | **1.21×** | **0.56×**; 0.61× (A53 lower) | 6.31 / 4.09 | 1.80 / 1.31 |

Evidence for every Cereals and A53 cell: [`final_board_v1_20261025`](../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (`final.json`, `table.md`,
`comparison.md`). Jetson cells: each `Jetson/README.md`, from cereals-benchmarks `1318bf3`.

**What the numbers say.**
- Against the competent A53 baselines at 4 threads, Cereals is faster at every workload (median): DIP 6.3×, GBP-DFF
  3.5×, PyrLK 3.5×, fViT 1.7–1.8×, PixelRNN 1.55×.
- With the PL's own idle power charged to Cereals, it uses less **total** energy per output than the A53's
  lowest-total configuration (4 threads) everywhere: DIP 4.1×, PyrLK 2.5×, GBP-DFF 2.4×, fViT 1.2–1.3×, PixelRNN
  1.15×.
- **Above B0** (Cereals carries the PL's 1.09 W idle; the A53 carries nothing extra), the A53's lowest
  configuration (1 thread) needs **less** energy than Cereals for PixelRNN (0.59×) and fViT (0.56–0.59×). Cereals
  is lower above B0 for DIP (3.0×), GBP-DFF (1.4×) and PyrLK (1.2×).
- Above-idle values carry the idle uncertainty stated in the protocol (at most 3.7 % for the A53 in this session).
  Jetson energies are on another rail and are indicative, not like-for-like ratios.

**Earlier numbers.** The workload READMEs keep the earlier sessions' rows for comparison (Cereals
`lv1_board_20261024` and `final_board_20261025`, A53 `final_board_20261025` with the pre-move `cpu-a53` binary
`01195a23…`). The Cereals medians agree to within 0.6 %; the A53 4-thread medians to within 1.2 % (fViT is 1.0–1.2 %
slower with the binary built from this tree, cause not investigated; GBP-DFF
changes because the baseline is now `gbp-dff-opt-neon`: 5.941 ms for `gbp-dff-opt` on 25 Oct, 5.281 ms for the NEON
variant here, so its speed-up falls from 3.9× to 3.5×).

**Comparability.**
1. PyrLK: the Jetson ports were measured at 144 × 144 (a 48 × 48 field, the drone144 stream), the Cereals v1 size is
   180 × 180; no 180 port exists. The 144 rows are in [`pyrlk/Jetson/README.md`](pyrlk/Jetson/README.md). At 144 the
   Jetson Nano was **faster** than the earlier Cereals image: 0.624 against 0.840 ms.
2. GBP-DFF: the Jetson port was measured at 96 × 96 (levels 8 → 48 → 96); the Cereals v1 size is 120 × 120; no 120
   port exists. The 96 rows are in [`gbp_dff/Jetson/README.md`](gbp_dff/Jetson/README.md). At 96 the Jetson Nano was
   **faster** than the earlier Cereals image: 0.859 against 3.110 ms.
3. DIP: no GPU port of setting S10 exists; the cereals-benchmarks DIP ports run the earlier DIP v1.2
   ([`dip/Jetson/README.md`](dip/Jetson/README.md)).
4. All sizes are the 60 × 60 array's, chosen so the array is filled exactly: resized, partly co-designed workloads
   (audit finding 7). Each platform is timed from its own preferred input layout (fViT: token pictures on the GPU,
   padded rows on the A53, the token mosaic on the KV260).
5. Energy is measured on different rails: the KV260's VCC_SOM (SOM only, not the carrier board) and the Jetson module
   input power. Cereals above B0 carries the PL's idle (1.086 W in the final session); above B1 is in the workload
   READMEs. Above-idle values carry the idle uncertainty stated in the protocol.
6. PyrLK and DIP inputs are synthetic re-renders of the drone flyover at 625 fps (PyrLK 180) and 833⅓ fps (DIP 240),
   so the image motion per frame is that of the 144-px clip at 500 fps: median 0.13 px per frame. Every platform
   processes the same frames; the inputs are rendered, not camera footage
   ([`common/data/README.md`](common/data/README.md)).
7. DIP's windows mode now also decodes and hashes every frame's feature plane between timed frames (untimed). That
   adds about 91 µs of host work per frame, so the sustained time (0.3253 ms) and the energy per frame, which the
   windows charge, include it; the median is unchanged. The check-free figures of 24 October were 0.2769 ms sustained
   and 1.565 mJ total ([`dip/README.md`](dip/README.md)).

**Where the GPU appears** (audit B7). There is a matched-size GPU comparison only for PixelRNN and fViT. None exists
for PyrLK (GPU measured at 144 × 144, Cereals v1 at 180 × 180) or GBP-DFF (GPU at 96 × 96, Cereals v1 at
120 × 120), and DIP has no S10 port. At those old sizes the Jetson Nano was faster than the earlier Cereals image:
PyrLK 0.624 against 0.840 ms and GBP-DFF 0.859 against 3.110 ms. Both Cereals figures are the 60 × 60 image at
200 MHz with the final2 host (cereals-benchmarks `cereals/results/2026-10-23_board_breakdown_tuning`); the
paper's 48 × 48 image gave 0.815 and 2.843 ms.

**Jetson numbers** (audit B5, B6). Each Jetson row is two runs of the same binary: the time from a run at fixed
clocks (`jetson_clocks`), the energy from a separate run at the default clock scaling (DVFS). The fixed-clock runs
logged power too, and their energies are 3–6 % lower on the Nano (PixelRNN 2.82 against 3.00 mJ, PyrLK 3.36 against
3.47, fViT 11.63 against 12.04, fViT-small 5.91 against 6.31) and within 2 % on Orin; each `Jetson/README.md`
tabulates both. Energy is module input power: Nano `POM_5V_IN`, Orin `VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`
(`VDDQ_VDD2_1V8AO` is logged but not summed). That coverage is not equivalent to the KV260's VCC_SOM, so
cross-platform energy ratios carry the difference. The measured binaries were built on the boards and are not
rebuilt and compared here. Campaigns 1b, 2 and 3 (PyrLK on Orin, GBP-DFF, fViT) ran before cereals-benchmarks' first
commit `2a011cb`, with no frozen source; campaign 5 (PixelRNN, PyrLK on the Nano) kept its sources, byte-identical to
`1318bf3`. Each binary is identified by commit `1318bf3` and the SHA-256 recorded in its runs' `manifest.json`, all
listed in the port READMEs.

**End to end, fViT** (audit B8). The encoder rows exclude the tokeniser on every platform. A complete output also
needs it: 0.65 ms on one A53, about 38 % of Cereals's 1.687 ms. Run serially on the KV260's host before the array,
it would make one output ≈ 2.34 ms; overlapped with the array on another A53 core (not implemented) it could hide
behind the 1.687 ms. Neither was measured. The A53 and GPU rows would add their own tokeniser time in the same
way, so the encoder-only ratios overstate the end-to-end ones for Cereals against the A53.

## Optimisation effort (audit B4)

The two sides did not get the same effort. The Cereals mappings went through several optimisation rounds
(profiling, kernel rewrites, host transport changes) and new ISA features were added for them (XOP, DIVSTEP,
SPILL.CHIP, IMPORT.REPL.SEL, the 10-band LDG.TILE). The A53 baselines had one competent pass each: the algorithm
rewritten for the core (narrow types, NEON-friendly layouts, bit-slicing or int8 GEMM kernels, OpenMP), checked
bit-exact, but not tuned round after round. To show how far each is from the A53's limit, the table compares the
measured time with a simple throughput bound.

**Bound.** Executed instructions per output of the measured binary (`cpu-a53` `01195a23…`, one thread, counted by
class under qemu-aarch64 8.2.7 with a TCG plugin), divided over a perfect 4 × A53 at 1.333 GHz: per core at most 2
instructions per cycle, 1 NEON/FP operation per cycle (128-bit included, as in LLVM's Cortex-A53 model), 1 load/store
per cycle, and a non-pipelined 32-bit UDIV of 8 cycles (LLVM's Cortex-A55 model); the bound is the largest of these,
with no stalls and perfect scaling. It bounds this implementation's instruction mix, not the best possible algorithm;
the fViT MAC count and the GBP divide count are the algorithm-level checks. Working:
`build/audit_fixes_20261025/a53_bounds/NOTE.md` (counts in `per_unit.csv`), which exists only in the private fork
`cereals-single-bram-fork` (untracked `build/`); it was not imported into this repository. The measured column is the
25 October session (pre-move binary), against which the bounds were computed; the final session's 4-thread medians
are within 1.2 % of it ("Results").

| Workload | What limits the bound | A53 simple bound ms | Measured 4t ACTIVE ms (25 Oct) | Measured / bound |
|---|---|--:|--:|--:|
| DIP S10 240 (frame) | 1.48 M NEON ops and 1.50 M loads / stores per frame (4.47 M instructions) | 0.42 | 1.484 | 3.5× |
| PyrLK 180 (field) | 7.88 M instructions per field (dual issue) | 0.74 | 1.817 | 2.5× |
| PixelRNN (bit-sliced, 16 frames) | 1.37 M NEON ops per sequence | 0.26 | 0.485 | 1.9× |
| GBP-DFF 120 (nyu0195) | 2.03 M UDIV per depth map (218,000 pixel-iterations × 9) × 8 cycles | 3.05 | 5.941 | 1.95× |
| fViT, 6 / 3 passes | 8.73 M / 4.46 M NEON ops (the SMULL / SMLAL2 / SADALP MAC kernel alone: 6.91 M / 3.54 M, i.e. 34.4 M / 17.7 M MACs at 3 ops per 16) | 1.64 / 0.84 (MACs only 1.30 / 0.66) | 2.942 / 1.497 | 1.8× (2.3× against the MACs) |

Notes. These bounds differ from the audit's rougher figures. DIP is 3.5× from its bound (2.7× if 128-bit NEON ops ran
at half rate), not ~2×; its one-thread run issues 0.68 instructions per cycle. PyrLK's 2.5× agrees with the audit's
~2×. PixelRNN is 1.9× from the full-rate bound; the audit's "≈ 0.5 ms" is the half-rate bound (0.510 ms), which the
board's 0.485 ms already beats, so half rate is not the A53's NEON rate. GBP-DFF's measured 145 cycles per
pixel-iteration equals llvm-mca's (A55 model) schedule of its compiled UDIV loop: the code runs at its in-order
schedule, and the gap to the 72-cycle divide bound is the integer work the core does not overlap with the divides. A
NEON-division variant, `gbp-dff-opt-neon` (two exact 4-lane divisions per pixel), is bit-exact and was estimated at
≈ 3.7 ms by llvm-mca; the final session measured 5.281 ms at 4 threads (against 5.825 ms for `gbp-dff-opt`), so it is
the faster of the two and the GBP-DFF baseline. fViT's
2.0 ms in the audit is close to llvm-mca's A53 schedule of the measured GEMM tile (≈ 2.2 ms for the GEMMs), a
schedule rather than a bound; against the MAC count alone the A53 is 2.3× off.

## Superseded baselines

The first A53 baselines stay in [`examples/baselines/`](../examples/baselines/README.md), built on the same harness
(`legacy_apps.cpp`), because they back historical numbers (the paper's Table V, the September 2026 campaign in
`examples/baselines/RESULTS.md`, and the "old A53" column of the v1 tables). They are **not** the comparison:

| Superseded | Why | Replaced by |
|---|---|---|
| `cpu.hpp` PixelRNN (`pixelrnn[-encoder]`, int16 MAC) | weak for ±1 weights and sign inputs (audit finding 1): 10.28 ms vs 0.485 ms | `pixelrnn/ARM_A53` |
| `gbp_dff.hpp` (`gbp-dff`, uint64, 9 × 64-bit `udiv` per pixel-iteration) | weak (audit finding 2): 28.79 ms vs 5.94 ms | `gbp_dff/ARM_A53` |
| `dip.hpp` / `dip_corpus.hpp` (`dip`, `dip-affine`, DIP v1.2 at 144) | a different algorithm (v1.2, not S10) and a weak port (Table V's 5.914 ms, audit finding 7) | `dip/ARM_A53` |
| `fvit.hpp` (`fvit[-encoder]`, the September six-block encoder) | a different model; and cereals-benchmarks' `cpu_baseline.cpp` (14.03 / 7.14 ms) was weak (audit finding 3) | `fvit/ARM_A53` |

Two of them remain in use as independent checks only: the PixelRNN A53 app runs `cpu.hpp`'s int16 encoder in lock
step during verification, and the GBP-DFF app checks random focal stacks against `gbp_dff.hpp`.

## Evidence index

In the fork these were all under `research/experiments/single_bram/results/` (raw board data in the fork's `build/`,
hashed there). The six sessions of the Cereals v1 evaluation (24–25 October) are imported unchanged into
[`research/paper/cereals_v1_2026_10/results/`](../research/paper/cereals_v1_2026_10/README.md), with their hashes; their raw tarballs stay in the fork's
`build/`. The earlier sessions in the lower part of the table were **not imported**: they exist only in the private
fork `cereals-single-bram-fork` (branch `cereals-v1`), under `research/experiments/single_bram/results/`, and are
named here without links.

| Folder | What it holds |
|---|---|
| [`final_board_v1_20261025/`](../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) | **The reported numbers.** Final session of 25 Oct, from fork `5874f933`: the five Cereals workloads (B1) and the A53 baselines at 4 and 1 threads ACTIVE with the PL empty (B0), timing and energy passes |
| [`final_board_20261025/`](../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md) | Paused session of 25 Oct: Cereals PixelRNN re-timed with every output checked (B1); the competent A53 baselines with the PL empty, 4 threads ACTIVE only (B0); `RESUME.md`: the plan of the final re-measurement |
| [`lv1_board_20261024/`](../research/paper/cereals_v1_2026_10/results/lv1_board_20261024/README.md) | First session of the cereals-v1 image: Cereals DIP, PyrLK, PixelRNN, GBP-DFF, fViT time and energy (B1), the power probe with the DSP operand gate (B0, B1) |
| [`v1_cpu_board_20261024/`](../research/paper/cereals_v1_2026_10/results/v1_cpu_board_20261024/README.md) | A53 baselines with the iob60 image loaded (24 Oct), 1 and 4 threads, ACTIVE and PASSIVE: DIP S10 and PyrLK (the current code) and the superseded GBP-DFF / PixelRNN |
| [`v1_ports_board_20261024/`](../research/paper/cereals_v1_2026_10/results/v1_ports_board_20261024/README.md) | The 60 × 60 workload ports on the iob60 image (24 Oct) |
| [`iob60_board_20261024/`](../research/paper/cereals_v1_2026_10/results/iob60_board_20261024/README.md) | The first iob60 image (10 × 10 patches, io-boost) on the board |
| [`studies/`](../research/paper/cereals_v1_2026_10/studies/), [`IOB60.md`](../research/paper/cereals_v1_2026_10/IOB60.md) | The evaluation audit and software re-audit, the DIP plane lifetimes, the workload study; the iob60 / cereals-v1 engineering log |
| Fork only: `iob60dsp_20261024/`, `iob60_2026102{3,4}/` | The DSP operand-isolation power fix and earlier iob60 runs (the released image's power probe with the gate is in `lv1_board_20261024`) |
| Fork only: `board_sb1_20261007/`, `board_sb2_20261008/`, `board_sb3_20261008/` | Earlier single-BRAM board sessions (8 × 8 at 166.7 and 200 MHz; 10 × 10) |
| Fork only: `fpga_full_20261007/`, `fpga_200mhz_20261008/`, `impl_10x10/` | FPGA implementation and timing of the single-BRAM design before io-boost (the released image's reports are in [`hardware/fpga/release_cereals_v1_2026_10_25/`](../hardware/fpga/release_cereals_v1_2026_10_25/README.md)) |
| Fork only: `verification_20261007/` | RTL verification of the single-BRAM design (the released RTL's regressions are in the release directory's `regressions/`) |

Jetson evidence (not in this repository): cereals-benchmarks commit `1318bf3`, `jetson/results/` —
`2026-10-22_campaign5_profiled_mappings` (PixelRNN on both boards, PyrLK on the Nano),
`2026-10-21_campaign1b_pyrlk_fvit-original_gbp` (PyrLK on Orin), `2026-10-22_campaign2_tuned_and_vendor` (GBP-DFF) and
`2026-10-22_campaign3_fvit-tinystt-v4` (fViT, fViT-small); the run folder of every number is in each
`Jetson/README.md`, the campaigns in
[`common/jetson_harness/README.md`](common/jetson_harness/README.md).

Identity proofs of the moves into this tree. They are in the private fork's `build/` (untracked, not imported into this
repository); each is summarised in the README named:

| Folder | Proves | Summary |
|---|---|---|
| `build/software_a53_identity/` | A53 baselines: outputs identical on every bundle; input hashes | each `*/ARM_A53/README.md`, [`common/data/README.md`](common/data/README.md) |
| `build/software_dip_identity/` | DIP: host-simulator and board binaries byte-identical; every kernel word, list byte, DMA and output identical | [`dip/README.md`](dip/README.md) |
| `build/software_pyrlk_identity/` | PyrLK: every kernel word, list byte, DMA, output, accuracy and cycle file identical (1,337 files) | [`pyrlk/README.md`](pyrlk/README.md) |
| `build/software_gbp_identity/` | GBP-DFF: programs, lists, DMAs, outputs, cycle model and board binary identical on 26 cases at 120 and 96; regenerated NYU cases; A53 outputs | [`gbp_dff/README.md`](gbp_dff/README.md) |
| `build/software_pixelrnn_identity/` | PixelRNN: kernel words, lists, DMA frames, outputs and cycle models identical (60 and 48); A53 binaries identical | [`pixelrnn/README.md`](pixelrnn/README.md) |
| `build/software_fvit_identity/` | fViT: generated programs, lists and resident image unchanged | [`fvit/README.md`](fvit/README.md) |
| `build/software_jetson_identity/` | Jetson ports: SASS (`sm_87`, `sm_75` for the Nano) and host launch sequence unchanged; outputs bit-exact on the RTX 5080 | each `*/Jetson/README.md` |
