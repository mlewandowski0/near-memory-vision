# PyrLK: pyramidal Lucas–Kanade optical flow

> **Scope, first.** Cereals and the Arm Cortex-A53 are measured on the same task: 180 × 180 frames in, a 60 × 60
> flow field out, every output checked against the same reference. **The Jetson GPU port was measured at 144 × 144
> only** (a 48 × 48 field, the drone144 stream); there is no GPU number at 180, so the Jetson columns below describe
> a different, smaller task and are not part of the comparison. At 144 the Jetson Nano (0.624 ms) was faster than the
> earlier Cereals runs at that size (audit finding 5). The reported Cereals and A53 numbers were measured in one
> session from this tree's source (fork commit `5874f933`): [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (see [Results](#results)).

## The task

Dense optical flow (`lkpyr`) over a stream of grey frames: for each new frame, one flow vector per 3 × 3-pixel block
between the previous frame and the new one.

- **Input:** consecutive 180 × 180 `uint8` frames. Stream unit u is the pair (frame u, frame u + 1); one new frame
  per output.
- **Output of one unit:** a 60 × 60 field, one vector per block, as two 12-bit Q.7 values per block,
  u = Fu / 128 − 16 px, v = Fv / 128 − 16 px (range [−16, 16) px), stored as two little-endian `uint16` (Fu, Fv) per
  block, row-major: 14,400 bytes.
- **Algorithm:** two coarse LK levels on the 60 × 60 block grid (level 2 on 3 × 3-block units with taps 3 blocks
  apart, one solve; level 1 with two solves, each after a per-block integer shift K1 ∈ [−6, 6] blocks and a
  quarter-unit warp), then two block-LK iterations on the full frames after a per-block shift K ∈ [−4, 4] blocks
  (±12 px) and a quarter-pixel warp. Each solve sums the five gradient products (Σix², Σiy², Σixiy, Σixit, Σiyit)
  over a window, normalises them to 12 bits (block floating point), solves the 2 × 2 system and divides to Q.7,
  clipped to one unit; medians and binomial smoothing run between the stages. Integer arithmetic throughout, so every
  platform's output is compared bit for bit. [`reference/reference.py`](reference/reference.py) states it in full.
- **Data:** `build/data/drone_180/frames.u8`, 625 frames = **624 fields**: the 144-px drone flyover (500 fps)
  re-rendered at 180 px and **625 fps**, so the image motion per frame is unchanged (median 0.13 px). Generator and
  hashes: [`../common/data/DRONE.md`](../common/data/DRONE.md) and [`../common/data/README.md`](../common/data/README.md)
  (frames `920ee7b0…`, expectation `2da56521…`). The size was chosen to fill the 60 × 60 array exactly: a resized,
  partly co-designed workload (audit finding 7).

## The contract on each platform

| | **Cereals** ([`cereals/`](cereals/README.md)) | **Arm Cortex-A53** ([`ARM_A53/`](ARM_A53/README.md)) | **Jetson** ([`Jetson/`](Jetson/README.md)), 144 only |
|---|---|---|---|
| Machine | KV260, `cereals-v1` image (60 × 60 PEs, array 200 MHz, memory 400 MHz); host program on the A53, built on the board with the final2 switches | the same KV260's 4 × A53 at 1.333 GHz, 4 threads, `OMP_WAIT_POLICY=ACTIVE`, **PL empty** | Nano (MAXN) and AGX Orin (MAXN), N. Fry's ports (cereals-benchmarks `1318bf3`) |
| Size | 180 → 60 × 60 | 180 → 60 × 60 | **144 → 48 × 48** (drone144, 499 fields) |
| Input in memory when timing starts | the new frame in the TX DMA buffer (coherent DRAM); the previous frame is already on the array | both frames in RAM (the whole clip is resident) | the new frame in device memory (the same DRAM); the previous frame still there |
| Inside the timed interval | arming the output DMA; one store DMA of the frame (32,416 B) into the accelerator's URAM store; one command list (9 FETCH.CHIP + LDG, 157 launches, 3 STG + UNLOAD.DRAM); the output DMA (10,800 B) with the cache invalidate; the host unpack to (Fu, Fv) records | one call of `LkpyrT<60>::field` (all stages, OpenMP) | one `cudaGraphLaunch` of the field's graph and `cudaStreamSynchronize` |
| Output in memory when timing stops | the 60 × 60 (Fu, Fv) `uint16` records in host RAM | the same, in RAM | the 48 × 48 records in pinned, mapped host memory |
| Excluded | copying the next frame into the TX buffer, the output check, bookkeeping, the prime at the start of each pass over the clip | loading the bundle; the verification pass before timing | uploading the clip, graph capture and instantiation, the checks |
| Correctness | every timed output compared with the NumPy expectation between timed units (272,467 fields in the final session, 0 mismatches), after an untimed pass against NumPy and the C++ reference | every field of the stream verified against the NumPy expectation before timing, at the run's thread count (4,492,800 values); the timed outputs are not re-checked | every field checked before and after the windows |
| Statistic | median time per output over 5 × 30 s windows of a continuous stream; sustained = window span / outputs | the same | median over 5 × 30 s windows (time at `jetson_clocks`; energy in separate runs at default DVFS) |
| Energy | INA260 on VCC_SOM, hwmon polled every 2 ms (`ina260_logger.py`, a separate process; the sensor updates every ~8.8 ms) | INA260 on VCC_SOM, hwmon: the energy pass, a separate nice-19 process every 50 ms (the 25 Oct runs: 20 ms, inside the runner) | module input power, 20 ms |

**Why the frame is copied before timing.** The clip is 625 × 32,416 B = 20.3 MB at the store pitch, more than the
16 MiB TX buffer, so the runner copies each unit's new frame into the buffer before its timer starts, as a camera's
DMA would leave a frame in DRAM. That is by design: the timed interval starts with the frame in DRAM, not on the
array. The copy and the check of the previous output form the **untimed gap of 22.9 µs per unit** (audit finding 10;
lv1 session), so the **sustained period is 0.5505 ms** against the 0.5258 ms median (final session). The energy
windows include that gap (host work near idle power), so it adds to Cereals's energy per output rather than hiding
any.

## Energy definitions

Per window, with P the VCC_SOM power (the SOM supply, not the whole board) and T the window span: **total** =
∫P / outputs; **above an idle reference B** = (∫P − B · T) / outputs. Two references:

- **B1** = idle with the Cereals image loaded: 4.2429 ± 0.0099 W (final session, mean ± half the spread of six
  30 s readings).
- **B0** = idle with the PL empty (no overlay, no driver): 3.1572 ± 0.0045 W (final session). B1 − B0 = 1.086 W is
  the PL's idle power, which Cereals carries and the A53 does not.

An idle error δ moves an above-idle value by δ × the sustained time per output ([`../README.md`](../README.md), "Idle
uncertainty").

The lead figure is the total. Both references were measured in the same session as the workloads, so Cereals's
energy above B0 is measured directly; the A53 ran with the PL empty, so its above-idle figure is above B0. The Jetson
figures use their own definition (above the board's idle with nothing running) and a different power rail.

## Results

Reported numbers: [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (Cereals and A53 in one session; ratios A53 / Cereals, recomputed from its `final.json`).
The Jetson columns are cereals-benchmarks' measurements at **144**, not re-measured, and not part of the comparison.

| | Cereals 180 | A53 180, 4t ACTIVE, PL empty | A53 180, 1t ACTIVE, PL empty | Jetson Nano MAXN, **144** | Jetson Orin MAXN, **144** |
|---|--:|--:|--:|--:|--:|
| ms per output (median) | **0.5258** | **1.8149** | 6.8981 | 0.624 | 0.110 |
| sustained ms per output | 0.5505 | 1.8334 | 6.9007 | – | – |
| window spread (sustained) | 0.05 % | 0.14 % | 0.06 % | | |
| mean power, W | 5.719 | 4.163 | 3.401 | | |
| mJ per output, total | **3.149** | **7.775** | 23.575 | 3.47 | 2.10 |
| mJ above B1 | 0.814 | – | – | – | – |
| mJ above B0 | 1.411 | 1.879 | **1.689** | – | – |
| mJ above the board's idle (Jetson definition) | – | – | – | 2.00 | 1.32 |
| evidence | [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md): 272,467 fields, every one checked | the same; 4,492,800 values verified before timing | the same | [`Jetson/`](Jetson/README.md) | [`Jetson/`](Jetson/README.md) |

**Cereals against the A53, same task, same board:**

| | Ratio |
|---|--:|
| Speed-up, median (1.8149 / 0.5258) | **3.45×** |
| Speed-up, sustained (1.8334 / 0.5505) | 3.33× |
| Total energy per output, against the A53's lowest total (4 threads: 7.775 / 3.149) | **2.47× lower** |
| Energy above B0, against the A53's lowest above B0 (1 thread: 1.689 / 1.411) | **1.20× lower** |
| Energy above B0, against 4 threads (1.879 / 1.411) | 1.33× lower |

Read honestly: Cereals is 3.45× faster and needs 2.5× less total energy per field. Once both sides' idle power is
removed the margin shrinks to 1.2× against the A53's lowest-energy configuration (1 thread), because the A53 cores
draw little above B0 while Cereals carries the PL's 1.09 W idle. The A53 baseline is a competent one (separable
windows, hoisted invariants, NEON auto-vectorisation): 2.5× from a simple throughput bound (0.74 ms, set by its
7.88 M instructions per field at dual issue; [`../README.md`](../README.md), "Optimisation effort"). No GPU ratio is
given: the GPU numbers are for the 144 task, and at 144 the Nano (0.624 ms) was faster than the earlier Cereals
image (0.840 ms): there is no matched-size GPU comparison (audit B7). The Jetson energy is from a default-DVFS run,
the time from a separate fixed-clock run (Nano MAXN at fixed clocks: 3.36 mJ; [`Jetson/README.md`](Jetson/README.md)).

**Earlier sessions.** Cereals 0.5286 ms median, 0.5531 ms sustained, 3.165 mJ total, 0.805 mJ above B1 (lv1,
24 Oct, [`lv1_board_20261024`](../../research/paper/cereals_v1_2026_10/results/lv1_board_20261024/README.md)); the
A53 4t ACTIVE with the pre-move binary `cpu-a53` (`01195a23…`): 1.817 ms median, 2.028 ms sustained, 8.36 mJ total,
1.943 mJ above B0 (25 Oct, PL empty,
[`final_board_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md)), 1.850 ms
with the PL loaded (24 Oct).

**Inputs (audit B12).** The clip is a synthetic re-render of the drone flyover at 625 fps (180 px), so the motion per frame is small: median 0.13 px ([`../common/data/README.md`](../common/data/README.md)).

**Co-design (audit B10).** The array program uses two instructions added in the io-boost work that profiled this
workload: **XOP** (narrow source operand, three-address write) and **DIVSTEP** (one non-restoring division step; the
Q.7 divisions are seven of them). The A53 runs the same arithmetic with its own instructions.

**Board binaries (audit B3).** The reported numbers were measured with binaries built from this tree's source (fork
commit `5874f933`): Cereals `bin/pyrlk` (`72027534adfb…`, built on the board, `make board60`) and the A53
`a53-pyrlk` (`773b6952eb5a…`, cross-built), in the final session ([`../README.md`](../README.md), "Results").

## Accuracy against ground truth

`reference/accuracy.py`: endpoint error (px) per 3 × 3 block against the mean truth vector of its valid pixels
(`software/common/data/flow_stats.py`), over all blocks of all units, the two pairs that cross the camera-shake
window's edges excluded (144: 299, 374; 180: 374, 468). Cereals's and the A53's outputs are bit-identical to the
reference's, so this is the accuracy of both.

| Set | Blocks | EPE median | EPE p95 | EPE mean | Median of unit medians | Median of unit p95 | Truth median / p95 |
|---|--:|--:|--:|--:|--:|--:|--:|
| 144, all | 1,141,514 | 0.0317 | 0.0925 | 0.0393 | 0.0316 | 0.0853 | 0.135 / 0.581 |
| 180, all | 2,231,508 | 0.0312 | 0.0976 | 0.0397 | 0.0317 | 0.0933 | 0.135 / 0.582 |
| 144, outside the shake | 971,020 | 0.0298 | 0.0863 | 0.0369 | 0.0303 | 0.0818 | 0.122 / 0.231 |
| 180, outside the shake | 1,896,726 | 0.0293 | 0.0926 | 0.0375 | 0.0306 | 0.0882 | 0.122 / 0.231 |
| 144, shake | 170,494 | 0.0451 | 0.1175 | 0.0532 | 0.0448 | 0.1152 | 0.470 / 0.890 |
| 180, shake | 334,782 | 0.0447 | 0.1159 | 0.0523 | 0.0438 | 0.1141 | 0.470 / 0.890 |

The truth statistics agree to 0.001 px and the errors to within 0.005 px, so the re-rendered 180 clip poses the same
task as the 144 one (a zero field would score the truth magnitude: mean 0.181 px).

## The array program: the iob3 rewrite and its cycles

The measured program is the deployed `lkpyr` (Tables II / V at 144) built for the 60 × 60 array, with nine kernels
rewritten bit-exactly in the iob3 study (`cereals/lk_rewrite.hpp`): products by offset adds at the contract
widths, the solve without copies, the Q.7 divisions by seven DIVSTEP instructions, and three-address XOP forms
instead of copies. One field is 157 launches and **97,088 array cycles** (485.4 µs at 200 MHz) in the RTL-calibrated
model `cereals.timing.model_words`, and **Verilator gives the same 97,088 cycles** on all 60 distinct programs
(96,800 = 96,800 at 48 × 48). The rewrite saves 40,378 cycles (−29.3 %) against the deployed kernels (137,466). The
list-timeline estimate is 509.7 µs per field; with the ≈ 22 µs of host and device residual measured at 48 × 48 the
estimate before the board run was 0.52–0.53 ms, which contains the board medians of 0.5286 ms (lv1 session) and
0.5258 ms (final session). Stage table, plane map
and command list: [`cereals/README.md`](cereals/README.md).

## Folders

| Folder | Contents |
|---|---|
| [`reference/`](reference/README.md) | `reference.py` (the NumPy specification, `--size 144` or `180`; `stream` writes `expected_stream.bin`), `lkpyr_reference.hpp` (the bit-exact scalar C++ reference the Cereals runner checks every unit against), `accuracy.py` |
| [`cereals/`](cereals/README.md) | the measured Cereals program: kernel generators, the runner, the cycle model, the build |
| [`ARM_A53/`](ARM_A53/README.md) | the measured A53 baseline (`pyrlk.hpp`, `LkpyrT<60>`; 144 → 48 × 48 kept) |
| [`Jetson/`](Jetson/README.md) | N. Fry's GPU ports, measured at 144 only |

What stayed in `examples/`: in the private fork, `examples/optical_flow/` held only this program (copied from
`cereals-io-boost` on 24 October 2026), its references and its 48 × 48 regression build, which is the same source
with `-DCEREALS_PPA=8`; all of it moved here. This repository keeps its own `examples/optical_flow/`: the 48 × 48
`lkpyr` of the 30 September 2026 release, which that release's tools still build
([`../../examples/optical_flow/README.md`](../../examples/optical_flow/README.md)); it is not the measured v1 program. The board sessions' frozen scripts
(`results/{lv1,v1_ports}_board_20261024/harness/build_*.sh`) still say `cd examples/optical_flow`: they record what
ran at their commits and are not rewritten. The Table V numbers at 144 come from this repository's
`examples/optical_flow` as it was before the move, not from the private fork's copy.

## Identity of the move

Before = `git archive` of `dbed1560` (`examples/optical_flow`, `software/`); after = this tree. Scripts and outputs:
`build/software_pyrlk_identity/` (`tool/`, `identity_report.txt`).

- **Cereals.** Every host-simulator variant (the measured io-boost runner at 60 × 60 and 48 × 48, the deployed-kernel
  build `-DLKPYR_BASELINE`, the legacy-path runner), linked with an API tracer that logs every instruction word
  uploaded, every command-list byte and a hash of every DMA, was built from both trees and run on 15 cases (all 624
  units of drone_180, all 499 of drone_144, the synthetic pairs, bench mode); then each tree's `reference.py`,
  `accuracy.py` and `cycles.py` ran on the outputs. **All 1,337 files written are byte-identical** (traces, the
  kernel and list dumps, every `out_*.u8`, logs, `correctness.json`, the expectations, accuracy and cycle JSON):
  the same kernels (`kernels.txt` `f4f34178…`), the same stream list (`146c83a5…`), outputs `2da56521…` (180) and
  `576a8623…` (144), the same 97,088 / 96,800 / 137,466 model cycles. The Makefile's compile and link commands are
  unchanged (`make -n -B`, paths normalised); `make`, `make test` and `cross60` pass.
- **A53.** The polish of `pyrlk.hpp` and `app.cpp` is comments only: both binaries are byte-identical before and after
  (`aarch64-static` `07707dbf…`, `x86_64` `79c56a87…`), and every field of both bundles passes at 1 and 4 threads.

## Reproduce

From the repository root, with `build/data` in place ([`../common/data/DRONE.md`](../common/data/DRONE.md)):

```bash
make -C software/pyrlk/cereals             # host simulators (60 x 60 and 48 x 48)
make -C software/pyrlk/cereals check       # synthetic pairs, then every unit of drone_180 and drone_144 against
                                             # the C++ and NumPy references, and the accuracy
make -C software/pyrlk/cereals cycles      # model cycles per field (after check)
make -C software/pyrlk/ARM_A53               # A53 binaries (x86_64 and the static KV260 one)
make -C software/pyrlk/ARM_A53 check         # every field at 180 and 144, 1 and 4 threads; 180 under qemu-aarch64
```

Board runs: [`cereals/README.md`](cereals/README.md#board-kv260-cereals-v1-image) (Cereals) and
[`../common/a53_harness/README.md`](../common/a53_harness/README.md) (A53, `run_v1.sh PL_EMPTY=1`).
