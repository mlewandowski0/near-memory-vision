# GBP-DFF: Gaussian belief propagation depth from focus

**Scope first.** Cereals and the A53 are measured at 120 × 120 on the same task, checked against the same reference.
The Jetson GPUs were measured **only at 96 × 96** (levels 8 → 48 → 96), so their cells for 120 × 120 are "not
measured", never filled. At that old size the Jetson Nano **beat** Cereals: 0.859 ms against 3.110 ms on the
earlier 60 × 60 image (audit finding 5, [`2026-10-25_evaluation_audit.md`](../../research/paper/cereals_v1_2026_10/studies/2026-10-25_evaluation_audit.md));
the AGX Orin took 0.180 ms. There is no matched-size GPU comparison. The 120 × 120 size is co-designed with the
array (it fills 60 × 60 PEs exactly, four pixels per PE), and so is the instruction set: the array program uses
**XOP** and **DIVSTEP**, added in the io-boost work that profiled this workload (audit B10); say so. The reported
Cereals and A53 numbers were measured in one session from this tree's source (fork commit `5874f933`), [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md); the A53
baseline is the faster of the two measured variants, the NEON-division `gbp-dff-opt-neon`.

## The task

Depth from a focal stack: 32 uint8 slices of one scene, each focused at a different depth, in; one depth byte per
pixel out. Data: 26 NYU Depth v2 test scenes (every 27th of the official test split, plus nyu0195, the timed case),
rendered into 32-slice focal stacks at 120 × 120 by [`reference/gen_cases.py`](reference/README.md).

1. **Focus**: per pixel and slice the exact 10-bit modified Laplacian; the sharpest slice (label 0..31); a pixel is
   observed if its peak response is in the top quarter.
2. **Solve**: integer Gaussian belief propagation fills and smooths the observed labels on a three-level pyramid,
   10 × 10 → 60 × 60 → 120 × 120, with 20 / 40 / 5 iterations, each level warm-started from the one below.
3. **Output**: (MU >> 1) & 255 per pixel, the depth in eighths of a label.

Why these sizes and this schedule: 120 × 120 is the largest size whose program keeps the 1,024-plane map of the
48 × 48 program unchanged and whose focal stack (460,800 B) fits the 512 KB on-chip store; on the 26 scenes 20 / 40 / 5
is as close to its converged output at 120 as at 96, and more iterations buy ≈ 0.02 labels for +24 % cycles
([`2026-10-24_workload_study.md`](../../research/paper/cereals_v1_2026_10/studies/2026-10-24_workload_study.md)).

## Folders

| Folder | Contents |
|---|---|
| [`reference/`](reference/README.md) | the integer contract (`focus_fixed` + `gbp_fixed`, kept in `tools/belief_propagation/`, see there why), the NYU case generator and the data contract with hashes |
| [`cereals/`](cereals/README.md) | the measured Cereals program (stage S11): Python generator driver and checks (`export.py`), cycle model, host runner, RTL replay; `make check` |
| [`ARM_A53/`](ARM_A53/README.md) | the measured A53 baseline `gbp-dff-opt-neon` (uint32, the message divisions as exact 4-lane NEON divisions), the measured `gbp-dff-opt` (uint32, hardware divide) and the slower reciprocal variant |
| [`Jetson/`](Jetson/README.md) | N. Fry's CUDA port (cereals-benchmarks `1318bf3`), measured at 96 × 96 only |

### Where the code lives

The Cereals program's generator modules stay in `tools/belief_propagation/` (`gbp_cereals_pipeline.py`,
`gbp_cereals_fast.py`, `focus_cereals.py`, `export_gbp_pipeline.py`, and the contracts `gbp_fixed.py`,
`focus_fixed.py`), because other code imports them: `tests/sim/test_gbp_cereals{,_fast,_pipeline}.py`,
`tests/sim/test_focus_{fixed,cereals}.py`, `tests/sim/test_gbp_cpu.py`, `tests/rtl/gbp_xop_test.py` (run by
`tests/rtl/test_gbp_xop.py`), `tools/belief_propagation/{validate_gbp_fast,compare_hostsim,audit_focus_resolution}.py`,
`software/common/a53_harness/cereals_v1.py` and frozen research scripts. Moving them would break those or leave
copies. Moved here: everything only this workload uses (`examples/gbp_dff/iob60/*` → `cereals/`, its `gen_cases.py`
→ `reference/`).

## Contract on each platform

| | Cereals (KV260 PL, 60 × 60 PEs, 200 MHz) | A53 (KV260 PS, 4 × 1.333 GHz) | Jetson Nano / AGX Orin |
|---|---|---|---|
| Size | 120 × 120 | 120 × 120 | **96 × 96 only** |
| Input when timing starts | the 32 × 120 × 120 stack in DRAM (DMA TX buffer), raster, slice-major | the same stack in RAM | the 32 × 96 × 96 stack in device memory (= DRAM on a Jetson) |
| Output when timing stops | 14,400 depth bytes in DRAM, visible to the CPU, as **four 60 × 60 polyphase lane frames** (not re-interleaved; a raster consumer would pay ≈ 14 KB of shuffling) | 14,400 depth bytes, raster | 96 × 96 uint16 MU in mapped host memory |
| Inside the interval | the **460,800-byte store DMA** of the stack, the command list (focus, solve, 4 STG + unload), the S2MM receive | `Pipeline::run` (one OpenMP region) | one CUDA graph launch + synchronise |
| Excluded | program upload, list build, the stack memcpy into the TX buffer (once), the check of every output (125.9 µs between outputs) | bundle loading, verification before timing | upload, graph capture, checks |
| Timed case | nyu0195 only (every case runs the same program and list; only the bytes differ) | nyu0195 (`CEREALS_GBP_CASE`); `gbp-dff-opt` took 5.930 ms over the 26 cases on 25 October (pre-move binary) | the timing case of its 96 × 96 set |
| Correctness | every byte of every timed output checked between units (91,173 outputs in the final session) | every bundle value verified before timing, not the timed outputs | before and after the windows |

Statistic, every platform: median time per output over five 30 s windows of back-to-back outputs, and the sustained
time (window span / outputs). Cereals's sustained period is **1.6452 ms** against its 1.5191 ms median: the gap is
the untimed output check.

## Results

Reported numbers: [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (Cereals and A53 in one session, nyu0195; ratios A53 / Cereals, recomputed from its
`final.json`).

| Platform | Median ms (sustained) | window spread | mean W | mJ total | mJ above B1 | mJ above B0 | Evidence |
|---|--:|--:|--:|--:|--:|--:|---|
| **Cereals** (cereals-v1, nyu0195) | **1.5191** (1.6452) | 0.09 % | 5.987 | **9.851** | 2.868 | 4.655 | [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md): 91,173 outputs, every one checked |
| **A53** `gbp-dff-opt-neon`, 4 threads ACTIVE, PL empty | **5.2813** (5.3180) | 0.07 % | 4.403 | **23.392** | – | 6.617 | the same; 3,246,256 values verified before timing |
| A53 `gbp-dff-opt-neon`, 1 thread ACTIVE, PL empty | 19.2697 (19.2871) | 0.03 % | 3.487 | 67.032 | – | **6.340** | the same |
| A53 `gbp-dff-opt`, 4 threads ACTIVE, PL empty | 5.8249 (5.8592) | 0.10 % | 4.326 | 25.609 | – | 6.919 | the same |
| A53 `gbp-dff-opt`, 1 thread ACTIVE, PL empty | 21.2069 (21.2212) | 0.02 % | 3.468 | 73.825 | – | 6.618 | the same |
| Jetson Nano / AGX Orin at 120 × 120 | not measured | | | | | | ([`Jetson/`](Jetson/README.md): 96 × 96 only) |

The window spread is that of the sustained time over the 5 windows. Cereals is polled every 2 ms by a separate
logger (the sensor updates every ~8.8 ms); the A53's time comes from a timing pass and its energy from a separate
energy pass (a nice-19 sampler process every 50 ms). Energy: INA260 on VCC_SOM (the SOM supply), hwmon; per window
∫P / outputs. **Total** leads. Above an idle reference B: (∫P − B·T) / outputs, with **B1** = idle with the Cereals
image loaded (4.2429 ± 0.0099 W) and **B0** = idle with the PL empty (3.1572 ± 0.0045 W), both measured in the same
session; B1 − B0 = 1.086 W is the PL's idle, which Cereals carries above B0. An idle error δ moves an above-idle value
by δ × the sustained time per output ([`../README.md`](../README.md), "Idle uncertainty").

**Comparison** (against `gbp-dff-opt-neon`, the faster A53 variant):

| | Ratio |
|---|--:|
| Speed-up, median (5.2813 / 1.5191) | **3.48×** |
| Speed-up, sustained (5.3180 / 1.6452) | 3.23× |
| Total energy, against the A53's lowest total (4 threads: 23.392 / 9.851) | **2.37× lower** |
| Energy above B0, against the A53's lowest above B0 (1 thread: 6.340 / 4.655) | **1.36× lower** |
| Energy above B0, against 4 threads (6.617 / 4.655) | 1.42× lower |

Cereals is 3.5× faster than the competent 4-thread A53 baseline, uses 2.4× less total energy per depth map and
1.4× less above B0. Against `gbp-dff-opt` the speed-up would be 3.83× (5.8249 / 1.5191); the earlier 3.9× (25 October,
`gbp-dff-opt`, pre-move binary) falls to 3.5× because the NEON-division variant is the faster baseline. Against the
superseded uint64 A53 code (28.79 ms) the factor was 19×; that number is withdrawn (audit finding 2). No Jetson ratio
is given at 120 × 120.

**How good is the A53 baseline.** `gbp-dff-opt`'s 5.94 ms (25 October) is 1.95× its simple bound (2.03 M
non-pipelined 32-bit divides per depth map × 8 cycles, 3.05 ms; [`../README.md`](../README.md), "Optimisation
effort"); its measured 145 cycles per pixel-iteration equal the in-order schedule of its compiled loop. The
NEON-division variant `gbp-dff-opt-neon` ([`ARM_A53/README.md`](ARM_A53/README.md)) is bit-exact; llvm-mca had
estimated it at ≈ 3.7 ms, and the board measured 5.281 ms, 1.10× faster than `gbp-dff-opt`.

**Board binaries (audit B3).** Cereals `bin/gbp_iob60` (`bd28d7a5…`, built on the board) is byte-identical to the
binary of the earlier sessions and to the one built from this tree (below); the A53 `a53-gbp_dff` (`8100ec51af96…`)
was cross-built from this tree's source (fork commit `5874f933`).

**Earlier sessions.** Cereals 1.5191 ms median (1.6450 sustained), 9.871 mJ total (lv1, 24 Oct,
[`lv1_board_20261024`](../../research/paper/cereals_v1_2026_10/results/lv1_board_20261024/README.md)); A53
`gbp-dff-opt` 4t ACTIVE, pre-move binary `01195a23…`: 5.941 ms (6.548), 27.86 mJ total, 7.12 mJ above B0 (25 Oct,
[`final_board_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md)).

## Reproduce

```bash
make -C software/gbp_dff/reference check     # case hashes + the reference's tests
make -C software/gbp_dff/cereals check     # export nyu0195 (every Python check) + host simulator, 3 passes
make -C software/gbp_dff/cereals check-all # 26 cases at 120 and at 96
make -C software/gbp_dff/ARM_A53 check       # the three apps, 120 and 96, x86 and qemu-aarch64
```

Board procedures: [`cereals/README.md`](cereals/README.md) section 8, and
[`../common/a53_harness/README.md`](../common/a53_harness/README.md).

## Identity of the move

`build/software_gbp_identity/` (in the private fork's untracked `build/`, not in this repository; scripts in
`scripts/`): before = `git archive` of fork HEAD `dbed1560`, after = that
tree with this folder's changes. Compared for the 26 cases at 120 and at 96: `program.bin`, `gbp_program.hpp`, the
expected and produced lanes, `manifest.json` (functional checks and the cycle model), every kernel word, list byte,
DMA and host-simulator cycle (identity shim), the joined-launch variant, and the aarch64 board binary built in the
board's gcc 11.4 (sha256 `bd28d7a5…`, the binary of both board sessions). The A53 outputs and the 52 regenerated
NYU cases are compared there too. Results: `compare_*.txt` in that folder.
