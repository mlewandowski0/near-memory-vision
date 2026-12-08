# GBP-DFF on the Arm Cortex-A53 (apps `gbp-dff-opt`, `gbp-dff-opt-recip`, `gbp-dff-opt-neon`)

The measured A53 baseline of GBP depth from focus at 120 × 120 (levels 10 → 60 → 120, 20 / 40 / 5 iterations; the
same code runs the 96 × 96 regression). The task, the contract on every platform and the comparison with Cereals
are in [`../README.md`](../README.md).

**Final session**, 25 October 2026, KV260, 4 × A53 at 1.333 GHz, `OMP_WAIT_POLICY=ACTIVE`, PL empty, nyu0195,
`a53-gbp_dff` (`8100ec51af96…`) cross-built from this folder's source (fork commit `5874f933`; [`final_board_v1_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)):

| App | Threads | Median ms per depth map (sustained) | mJ total / above B0 |
|---|--:|--:|--:|
| `gbp-dff-opt-neon`: **the baseline** (the faster) | 4 | **5.2813** (5.3180) | **23.392** / 6.617 |
| | 1 | 19.2697 (19.2871) | 67.032 / **6.340** |
| `gbp-dff-opt` | 4 | 5.8249 (5.8592) | 25.609 / 6.919 |
| | 1 | 21.2069 (21.2212) | 73.825 / 6.618 |

`gbp-dff-opt-neon` is 1.10× faster than `gbp-dff-opt` at 4 threads (5.8249 / 5.2813) and lower in energy, so it is
the reported GBP-DFF A53 baseline (llvm-mca had estimated ≈ 3.7 ms). Every timed pass verified its bundle before
timing (0 mismatches). PASSIVE, the 26-case forms and the recip / superseded variants were not re-measured (dropped
for time by the designer).

Earlier, 25 October 2026, 4 threads ACTIVE, the PL empty
([`final_board_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md); binary
`cpu-a53` `01195a23…`, built from fork commit `0a969cc0`, before the move into this folder):

| App | What | Median ms per depth map (sustained) | mJ total / above B0 |
|---|---|--:|--:|
| `gbp-dff-opt` | uint32 cells, 32-bit hardware divide (the baseline until the final session) | 5.941 (6.548) on nyu0195; 5.930 (6.543) cycling over the 26 cases | 27.86 / 7.12 (nyu0195) |
| `gbp-dff-opt-recip` | the same with a reciprocal-estimate division and an exact correction: measured **2.06× slower**, kept as the documented alternative | 12.225 (12.718) on nyu0195; 12.297 (12.787) over the 26 cases | 51.07 / 10.82 (nyu0195) |
| `gbp-dff-opt-neon` | the same pass with the eight message divisions per pixel as two exact 4-lane NEON divisions (FRECPE + FRECPS, one integer correction; MU keeps UDIV) | not measured in this session (final session above: 5.2813) | — |
| `gbp-dff` (superseded, `examples/baselines/gbp_dff.hpp`) | uint64, nine 64-bit `udiv` per pixel-iteration (audit finding 2) | 28.785 (30.586) on nyu0195 | 126.99 / 30.12 |

Every timed configuration of that session verified its whole bundle before timing (26 cases: 806,400 values, the
lane bytes and the 16-bit MU, 0 mismatches).

The NEON variant's exactness proof is in the header of `gbp_dff_opt.hpp`; each run checks the FRECPE error bound and,
before the bundle, 2.4 M adversarial divisions (`CEREALS_GBP_DIVTEST`).

## Files

| File | What it is |
|---|---|
| [`gbp_dff_opt.hpp`](gbp_dff_opt.hpp) | **Read first.** `gbp_dff_opt::Pipeline`: the header derives why uint32 is exact, explains the padded grid that removes every bounds check, and documents both divisions with their board times |
| [`app.cpp`](app.cpp) | The harness apps: load the bundle; verify every output byte and every MU against the reference, and random stacks against the superseded uint64 code (`examples/baselines/gbp_dff.hpp`, an independent check only); the timed unit |
| [`Makefile`](Makefile) | `make`: `build/software_a53/{x86_64,aarch64-static}/a53-gbp_dff`; `make check` (rules in `../../common/a53_harness/a53.mk`) |

## Contract (A53 side)

| | |
|---|---|
| Input in memory when timing starts | the 32 × 120 × 120 uint8 focal stack of the case in RAM (the bundle's `stacks.u8`, loaded before timing) |
| Output in memory when timing stops | 120 × 120 depth bytes, (MU >> 1) & 255, raster order |
| Timed unit | one `Pipeline::run` (focus, threshold, unaries, the three levels, the output bytes) in one OpenMP parallel region |
| Excluded | bundle loading, the `Pipeline` allocation (once), the verification of every case before timing, `mean()` (checks only) |
| Statistic | `a53::benchmark`: one untimed warm-up pass over the bundle (the 25 October board run used the earlier default, one warm-up unit), then 5 windows of 30 s; per window the median unit time and the sustained time (span / units); medians over the windows |
| Cases | `CEREALS_GBP_CASE=nyu0195` times the array's case (the comparison row); without it the units cycle over the 26 cases |

## Build and check

```bash
make -C software/gbp_dff/ARM_A53          # native + static KV260 binary (Vitis GCC 13.4, -O3 -mcpu=cortex-a53 -fopenmp)
make -C software/gbp_dff/ARM_A53 check    # the three apps on 120 and 96 at 1 and 4 threads (x86); qemu-aarch64: all three on 120, the neon app on 96
```

Bundles: `build/baselines-v1/bundles/gbp-dff-{120,96}` (`software/common/a53_harness/cereals_v1.py bundles`;
hashes in [`../../common/data/README.md`](../../common/data/README.md)).

## Identity of this folder

- **Outputs.** Every output byte and MU of both divisions at 1 and 4 threads, on all 26 cases at 120 and 96 plus
  random focal stacks (x86_64), and on the 120 cases under qemu-aarch64 (the KV260 build flags), are identical
  before (`git archive` of fork HEAD `dbed1560`) and after the clean-up of 25 October:
  `build/software_gbp_identity/a53_{before,after}/outputs.sha256`, `compare.txt`. `make check` passes.
- **Machine code.** That clean-up changed comments only; the static KV260 binary built from this folder is
  byte-identical before and after it (`binaries.sha256` in the same folders). The earlier move out of
  `examples/baselines/` did change code generation (GCC now inlines `Pipeline::focus` into `run_t`'s parallel body;
  `build/software_a53_identity/`), so the 25 October numbers, from the pre-move binary, were re-measured from this
  folder in the final session (table above). The identity folders named here are in the private fork's untracked
  `build/`, not in this repository.
