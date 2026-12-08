# DIP S10 on the Arm Cortex-A53

> **Scope, first.** This baseline runs the same task as Cereals (setting S10, 240 × 240, the drone clip, the same
> reference). The reported board figure, **1.4816 ms per frame** (4 threads ACTIVE, PL empty), was measured in the
> final session of 25 October 2026 with `a53-dip` (`90e14ffde7d2…`) cross-built from this folder's source (fork commit
> `5874f933`): [`final_board_v1_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md).

The measured A53 baseline of Descriptor-In-Pixel, setting S10, at 240 × 240 (and 144 × 144, the old size). Task,
contract and the comparison: [`../README.md`](../README.md).

| File | What it is |
|---|---|
| [`dip_s10.hpp`](dip_s10.hpp) | **Read first.** The algorithm: `dip_s10::Tracker`, written from the specification for speed. Its header states what one frame computes, stage by stage, and why each speed change is exact |
| [`app.cpp`](app.cpp) | The harness app `dip-s10`. It loads the bundle, then verifies every frame, untimed, against the per-frame digests, against the NumPy planes when present and, with `CEREALS_DIP_CPPREF=1`, against the C++ reference in lock step. Then comes the timed unit (banner `TIMED`) |
| [`Makefile`](Makefile) | `make` builds `build/software_a53/x86_64/a53-dip` and the static KV260 binary `build/software_a53/aarch64-static/a53-dip`. `make check` runs the four bundles (240 and 144, drone and synthetic) at 1 and 4 threads on x86, then the 240 drone clip under qemu-aarch64 |

**Timed unit:** one frame. A grey frame in RAM (the whole clip is resident) goes in; the feature plane, n × n bytes of
0 or 1, comes out in RAM. The descriptors are tracker state: they are kept from frame to frame and verified every
frame, but not delivered. Each pass over the clip starts from reset. Harness, OpenMP settings and statistic:
[`../../common/a53_harness/`](../../common/a53_harness/README.md).

**How it is fast, and why it stays exact** (details in `dip_s10.hpp`):
- narrow planes (uint8 image through the blur, int16 maps);
- zero-padded planes, so the loops auto-vectorise without bounds checks;
- payload-free masks as separable morphology;
- the LMT rule folded into one pass per sub-step;
- row bands per thread, with private halos and three barriers per frame.

It is about 3.5× from a simple throughput bound (0.42 ms per frame at 4 threads: 1.48 M NEON operations and 1.50 M
loads / stores per frame; [`../../README.md`](../../README.md), "Optimisation effort"), more than the first audit's ~2×.

## Board results

| Configuration | ms / frame (median) | sustained | mean W | mJ / frame | above idle | Evidence |
|---|--:|--:|--:|--:|--:|---|
| **4 threads ACTIVE, PL empty** (final, 25 Oct) | **1.4816** | 1.5057 | 4.800 | **7.304** | 2.501 above B0 | [`final_board_v1_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) |
| 1 thread ACTIVE, PL empty (final, 25 Oct) | 4.8813 | 4.8933 | 3.614 | 17.693 | **2.238** above B0 | the same |
| 4 threads ACTIVE, PL empty (25 Oct, pre-move binary `01195a23…`) | 1.484 | 1.682 | 4.751 | 7.99 | 2.669 above B0 | [`final_board_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md) |
| 4 threads ACTIVE, PL loaded (24 Oct, pre-move binary) | 1.483 | 1.681 | 5.820 | 9.78 | 2.658 above B1 | [`v1_cpu_board_20261024`](../../../research/paper/cereals_v1_2026_10/results/v1_cpu_board_20261024/README.md) |
| 1 thread ACTIVE, PL loaded (24 Oct, pre-move binary) | 4.908 | 4.928 | 4.697 | 23.15 | 2.258 above B1 | the same |

Each row is the median of 5 × 30 s windows. In the final session the time comes from a timing pass and the energy
from a separate energy pass (B0 = 3.1572 ± 0.0045 W). PASSIVE was not measured with the PL empty (dropped by the
designer during the session). The lowest total energy is 4 threads; the lowest energy above B0 is 1 thread.

## Identity of the move and the polish

Scripts and outputs are in `build/software_dip_identity/` (`SUMMARY.txt`, `a53/`, `tool/a53_identity.sh`).
"Before" is the binary pair built from a `git archive` of `dbed1560`; it is byte-identical to the
`build/software_a53` binaries of that commit.

- **Outputs: identical.** 17 of 17 job pairs match byte for byte: exit status, stdout including the canonical
  SHA-256, stderr and `correctness.json`.
  - x86, at 1 and 4 threads, on all four bundles.
  - x86 with the C++ reference in lock step (`CEREALS_DIP_CPPREF=1`), on all four bundles.
  - qemu-aarch64, at 1 and 4 threads, on the 240 drone and 144 synthetic bundles.
  - One bench smoke run (x86, 4 threads): `correctness.json` and the `timing.csv` header match.
- **Machine code: different.** The unused XorShift draw was removed; S10's search code is the counter. Removing it
  drops one member of `Tracker`, which shifts the member offsets.
  - The timed parallel body (`Tracker::frame._omp_fn.0`) and the stage functions have the same number of
    instructions as before; only immediate field offsets differ (`a53/disasm/offsets_only.txt`).
  - The constructor (untimed) is rescheduled.
- **Hashes.** New static aarch64 binary: `04177cd7ec443a57a89e6796f48137bfce90fff44eb5d0bd57f91616cc6d0f0c`. Before
  the polish (and after the move into `software/`): `ac8b758c…`. The measured board binary: `01195a23…` (the legacy
  multi-app `cpu-a53`, `build/software_a53_identity/`).

An earlier move, from `examples/baselines`, has its own identity proof in `build/software_a53_identity/`.
