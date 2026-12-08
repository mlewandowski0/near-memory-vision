# PyrLK (lkpyr) on the Arm Cortex-A53

The measured A53 baseline of pyramidal Lucas–Kanade (`lkpyr`): 180 × 180 frames → 60 × 60 field (and 144 → 48 × 48,
the Table V size), OpenMP over the PE rows. The task, the contract on every platform and the comparison are in
[`../README.md`](../README.md).

**Board result** (final session, 25 October 2026, PL empty, `a53-pyrlk` `773b6952eb5a…` cross-built from this
folder's source, fork commit `5874f933`; [`final_board_v1_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)): 4 threads `OMP_WAIT_POLICY=ACTIVE` **1.8149 ms per field** (median;
sustained 1.8334 ms), 7.775 mJ total, 1.879 mJ above B0; 1 thread ACTIVE 6.8981 ms (sustained 6.9007 ms), 23.575 mJ
total, **1.689 mJ above B0** (the lowest above B0).

Earlier: 1.817 ms (sustained 2.028 ms), 8.36 mJ total, 1.943 mJ above B0 on 25 October with the pre-move binary
(`cpu-a53` `01195a23…`, built from `examples/baselines`;
[`final_board_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md)). The
binary built in this folder generates different machine code: in its own translation unit GCC inlines more into
`LkpyrT::field`'s parallel body (5,868 → 8,076 A53 instructions at 48, 6,784 → 9,164 at 60; the stage functions
themselves are identical). The outputs are identical; on x86 the time is unchanged (0.1113 vs 0.1114 ms,
`build/software_a53_identity/pyrlk_ab/` in the private fork), and on the board the medians agree within 0.2 %.

| File | What it is |
|---|---|
| `pyrlk.hpp` | **Read first.** The algorithm, `lkpyr_cpu::LkpyrT<NC>` (`Lkpyr60` for 180, `Lkpyr48` for 144): its header lists the stages of one field in order and every exact difference from the reference |
| `app.cpp` | The harness app `pyrlk`: loads the bundle (size from the file sizes), verifies every field of the stream against the NumPy expectation, then times one field per unit (the `==== TIMED` block) |
| `Makefile` | `make`: `build/software_a53/{x86_64,aarch64-static}/a53-pyrlk`; `make check`: every field at 180 and 144, 1 and 4 threads (x86), then 180 under qemu-aarch64 |

**Timed unit:** one field from two frames already in RAM (`LkpyrT<NC>::field`), cycling over all stream units;
loading and the verification pass are outside. Harness, windows and energy:
[`../../common/a53_harness/`](../../common/a53_harness/README.md). **Bundles:** `build/baselines-v1/bundles/pyrlk-{180,144}`
(`frames.u8` and the NumPy `expected_stream.bin` of [`../reference/reference.py`](../reference/reference.py) `stream`;
hashes in [`../../common/data/README.md`](../../common/data/README.md)).

## Identity

- The move from `examples/baselines` (25 Oct): outputs identical on every bundle, `build/software_a53_identity/`.
- The polish of 25 Oct (`pyrlk.hpp`'s header: the stages of a field, references to `software/pyrlk`; `app.cpp`'s
  reference path): comments only. Both binaries are **byte-identical** to those built from the commit before it
  (`aarch64-static/a53-pyrlk` `07707dbf…`, `x86_64/a53-pyrlk` `79c56a87…`), and every field of both bundles passes
  at 1 and 4 threads (`build/software_pyrlk_identity/a53/`).
