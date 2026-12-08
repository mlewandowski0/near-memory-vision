# GBP-DFF reference: the integer contract and the NYU Depth v2 cases

Every GBP-DFF implementation in this tree (the Cereals program, the A53 baseline, and at 96 × 96 the Jetson port)
is checked bit for bit against one integer reference, on cases made by one generator. This folder documents both and
holds the generator. **The reference modules themselves stay in `tools/belief_propagation/`** (below: the simulator
and RTL tests, the Cereals program generator and the A53 bundle writer import them from there).

## The contract

One depth map from a focal stack of 32 uint8 slices of N × N pixels (slice-major, raster):

1. **Focus** — `focus_fixed.streaming_focus(stack, response_bits=10)`: per pixel the exact 10-bit modified Laplacian
   |2I − W − E| + |2I − N − S| of each slice (zero outside the image; range 0..1,020), the first argmax over the
   slices (label 0..31), the threshold t = the largest value with at least ⌈N² / 4⌉ peaks ≥ t (ties kept; 3,600 at
   N = 120), and observed = (peak ≥ t) and (peak > 0).
2. **Solve** — `gbp_fixed.run_pipeline(observed, label, (20, 40, 5))`: integer Gaussian belief propagation on three
   levels N/12, N/2, N (10 × 10, 60 × 60, 120 × 120 at N = 120), 20 / 40 / 5 synchronous iterations, each level
   warm-started from the one below. Unaries: one prior unit at label 15.5 (LU = 1, EU = 248) plus, per observed
   pixel under the node, LU += 21,333 and EU += 21,333 × 16 × label. Messages: precision LM = ⌊A·CL / (A + CL)⌋ with
   the power-of-two Huber weight A = 256 >> #{t ∈ 16, 32, 64, 128, 256 : |MU − MJ| > t}, mean
   MM = ⌊(2 CE + CL) / (2 CL)⌋ (511 off the grid); belief mean MU = ⌊EB / LB⌋ in Q4 labels. The module docstring
   derives every bound; nothing saturates.
3. **Output** — one byte per pixel, (MU >> 1) & 255, the depth in eighths of a label. The Cereals array delivers it
   as four 60 × 60 polyphase lane frames (lane 2a + b holds pixel (2y + a, 2x + b)); the A53 in raster order. The
   Jetson port (96 × 96 only) returns the uint16 MU.

The same code is size-generic: at N = 96 it is the 8 → 48 → 96 contract of the 48 × 48 array and of the Jetson port.

## Where the code lives, and why it stays there

| Module (`tools/belief_propagation/`) | What it is | Imported by, besides this workload's `cereals/export.py`, `cereals/rtl_replay_test.py` and `reference/gen_cases.py` |
|---|---|---|
| `focus_fixed.py` | the focus contract (step 1) | `tests/sim/test_focus_fixed.py`, `tests/sim/test_focus_cereals.py`, `software/common/a53_harness/cereals_v1.py` (A53 expectations), `tools/belief_propagation/{focus_cereals,audit_focus_resolution}.py` |
| `gbp_fixed.py` | the solve contract (step 2) | `tests/sim/test_gbp_cereals.py`, `tests/sim/test_gbp_cpu.py`, `tests/rtl/gbp_xop_test.py` (via the generator), `software/common/a53_harness/cereals_v1.py`, `tools/belief_propagation/{gbp_cereals,gbp_cereals_fast,gbp_cereals_pipeline,focus_cereals,export_gbp_pipeline,audit_focus_resolution}.py`, `research/paper/gaussian_bp_depth_2026-09-28/scripts/{fixed_pipeline_accuracy,pipeline_diagnostics}.py` (frozen) |
| `run_fixed_point_poc.py` | the optics (focal-stack rendering) that `gen_cases.py` calls | ten other scripts of `tools/belief_propagation/`, `examples/belief_propagation/kernels.hpp`, frozen research manifests |

Moving them would break those importers (the RTL test `tests/rtl/test_gbp_xop.py` among them) or leave copies, which
rule 1 of [`../../CONVENTIONS.md`](../../CONVENTIONS.md) forbids. Two C++ implementations of the same contract are
checked against it there too: `tools/belief_propagation/gbp_cpu.cpp` (`tests/sim/test_gbp_cpu.py`, every state of the
three levels) and the superseded uint64 A53 baseline `examples/baselines/gbp_dff.hpp`.

## The cases (data contract)

| | |
|---|---|
| Source | NYU Depth v2 labeled set (`nyu_depth_v2_labeled.mat`, `splits.mat`; `CEREALS_NYUV2`, default `build/external/nyuv2`; the workstation copy is in the main repository's `build/external/nyuv2/`, `splits.mat` sha256 `6e081404…`) |
| Selection | the sorted official test split, every 27th image, plus nyu0195 (the timed case): 26 scenes, zero-based indices 0, 55, 130, 189, 195, 278, 331, 411, 473, 538, 591, 657, 707, 766, 810, 859, 965, 1033, 1095, 1144, 1180, 1226, 1278, 1330, 1393, 1443 (`selection.json`) |
| Generator | [`gen_cases.py`](gen_cases.py) (moved here from `examples/gbp_dff/iob60/`): render at 2N, 32 slices, blur and mask scaled from the 96 × 96 set; luminance box-resized to N; the bytes are clip(rint(sensor_float)) |
| Case file | `build/gbp-dff-iob60/cases/n{120,96}/nyu{index:04d}.npz`: `sensor_float` (32 × N × N float32), `truth` (labels at N), `observed`, `label`, `threshold` (the focus contract, re-derived and checked by `export.py`), `nyu_index`; at 96 also `legacy_z`, `legacy_obs` |
| Hashes | [`cases.sha256`](cases.sha256): the 52 case files and `selection.json` used for every reported result (`make check` verifies them) |
| Cereals bundle | `../cereals/export.py` → `focal_stack.raw` (the uint8 stack, 460,800 B at 120), `expected_lane{0..3}.raw` (4 × 3,600 B), `program.bin`, `manifest.json` (hashes, checks, cycle model). nyu0195 at 120: `focal_stack.raw` `084def25…`, lanes `bdb4fa0d…`, `b479d5ad…`, `591b639e…`, `f5ae87b8…` |
| A53 bundle | `software/common/a53_harness/cereals_v1.py bundles` concatenates the 26 stacks (`stacks.u8`), the lanes re-interleaved to raster (`expected.u8`) and gbp_fixed's MU (`expected_mu.u16`); hashes in [`../../common/data/README.md`](../../common/data/README.md) |

`gen_cases.py` is not standalone: it loads `run_fixed_point_poc.py` and `focus_fixed.py` from `tools/belief_propagation/`
(by file path, nothing is written there) and needs h5py and scipy, which the private fork's `.venv` did not have (install them, or use another environment):

```bash
CEREALS_NYUV2=/path/to/nyuv2 /path/to/python-with-h5py software/gbp_dff/reference/gen_cases.py build/gbp-dff-iob60/cases 120 96
```

Regenerated from this folder on 25 October 2026 into `build/software_gbp_identity/regen/` (the main repository's
NYU files, anaconda Python with h5py): every array of all 52 case files equal to the files in `cases.sha256`
(`build/software_gbp_identity/regen/compare.txt`).

## Checks

`make check` (this folder): the case hashes, then the reference's own tests, `tests/sim/test_focus_fixed.py` (the
focus contract against a scalar stencil and batch argmax, ties, borders, invalid input) and `tests/sim/test_gbp_cpu.py`
(`gbp_cpu.cpp` against `gbp_fixed` state by state, and the focus-stack contract).
