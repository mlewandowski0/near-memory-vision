# PyrLK references

What every PyrLK implementation is checked against. Integer arithmetic throughout, so the checks are bit for bit.

| File | What it is | Used by |
|---|---|---|
| [`reference.py`](reference.py) | **Read first.** The independent NumPy specification of `lkpyr` (its docstring states the algorithm stage by stage). `synth` writes synthetic frame pairs, `expect` their fields, `stream` the fields of a clip (`expected_stream.bin`: unit u = frames (u, u + 1), 4 bytes per block), `check` compares a run's `out_NNNNN.u8` with an expectation. `--size 144` or `180` | the expectation of every platform: the Cereals runner (bench mode), the A53 bundles (`pyrlk-180`, `pyrlk-144`), the Jetson port at 144 |
| [`lkpyr_reference.hpp`](lkpyr_reference.hpp) | The bit-exact scalar C++ reference, `lkpyr_ref::reference_lkpyr<NC>`: the same algorithm in plain loops over arrays, with its own constants; it shares no code with the kernel generators | the Cereals runner, on every unit it computes |
| [`accuracy.py`](accuracy.py) | Endpoint error of a run's fields against the drone simulator's ground truth (`drone_truth.npz`; truth flow as `software/common/data/flow_stats.py`) | the accuracy table of [`../README.md`](../README.md#accuracy-against-ground-truth) |

`reference.py` and `lkpyr_reference.hpp` were written separately and agree on every unit of drone_180 (624),
drone_144 (499) and the synthetic pairs. Until 25 October 2026 the C++ reference was the last function of
`../cereals/kernels.hpp` (`pyr::reference_lkpyr`); it moved here with its own constants, and `../cereals/main.cpp`
static_asserts that the program's constants equal them.

```bash
python reference.py stream build/data/drone_180/frames.u8 build/optical_flow60/drone180/expected_stream.bin --size 180
python reference.py check <out_dir> <expected_stream.bin> --size 180
python accuracy.py <out_dir> build/data/drone_180/drone_truth.npz [--json out.json]
```
