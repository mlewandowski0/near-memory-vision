# Algorithm framework examples

Start with the paired tutorial in [`examples/hello_cereals/`](../../examples/hello_cereals/README.md):
an event camera and the Game of Life, each in Python on this simulator and in C++ for the host simulator and
the KV260. It lives there, not here, because each example is a Python program, a C++ program and a board run
that must agree.

These programs introduce the public Python algorithm API in increasing order of
complexity:

| Program | Pattern demonstrated |
|---|---|
| `threshold.py` | Predication, byte input/output, debugger, SoC report and native export |
| `neighbourhood_dilation.py` | Four NEWS movements and a local spatial operation |
| `edge_count.py` | Registers declared as memory ranges, a NEWS move, predication and a reduction: the program the site steps through |
| `temporal_change.py` | PE-local state retained across multiple frame invocations |
| `repeat_copy.py` | Compact structured REPEAT with signed raw-field address strides |
| `fvit_softmax_cf7.py` | In-patch max/sum with NEWS and patch broadcast, predicated LUT and restoring division: the fViT host softmax reproduced bit-exactly on the fabric (CF7) |

```bash
python simulation/examples/threshold.py
python simulation/examples/threshold.py --debug
python simulation/examples/threshold.py --memory
python simulation/examples/threshold.py --patches 16
python simulation/examples/threshold.py \
  --export build/algorithm-framework-threshold
python simulation/examples/neighbourhood_dilation.py
python simulation/examples/neighbourhood_dilation.py --patches 16
python simulation/examples/temporal_change.py
python simulation/examples/temporal_change.py --memory
python simulation/examples/repeat_copy.py
python simulation/examples/fvit_softmax_cf7.py
```

`threshold.py`, `neighbourhood_dilation.py` and `temporal_change.py` default to
the deployed Cereals v1 geometry, `FabricConfig.cereals_v1()` (10 patches
per side, 60 x 60 PEs, 200 MHz); `--patches` changes the patches per side. The
16-patches-per-side runs model a 96x96 array. They are not claims about a built
FPGA. `kernel.export()` writes the generated native runner only for
`FabricConfig.release_20260930()`, the 48x48 image of the 30 September 2026
release; for the deployed configuration it writes words and a manifest only.
`fvit_softmax_cf7.py` and `systolic_gemm.py` pin
`FabricConfig.release_20260930()` (48x48), because CF7 and the systolic GEMM
belong to that image; SYS.STEP is not in Cereals v1.

The dilation and temporal-change programs are deliberately small algorithmic
building blocks rather than claims about complete Flow or DIP implementations.
They use the same NEWS, predicate and persistent-state behavior those mappings
depend on.

`--memory` prints two intentionally separate views. The kernel table attributes
LDG requests and STG capture-buffer updates to individual instructions. The SoC
table counts MM2S/S2MM stream beats, AXI memory bursts and handshakes, coherent
buffer copies, and exact-matching KV260 API measurements where available.
