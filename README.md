# Cereals

**An open, digital pixel-processor array for near-memory computer vision.**

Cereals is a pixel-processor array with the SCAMP programming model: one instruction stream, executed by
every pixel at once. Each of its 60 × 60 processing elements has 1,024 bits of memory and a bit-serial ALU,
talks to its four neighbours, and shares int8 multipliers with the elements around it. A program chooses its
own resolution (60, 120, 180 or 240 pixels a side) and the width of every value. The prototype runs on a
KV260 FPGA board.

Maciej Lewandowski, Nicholas Fry, Shinjeong Kim, Andrew J. Davison, Paul H. J. Kelly and Piotr Dudek.
University of Manchester and Imperial College London.

## What is here

| Path | Contents |
|---|---|
| `simulation/cereals/` | The Python API: `KernelBuilder`, the simulator, cycle and transfer models |
| `simulation/examples/` | Small programs, each checked against a NumPy reference |
| `software/` | The workloads (feature tracking, optical flow, depth from focus, a vision transformer, PixelRNN, CNNs): array programs, references and CPU baselines |
| `hardware/fpga/host/`, `hostsim/`, `linux/` | The host runtime, a host-side simulator and the Linux driver |
| `examples/hello_cereals/` | A first program, in Python and C++ |
| `hardware/fpga/kv260/` | Run on a KV260: load the released bitstream, run a first program |
| `docs/` | The sources of the project site (draft documentation) |

The KV260 bitstream is on the [Releases page](https://github.com/mlewandowski0/near-memory-vision/releases); [`hardware/fpga/kv260/`](hardware/fpga/kv260/README.md) gives
the five steps to load it and run a first program. Not here yet: the RTL and the model weights and input
sequences. To use the RTL before its release, contact the authors.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test,docs]"
python simulation/examples/edge_count.py  # an edge detector, checked against NumPy
make test-sim                             # the simulator tests
```

A program is a list of operations on named ranges of each pixel's memory:

```python
import numpy as np
from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator

b = KernelBuilder("add_constant")
pixels = b.reg("pixels", 8)
b.setp().load_u8(pixels).addi(pixels, 7).store_u8(pixels)
kernel = b.build()

config = FabricConfig.cereals_v1()
image = np.zeros(config.shape, dtype=np.uint8)
soc = SocSimulator(SocConfig(fabric=config))
soc.send(image)
soc.install(kernel)
soc.run()
np.testing.assert_array_equal(soc.receive(), image + 7)
```

`make help` lists the other targets; `make docs` builds the site under `build/docs-site`.

## Citing and licence

See `CITATION.cff` and `LICENSE`.
