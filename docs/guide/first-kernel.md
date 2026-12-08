# Install and write a first kernel

The algorithm simulator needs only Python and NumPy. In ten minutes you can run a kernel on a simulated 60 × 60 Cereals v1, read its instruction listing and cycle count, step through it in the debugger, and export it for the board.
{: .lead }

## 1. Install

The Python simulator (`simulation/cereals/` and `simulation/sim/`) depends only on NumPy:

```bash
git clone https://github.com/mlewandowski0/near-memory-vision.git cereals
cd cereals
python3 -m venv .venv && . .venv/bin/activate
pip install numpy
python simulation/examples/threshold.py
```

The examples add `simulation/` to the import path themselves. For your own scripts, either set
`PYTHONPATH=simulation`, or install the repository with `pip install -e .`, which also installs the RTL
test, documentation and animation tools.

## 2. Run the threshold example

[`simulation/examples/threshold.py`](../../simulation/examples/threshold.py) outputs 255 where an input
pixel is at least 128 and 0 elsewhere, on a whole frame at once. It prints three things.

**The instruction listing.** Every line is one 32-bit instruction word, exactly as the RTL decodes it:

```text
0000  0c000000  predicate_state    set           ; enable all PEs
0001  0e000000  ldg                None         rd=0 imm=0 ; load input
...
0009  38f02000  type1              15           rd=8 rs1=0 bits=8
0010  39402080  type1_imm          4            rd=8 imm=128 bits=8
0011  0ce0000f  predicate_io       load         rs1=15 ; select input below 128
0012  39f04000  type1_imm          15           rd=16 imm=0 bits=8
0013  0c200000  predicate_state    inv
0014  39f040ff  type1_imm          15           rd=16 imm=255 bits=8
...
```

Eight `LDG` instructions bring the frame in, one bit plane each; a copy and an 8-bit subtraction
compute `pixel − 128`; its sign bit becomes the [predicate](../architecture/predication.md); two
predicated constants write 0 and 255; eight `STG` instructions send the result out.

**A report of the whole system-on-chip**, with the host-to-fabric transfer, the kernel, and the
transfer back:

```text
fabric: 60x60 PEs, 100 patches at 200.000 MHz; host: 4x Cortex-A53
kind              duration       cycles       bytes  name
transfer_in             untimed            -       3,600  host to fabric frame
control                 untimed            -         108  install threshold_u8
fabric                0.0020 ms          406           -  threshold_u8
transfer_out            untimed            -       3,600  fabric to host frame
timed total: 0.0020 ms (partial; untimed phases are excluded)
verified 3,600 pixels; RTL-calibrated command: 406 cycles
```

The fabric's 406 cycles come from a cycle model calibrated against the RTL. The default
configuration is the deployed Cereals v1 image (60 × 60 PEs at 200 MHz); `--patches` or another
`FabricConfig` changes the array size or the clock. The transfers are counted (bytes, AXI beats and
bursts) but not timed: no board DMA interval has been calibrated for the Cereals v1 image yet, so
the total is marked partial. These are model numbers, not board measurements
([how to read our numbers](../results/reading-numbers.md)).

**A check:** the script compares the output with a NumPy reference and stops if any pixel differs.
Every program should end like this.

## 3. Step through it

```bash
python simulation/examples/threshold.py --debug
```

The debugger stops at a label and shows the watched registers as whole images, then a per-instruction
schedule:

```text
delta [8:16]
[[-128 -127 -126 ...  -71  -70  -69]
 [ -68  -67  -66 ...  -11  -10   -9]
 ...

pc  src  start  fetch  resource  issue    end  cache  instruction / label
 9    9     98      0         0      8    106      -  TYPE1.15
10   10    106      0         0      8    114      -  TYPE1_IMM.4
11   11    114      0         0      1    115      -  PREDICATE.14 ; select input below 128
```

`delta` occupies planes 8 to 15 of every PE. Each 8-bit operation issues in 8 cycles and the predicate
update in 1, as in the [ISA tour](../architecture/programming-model.md).

## 4. Write your own

The pattern is always the same: name registers, emit instructions, build, run, compare with NumPy.

```python
import numpy as np
from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator

b = KernelBuilder("add_constant")
pixels = b.reg("pixels", 8)
b.setp().load_u8(pixels).addi(pixels, 7).store_u8(pixels)
kernel = b.build()

cfg = FabricConfig.deployed_kv260()
image = np.random.default_rng(0).integers(0, 249, cfg.shape, dtype=np.uint8)
soc = SocSimulator(SocConfig(fabric=cfg))
soc.send(image)
soc.install(kernel)
soc.run()
np.testing.assert_array_equal(soc.receive(), image + 7)
print(kernel.listing())
```

From here, the other examples in [`simulation/examples/`](../../simulation/examples/) add one idea
each:

| Example | Adds |
|---|---|
| `neighbourhood_dilation.py` | NEWS shifts in four directions, a local spatial operation |
| `temporal_change.py` | state kept in the PEs across several frames |
| `repeat_copy.py` | hardware loops with address strides |
| `fvit_softmax_cf7.py` | in-patch max and sum with NEWS and the patch broadcast, a look-up table and a division |
| `systolic_gemm.py` | the systolic Type-2 dataflow |

## 5. Export for the board

```bash
python simulation/examples/threshold.py --export build/threshold-bundle
```

writes a bundle: the program as deployed instruction words, a listing, a manifest and the input
frame. A C++ runner to build on the board is generated only for `FabricConfig.release_20260930()`,
the 48 × 48 image of the 30 September 2026 release; no generated runner has been
checked on the Cereals v1 image, whose programs run through the hosts under `software/*/cereals`
([run on a KV260](../fpga_deployment.md)).

## Where to go next

- [Algorithm development](../algorithm_development.md): the full Python API, the timing and DMA
  models, the debugger and the export bundle.
- [Simulator programming guide](../simulator_programming_guide.md): the low-level instruction
  representation.
- [Porting from SCAMP](porting-from-scamp.md), if you have SCAMP code.
- The [workloads](../workloads/index.md): complete programs, each with a reference and a CPU baseline.
