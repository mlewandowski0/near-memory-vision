# PyrLK, readable: the measured program in Python

Pyramidal Lucas–Kanade optical flow on the Cereals v1 array: two consecutive 180 × 180 grey frames in, a 60 × 60
flow field out (one vector per 3 × 3-pixel block, two 12-bit Q.7 values). This folder re-expresses the **measured**
program (the iob3 rewrite in [`../cereals/`](../cereals/README.md), stream mode) with the public
`cereals.KernelBuilder`, for a reader who knows Python and a little about images. It follows the conventions of
[`software/common/readable/README.md`](../../common/readable/README.md).

**It is the measured program, not a sketch.** `test_identity.py` proves that the 157 launches of one output are,
word for word and in order, the launches of the deployed program (the trace the C++ host simulator recorded; the
same program ran bit-exactly on the KV260). The Python functional simulator also runs these kernels over streams of
frames and matches the independent reference (`../reference/reference.py`) on every field value.

## How to read it

1. [`layout.py`](layout.py): the PE memory. Each PE holds a 3 × 3 block: 9 *regions* of 111 planes, one per
   pixel. Per-pixel fields sit at the same offset in every region; per-PE fields (coarse images, LK sums, the
   field) at absolute planes. The only file with plane numbers; each field keeps its C++ name.
2. [`program.py`](program.py): the whole schedule of one output (input, pyramid images, level 2, level 1 twice,
   the fine level twice, output) and the host's part (one command list, no host work between launches).
3. [`builder.py`](builder.py): `PyrKernel`, a `KernelBuilder` with layout fields (`k.f(FIELD)`) and the idioms
   every kernel uses (`news_from`, `where`, `each_region`, `place`, `chain`, `pixel_from`, `equals`).
4. [`arith.py`](arith.py): shift-and-add multiplication with XOP operands, predicated negation, clamping.
5. The kernels, by stage: [`kernels_io.py`](kernels_io.py) (frames in, field out),
   [`kernels_pyramid.py`](kernels_pyramid.py) (images, coarse products, the level-1 warp, field updates),
   [`kernels_lk.py`](kernels_lk.py) (window sums, normalisation, the 2 × 2 solve, DIVSTEP division),
   [`kernels_smooth.py`](kernels_smooth.py) (binomial rounds and medians of the field),
   [`kernels_fine.py`](kernels_fine.py) (block shift, per-pixel residual codes, the warp, the fine products).
6. [`simulate.py`](simulate.py): one stream in the Python simulator, the host's part played as on the board.

## Checks and report

From the repository root:

```bash
PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/pyrlk/readable   # about 10 s
PYTHONPATH=simulation:software/common .venv/bin/python software/pyrlk/readable/make_report.py  # about 15 s
```

The report is `build/readable/pyrlk/REPORT.md` with its figures (stages, pyramid levels, memory map, instruction
breakdown, program sections, findings).

## What is proven and what is not

- **Proven, word for word:** all 157 launches of one stream output (60 distinct kernels, 6,865 words) equal the
  deployed trace `readable.paths.trace_path("pyrlk")` in order. No launch is excluded.
- **Proven by the shared cost model:** 97,088 array cycles per output (the published figure, which Verilator
  confirms on every program).
- **Checked, not proven in general:** in the Python functional simulator, with the array memory kept across the
  outputs of a stream as on the board, every field equals `reference.py`: the five stream outputs of
  `reference.py synth --units 3` (the traced run's input), the 6 px pair of `synth --units 8`, and the first 8
  outputs of the drone clip (when `build/data/drone_180` exists). The simulator is a functional model, not the RTL;
  the board evidence is the deployed program's (272,467 checked fields).
- **Not modelled here:** the host and DMA part of the board interval (the store DMA of the frame, the fetch
  engine's wait, the unloads, the unpack). The board time is quoted, not derived.

Two details the word identity forces, explained where they occur: the C++ encoder writes XOP's unused bits field as
1 (`PyrKernel.words()` sets it; `sim.simulator_ir` writes 0), and one kernel (`coarse_warp`) reuses planes of a
scratch field (`tmp2`) for a later step's temp, which `PyrKernel` registers as a named view (`reuses`).
Also kept as deployed: `lk_init` clears 28 planes the rewritten products no longer read, and `zero24` clears a plane
the read-back does not read.

Module names are plain (`layout`, `program`, ...), imported from this folder; run pytest on this folder on its own
(other workloads' readable folders use the same names).
