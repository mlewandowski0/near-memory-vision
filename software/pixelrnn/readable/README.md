# PixelRNN, readable: the measured M1 program in plain Python

A minimal, commented re-expression of the PixelRNN program measured on the KV260 (`../cereals/`, mapping "M1",
generator `m1.hpp`), written with the public `cereals.KernelBuilder` API. It is **the measured program, word for
word**: `test_identity.py` checks that each of the 178 launches of one output equals, in order, the launch the
deployed program executed. Conventions: [`../../common/readable/README.md`](../../common/readable/README.md).

## What the workload does

One output is one sequence of 16 frames of 64 x 64 pixels (the reference: `../reference/reference.py`):

1. the sign of each input pixel (-1, 0, +1);
2. a 16-channel 5 x 5 convolution with weights ±1, a 4 x 4 max-pool and a threshold: a 64 x 64 ±1 *mosaic* x;
3. the recurrence, h = +1 at the start: gate = sign(conv16(x) + conv17(h)), h = h * gate;
4. after frame 15: output = conv18(x) + conv19(h) (int8, in [-50, 50]).

On the 60 x 60 array the CNN runs frame-parallel (9 frames at once, one per 16 x 16-PE tile, 16 pixels per PE, in
two rounds of 7 and 9 frames); the recurrence runs one frame at a time on a 32 x 32-PE region R (4 pixels per PE).
The weights come from the bundle the board used (`build/pixelrnn-packed/weights.i8`, hash-checked); they are not in
the code.

## How to read it (in this order)

| File | What it holds |
|---|---|
| `layout.py` | the geometry (tiles, staging images, region R) and the PE memory map: every field, its planes, its lifetime; the only place with plane addresses |
| `plans.py` | the generator's decisions from the weights alone: minority taps, shared tap sub-sums, staging walks, shared popcount triples, the tap-kernel scheduler |
| `isa.py` | three helpers: NEWS direction, an instruction behind an XOP prefix, a multi-hop move |
| `kernels_cnn.py` | `ldg`, `prepare`, `taps`, `stage`, `move`: from input codes to the staged mosaic |
| `kernels_recurrence.py` | `reset`, `copies`, `convolution` (16..19), `gate`, `update`, `save`, `stg_out` |
| `program.py` | builds every kernel and lists the 178 launches of one output in command-list order, plus the host steps |
| `simulate.py` | runs the program in the Python functional simulator (constant planes, input packing, output decoding) |
| `test_identity.py` | the proof: word identity with the deployed trace, and the functional check |
| `analysis.py` | plane-level dataflow of the words (for the report's findings only) |
| `make_report.py` | writes `build/readable/pixelrnn/REPORT.md` and its figures |

## Run

From the repository root:

```bash
PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/pixelrnn/readable   # about 5 s
PYTHONPATH=simulation:software/common .venv/bin/python software/pixelrnn/readable/make_report.py  # about 1 min
```

`make_report.py --quick` skips the 106 TULIPS1 sequences of the functional run. The modules import each other by
plain module name (`import layout`), so pytest and the report script find them through their own folder; the shared
package is `readable` (`software/common/readable`).

## What is proven, and what is not

- **Proven, word for word:** all 178 launches of one output (59 distinct kernels) equal the deployed program's,
  recorded with the C++ host simulator (`readable.paths.trace_path("pixelrnn")`, update 7 of the `pixelrnn-packed`
  bundle). That program is the one measured on the board, where every timed output was checked bit-exact.
- **Proven functionally (Python simulator):** run in `cereals.FabricSimulator`, the readable program gives exactly
  the expected output, frame-15 gate and hidden state of the three diagnostic sequences (run back to back, so the
  state carried between sequences is exercised), exactly `reference.py`'s output for three seeded random sequences,
  and (in `make_report.py`) exactly `expected_final.i8` for the 106 TULIPS1 evaluation sequences.
- **Not covered here:** the command list's FETCH.CHIP and UNLOAD.DRAM, and the host's NEON pack and unpack, are
  replayed in NumPy (`simulate.py`), not run; the one-time start-up is reproduced from `pixelrnn_m1.cpp`
  (the constant planes; `init_zero`'s zeros come from the simulator's zero-initialised memory) but not checked
  against a trace (the trace holds one output only). The deployed program was not
  replayed on the RTL simulator.

## Tricks the word identity forces us to keep

- **XOP encoding.** The deployed XOP words carry the predicate family's raw width field 1; `cereals` writes 0. The
  RTL ignores the field for XOP; `isa.xop` re-encodes the prefix so that the words match.
- **Planner tie-breaks.** The shared-term planner tries 200 seeds of a 64-bit LCG and the staging planner every stop
  order; both are ported line by line, including the order in which candidates are visited.
- **Register views.** Several fields alias each other (the 5-sums over the vertical copies, the recurrence scratch
  over the CNN scratch), so each kernel gets one register for the whole memory and named views of it (`layout.Planes`).
- **Operand windows.** After an XOP that narrows the source, the instruction word names a source as wide as the
  destination; `Planes.window` makes that window explicit.
- **Redundant words kept as deployed:** the trailing SETP of `stage`, `gate` and `save`, and the `reset` writes of
  x and of h's low planes (see the report's findings).
