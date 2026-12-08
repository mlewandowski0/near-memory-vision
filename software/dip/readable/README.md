# DIP S10: the readable program

The DIP program the KV260 measured (S10, 240 x 240 on the 60 x 60 Cereals v1 array), written again in plain,
commented Python with the public `cereals.KernelBuilder`. It is **the measured program, word for word**: its 65
launches per frame equal, launch by launch, the deployed program recorded by the C++ host simulator. In the Python
functional simulator it also gives, bit for bit, the output of the independent NumPy reference.

The deployed generator is `../cereals/kernels_rs63.hpp` (kernels) with `../cereals/kernels.hpp` (settings,
geometry) and `../cereals/main.cpp` (the command list). The task, the platforms and the board results are in
[`../README.md`](../README.md). The shared tools (`software/common/readable/`) and the conventions are in
[`../../common/readable/README.md`](../../common/readable/README.md).

## What it computes

DIP tracks point features inside the pixel array. Each frame does six things:

1. **Search code.** Cells without a feature take the frame's search code.
2. **Layout.** Every feature's 8-bit descriptor is spread over its 11 x 11 patch.
3. **Response.** The image is blurred, then the descriptor response is computed: 8 signed pixel differences.
4. **Isolation.** The response minus its maximum over a 16-point ring.
5. **Tracking.** Features climb 2 rounds of one-pixel W, E, N, S moves on that measure.
6. **Detection.** New features are born at isolated 5 x 5 maxima.

The output is the 240 x 240 feature plane. The descriptors stay in the array. The formulas are at the top of
`kernels.py`, and `../reference/reference.py` states the algorithm in full.

## How to read the code

Read the files in this order:

| File | What it holds |
|---|---|
| `layout.py` | The memory map: 16 pixels per PE (virtual patching, R = 4) and, per pixel, 63 bit planes. Every field has its offset, width, kind and lifetime. Plane numbers appear only here. |
| `regions.py` | How one operation covers the 16 pixels of a PE: a REPEAT over the regions. How an image is shifted by one pixel: a MOV inside the PE or a NEWS hop to the neighbour. Per-pixel predication. The SETP fillers the deployed words contain. |
| `kernels.py` | One function per kernel, in frame order. Each one gives its formula on whole images, then how the array computes it. |
| `program.py` | One frame's command list: FETCH.CHIP, LAUNCH, UNLOAD.DRAM and END, in order. Also the search code, the tracker start, the checking-only descriptor readback and the host's steps. |
| `functional.py` | Runs the program in the Python simulator, with the host's side of the lists played by Python, and compares it with the reference. |
| `analysis.py` | For the report: cycles by role and by section, a plane-liveness pass, and the variant without fillers. |
| `test_identity.py` | The proof (below). |
| `make_report.py` | Writes `build/readable/dip/REPORT.md` and its figures. |

## What is proven, and how

```bash
PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/dip/readable
DIP_READABLE_DRONE=1 PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/dip/readable  # + drone clip, ~3 min
PYTHONPATH=simulation:software/common .venv/bin/python software/dip/readable/make_report.py [--drone]
```

- **Word identity (the primary evidence).** The test loads the deployed trace `readable.paths.trace_path("dip")`. That
  trace is frame 4 of a 4-frame run on the synthetic clip: 65 launches of 41 distinct programs. The test then asserts
  `identity.check_launches(program.launches(s), deployed).raise_if_failed()`, and every launch is identical, word for
  word and in order. The board verified the deployed program bit-exact (`../README.md`).
- **The per-frame kernel.** One kernel depends on data: `k_sdesc`. It holds the frame's 8-bit search code as
  immediates, and the host rebuilds and uploads it every frame. In the readable program it is a function of the code,
  `kernels.k_sdesc(search_code)`. The test decodes the code from the trace's own words (per bit an OR for 1, an AND
  for 0) and gets 0xDF. That equals the official counter's code for frame 4, `program.search_code_of_frame(4)`. The
  test checks both.
- **Operands compiled into kernels.** `k_gate` and `k_trk` are built with S10's thresholds: thr_iso 31, hyst 0 and
  kthr −10. They are function arguments, with these defaults.
- **Kernels outside the traced frame.** These are `k_init`, the 16 border-mask loads that run at tracker start, and
  the 16 checking-only descriptor readbacks. They are not in the trace, so their words are not compared. The test
  checks only that the 74 cached kernels (`k_sdesc`'s slot included) total the 1,774 instruction words of the host's
  log. The functional runs below execute all of them.
- **Functional check.** `functional.py` runs every launch in `cereals.FabricSimulator`, and the simulator's state
  stays between launches, as on the board. It compares F and the descriptors of every frame with
  `../reference/reference.py`, bit for bit:
  - on the trace's 4-frame synthetic clip, the canonical SHA-256 also equals the one the C++ host simulator printed
    when the trace was recorded (`85068399…`);
  - on 30 synthetic frames there are no mismatches;
  - on the measured input, the 834-frame `build/data/drone_240` clip (about 3 minutes), the hash is `82073c00…`. This
    is the hash of the board, the host simulator and the A53.

  The simulator executes the builder's instruction list (the IR from which the words are encoded), not the words
  themselves.
- **Order equivalence of the tracking objective.** The program climbs on a 16-plane value. The reference climbs on
  `4 ISO + hyst F − 4096 NOT BM`. A test checks on random pairs that both order every pair of cells the same way, for
  several hyst values.

What is **not** proven here:

- the cycle counts are the RTL-calibrated model of `readable.cost`, not RTL or board measurements, and no DIP kernel
  has been replayed on the 60 x 60 RTL;
- the report's what-if variant (without the SETP fillers) was checked only in the Python simulator.

## Tricks the word identity keeps (explained at their point of use)

- **SETP fillers.** A SETP follows a carry operation that ends a loop body, a rule older drivers needed. Another SETP
  ends every shift body.
- **In-place max.** `max(dst, sh)` is computed as `sh -= dst; dst += sh where sh >= 0`, so no temporary is needed.
- **Response terms in place.** A response term is formed in P, and `MAP -= 2P` is applied as `MAP[1..] -= P`.
- **In-place descriptor shift.** The layout dilation shifts the descriptor in place.
- **Unrolled predicated immediates.** `k_trk` and `k_mask_map` write their predicated immediates region by region,
  because a REPEAT has only one source stride.
- **Order-equivalent objective.** The tracking objective is stored as an order-equivalent value, `TRK''`.
- **Negative operands.** A negative kthr is emitted as an ADDI of its magnitude.

## Notes

- The modules import each other by their plain names (`import layout`). pytest puts this folder on `sys.path`, and so
  does Python when it runs `make_report.py` as a script. Other workloads' readable folders follow the same contract and so use the same file names.
  Run each folder's tests in its own pytest call.
- `analysis.py` and the report tag kernel sections through `Instruction.metadata["section"]`. The tag never changes a
  word, and the identity test runs on kernels that carry the tags.
