# Readable workload programs: shared tools and conventions

Every Cereals v1 workload the paper reports has, next to its measured program, a **readable program** in
`software/<workload>/readable/`: a minimal, commented Python re-expression of that program, written with the public
`cereals.KernelBuilder` API, for a reader with little background in the architecture. Each comes with a **report**
(`build/readable/<workload>/REPORT.md` and its figures) that explains how the implementation is organised: its
stages, its memory map, where its cycles go.

**The readable program is the measured program, not a sketch of it.** Its tests prove, word for word, that every
kernel it builds equals the kernel the board launched, in the same launch order, using an instruction trace of the
deployed program recorded with the C++ host simulator. Where it also runs in the Python simulator, its output is
checked bit for bit against the workload's independent reference.

This directory is the shared part (Python package `readable`):

| Module | What it gives |
|---|---|
| `trace.py` | `load(path)`: the deployed program of one output: distinct programs (words) and launch order |
| `identity.py` | `check_launches(readable, deployed)`: word-for-word, launch-by-launch comparison with a readable diff |
| `cost.py` | the RTL-exact v1 cycle model per instruction (IMPORT 81 / EXPORT 80 corrected), grouped as in the paper |
| `disasm.py` | mnemonics and listings of instruction words (REPEAT stride words recognised) |
| `figures.py` | the five standard report figures, fixed palette |
| `report.py` | Markdown writer and the standard tables |
| `paths.py` | repository root, trace folder (`CEREALS_TRACES`), output folder `build/readable/` |
| `make_index.py` | `build/readable/README.md`: all workloads side by side, with links to their reports |
| `run_all.sh` | every workload's tests, each in its own pytest process; `--reports` also regenerates every report and the index |

Run everything from the repository root with `PYTHONPATH=simulation:software/common` (and the repository's
`.venv/bin/python`). Self-test: `PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/common/readable`.
Everything: `software/common/readable/run_all.sh [--reports]`.

**One pytest process per workload.** The workload folders use the same plain module names (`layout`, `program`,
`test_identity`) as flat modules, not packages (a package named `readable` would clash with this one), so two
workloads must not be collected in one interpreter; `run_all.sh` runs them separately. Programs with no trace (the
CNNs) freeze their deployed words as JSON, checked against recorded hashes, and load them with `trace.load_frozen`.

The traces are cereals-benchmarks `experiments/cycle_model_accuracy/model/traces/` (one output per workload,
recorded 29 October 2026); `cost.py` reproduces their recorded RTL-exact command cycles on every launch
(`test_common.py`).

## Conventions for a readable program

**Layout** (`software/<workload>/readable/`):

| File | Content |
|---|---|
| `README.md` | What the workload does, how to read the code (in which order), how to run the checks and the report, what is proven and what is not |
| `layout.py` | The memory map: every named field of the PE memory (planes), with its width, signedness and lifetime |
| `kernels.py` (or a few modules by stage) | One function per kernel, building it with `KernelBuilder` |
| `program.py` | One output: the ordered list of launches `[(stage, kernel_name, words)]`, and the host-side steps between them (input frames, read-backs, command list) as plain data |
| `test_identity.py` | pytest: the launches equal the deployed trace word for word (and, where feasible, the simulator's output equals the reference) |
| `make_report.py` | Writes `build/readable/<workload>/REPORT.md` and its figures |

**Code.**
- Write for a reader who knows Python and a little about images, not the ISA. Each module starts with a docstring
  that explains the idea in plain words before any code; each kernel function starts with what it computes, as a
  formula on whole images (for example `out = max(dst, shift(src, 0, +1))`), then why it is done this way on the array.
- Name things by meaning (`descriptor`, `response`, `hidden_state`), never by plane number. Plane addresses appear
  once, in `layout.py`, as data.
- Prefer the high-level `KernelBuilder` methods (`add`, `news`, `mov`, `repeat`, ...). Drop to
  `builder.program.<op>(...)` or `builder.emit(...)` only when the deployed word has no high-level form, and say why
  in a comment.
- Explain every trick that the word-identity forces you to keep (an in-place max, a SETP filler after a carry op in a
  REPEAT body, an exact width chosen from a value range): one or two sentences at the point of use.
- Small helpers over repetition (a `for_each_region` context, a `shift_image(dst, src, dy, dx)` helper), but no
  framework: a reader must be able to follow one kernel top to bottom.
- Type hints, no global mutable state, no I/O at import time. `ruff`-clean style (100–120 columns).
- Constants that come from the algorithm (thresholds, iteration counts, widths) are named and documented with where
  they come from (the reference, the paper).

**Proof.**
- `test_identity.py` must load the deployed trace and call `identity.check_launches(...).raise_if_failed()`.
- If something cannot be made identical (a kernel whose deployed words depend on the input, for example), the test
  must still check every other launch, and the README and the report must say exactly which launches are not
  covered and why. Never weaken the check silently.

## Conventions for a report

Written by `make_report.py` with `readable.report`, figures with `readable.figures`, all numbers computed (none typed
in), into `build/readable/<workload>/`. Sections:

1. **What the workload computes**: input, output, the algorithm in a few sentences, with the paper's sizes.
2. **How it is mapped onto the array**: pixels per PE (virtual patching), which values live in the array between
   outputs, what the host does, which special instructions it relies on (XOP, DIVSTEP, Type-2, reductions).
3. **Memory map**: `figures.plane_map` and a table of the fields.
4. **The program, stage by stage**: a table of the stages (launches, kernels, purpose) and `figures.launch_timeline`.
5. **Where the cycles go**: `figures.output_breakdown`, `figures.stage_breakdown`, `figures.top_instructions`, with
   `report.stage_table`, `report.group_table`, `report.mnemonic_table`.
6. **Each stage in detail**: per stage, what it does, its kernels, and a short excerpt of its disassembly
   (`disasm.listing`) for the most expensive kernel.
7. **Evidence**: the identity table (`LaunchCheck.markdown()`), the functional check if any, and how the modelled
   cycles relate to the measured board time (state the board number and its source; never merge the two).
8. **Provenance**: `report.provenance(...)`.

The cycle groups attribute an instruction's prefetch and resource waits to that instruction, so they can differ by
about a percentage point from the paper's breakdown figure, which counts waits separately; the totals are identical.
