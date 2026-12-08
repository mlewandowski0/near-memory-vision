# fViT, readable

A minimal Python re-expression of the fViT program measured on the KV260 (Cereals v1, 60 x 60 PEs): the **x2tokf**
build, i.e. `../cereals/fvit_iob.cpp` x2 with the on-array, fetch-engine tokeniser (`-DFVIT_TOK=2`, whose source
is in cereals-benchmarks `cereals/results/2026-10-26_fvit_tokeniser_onarray/src/`). It is written with the public
`cereals.KernelBuilder` API and follows `software/common/readable/README.md`.

**What it computes.** One 120 x 120 RGB crop -> 100 foveated tokens (3 x 6 x 6 int8 pictures) -> embedding 108 -> 72
-> P passes of a pre-norm transformer block (6 heads of 12, ReLU in place of softmax, MLP 144; pass 1 uses weight
set A, later passes the shared set B) -> latent 72 -> 16 per token. fViT = 6 passes, fViT-small = 3. All int8 with
power-of-two scales (`../reference/README.md` states every stage).

**What is proven** (`test_identity.py`):

| Check | fViT-6 | fViT-3 |
|---|---|---|
| every launch's instruction words, in order, against the deployed trace (`fvit_x2tokf_p6` / `_p3`) | 1,561 launches identical | 814 identical |
| the command list (FETCH.CHIP, LAUNCH, SPILL.CHIP, UNLOAD.DRAM, END, every field) against the bytes the deployed C++ list builder recorded | 2,837 commands identical | 1,478 identical |
| the resident store image (every weight, bias, norm and constant frame) against the deployed `resident.bin` | identical | identical |
| the set-up kernels (not in the trace) against the deployed kernel cache | present | |
| the command list run in the Python functional simulator against the archive's test vectors, crop 16, every stage | 87 checks, 0 mismatches | 45 checks, 0 mismatches |

**What is not proven.** The host code (splitting the crop into colour planes, the LOAD.DRAM transfers, the latent
read-back and unpack, the untimed set-up) is described in `program.py`, not checked. Timing beyond the per-launch
cycle model (watermark waits, seams, fetch / spill overlap) is not modelled here; board times are quoted in the
report, never derived. The functional check uses the repository's Python simulator for Type-1 instructions and
`simulate.LaneModel` (written here, after the C++ host simulator's model) for the MAC lanes, because the Python
simulator's own Type-2 model has no packed words; neither is the RTL. The LAUNCH addresses in instruction memory are
taken from the deployed session's kernel cache (they depend on the order in which the deployed program first built
its kernels, including check-only kernels), so the list check compares launched *words*, not a placement of our own.

## How to read the code

1. `model.py`: the archive and the few exponents that appear in instruction words (weights never do: they are
   streamed by the command list).
2. `layout.py`: the PE memory map (the only place plane numbers appear) and the `bind` helper.
3. `isa.py`: the MAC-lane instructions, tile loads, and `place_stores` (the deployed generator's STG placement).
4. `frames.py`, `tokeniser.py`: the frame loads and the 292-word tokeniser.
5. `dense.py`: dense layers on the MAC lanes with streamed weights (body, period, bias and norm loads, packers),
   and the host's tile-frame packing.
6. `bitserial.py`: norms, residual adds, requantisation, ReLU: the bit-serial kernels.
7. `attention.py`: heads in lanes, K / V parked in the store, scores, ReLU, P.V.
8. `program.py`: one output as a command list (plain data), the store map, and the resident image.
9. `simulate.py`: the functional run and the comparison with the test vectors.

Tricks the word identity forces, each explained where it occurs: the first body of each dense layer runs the MACs
of a stale staging buffer; every MAC run is a REPEAT, even of length 1; a single-plane LDG.TILE uses the old
one-plane form (set-up only); IMPORT always writes 9 words (so q / k words 15..17 are written twice); the STGs of
parked frames are placed by the C++ generator's own cost estimate; the K words wait for 24 (not 18) groups; the
spill area of pass i is (P + i) mod 2.

## Run

From the repository root, with the archive at `build/fvit/` (`software/fvit/reference/fetch_archive.sh`):

```bash
PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/fvit/readable      # about 10 s
PYTHONPATH=simulation:software/common .venv/bin/python software/fvit/readable/make_report.py    # about 2 min
```

The report goes to `build/readable/fvit/REPORT.md` with its figures (`--quick` skips the functional run of all 16
crops). The traces come from cereals-benchmarks `experiments/cycle_model_accuracy/model/traces/`
(`CEREALS_TRACES` overrides); the deployed list and store from that repository's
`cereals/results/2026-10-26_fvit_tokeniser_onarray/sim_runs/` (the list checks skip if it is absent).
