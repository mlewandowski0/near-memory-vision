# software/ — conventions

This tree is the readable, reviewed home of every workload implementation the Cereals v1 paper reports: the
Cereals array program, the Arm Cortex-A53 baseline and the Jetson GPU port of each workload, next to the
independent reference they are all checked against. It is written for a peer reviewer and for the designer, who will
read it end to end. Hardware (RTL, FPGA build) is out of scope here; it stays in `hardware/` (`hardware/rtl/`,
`hardware/fpga/cereals_v1/`).

## Layout

```
software/
  README.md                 evaluation protocol, results table, evidence index, how to reproduce
  CONVENTIONS.md            this file
  common/
    cereals_runtime/      README: the host runtime the Cereals programs build against (driver, io-boost host
                            library, encoders, host simulator, cycle model) — kept in place in hardware/ and
                            simulation/ (shared with the RTL tests); this folder documents and wraps it
    a53_harness/            the A53 timing harness (run.py, windows, verification, board scripts) shared by all
                            ARM_A53 baselines
    jetson_harness/         the GPU timing/energy harness shared by all Jetson ports (gpu_common.hpp, ...)
    data/                   data generators and the data contract (drone renders, NYU focal stacks, ...) + hashes
  <workload>/               pixelrnn, dip, pyrlk, gbp_dff, fvit
    README.md               the task, the input/output contract, the data, the timed interval on each platform,
                            results with links to the board evidence
    reference/              the independent reference (NumPy / C++) every implementation is checked against
    cereals/              the measured Cereals program: kernel generator(s) + host runner + build
    ARM_A53/                the measured A53 baseline (the competent one)
    Jetson/                 the best GPU port (or a README explaining why there is none / why it is not comparable)
```

## Rules

1. **One source of truth.** Code is moved here (git mv), not copied. Nothing measured lives anywhere else.
2. **The measured code, provably.** A restructure must not change what was measured:
   - Cereals: every generated kernel word and command-list byte identical; outputs bit-exact; cycle models equal.
   - ARM_A53: outputs bit-exact on every bundle; the final numbers are re-measured from this tree on the board (done on
     25 October 2026: `research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/`).
   - Jetson: device code unchanged — the SASS for the Jetson architectures (`sm_53` Nano, `sm_87` Orin) and the
     host-side launch sequence identical to the measured code; outputs bit-exact on the workstation GPU (RTX 5080).
     The workstation's CUDA 13.4 no longer targets `sm_53`, so the proof compares `sm_75` (its oldest architecture)
     as a stand-in for the Nano, beside `sm_87` and `sm_120` (`build/software_jetson_identity/`); the Nano's own
     SASS (CUDA 10.2) is not compared.
     The Jetson timings come from the measured code in `cereals-benchmarks` (commit recorded) and cannot be
     re-taken here; say so.
   Each folder keeps its identity proof (script + output) under `build/` and summarises it in its README. (The proofs of
   the 25 October moves are in the private fork's untracked `build/`; this repository has the summaries only.)
3. **Readable.** Every source file starts with a header: what it is, where it sits in the pipeline, what to read
   first. Every kernel / function that does real work has a comment stating what it computes (formula), its data
   layout, and why its arithmetic is exact where that matters. The timed region is visibly separated from untimed
   set-up and checks (banner comments) in every runner, on every platform. Clear names; small functions; no dead
   code, no commented-out experiments; build switches only where a reported result needs them, each documented.
   British English, plain and precise.
4. **Same contract everywhere.** Each workload README states, for all three platforms side by side: the input in
   memory where timing starts, the output in memory where it stops, what is excluded (tokeniser, layout preparation,
   checks), the statistic reported (median time per output in a continuous stream, plus the sustained rate), and the
   energy definitions (total; above the idle with the FPGA image loaded, B1; above the idle with the FPGA empty, B0).
5. **Honest scope.** Where a platform's number is not comparable (different size or algorithm, not measured), the
   README says so in the first lines. Attribution: the Jetson ports are Nicholas Fry's (cereals-benchmarks);
   keep his name and the source commit in each file header.
6. **Builds.** `make` in each platform folder builds its programs; `make check` runs its correctness check on the
   workstation (host simulator for Cereals, x86 or qemu for A53, the local GPU for Jetson).
