# Repository structure

The repository has three primary navigation roots. Start algorithm work in
`simulation/`, hardware work in `hardware/`, and experimental evidence or decks
in `research/`.

## Primary layout

| Path | Put here |
|---|---|
| `simulation/cereals/` | Public Python algorithm API, SoC phase model, cycle/DMA models, debugger, and board exporter |
| `simulation/sim/` | Low-level instruction representation and validated NumPy functional simulator |
| `simulation/examples/` | Small readable programs used to learn or debug the architecture |
| `simulation/models/` | Model-mapping notebooks and reference implementations |
| `simulation/exploration/` | Early numerical experiments that remain useful but are not maintained APIs |
| `hardware/rtl/` | Canonical synthesizable SystemVerilog (Cereals v1, the deployed design) |
| `hardware/legacy/` | Superseded RTL trees kept verbatim for a release (`rtl_48x48_20260930/`, the 30 September 2026 image); never edited |
| `hardware/ip_repo/` | Packaged Vivado IP metadata and synchronized source copies |
| `hardware/fpga/` | KV260 project, production applications, Linux driver, deployments, and FPGA evidence |
| `hardware/asic/` | `cereals_v1_lp45/`: the current 45 nm study of Cereals v1 (overlays, flows, chip, energy model); everything else is the historical 48 × 48 work (`hardware/asic/README.md`) |
| `research/paper/` | Dated measurement evidence, manifests, tables, figures, and paper-facing reports |
| `research/presentations/` | Deck source and presentation-specific media |
| `docs/` | Current human-readable architecture and programming documentation |
| `software/` | The five Cereals v1 workloads: independent reference, Cereals program, A53 baseline and Jetson port each (`software/CONVENTIONS.md`) |
| `examples/` | The paired Python and C++ tutorial `hello_cereals/`, other workloads, superseded CPU baselines, and the 48 × 48 programs of the 30 September 2026 release |
| `tests/` | Simulator, RTL, interface, documentation, and repository checks |
| `tools/` | Reusable data, analysis, plotting, packaging, and measurement utilities |
| `simulation/training/` | Model definitions, training, and evaluation programs |
| `research/experiments/configs/` | Reproducible experiment configurations |
| `simulation/prototypes/` | Non-production host API prototypes |
| `hardware/pynq/` | Historical PYNQ interface retained for reproducibility |
| `research/archive/` | Superseded material kept only when it remains useful to readers |

`hardware/rtl/` is the deployed FPGA design source of truth. Packaged IP copies
are synchronized by `hardware/fpga/sync_rtl_to_ip.sh`; generated Vivado copies
are never authoritative. `hardware/rtl/make_aggregates.py` regenerates the
flattened `all.sv` / `all_interface.sv` (`make lint` checks them). The 48 × 48
release is rebuilt from tag `fpga-200mhz-20260930`, not from `hardware/legacy/`
in this tree (see `hardware/README.md`).

## Physical layout and historical paths

The paths above are the physical source locations. The former top-level
compatibility links have been removed so that a checkout has one unambiguous
location for each subsystem. Dated manifests and reports may still mention the
old layout because those strings are part of the experiment identity.

## Documentation and evidence

A current explanation belongs in `docs/`. A result belongs in
`research/paper/<study>/` when it depends on a particular source tree, binary,
firmware image, input, workload boundary, or statistical procedure. Preserve
frozen files and their hashes. Presentation media should link to the report or
manifest that supports it.

Generated binaries, traces, board captures, rendered sites, and bulky
intermediates belong in `build/<descriptive-name>/`. Do not add a second source
copy merely to make a run self-contained; record a source archive and hash in
the experiment manifest. Run `make hygiene` before committing.

## Where common additions belong

| Addition | Location |
|---|---|
| New algorithm or simulator API | `simulation/cereals/` |
| Small teaching/debug example | `simulation/examples/` |
| Cereals v1 workload (program, baselines, reference) | `software/<workload>/` |
| Other full workload plus independent reference | `examples/<workload>/` |
| RTL feature | `hardware/rtl/`, followed by IP synchronization and RTL tests |
| KV260 application or driver change | `hardware/fpga/` |
| ASIC experiment on Cereals v1 | `hardware/asic/cereals_v1_lp45/` (generated output under `build/asic_lp45/`) |
| Reusable analysis program | `tools/<topic>/` |
| Current explanation | `docs/` |
| Frozen measurement or figure | `research/paper/<study>/` with a manifest |
| Presentation source | `research/presentations/<deck>/` |
| Generated local output | `build/<task>/` |
