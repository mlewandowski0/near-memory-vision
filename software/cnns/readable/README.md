# Readable CNN programs: the MNIST CNN and the RETINE CNN on Cereals v1

The paper's two small CNNs, run on the 60 x 60 Cereals v1 array without the MAC lanes, as minimal readable Python
programs built with `cereals.KernelBuilder`. **They are the measured programs**: every launch's instruction words equal,
word for word, the words of the bundles the KV260 ran on 30 October 2026 (cereals-benchmarks
`experiments/cnn_workloads`, session `raw/kv260_20261030T0019Z`).

| Folder | Network | Paper name | Internal name | Launches | Array cycles per inference (model = RTL) |
|---|---|---|---|--:|--:|
| `mnist/` | Bose et al., ECCV 2020, two-layer ternary CNN (SCAMP-5) | MNIST CNN | `bose2l` | 5 | 12,016 |
| `retine/` | Lepecq et al. 2023, LeNet-5-like CNN (RETINE) | RETINE CNN | `retine` | 11 | 11,678 |

(Cycles: command cycles plus one queue seam per launch, as the 45 nm model and cereals-benchmarks count them.)

## Where the measured programs come from

They are not in this repository. cereals-benchmarks `experiments/chip_head_to_head/` holds the generators
(`bose_ll.py`, `retine_ll.py`, on the toolkit `lltk.py`) and the trained integer weights (`weights/<net>.npz`);
`experiments/cnn_workloads/cereals_export.py` wrote each generator's launches as a bundle (`program.bin`, resident
planes, launch table) that the board runner `src/cereals/mnist_iob.cpp` executed. The bundle's `program.bin` SHA-256
is recorded in `cnn_workloads/results/cereals_hostsim_check.csv`, every launch's SHA-256 and RTL cycle count in
`chip_head_to_head/results/rtl_launches.csv`.

`deployed/export_deployed.py` regenerates those words with the benchmarks' own code (read only), refuses to write
unless they reproduce both recorded hashes, and freezes them in `deployed/bose2l.json` and `deployed/retine.json`
(with the hash of the resident planes in the bundle's packing). There is no host-simulator instruction trace for these
programs; these JSON files play its part (`cnn_common.deployed_run` turns one into a `readable.trace.DeployedRun`).

## How to read the code

Start with `cnn_common.py` (fields, `KernelDraft`, the shared instruction idioms: `shift_image`, `add_narrow`,
`requantise`), then one network:

- **MNIST CNN** (`mnist/`): `conv_plan.py` (the +-1 convolution as additions: `Box - 2 x subset sum`, shared partial
  sums), `layout.py` (memory map), `resident.py` (masks and FC weights), `kernels.py` (five launches), `program.py`.
- **RETINE CNN** (`retine/`): `layout.py` (memory map, and what is alive in each launch), `resident.py` (where each
  layer computes and the weights placed there), `kernels.py` (eleven launches; multiplication by bit-plane counters),
  `program.py`.

Plane addresses appear only in the two `layout.py` files. Weights are read from the benchmarks' `weights/<net>.npz`.
`cnn_report.py`, `*/make_report.py` and `make_reports.py` write the reports.

Tricks the word identity forces the code to keep (each explained where it is used):

- every launch starts with SETP; registers wider than their values with zero planes above them (8-bit taps in
  11-plane registers, Box with a spare zero plane, an 8-plane broadcast target of which 4 are written), because the
  next add reads them at a larger width;
- XOP prefixes for narrow sources and three-address adds (`add_narrow`), and plane offsets for `x 2`, `>> n` and
  `<< k`;
- the exact ping-pong order of multi-PE NEWS moves (`shift_image`), and the order of the greedy shared-sum plan.

## Checks and reports

```bash
PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/cnns/readable
PYTHONPATH=simulation:software/common .venv/bin/python software/cnns/readable/make_reports.py --digits 1000
```

The tests (13, a few seconds) prove, per network: the launches equal the measured words (`identity.check_launches`);
the frozen words reproduce the recorded `program.bin` and per-launch hashes, and equal what the benchmarks' generator
produces now; the resident planes equal the bundle's; every launch's modelled cycles equal the RTL's; and, on the first
16 MNIST test digits (`CNN_READABLE_DIGITS`), the Python functional simulator's hidden layers and logits equal
chip_head_to_head's NumPy integer reference bit for bit. The reports go to `build/readable/cnns/` (`README.md`,
`mnist/REPORT.md`, `retine/REPORT.md`, figures).

Requirements: the cereals-benchmarks checkout at `preprint/cereals-benchmarks` (or `CEREALS_BENCHMARKS`) for the
weights, the reference and the board results; MNIST in `build/data/MNIST/raw` (or `CHH_MNIST_DIR`) for the functional
check. The programs are built from the benchmarks' weights, so without the checkout only the frozen-hash test runs.

## What is proven and what is not

- Proven here: word identity of every launch with the measured bundle; resident planes equal; modelled cycles equal the
  recorded RTL cycles per launch; bit-exact hidden layers and logits on the digits checked.
- Taken from cereals-benchmarks, not re-run here: the RTL cycle counts (Verilator), the C++ host-simulator check of
  the runner (all 10,000 digits), and the board runs (all 10,000 digits, 0 mismatches; times in
  `cnn_workloads/results/summary.csv`).
- Not covered: the host runner (`mnist_iob.cpp`: packing, DMA, command list) is described as data (`program.py`,
  `command_list()`), not re-expressed; the resident planes' upload is untimed set-up.
