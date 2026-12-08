# PixelRNN on the Arm Cortex-A53

The measured A53 baseline of the PixelRNN encoder (16 sign-quantised 64 × 64 frames, binary 5 × 5 CNN, recurrence),
bit-sliced. Board, final session of 25 October 2026, PL empty, binary `a53-pixelrnn` (`33c435583…`) cross-built from
this folder's source (fork commit `5874f933`): [`final_board_v1_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md). Workload README, contract and comparison:
[`../README.md`](../README.md).

| App | What | Median ms per 16-frame sequence (sustained), 4 threads ACTIVE | 1 thread ACTIVE | mJ total / above B0, 4t; 1t |
|---|---|--:|--:|--:|
| `pixelrnn-opt-q-encoder` | two rows per 128-bit NEON register: **the baseline** | **0.4822** (0.4882) | 1.8528 (1.8549) | 2.034 / 0.473; 6.327 / 0.423 |
| `pixelrnn-opt-encoder` | one row per 64-bit word: 8 % slower on 25 October (0.526 against 0.485 ms, pre-move binary `01195a23…`, [`final_board_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md)); the documented alternative, not re-measured | | | |
| `pixelrnn-opt-q`, `pixelrnn-opt` | the same with the classifier inside the timed unit (not reported) | | | |

| File | What it is |
|---|---|
| `pixelrnn_opt.hpp` | The encoder (`EncoderT`, `Encoder`, `Encoder2`), read first |
| `bitslice.hpp` | Bit-sliced counting (carry-save adder trees planned at compile time) |
| `classifier.hpp` | The classifier after the encoder (moved from `examples/baselines/cpu.hpp`, which now includes it) |
| `app.cpp` | The harness apps: bundle, verification against the reference and, in lock step on every frame, the superseded int16 baseline (`examples/baselines/cpu.hpp`, an independent check only), the timed unit |
| `Makefile` | `make`: `build/software_a53/{x86_64,aarch64-static}/a53-pixelrnn`; `make check` |

## How it computes (read `pixelrnn_opt.hpp` first)

Each 64-pixel image row is one 64-bit word per indicator plane; every sum is a population count of such planes,
computed with a carry-save adder tree (`bitslice::count`), 64 or 128 pixels per bitwise instruction. The CNN needs only
the sign of each convolution: with the 5 × 5 box sum shared by all channels, each channel compares the count of its
≤ 12 minority-sign taps with a threshold (a 5-bit comparison instead of a 25-term sum). The pool is an OR over 4 × 4
blocks; the recurrence counts agreeing taps (s = 2A − V). Every count is an exact integer (`bitslice.hpp` gives the
argument), so the outputs are exact by construction and equal the reference bit for bit.

## Checks

`make check` (x86 at 1 and 4 threads, then the static aarch64 binary under qemu-aarch64): every app verifies, before
timing, every frame's 16 convolutions, mosaic, output and hidden state against the bundle (`expected.i8`, from
[`../reference/`](../reference/README.md)) and against the int16 C++ reference `baseline::PixelRNN` in lock step, then
32 random sequences against `baseline::PixelRNN`. The timed outputs are not re-checked ("verified before timing").

## Identity

- Move from `examples/baselines` (24–25 Oct): `build/software_a53_identity/` (outputs and logits identical on every
  bundle; the A53 machine code of `cnn`, `recur` and `sequence`'s parallel body instruction-identical to the board
  binary `01195a23…`).
- Polish of 25 Oct (comments only, commit 87e365f1): `build/software_pixelrnn_identity/` (`scripts/a53.sh`,
  `compare.txt`). The x86 binary (`9e8f00f6…`) and the static aarch64 KV260 binary (`9f7c7593…`) are
  **byte-identical** before and after; the four apps on both bundles at 1 and 4 threads (x86) and on the diagnostic
  bundle under qemu-aarch64 give identical stdout, `correctness.json` and `logits.csv`.
