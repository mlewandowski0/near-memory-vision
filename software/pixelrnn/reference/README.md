# PixelRNN reference

The independent reference every PixelRNN implementation (Cereals, the A53, the Jetson GPUs) is checked against: an
integer NumPy model written from the published model, checked against the upstream PyTorch classes value for value,
and the two bundles of inputs and expected outputs made from it. Workload README: [`../README.md`](../README.md).

## Model contract

Upstream: So, Bose, Dudek and Wetzstein, *PixelRNN: In-pixel Recurrent Neural Networks for End-to-end-optimized
Perception with Neural Sensors*, CVPR 2024; <https://github.com/computational-imaging/PixelRNN> at
`de43ac024fd55f4d443c9635bb37efca60a3a120`, config `configs/Lips/1cnnPixelRNN/test_lips.json`, checkpoint
`pretrained/lips_no_noise.pt` (SHA-256 `21d35cd5…aaa5d1`). This is the no-noise `rnn_1_qt` configuration with a
16-channel binary 5 × 5 CNN and a compatible four-class decoder. No retraining and no channel reduction; the export
loads the complete state dictionary strictly and rejects any unexpected shape or a quantised zero weight.

Per frame (64 × 64), with x the input and h the hidden state:

- **Input**: the sign of the normalised 64 × 64 grayscale tensor, sign(0) = 0, so every value is −1, 0 or +1.
- **CNN**: 16 channels of signed cross-correlation with ±1 weights, stride 1, zero padding 2; ReLU; 4 × 4 max-pool;
  sign(pool − 0.1405256688594818) (`cnn_model.thresh1`; `thresh2` is unused upstream). Channel c occupies mosaic rows
  `(c % 4) · 16` and columns `(c // 4) · 16` of the 64 × 64 mosaic (±1).
- **Recurrence**: the four ±1 5 × 5 kernels 16–19 convolve the whole mosaic and h (zero padding, across the channel
  blocks). Initially h = +1. Gate f = sign(conv16(mosaic) + conv17(h) + 0.001), i.e. +1 when the integer sum is ≥ 0;
  h′ = f · h.
- **Output**: o = conv18(mosaic) + conv19(h) with the **old** h, no clipping or binarisation: int8, in [−50, 50].
- **One unit**: a 16-frame sequence, h reset to +1 at its start; the output of frame 15 (the earlier outputs affect no
  state and may be skipped).
- **Classifier** (not in any reported interval): signed 1 × 1 convolution, inference batch norm (ε = 1e-5), tanh,
  minus `thresh3`, then a 4096 → 4 linear layer.

Every quantity is an integer: inputs −1, 0, +1 and weights ±1 make every 5 × 5 sum lie in [−25, 25]. Since the CNN
threshold lies in (0, 1), the pooled, thresholded value is +1 exactly when some convolution in the 4 × 4 block is
positive. Every implementation is therefore required to be bit-exact, and is.

## Files

| File | What it is |
|---|---|
| `reference.py` | the model: `frame(x, h, weights, threshold)` returns every map of one frame; `classify` the decoder |
| `export.py` | writes the diagnostic bundle: the published ±1 weights (`weights.i8`), the decoder (`decoder.f32`), three test sequences and every frame's maps (`expected.i8`), after checking `reference.py` against the upstream classes on every frame |
| `evaluate.py` | `prepare` writes the TULIPS1 evaluation bundle (106 sequences, `expected_final.i8`) the same way; `report` audits a backend's latents and predictions (provenance and accuracy: `examples/pixelrnn/EVALUATION.md`) |
| `check.py`, `Makefile` | `make check`: recomputes both bundles' expected outputs from `reference.py` (NumPy only) and compares every byte |

## The bundles

| Bundle | Contents | Made by |
|---|---|---|
| diagnostic, `build/pixelrnn-packed` (a link to the main repository's) | `weights.i8` (20 × 5 × 5 ±1: CNN channels 0–15, then kernels 16–19); `decoder.f32` (7 scalars, 4 × 4096 weights, 4 biases; element 6 is the CNN threshold); `inputs.f32` (3 sequences × 16 × 64 × 64: seeded Gaussian A; B with an all-zero frame, frames of the smallest positive and negative floats, and stripes on the image edges and the old 48 × 48 mapping's seams; A again, to check the reset); `expected.i8` (per frame 23 int8 maps: the 16 convolutions, mosaic, fi, ft, oi, output, gate, hidden) | `export.py` |
| evaluation, `build/pixelrnn-evaluation` (in the fork a link to the main repository's copy) | the same weights and decoder; `inputs.f32` (106 sequences: the authors' 10 released binary sequences and the 96 raw TULIPS1 videos through the upstream test transform); `expected_final.i8` (106 × 64 × 64 int8 outputs) | `evaluate.py prepare` |

SHA-256 of every file: [`../../common/data/README.md`](../../common/data/README.md) (`weights.i8` `d001fb14…`,
`inputs.f32` `e5fcc5f1…` and `b5c8f3c5…`, `expected.i8` `7741095c…`, `expected_final.i8` `fdf404f4…`).

Sign-off of the reference (7 September 2026, `examples/pixelrnn/EVALUATION.md`): 20,840,448 mosaic, hidden and output
values equal to the upstream PyTorch model across 1,696 frames; the authors' archived mosaics (655,360 pixels) and
recurrent visualisations (1,310,720 pixels) reproduced exactly; classifier logits within 3.8 × 10⁻⁶ of upstream, 106 of
106 decisions equal. `make check` (25 October 2026): both bundles' expected outputs equal `reference.py`'s, byte for
byte (4,521,984 and 434,176 bytes).

## How each platform checks itself against it

| Platform | Checked against | What, and when |
|---|---|---|
| Cereals ([`../cereals/`](../cereals/README.md)) | `expected.i8`; `baseline::PixelRNN`; `expected_final.i8` | Untimed, before the windows: every bundle sequence step by step (every frame's staged mosaic, mosaic, gate and hidden state; the output) and through the timed path; 1,000 seeded random sequences and the 106 TULIPS1 sequences against `baseline::PixelRNN` and `expected_final.i8`. In the windows (since 25 October) every timed output against `expected.i8`, between timed units |
| A53 ([`../ARM_A53/`](../ARM_A53/README.md)) | `expected.i8` or `expected_final.i8`; `baseline::PixelRNN` | Untimed, before timing: every frame's 16 convolutions, mosaic, output and hidden state, in lock step with `baseline::PixelRNN`; the timed path's final output; 32 random ternary sequences against `baseline::PixelRNN`. The timed outputs are not re-checked |
| Jetson ([`../Jetson/`](../Jetson/README.md)) | `expected.i8` | Before timing and again after the windows: every frame's convolutions, mosaic, output and hidden state and the timed path's output (3,956,736 values) |

`baseline::PixelRNN` is the second, independent reference: a direct int16 C++ correlation in
`examples/baselines/cpu.hpp`, written separately from `reference.py` (another language, another formulation); it
agrees with `expected.i8` on every value. It stays there because it is also the first, superseded A53 baseline, which
backs historical numbers (the paper's Table V; 10.28 ms on 25 October). For the same reason the 48 × 48 Cereals
program (`examples/pixelrnn/main.cpp`, `kernels.hpp`) and its documents (`README.md`, `MAPPING.md`, `PACKING.md`,
`RESULTS.md`, `EVALUATION.md`) stay in `examples/pixelrnn/`.

## Reproduce

```bash
make -C software/pixelrnn/reference check          # NumPy only: PIXELRNN REFERENCE PASS
# Regenerate the bundles (pinned upstream checkout; PyTorch etc. from the repository .venv; the TULIPS1 archive,
# https://inc.ucsd.edu/mplab/36/media/tulips1.zip, for evaluate.py)
git clone https://github.com/computational-imaging/PixelRNN.git /tmp/PixelRNN-upstream
git -C /tmp/PixelRNN-upstream checkout de43ac024fd55f4d443c9635bb37efca60a3a120
.venv/bin/python software/pixelrnn/reference/export.py --upstream /tmp/PixelRNN-upstream --out build/pixelrnn
.venv/bin/python software/pixelrnn/reference/evaluate.py prepare --upstream /tmp/PixelRNN-upstream \
    --archive /tmp/tulips1.zip --bundle build/pixelrnn-packed --out build/pixelrnn-evaluation
```

These files moved here from `examples/pixelrnn/` with `git mv` on 25 October 2026 (commit 87e365f1; headers added and
`check.py` new, no model code changed).
