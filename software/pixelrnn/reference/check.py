#!/usr/bin/env python3
"""Re-derive the PixelRNN bundles' expected outputs from the NumPy reference and compare them byte for byte.

Where this sits: export.py and evaluate.py wrote the expected outputs once, from reference.py, after checking
reference.py against the upstream PyTorch model (they need the pinned upstream checkout, PyTorch and the TULIPS1
archive). This script needs only NumPy and the bundle files: it recomputes, from inputs.f32 and weights.i8,

  - BUNDLE (diagnostic, export.py): expected.i8, 23 int8 64 x 64 maps per frame, in the order
    conv[0..15], mosaic, fi, ft, oi, output, gate, hidden (every frame of every sequence);
  - EVAL (TULIPS1, evaluate.py): expected_final.i8, the frame-15 output of every sequence;

and checks that every byte equals the file's. So the bundles every implementation is checked against are exactly
what reference.py computes from their inputs. The CNN threshold is decoder.f32[6] (cnn_model.thresh1, in (0, 1)).

    python3 check.py BUNDLE [EVAL]
"""
import sys
from pathlib import Path

import numpy as np

from reference import frame

MAPS = ('conv', 'mosaic', 'fi', 'ft', 'oi', 'output', 'gate', 'hidden')   # conv counts 16 maps: 23 per frame


def load(bundle):
    weights = np.fromfile(bundle / 'weights.i8', np.int8).reshape(20, 5, 5)
    threshold = float(np.fromfile(bundle / 'decoder.f32', '<f4')[6])
    inputs = np.fromfile(bundle / 'inputs.f32', '<f4').reshape(-1, 16, 64, 64)
    assert np.all(np.abs(weights) == 1) and 0 < threshold < 1
    return weights, threshold, inputs


def run(sequence, weights, threshold, every_frame):
    """The reference's maps of one 16-frame sequence: every frame's 23 maps, or the frame-15 output."""
    out, h = [], None
    for x in sequence:
        ref = frame(x, h, weights, threshold)
        if every_frame:
            out += [ref[k].astype(np.int8).reshape(-1) for k in MAPS]
        h = ref['hidden']
    return np.concatenate(out) if every_frame else ref['output'].astype(np.int8).reshape(-1)


def check(bundle, name, every_frame):
    weights, threshold, inputs = load(bundle)
    want = np.fromfile(bundle / name, np.int8)
    got = np.concatenate([run(s, weights, threshold, every_frame) for s in inputs])
    if got.shape != want.shape or not np.array_equal(got, want):
        bad = np.flatnonzero(got != want) if got.shape == want.shape else 'shape'
        raise SystemExit(f'FAIL {bundle / name}: {bad if isinstance(bad, str) else f"{bad.size} bytes differ"}')
    print(f'{bundle / name}: {len(inputs)} sequences, {want.size:,} bytes equal to reference.py')


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    check(Path(sys.argv[1]), 'expected.i8', True)
    if len(sys.argv) == 3:
        check(Path(sys.argv[2]), 'expected_final.i8', False)
    print('PIXELRNN REFERENCE PASS')


if __name__ == '__main__':
    main()
