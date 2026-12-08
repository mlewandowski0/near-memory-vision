"""Independent batch/scalar checks of the WP1 streaming measurement contract."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/belief_propagation"))
from focus_fixed import laplacian_numerator, streaming_focus, top_quarter_threshold


@pytest.mark.parametrize("bits", [8, 10])
def test_streaming_matches_scalar_stencil_and_batch_argmax(bits):
    stack = np.random.default_rng(19).integers(0, 256, (32, 6, 8), dtype=np.uint8)
    traces = np.zeros(stack.shape, dtype=np.int64)
    for k in range(32):
        for y in range(6):
            for x in range(8):
                get = lambda yy, xx: int(stack[k, yy, xx]) if 0 <= yy < 6 and 0 <= xx < 8 else 0
                traces[k, y, x] = (abs(2 * get(y, x) - get(y, x-1) - get(y, x+1))
                                  + abs(2 * get(y, x) - get(y-1, x) - get(y+1, x))) >> (2 if bits == 8 else 0)
    result = streaming_focus(stack, bits)
    labels = traces.argmax(axis=0)
    padded = np.pad(traces, ((1, 1), (0, 0), (0, 0)))
    np.testing.assert_array_equal(result.label, labels)
    np.testing.assert_array_equal(result.peak, traces.max(axis=0))
    np.testing.assert_array_equal(result.left, np.take_along_axis(padded, labels[None], axis=0)[0])
    np.testing.assert_array_equal(result.right, np.take_along_axis(padded, (labels+2)[None], axis=0)[0])
    t = np.sort(result.peak.ravel())[-((result.peak.size + 3)//4)]
    assert result.threshold == t
    np.testing.assert_array_equal(result.observed, (result.peak >= t) & (result.peak > 0))


@pytest.mark.parametrize("peak_plane", [0, 15, 31])
def test_endpoint_capture_and_ties(peak_plane):
    stack = np.zeros((32, 3, 3), np.uint8)
    stack[peak_plane:, 1, 1] = 255
    r = streaming_focus(stack)
    assert r.label[1, 1] == peak_plane
    assert r.peak[1, 1] == 1020
    assert r.left[1, 1] == 0
    assert r.right[1, 1] == (0 if peak_plane == 31 else 1020)


def test_zero_stack_and_border_semantics():
    r = streaming_focus(np.zeros((32, 4, 4), np.uint8))
    assert r.threshold == 0 and not r.observed.any() and not r.label.any()
    frame = np.full((3, 3), 255, np.int64)
    np.testing.assert_array_equal(laplacian_numerator(frame), [[510,255,510],[255,0,255],[510,255,510]])
    assert not laplacian_numerator(frame, border="nearest").any()


def test_threshold_ties_and_small_positive_population():
    assert top_quarter_threshold(np.array([1, 2, 2, 3, 3, 3, 3]), 8) == 3
    peak = np.array([0]*15 + [10])
    assert top_quarter_threshold(peak, 8) == 0


@pytest.mark.parametrize("stack,bits", [(np.zeros((31, 2, 2), np.uint8),10),
    (np.zeros((32,2,2)),10), (np.zeros((32,2,2),np.uint8),9)])
def test_reject_invalid_contract(stack,bits):
    with pytest.raises(ValueError):
        streaming_focus(stack,bits)
