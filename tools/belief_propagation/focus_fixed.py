"""Streaming, sensor-resolution DFF integer reference (WP1).

Input: exactly 32 grayscale uint8 frames. The optical simulator/grayscale
conversion is outside the fabric. NEWS sees zero beyond the image boundary.
The exact response is abs(2I-W-E) + abs(2I-N-S), range 0..1020: no window
sum and no division are needed. The legacy /4 scaling does not affect rank.
An 8-bit candidate floors this numerator /4; 10-bit keeps it exactly.

The first maximum wins. Missing left/right samples at planes 0/31 are zero.
The threshold is the largest integer t with count(peak >= t) >= ceil(N/4).
Ties are retained; zero responses are never observations, including an empty
stack. This deliberately differs from the legacy positive-only percentile.
All intermediate arithmetic uses int64 to expose the intended finite bounds.
Size-generic (any H x W); the 60 x 60 port (software/gbp_dff/cereals) uses 32 x 120 x 120 stacks, so
N = 14,400 responses and the threshold target ceil(N / 4) = 3,600.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FocusResult:
    label: np.ndarray
    peak: np.ndarray
    left: np.ndarray
    right: np.ndarray
    observed: np.ndarray
    threshold: int


def laplacian_numerator(frame: np.ndarray, *, border: str = "zero") -> np.ndarray:
    """Unscaled modified Laplacian; supports floats for the optical audit."""
    if frame.ndim != 2:
        raise ValueError("expected one grayscale image")
    if border not in ("zero", "nearest"):
        raise ValueError("border must be zero or nearest")
    frame = frame.astype(np.float64 if np.issubdtype(frame.dtype, np.floating) else np.int64)
    a = np.pad(frame, 1, mode="constant" if border == "zero" else "edge")
    centre = 2 * a[1:-1, 1:-1]
    return (np.abs(centre - a[1:-1, :-2] - a[1:-1, 2:])
            + np.abs(centre - a[:-2, 1:-1] - a[2:, 1:-1]))


def top_quarter_threshold(peak: np.ndarray, response_bits: int) -> int:
    """MSB-first global-count search, with no sorting or percentile arithmetic."""
    if peak.size == 0 or response_bits not in (8, 10):
        raise ValueError("nonempty responses and an 8- or 10-bit format required")
    if not np.issubdtype(peak.dtype, np.integer) or np.any(peak < 0) or np.any(peak >= 1 << response_bits):
        raise ValueError("responses exceed the unsigned format")
    target, threshold = (peak.size + 3) // 4, 0
    for bit in reversed(range(response_bits)):
        candidate = threshold | (1 << bit)
        if np.count_nonzero(peak >= candidate) >= target:
            threshold = candidate
    return threshold


def streaming_focus(stack: np.ndarray, response_bits: int = 10) -> FocusResult:
    if stack.ndim != 3 or stack.shape[0] != 32 or stack.dtype != np.uint8 or not all(stack.shape[1:]):
        raise ValueError("expected a nonempty 32 x H x W uint8 sensor stack")
    if response_bits not in (8, 10):
        raise ValueError("response_bits must be 8 or 10")
    shape = stack.shape[1:]
    peak = np.full(shape, -1, dtype=np.int64)
    label = np.zeros(shape, dtype=np.uint8)
    left = np.zeros(shape, dtype=np.int64)
    right = np.zeros(shape, dtype=np.int64)
    previous = np.zeros(shape, dtype=np.int64)
    pending = np.zeros(shape, dtype=bool)
    for k, frame in enumerate(stack):
        response = laplacian_numerator(frame.astype(np.int64))
        if response_bits == 8:
            response >>= 2
        # Capture the old peak's right neighbour before replacing the peak.
        right = np.where(pending, response, right)
        better = response > peak
        left = np.where(better, previous, left)
        right = np.where(better, 0, right)
        label = np.where(better, k, label).astype(np.uint8)
        peak = np.maximum(peak, response)
        pending, previous = better, response
    threshold = top_quarter_threshold(peak, response_bits)
    observed = (peak > 0) & (peak >= threshold)
    return FocusResult(label, peak, left, right, observed, threshold)
