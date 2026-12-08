#!/usr/bin/env python3
"""Generate the small synthetic images the simulator tests read.

The images are procedural, so the repository carries no third-party data:

    glyph_18x18.npy   an 18 x 18 uint8 stroke figure (bright strokes on black), for the 3 x 3-patch tests
    scene_60x60.npy   a 60 x 60 uint8 scene (gradient, rectangle, disc, bars, seeded noise), for the 60 x 60 tests

Run from the repository root:  python tests/data/make_test_images.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def glyph() -> np.ndarray:
    """A hand-drawn figure of soft strokes: a vertical bar, a diagonal and a horizontal bar."""
    y, x = np.mgrid[0:18, 0:18].astype(np.float64)

    def stroke(x0, y0, x1, y1, width=1.3):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        dist = np.hypot(x - (x0 + t * dx), y - (y0 + t * dy))
        return np.clip(1.5 - dist / width, 0.0, 1.0)

    image = np.maximum.reduce([
        stroke(11, 2, 11, 15),      # vertical bar
        stroke(11, 2, 4, 10),       # diagonal
        stroke(4, 10, 14, 10),      # horizontal bar
    ])
    return np.round(255 * image).astype(np.uint8)


def scene() -> np.ndarray:
    """A textured scene with edges in every direction and the full 8-bit range."""
    rng = np.random.default_rng(60)
    y, x = np.mgrid[0:60, 0:60].astype(np.float64)
    image = 40 + 1.5 * x + 0.8 * y                                   # background gradient
    image[8:26, 6:30] = 215                                          # bright rectangle
    image[(x - 42) ** 2 + (y - 20) ** 2 < 11 ** 2] = 25              # dark disc
    bars = (36 <= y) & (y < 54) & (4 <= x) & (x < 56)
    image[bars] = np.where(((x[bars] - 4) // 4) % 2 == 0, 250, 12)   # vertical bars
    image += rng.normal(0.0, 4.0, image.shape)                       # sensor-like noise
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    np.save(HERE / "glyph_18x18.npy", glyph())
    np.save(HERE / "scene_60x60.npy", scene())
    print("wrote", HERE / "glyph_18x18.npy", "and", HERE / "scene_60x60.npy")
