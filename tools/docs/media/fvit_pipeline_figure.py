#!/usr/bin/env python3
"""Still figure for docs/workloads/fvit.md: input and foveated tokens, token placement on the 8x8 patch
grid, the encoder's latent read back from the KV260, and the host decoder's mask.

Sources (all local, no board access):
  build/baselines/fvit-model/input.ppm                       48x48 RGB reference input (release inputs)
  build/baselines/fvit-model/reference_decoder_logits_f32.bin  48x48 decoder logits (the board checks its own
                                                              logits against these within 1e-4 in every run)
  build/profile-energy/board/pe-20261005/campaign/fvit-fabric-01-1/setup-latent.i16
                                                              40x64 latent of the `fabric` program on the KV260,
                                                              5 Oct 2026 session (0 mismatches, correctness.json)
Token geometry: hardware/fpga/linux/foveated_host.cpp make_token_map (16x16 grid of 3x3-pixel cells).
Placement: token t in patch (t // 8, t % 8) (hardware/fpga/sw/encoder_app/src/main.cpp place_tokens_per_patch_impl).

  python3 tools/docs/media/fvit_pipeline_figure.py docs/assets/workloads/fvit_pipeline.png
"""
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "build/baselines/fvit-model"
LATENT = ROOT / "build/profile-energy/board/pe-20261005/campaign/fvit-fabric-01-1/setup-latent.i16"
LATENT_SHA = "d742548430c750473d040d9ad5c100c90a50e3418fff48c73d78f50711472fec"
LEVEL_COLOURS = {0: "#d62728", 1: "#ff9f1c", 2: "#ffffff"}


def token_map():
    """Port of foveated_host.cpp make_token_map: 16x16 cells -> token id."""
    m = -np.ones((16, 16), int)
    tid = 0
    for r in range(6, 10):
        for c in range(6, 10):
            m[r, c] = tid; tid += 1
    for size, origin in ((2, 4), (4, 0)):
        for br in range(4):
            for bc in range(4):
                if 1 <= br <= 2 and 1 <= bc <= 2:
                    continue
                r0, c0 = origin + br * size, origin + bc * size
                m[r0:r0 + size, c0:c0 + size] = tid; tid += 1
    assert tid == 40 and (m >= 0).all()
    return m


def level(t):
    return 0 if t < 16 else 1 if t < 28 else 2


def main() -> int:
    out = Path(sys.argv[1])
    rgb = np.asarray(Image.open(MODEL / "input.ppm").convert("RGB"))
    logits = np.fromfile(MODEL / "reference_decoder_logits_f32.bin", "<f4").reshape(48, 48)
    if hashlib.sha256(LATENT.read_bytes()).hexdigest() != LATENT_SHA:
        raise SystemExit("unexpected latent file")
    latent = np.fromfile(LATENT, "<i2").reshape(40, 64).astype(float)
    tmap = token_map()

    fig, axes = plt.subplots(2, 2, figsize=(10, 10.4), dpi=110)
    axes = axes.ravel()
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.07, wspace=0.1, hspace=0.25)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])

    # 1. input + token regions (each token's cells, outlined in the level's colour)
    ax = axes[0]
    ax.imshow(rgb, interpolation="nearest", extent=(0, 48, 48, 0))
    for t in range(40):
        ys, xs = np.nonzero(tmap == t)
        y0, x0, h, w = ys.min() * 3, xs.min() * 3, (ys.max() - ys.min() + 1) * 3, (xs.max() - xs.min() + 1) * 3
        ax.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=LEVEL_COLOURS[level(t)], lw=1.2))
    ax.set_title("a) 48 × 48 input, 40 foveated tokens", fontsize=14, loc="left")
    ax.set_xlabel("red L0: 16 of 3×3 px · orange L1: 12 of 6×6 px\nwhite L2: 12 of 12×12 px", fontsize=11.5)

    # 2. placement on the 8 x 8 patch grid
    ax = axes[1]
    grid = np.full((8, 8, 3), 0.93)
    for t in range(40):
        c = {0: (0.84, 0.15, 0.16), 1: (1.0, 0.62, 0.11), 2: (0.55, 0.55, 0.6)}[level(t)]
        grid[t // 8, t % 8] = c
    ax.imshow(grid, interpolation="nearest", extent=(0, 8, 8, 0))
    for t in range(40):
        ax.text(t % 8 + .5, t // 8 + .55, str(t), ha="center", va="center", fontsize=8.5, color="white")
    for k in range(9):
        ax.axhline(k, color="white", lw=1.5); ax.axvline(k, color="white", lw=1.5)
    ax.text(4, 6.5, "24 idle patches", ha="center", va="center", fontsize=10, color="#666")
    ax.set_title("b) one token per patch (36 PEs)", fontsize=14, loc="left")
    ax.set_xlabel("token t sits in patch t (row-major);\nits 64 channels are spread over the 36 PEs", fontsize=11.5)

    # 3. latent read back from the KV260
    ax = axes[2]
    v = np.abs(latent).max() or 1.0
    ax.imshow(latent / v, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest", aspect=1.6)
    ax.set_title("c) latent, 40 tokens × 64 int8 (KV260 output)", fontsize=14, loc="left")
    ax.set_xlabel("channel →    (token ↓)", fontsize=11.5)

    # 4. mask from the host decoder
    ax = axes[3]
    ax.imshow(rgb, interpolation="nearest")
    mask = logits > 0
    overlay = np.zeros((48, 48, 4)); overlay[mask] = (0.13, 0.4, 0.75, 0.55)
    ax.imshow(overlay, interpolation="nearest")
    ax.contour(mask.astype(float), levels=[.5], colors="white", linewidths=1.2)
    ax.set_title("d) mask from the host decoder", fontsize=14, loc="left")
    ax.set_xlabel("decoder logits > 0, 48 × 48", fontsize=11.5)

    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
