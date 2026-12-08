#!/usr/bin/env python3
"""Render the PyrLK workload video for the documentation site from the board's flow fields.

Inputs (all checked by hash before rendering):
  frames.u8   build/optical_flow/drone144/frames.u8: 500 frames of 144 x 144, the simulated 500 fps drone sequence
  board dir   build/tables-ii-v/board/tv-20261007/correct/drone-stream/out_00000..00498.u8: the 499 fields that
              the KV260 (30 Sep 2026 image, 200 MHz) returned on 7 Oct 2026; their concatenation is byte-identical
              to the NumPy expectation (sha256 576a8623...), see research/paper/pyrlk_20261007/board/numpy_check.txt

Field k is computed from frames k and k+1; each is 48 x 48 pairs (Fu, Fv) of 12-bit Q.7 values, u = Fu / 128 - 16 px.

  python3 tools/docs/media/pyrlk_flow_video.py <out_dir>
  ffmpeg -framerate 25 -i <out_dir>/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 26 -preset slow \
         -movflags +faststart -an docs/assets/workloads/pyrlk_flow.mp4
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
FRAMES = ROOT / "build/optical_flow/drone144/frames.u8"
BOARD = ROOT / "build/tables-ii-v/board/tv-20261007/correct/drone-stream"
FRAMES_SHA = "b476b290314f3edd704dc074a2d1dc6e11f1c185a4cddcefa6cefe220954e9c5"
FIELDS_SHA = "576a8623663d5e3e69a8aa8d6221fcb143c752da99aea7cc59d9987f1c540e55"

SS = 2                                  # supersampling factor for smooth arrows and text
W, H = 1280, 720
P = 528                                 # panel size in output pixels
LX, RX, PY = 40, 600, 118               # panel positions
MAXF = 0.5                              # px/frame at full colour saturation
GAIN = 16.0                             # arrow length = GAIN x flow
STEP = 3                                # one arrow every STEP PEs (16 x 16 arrows)
FPS = 25
STRIDE = 2                              # show every STRIDE-th field

BG = (244, 246, 250)
INK = (20, 32, 46)
MUTED = (84, 98, 116)
BOX = (229, 234, 241)
ARROW = (255, 214, 0)

FONT_DIR = Path("/usr/share/fonts/opentype/inter")


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / f"Inter-{weight}.otf"), size * SS)


def flow_colour(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Hue = direction (image coordinates, +y down), saturation = magnitude / MAXF, white = no motion."""
    mag = np.clip(np.hypot(u, v) / MAXF, 0, 1)
    hue = (np.arctan2(v, u) / (2 * np.pi)) % 1.0
    h6 = hue * 6
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p = 1 - mag
    q = 1 - mag * f
    t = 1 - mag * (1 - f)
    one = np.ones_like(mag)
    r = np.choose(i, [one, q, p, p, t, one])
    g = np.choose(i, [t, one, one, q, p, p])
    b = np.choose(i, [p, p, t, one, one, q])
    return (np.stack([r, g, b], -1) * 255).round().astype(np.uint8)


def colour_key(size: int) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2
    u, v = (xx - c) / c * MAXF, (yy - c) / c * MAXF
    rgb = flow_colour(u, v)
    alpha = (np.hypot(xx - c, yy - c) <= c).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def sha(path_or_bytes) -> str:
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    return hashlib.sha256(data).hexdigest()


def load():
    if sha(FRAMES) != FRAMES_SHA:
        raise SystemExit(f"{FRAMES}: unexpected sha256")
    frames = np.fromfile(FRAMES, np.uint8).reshape(-1, 144, 144)
    blobs = [(BOARD / f"out_{k:05d}.u8").read_bytes() for k in range(499)]
    if sha(b"".join(blobs)) != FIELDS_SHA:
        raise SystemExit("board fields do not match the frozen NumPy expectation")
    F = np.frombuffer(b"".join(blobs), "<u2").reshape(499, 48, 48, 2).astype(np.float64)
    return frames, (F[..., 0] - 2048) / 128, (F[..., 1] - 2048) / 128


def arrow(d: ImageDraw.ImageDraw, x0, y0, x1, y1, width):
    d.line([(x0, y0), (x1, y1)], fill=(0, 0, 0), width=width + 2 * SS)
    d.line([(x0, y0), (x1, y1)], fill=ARROW, width=width)
    L = np.hypot(x1 - x0, y1 - y0)
    if L < 3 * SS:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    hl = min(5 * SS, 0.45 * L)
    a = (x1 - hl * ux + 0.55 * hl * uy, y1 - hl * uy - 0.55 * hl * ux)
    b = (x1 - hl * ux - 0.55 * hl * uy, y1 - hl * uy + 0.55 * hl * ux)
    d.polygon([(x1, y1), a, b], fill=ARROW)


def render(k: int, frame: np.ndarray, u: np.ndarray, v: np.ndarray, key: Image.Image) -> Image.Image:
    img = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(img)
    d.text((LX * SS, 22 * SS), "Pyramidal Lucas–Kanade optical flow on the KV260: 499 fields from the board",
           font=font("SemiBold", 27), fill=INK)
    d.text((LX * SS, 82 * SS), "Input frame t (144 × 144) with the flow, arrows 16× longer", font=font("Medium", 19), fill=MUTED)
    d.text((RX * SS, 82 * SS), "Flow field (48 × 48, one vector per 3 × 3 pixels)", font=font("Medium", 19), fill=MUTED)

    # left: the input frame, bilinear 144 -> P, with arrows every STEP PEs
    left = Image.fromarray(frame).resize((P * SS, P * SS), Image.BILINEAR).convert("RGB")
    ld = ImageDraw.Draw(left)
    s = P * SS / 48                       # panel pixels per PE
    px = P * SS / 144                     # panel pixels per image pixel
    for i in range(STEP // 2, 48, STEP):
        for j in range(STEP // 2, 48, STEP):
            cx, cy = (j + 0.5) * s, (i + 0.5) * s
            arrow(ld, cx, cy, cx + GAIN * px * u[i, j], cy + GAIN * px * v[i, j], 2 * SS)
    img.paste(left, (LX * SS, PY * SS))

    # right: the colour-coded field, nearest-neighbour so each PE stays a visible block
    right = Image.fromarray(flow_colour(u, v)).resize((P * SS, P * SS), Image.NEAREST)
    img.paste(right, (RX * SS, PY * SS))
    for x in (LX, RX):
        d.rectangle([x * SS - 1, PY * SS - 1, (x + P) * SS, (PY + P) * SS], outline=(190, 198, 210), width=SS)

    # key and caption column
    kx, ky, ks = 1148, 150, 96
    img.paste(key.resize((ks * SS, ks * SS), Image.LANCZOS), (kx * SS, ky * SS), key.resize((ks * SS, ks * SS), Image.LANCZOS))
    f_small = font("Regular", 14)
    d.text(((kx + ks + 4) * SS, (ky + ks / 2 - 9) * SS), "+x", font=f_small, fill=MUTED)
    d.text(((kx + ks / 2 - 8) * SS, (ky + ks + 2) * SS), "+y", font=f_small, fill=MUTED)
    d.text((kx * SS, (ky - 30) * SS), "Colour key", font=font("Medium", 15), fill=INK)
    d.text((kx * SS, (ky + ks + 24) * SS), "edge = 0.5 px\nper frame", font=f_small, fill=MUTED, spacing=4 * SS)

    t_ms = k / 500 * 1000
    d.text((kx * SS, 330 * SS), f"field\n{k + 1} / 499", font=font("SemiBold", 20), fill=INK, spacing=6 * SS)
    d.text((kx * SS, 400 * SS), f"t = {t_ms:.0f} ms", font=font("Medium", 17), fill=INK)
    d.text((kx * SS, 440 * SS), f"500 frames\nper second;\nevery {'second' if STRIDE == 2 else STRIDE} field\nshown, {500 / STRIDE / FPS:.0f}× slower", font=f_small, fill=MUTED,
           spacing=4 * SS)

    d.text((LX * SS, 660 * SS),
           "Simulated drone flight, camera looking down. Each field is computed from frames t and t+1 on the array.",
           font=font("Regular", 15), fill=MUTED)
    d.text((LX * SS, 684 * SS),
           "Board output (30 Sep 2026 image, 200 MHz, 7 Oct 2026); all 499 fields byte-identical with the NumPy reference.",
           font=font("Regular", 15), fill=MUTED)
    return img.resize((W, H), Image.LANCZOS)


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/docs-media/pyrlk_frames")
    out.mkdir(parents=True, exist_ok=True)
    frames, U, V = load()
    key = colour_key(256)
    for n, k in enumerate(range(0, 499, STRIDE)):
        render(k, frames[k], U[k], V[k], key).save(out / f"f_{n:04d}.png")
    print(f"499 frames -> {out}; max |flow| {np.hypot(U, V).max():.2f} px/frame")
    return 0


if __name__ == "__main__":
    sys.exit(main())
