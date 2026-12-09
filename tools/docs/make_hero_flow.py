#!/usr/bin/env python3
"""Make the two files the landing page's hero animation plays in its "Flow" chapter, from a real clip.

Input: a 240 x 240 greyscale clip (frames.u8, as `make_showcase_videos.py clip` or ffmpeg writes it).  The clip
is reduced to 180 x 180 and the PyrLK reference (software/pyrlk/reference) gives one 60 x 60 field per frame
pair; each stored field is the mean of SMOOTH consecutive fields.

Output: docs/assets/hero/flow_frames.jpg (COUNT frames, tiled COLS wide) and flow_field.png (the
60 x 60 fields in the same tiling; red = u, green = v, 128 + GAIN * pixels per frame, clipped).

    python tools/docs/make_hero_flow.py <clip.u8> [first frame] [stride]

The site uses "Roundabout 14 61.webm" from Wikimedia Commons (CC0), a fixed camera above a roundabout:
    ffmpeg -i Roundabout_14_61.webm -vf "crop=540:540:650:270,scale=240:240:flags=area,format=gray" -f rawvideo round.u8
    python tools/docs/make_hero_flow.py round.u8 560 2
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software/pyrlk/reference"))
from reference import lkpyr_field  # noqa: E402

N, M, COUNT, COLS, SMOOTH = 180, 60, 96, 12, 3
GAIN = 120                                     # levels per pixel/frame; docs/js/cereals-hero.js uses the same number

first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
stride = int(sys.argv[3]) if len(sys.argv) > 3 else 2
clip = np.fromfile(sys.argv[1], dtype=np.uint8).reshape(-1, 240, 240)
small = lambda k: cv2.resize(clip[k], (N, N), interpolation=cv2.INTER_AREA)
field_at = lambda k: lkpyr_field(small(k - 1), small(k)).astype(np.float64) / 128.0 - 16.0

picks = [first + i * stride for i in range(COUNT)]
frames = [small(k) for k in picks]
fields = [np.mean([field_at(k - j) for j in range(SMOOTH)], axis=0) for k in picks]
mag = np.array([np.hypot(F[..., 0], F[..., 1]) for F in fields])

out = ROOT / "docs/assets/hero"
out.mkdir(parents=True, exist_ok=True)
sheet = np.zeros((COUNT // COLS * N, COLS * N), dtype=np.uint8)
field = np.zeros((COUNT // COLS * M, COLS * M, 3), dtype=np.uint8)
for k, F in enumerate(fields):
    r, c = k // COLS, k % COLS
    sheet[r * N:(r + 1) * N, c * N:(c + 1) * N] = frames[k]
    field[r * M:(r + 1) * M, c * M:(c + 1) * M, 0] = np.clip(128 + GAIN * F[..., 0], 0, 255)
    field[r * M:(r + 1) * M, c * M:(c + 1) * M, 1] = np.clip(128 + GAIN * F[..., 1], 0, 255)
Image.fromarray(sheet).save(out / "flow_frames.jpg", quality=82, optimize=True)
Image.fromarray(field).save(out / "flow_field.png", optimize=True)
print(f"{COUNT} fields; |flow| mean {mag.mean():.2f}, 99th percentile {np.percentile(mag, 99):.2f}, max {mag.max():.2f} px/frame; "
      f"{(out / 'flow_frames.jpg').stat().st_size // 1024} KB frames, {(out / 'flow_field.png').stat().st_size // 1024} KB fields")
