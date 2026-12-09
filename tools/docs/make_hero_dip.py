#!/usr/bin/env python3
"""Make the two files the landing page's hero animation plays in its "Tracking" chapter.

Input: a 240 x 240 greyscale clip (frames.u8, as `make_showcase_videos.py flight` writes it).  The Descriptor-in-Pixel
reference (software/dip/reference) runs on every frame of it.
Output: docs/assets/hero/dip_frames.jpg (every STEP-th frame, tiled COLS wide) and dip_tracks.json
(for each of those frames a flat list id, x, y, ... of the features drawn: at most KEEP at a time, the
longest-lived ones that are well apart; the tracker itself follows many more).

The site uses a simulated descent over "Orthophoto may 2023" (Wikimedia Commons, CC0), a quarter of its size:
    python tools/docs/make_showcase_videos.py flight photo.png descend.u8 480 descend 0.31 0.70
    python tools/docs/make_hero_dip.py descend.u8
or, for a fixed camera (only long-lived features that travel are drawn, see long_tracks):
    python tools/docs/make_hero_dip.py round.u8 <first frame> moving
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

N, STEP, COUNT, COLS = 240, 5, 96, 12
src = Path(sys.argv[1])
ROOT = Path(__file__).resolve().parents[2]
out = ROOT / "docs/assets/hero"
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_showcase_videos import tracks_of  # noqa: E402

FIRST = int(sys.argv[2]) if len(sys.argv) > 2 else 0
MOVING = len(sys.argv) > 3 and sys.argv[3] == "moving"      # a fixed camera: draw the features that travel
frames = np.fromfile(src, dtype=np.uint8).reshape(-1, N, N)[FIRST:]
picks = [i * STEP for i in range(COUNT)]
sheet = np.zeros((COUNT // COLS * N, COLS * N), dtype=np.uint8)
for k, f in enumerate(picks):
    sheet[k // COLS * N:(k // COLS + 1) * N, k % COLS * N:(k % COLS + 1) * N] = frames[f]
Image.fromarray(sheet).save(out / "dip_frames.jpg", quality=78, optimize=True)

per = tracks_of(frames[:picks[-1] + 1])
KEEP, SPACING, MARGIN = 18, 36, 14            # drawn at a time; pixels between them; pixels from the border
GAP, REACH, MIN_LIFE, MIN_TRAVEL, APART = 40, 4.0, 150, 30.0, 5.0
WINDOW, STILL = 30, 5.0                       # standing still: less than STILL pixels in WINDOW frames


def long_tracks():
    """For a fixed camera: the long-lived features that travel.

    1. Every identity's path, frame by frame.
    2. A feature the tracker loses and finds again is one track: a path that ends is joined to a path that starts
       within GAP frames and within REACH pixels of where the first would be by then at its recent velocity (the
       positions in between are interpolated).
    3. The ends of a track where the feature stands still (it sat on the background before a drone reached it) are
       cut off.
    4. Kept: tracks at least MIN_LIFE frames long that travel at least MIN_TRAVEL pixels, longest first, at most KEEP,
       leaving out a track that runs within APART pixels of a longer one (two features on the same corner).
    """
    paths = {}
    for f, cur in enumerate(per):
        for (y, x), (i, _, _) in cur.items():
            paths.setdefault(i, {})[f] = (float(x), float(y))
    tracks = sorted(([min(t), max(t), t] for t in paths.values() if len(t) >= 8), key=lambda t: t[0])
    merged = True
    while merged:
        merged = False
        for a in tracks:
            n = min(20, a[1] - a[0])
            vx, vy = [(a[2][a[1]][k] - a[2][a[1] - n][k]) / n for k in (0, 1)]
            best = None
            for b in tracks:
                gap = b[0] - a[1]
                if b is a or not 0 < gap <= GAP:
                    continue
                err = np.hypot(a[2][a[1]][0] + vx * gap - b[2][b[0]][0], a[2][a[1]][1] + vy * gap - b[2][b[0]][1])
                if err <= REACH and (best is None or err < best[0]):
                    best = (err, b)
            if best:
                b = best[1]
                for f in range(a[1] + 1, b[0]):
                    w = (f - a[1]) / (b[0] - a[1])
                    a[2][f] = tuple(a[2][a[1]][k] * (1 - w) + b[2][b[0]][k] * w for k in (0, 1))
                a[2].update(b[2]); a[1] = b[1]
                tracks.remove(b); merged = True
                break
    for t in tracks:                    # a track is drawn only while it travels: cut the ends where it stands still
        still = lambda f, g: np.hypot(t[2][f][0] - t[2][g][0], t[2][f][1] - t[2][g][1]) < STILL
        while t[1] - t[0] > WINDOW and still(t[0], t[0] + WINDOW):
            t[0] += 1
        while t[1] - t[0] > WINDOW and still(t[1], t[1] - WINDOW):
            t[1] -= 1
    chosen = []
    for t in sorted(tracks, key=lambda t: t[0] - t[1]):
        travel = np.hypot(t[2][t[1]][0] - t[2][t[0]][0], t[2][t[1]][1] - t[2][t[0]][1])
        if t[1] - t[0] < MIN_LIFE or travel < MIN_TRAVEL:
            continue
        def near(c):
            common = [f for f in range(max(c[0], t[0]), min(c[1], t[1]) + 1, 5)]
            return common and np.mean([np.hypot(c[2][f][0] - t[2][f][0], c[2][f][1] - t[2][f][1]) for f in common]) < APART
        if not any(near(c) for c in chosen):
            chosen.append(t)
        if len(chosen) == KEEP:
            break
    return chosen


per_frame, drawn, history = [], [], {}
if MOVING:
    chosen = long_tracks()
    print("tracks drawn:", len(chosen), "lifetimes (frames):", [t[1] - t[0] + 1 for t in chosen])
    for f in picks:
        per_frame.append([v for i, t in enumerate(chosen) if t[0] <= f <= t[1] for v in (i, round(t[2][f][0], 1), round(t[2][f][1], 1))])
for f in range(picks[-1] + 1) if not MOVING else []:
    alive = {i: (int(x), int(y)) for (y, x), (i, born, _) in per[f].items()}
    birth = {i: born for (i, born, _) in per[f].values()}
    drawn = [i for i in drawn if i in alive]
    for i in sorted(alive, key=lambda i: (birth[i], i * 2654435761 % 1009)):   # ties in a fixed, scattered order
        if len(drawn) >= KEEP:
            break
        x, y = alive[i]
        if i in drawn or f - birth[i] < 10 or not (MARGIN <= x < N - MARGIN and MARGIN <= y < N - MARGIN):
            continue
        if all(abs(alive[j][0] - x) + abs(alive[j][1] - y) >= SPACING for j in drawn):
            drawn.append(i)
    if f in picks:
        per_frame.append([v for i in drawn for v in (i, *alive[i])])
(out / "dip_tracks.json").write_text(json.dumps(
    {"source": src.name, "features_tracked": round(float(np.mean([len(c) for c in per]))), "size": N, "step": STEP, "cols": COLS, "frames": per_frame}, separators=(",", ":")))
print(f"{COUNT} frames of {src.name}, {np.mean([len(c) for c in per]):.0f} features tracked per frame: {(out / 'dip_frames.jpg').stat().st_size // 1024} KB image, "
      f"{(out / 'dip_tracks.json').stat().st_size // 1024} KB tracks")
