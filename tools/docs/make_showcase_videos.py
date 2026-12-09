#!/usr/bin/env python3
"""Render the tracking and optical-flow videos of the landing page from a film clip, with no text in the picture.

  flight    synthesise a smooth, looping camera flight over a nadir aerial photograph (240 x 240 greyscale frames)
  clip      cut a square greyscale clip (240 x 240, the film's own frame rate) out of a film with ffmpeg
  tracking  run the Descriptor-in-Pixel reference (software/dip/reference) on a 240 x 240 clip and draw its features
            as dots with their whole paths.  Drawn: at most 16 features at a time, the longest-lived ones that are
            well apart; the tracker itself follows a few hundred.
  flow      run the PyrLK reference (software/pyrlk/reference) on the clip at 180 x 180 and draw the 60 x 60 field
            beside the input with the usual colour wheel (hue = direction, strength = speed)

    python tools/docs/make_showcase_videos.py flight <aerial photo> <clip.u8> [frames] [tour|orbit|descend] [cx] [cy]
    python tools/docs/make_showcase_videos.py clip <film> <start s> <seconds> <clip.u8> [x offset 0..1]
    python tools/docs/make_showcase_videos.py tracking <clip.u8> [name] [features drawn] [spacing]
    python tools/docs/make_showcase_videos.py flow <clip.u8> [name] [full scale, px/frame] [smooth frames]

The site's videos:
  tracking  "Orthophoto may 2023" (Wikimedia Commons, CC0), reduced to a quarter of its size
            https://commons.wikimedia.org/wiki/File:Orthophoto_may_2023.jpg
                flight photo.png tour.u8 900 tour;  tracking tour.u8
  flow      "Roundabout 14 61.webm" (Wikimedia Commons, CC0), a fixed camera above a roundabout
            https://commons.wikimedia.org/wiki/File:Roundabout_14_61.webm
                ffmpeg -i Roundabout_14_61.webm -vf "crop=540:540:650:270,scale=240:240:flags=area,format=gray" -f rawvideo round.u8
                flow round.u8 pyrlk_flow 0.6 3

Output: docs/assets/showcase/<name>.mp4 and <name>_poster.jpg. Needs ffmpeg and opencv.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__import__('os').environ.get('SHOWCASE_OUT', ROOT / 'docs/assets/showcase'))
FPS = 30
N = 240


def clip(film, start, seconds, out, xoff=0.5):
    vf = f"crop=ih:ih:(iw-ih)*{xoff}:0,scale={N}:{N}:flags=area,format=gray"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(film), "-vf", vf,
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    Path(out).write_bytes(raw)
    print(len(raw) // (N * N), "frames")


def flight(photo, out, frames=900, mode="tour", cx=0.25, cy=0.54, span=0.145):
    """A looping camera flight over a nadir aerial photograph.  "tour": a figure of eight with a slow turn and a
    climb and descent.  "orbit": one full turn about a slowly drifting point while climbing and descending twice.  cx, cy: centre of the flight as fractions of the photograph; span: frame width as a fraction of its width."""
    img = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    foot = span * W                                   # source pixels across one frame at the mean height
    R = 2 * N                                         # render at twice the size, then average down
    clip_, worst = [], 0.0
    prev = None
    for k in range(frames):
        t = 2 * np.pi * k / frames
        if mode == "tour":
            x = cx * W + 0.66 * foot * np.sin(t)
            y = cy * H + 0.40 * foot * np.sin(2 * t)
            ang = 0.45 * np.sin(t + 0.6)
            zoom = 1.0 + 0.22 * np.sin(t - 1.1)
        elif mode == "descend":                       # one slow turn while descending; does not loop
            u = k / frames
            x = cx * W + 0.30 * foot * u
            y = cy * H - 0.12 * foot * u
            ang = 1.0 * u
            zoom = 1.30 - 0.50 * u
        else:
            x = cx * W + 0.10 * foot * np.sin(t)
            y = cy * H + 0.10 * foot * np.sin(2 * t)
            ang = t
            zoom = 1.0 + 0.30 * np.sin(2 * t)
        s = foot * zoom / R                           # source pixels per rendered pixel
        c, d = np.cos(ang) * s, np.sin(ang) * s
        M = np.array([[c, -d, x - (c - d) * R / 2], [d, c, y - (d + c) * R / 2]])
        big = cv2.warpAffine(img, M, (R, R), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        clip_.append(cv2.resize(big, (N, N), interpolation=cv2.INTER_AREA))
        Minv = cv2.invertAffineTransform(M)
        if prev is not None:                          # how far the frame corners move, in clip pixels
            corners = np.array([[0, 0, 1], [R, 0, 1], [0, R, 1], [R, R, 1]], dtype=float)
            world = corners @ prev.T
            now = np.c_[world, np.ones(4)] @ Minv.T
            worst = max(worst, float(np.abs(now - corners[:, :2]).max()) / 2)
        prev = M
    np.stack(clip_).tofile(out)
    print(f"{frames} frames; largest corner motion {worst:.2f} px per frame")


def encode(name, frames, size):
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "25", "-preset", "slow", "-movflags", "+faststart",
           str(OUT / f"{name}.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    poster = None
    for k, frame in enumerate(frames):
        proc.stdin.write(frame.tobytes())
        if k == 90:
            poster = frame.copy()
    proc.stdin.close()
    proc.wait()
    cv2.imwrite(str(OUT / f"{name}_poster.jpg"), poster, [cv2.IMWRITE_JPEG_QUALITY, 88])


def tracks_of(frames):
    """Run the reference tracker and give every feature an identity: a feature continues the previous frame's
    feature with the same descriptor within the tracker's two-pixel step."""
    sys.path.insert(0, str(ROOT / "software/dip/reference"))
    from reference import Tracker
    tracker = Tracker(N)
    prev, nxt, out = {}, 0, []
    for frame in frames:
        F, D = tracker.step(frame)
        cur, taken = {}, set()
        for y, x in zip(*np.nonzero(F)):
            best = None
            for (py, px), (i, born, desc) in prev.items():
                if abs(py - y) <= 2 and abs(px - x) <= 2 and desc == D[y, x] and i not in taken:
                    d = abs(py - y) + abs(px - x)
                    if best is None or d < best[0]:
                        best = (d, i, born)
            if best is None:
                cur[(y, x)] = (nxt, len(out), int(D[y, x]))
                nxt += 1
            else:
                taken.add(best[1])
                cur[(y, x)] = (best[1], best[2], int(D[y, x]))
        out.append(cur)
        prev = cur
    return out


PALETTE = [(30, 122, 221), (137, 78, 29), (60, 160, 60), (180, 60, 150), (40, 180, 220), (200, 130, 40), (80, 80, 200), (150, 150, 30)]


def travelling(history, window=30, far=7.0):
    """The features that move against the background: over the last `window` frames, further than `far` pixels from
    the median displacement of all features (which is the camera's own drift)."""
    d = {i: (h[-1][0] - h[-window][0], h[-1][1] - h[-window][1]) for i, h in history.items() if len(h) >= window}
    if not d:
        return {}
    mx, my = np.median([v[0] for v in d.values()]), np.median([v[1] for v in d.values()])
    return {i: float(np.hypot(v[0] - mx, v[1] - my)) for i, v in d.items()}


def tracking(path, name="dip_tracking", keep=16, spacing=44, moved=0):
    """Draw at most `keep` features, each with its whole path since it was first seen.  A free place goes to the
    longest-lived feature that is at least `spacing` pixels from every feature already drawn.  With `moved` > 0
    (a fixed camera), only features that travel against the background are drawn, and only while they do."""
    frames = np.fromfile(path, dtype=np.uint8).reshape(-1, N, N)
    per = tracks_of(frames)
    S, K = 720, 3.0
    print(f"features per frame {np.mean([len(c) for c in per]):.0f}, drawn at most {keep}")
    history, drawn = {}, []

    def gen():
        for f, cur in enumerate(per):
            img = cv2.cvtColor(cv2.resize(frames[f], (S, S), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
            alive = {i: (x, y, born) for (y, x), (i, born, _) in cur.items()}
            for i, (x, y, _) in alive.items():
                history.setdefault(i, []).append((x, y))
            for i in [i for i in history if i not in alive]:
                del history[i]
            drawn[:] = [i for i in drawn if i in alive]
            speed = travelling(history) if moved else {}
            if moved:
                drawn[:] = [i for i in drawn if speed.get(i, 9) >= 2.0]      # dropped once it has stopped
            for i in sorted(alive, key=lambda i: (alive[i][2], i * 2654435761 % 1009)):
                if len(drawn) >= keep:
                    break
                x, y, born = alive[i]
                if i in drawn or f - born < 12 or not (14 <= x < N - 14 and 14 <= y < N - 14):
                    continue
                if moved and speed.get(i, 0) < moved:
                    continue
                if all(abs(alive[j][0] - x) + abs(alive[j][1] - y) >= spacing for j in drawn):
                    drawn.append(i)
            layer = img.copy()
            for i in drawn:
                line = np.array([[(px + 0.5) * K * 16, (py + 0.5) * K * 16] for px, py in history[i]], dtype=np.int32)
                cv2.polylines(layer, [line], False, (255, 255, 255), 3, cv2.LINE_AA, shift=4)
                cv2.polylines(layer, [line], False, PALETTE[i % len(PALETTE)], 2, cv2.LINE_AA, shift=4)
            img = cv2.addWeighted(layer, 0.9, img, 0.1, 0)
            for i in drawn:
                x, y, _ = alive[i]
                c = (int((x + 0.5) * K * 16), int((y + 0.5) * K * 16))
                cv2.circle(img, c, int(6 * 16), (255, 255, 255), -1, cv2.LINE_AA, shift=4)
                cv2.circle(img, c, int(4.4 * 16), PALETTE[i % len(PALETTE)], -1, cv2.LINE_AA, shift=4)
            yield img
    encode(name, gen(), (S, S))


def wheel(u, v, full):
    """Flow (pixels per frame) to BGR: hue = direction, white = no motion."""
    hue = (np.degrees(np.arctan2(v, u)) % 360) / 2
    sat = np.clip(np.hypot(u, v) / full, 0, 1) * 255
    hsv = np.stack([hue, sat, np.full_like(sat, 255)], axis=-1).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def flow(path, name="pyrlk_flow", full=1.5, smooth=1):
    sys.path.insert(0, str(ROOT / "software/pyrlk/reference"))
    from reference import lkpyr_field
    frames = np.fromfile(path, dtype=np.uint8).reshape(-1, N, N)
    frames = np.stack([cv2.resize(f, (180, 180), interpolation=cv2.INTER_AREA) for f in frames])
    S, GAP = 720, 24
    yy, xx = np.mgrid[-1:1:96j, -1:1:96j]
    legend = wheel(xx * full, yy * full, full)
    inside = np.hypot(xx, yy) <= 1
    mags, recent = [], []

    def gen():
        for f in range(1, len(frames)):
            F = lkpyr_field(frames[f - 1], frames[f]).astype(np.float32) / 128.0 - 16.0
            mags.append(float(np.hypot(F[..., 0], F[..., 1]).mean()))
            recent.append(F)
            del recent[:-smooth]
            G = np.mean(recent, axis=0)
            left = cv2.cvtColor(cv2.resize(frames[f], (S, S), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
            right = cv2.resize(wheel(G[..., 0], G[..., 1], full), (S, S), interpolation=cv2.INTER_CUBIC)
            corner = right[S - 112:S - 16, S - 112:S - 16]
            cv2.circle(right, (S - 64, S - 64), 52, (255, 255, 255), -1, cv2.LINE_AA)
            corner[inside] = legend[inside]
            canvas = np.full((S, 2 * S + GAP, 3), 255, dtype=np.uint8)
            canvas[:, :S] = left
            canvas[:, S + GAP:] = right
            yield canvas
    encode(name, gen(), (2 * S + GAP, S))
    print(f"mean |flow| {np.mean(mags):.2f} px/frame, largest frame mean {np.max(mags):.2f}")


if __name__ == "__main__" and len(sys.argv) > 1:
    a = sys.argv[2:]
    if sys.argv[1] == "flight":
        flight(a[0], a[1], *(int(v) for v in a[2:3]), *a[3:4], *(float(v) for v in a[4:]))
    elif sys.argv[1] == "clip":
        clip(a[0], float(a[1]), float(a[2]), a[3], *(float(v) for v in a[4:]))
    elif sys.argv[1] == "tracking":
        tracking(a[0], *a[1:2], *(int(v) for v in a[2:]))
    else:
        flow(a[0], *a[1:2], *(float(v) if "." in v else int(v) for v in a[2:]))
