#!/usr/bin/env python3
"""Render several Manim scenes and join them into one video with short cross-fades, encoded once.

    python tools/docs/media/manim_sequence.py --out build/x/video.mp4 --frames-root build/manim-seq \\
        docs/animations/fvit_video_scenes.py:PartCard1 docs/animations/fvit_scenes.py:FvitTokens ...

Every scene is rendered to PNG frames by manim_render.py (in parallel, each in its own frames directory), the last
frame of one scene cross-fades into the first frame of the next (--fade seconds, smoothstep), the joined frames are
encoded once (key frames on blank frames only), and the result goes through the same checks as manim_render.py. The report
(<out>.check.txt) also lists where each scene starts, for chapter marks.

--reuse SCENE[,SCENE...] keeps the frames of earlier renders of those scenes (after an edit to another scene).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manim_render  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+", help="scene_file.py:SceneName, in order")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, default=Path("build/manim-seq"))
    ap.add_argument("--quality", default="h", choices="lmhpk")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--fade", type=float, default=0.5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--reuse", default="", help="comma-separated scenes whose frames are kept")
    a = ap.parse_args()

    items = [(Path(i.split(":")[0]), i.split(":")[1]) for i in a.items]
    reuse = set(filter(None, a.reuse.split(",")))

    def frames_of(item):
        scene_file, scene = item
        root = a.frames_root / scene
        seq = root / "seq" / scene
        if scene in reuse and seq.exists():
            return sorted(seq.glob("*.png"))
        return manim_render.render_frames(scene_file, scene, root, a.quality, a.fps)

    with ThreadPoolExecutor(a.jobs) as pool:
        parts = list(pool.map(frames_of, items))

    out_seq = a.frames_root / "_sequence" / a.out.stem
    if out_seq.exists():
        shutil.rmtree(out_seq)
    out_seq.mkdir(parents=True)
    n_fade = round(a.fade * a.fps)
    frames, starts = [], []

    def add_link(src: Path):
        dst = out_seq / f"{len(frames):06d}.png"
        os.link(src, dst)
        frames.append(dst)

    for k, part in enumerate(parts):
        if k > 0 and n_fade:
            last = Image.open(parts[k - 1][-1]).convert("RGB")
            first = Image.open(part[0]).convert("RGB")
            for i in range(1, n_fade + 1):
                x = i / (n_fade + 1)
                dst = out_seq / f"{len(frames):06d}.png"
                Image.blend(last, first, x * x * (3 - 2 * x)).save(dst)
                frames.append(dst)
        starts.append(len(frames) / a.fps)
        for f in part:
            add_link(f)

    st = manim_render.frame_stats(frames)
    manim_render.encode(frames, a.out, a.fps, a.crf, manim_render.key_frames(st))
    found = manim_render.pops(st, a.fps)
    p = manim_render.psnr(a.out, frames, a.fps)
    lines = [f"{a.out}: {len(frames)} frames, {len(frames) / a.fps:.2f} s, {a.out.stat().st_size / 1e6:.2f} MB",
             f"encoding: PSNR-Y median {np.median(p):.1f} dB, min {p.min():.1f} dB, "
             f"largest frame-to-frame swing {np.abs(np.diff(p)).max():.1f} dB",
             *manim_render.key_frame_report(a.out, st, a.fps),
             "scene starts: " + ", ".join(f"{s} {t:.2f} s" for (_, s), t in zip(items, starts)),
             f"pops: {len(found)}"] + found
    report = "\n".join(lines)
    print(report)
    a.out.with_suffix(".check.txt").write_text(report + "\n")
    a.out.with_suffix(".starts.json").write_text(json.dumps({s: t for (_, s), t in zip(items, starts)}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
