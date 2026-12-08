#!/usr/bin/env python3
"""Render a Manim scene without the per-animation flicker, then check the result for pops.

    python tools/docs/media/manim_render.py docs/animations/fvit_scenes.py FvitTokens --out build/x/FvitTokens.mp4

Why. Manim's normal output encodes every play() and wait() as its own H.264 file (libx264, crf 23) and joins the
files without re-encoding, so every animation starts on a fresh key frame. Fine detail (the 2,304 PEs, small text)
softens over the predicted frames of one animation and snaps back sharp at the next, which shows as a whole-page
flash at every transition. Disabling the cache changes nothing: the partial files are identical.

What this does instead.
  1. Manim writes every frame as a PNG (--format png), with the cache disabled; old frames are deleted first.
     Manim's PNG mode writes a frozen wait() as ONE image, which would drop its duration; the child process below
     patches SceneFileWriter.write_frame so a frame that stands for n frames is written n times (hard links).
  2. ffmpeg encodes the frame sequence once (libx264, crf 18, tune animation, yuv420p, faststart), with key
     frames ONLY on blank frames (and frame 0). A key frame re-codes the whole picture with a fresh pattern of
     compression noise; on a still picture with fine detail that shows as a faint flash, at any crf (measured:
     0.07-0.3 mean grey-level change at crf 14-24, against 0.0005 between two predicted frames of a still hold).
     On a blank frame there is nothing to flash. The price is long key-frame gaps, so seeking decodes further.
  3. Three checks, printed and written next to the output as <out>.check.txt:
     * pops in the scene itself: one frame-to-frame change much larger than the changes just before and after
       it, either over the whole frame (mean change) or locally (pixels that change by more than 24 levels): an
       object appearing, vanishing or jumping in one frame. A fade changes over many frames and is not reported. Typical causes: self.add/self.remove swaps, a stacked copy removed
       (all its antialiased edges change at once), FadeOut(VGroup(...)) redrawing its members in group order.
     * encoding: per-frame PSNR of the video against the PNG frames, and its largest frame-to-frame swing;
     * key frames: where they are, that none falls on a non-blank frame, and the longest gap between them.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def child(argv: list[str]) -> None:
    """Run the Manim CLI with write_frame patched to honour num_frames in PNG mode."""
    import manim
    from manim.scene import scene_file_writer as w
    if manim.__version__ != "0.19.1":
        raise SystemExit(f"the write_frame patch was written for manim 0.19.1, not {manim.__version__}")
    original = w.SceneFileWriter.write_frame

    def write_frame(self, frame_or_renderer, num_frames=1):
        if not w.is_png_format() or num_frames <= 1:
            return original(self, frame_or_renderer, num_frames)
        first = self.frame_count
        original(self, frame_or_renderer, 1)
        stem = self.image_file_path.parent / self.image_file_path.stem
        name = lambda k: f"{stem}{str(k).zfill(w.config['zero_pad'])}{self.image_file_path.suffix}"  # noqa: E731
        for _ in range(num_frames - 1):
            os.link(name(first), name(self.frame_count))
            self.frame_count += 1

    w.SceneFileWriter.write_frame = write_frame
    from manim.__main__ import main as manim_main
    sys.argv = ["manim", *argv]
    manim_main()


def render_frames(scene_file: Path, scene: str, frames_root: Path, quality: str, fps: int) -> list[Path]:
    """Render the scene to PNGs and return them, renumbered in order as seq/<scene>/000000.png ..."""
    images = frames_root / "images" / scene_file.stem
    seq = frames_root / "seq" / scene
    for old in images.glob(f"{scene}[0-9]*.png"):
        old.unlink()
    if seq.exists():
        shutil.rmtree(seq)
    args = [f"-q{quality}", "--fps", str(fps), "--format", "png", "--disable_caching",
            "--media_dir", str(frames_root), str(scene_file), scene]
    subprocess.run([sys.executable, __file__, "--child", *args], check=True)
    raw = sorted(images.glob(f"{scene}[0-9]*.png"), key=lambda f: int(f.stem[len(scene):]))
    if not raw:
        raise SystemExit(f"no frames for {scene} in {images}")
    seq.mkdir(parents=True)
    frames = []
    for k, f in enumerate(raw):
        frames.append(seq / f"{k:06d}.png")
        os.link(f, frames[-1])
    return frames


def frame_stats(frames: list[Path]) -> dict:
    """Per frame: change into it from the previous frame (mean, pixels > 8 and > 24 levels), and blankness."""
    prev, mean, visible, sharp, blank = None, [], [], [], []
    for f in frames:
        g = np.asarray(Image.open(f).convert("L").reduce(2), dtype=np.int16)
        blank.append(bool(g.std() < 3))
        if prev is not None:
            d = np.abs(g - prev)
            mean.append(float(d.mean()))
            visible.append(int((d > 8).sum()))
            sharp.append(int((d > 24).sum()))
        prev = g
    return {"mean": np.array(mean), "visible": np.array(visible), "sharp": np.array(sharp), "blank": np.array(blank)}


def key_frames(st: dict) -> list[int]:
    """Frame 0 and the first frame of every run of blank frames."""
    b = st["blank"]
    return [0] + [k for k in range(1, len(b)) if b[k] and not b[k - 1]]


def encode(frames: list[Path], out: Path, fps: int, crf: int, keys: list[int] | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(frames[0].parent / "%06d.png")
    gop = []
    if keys is not None:
        times = ",".join(f"{max(k - 0.25, 0) / fps:.4f}" for k in keys)
        gop = ["-force_key_frames", times, "-forced-idr", "1", "-x264-params", "keyint=infinite:scenecut=0"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", pattern,
                    "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-tune", "animation", *gop,
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)], check=True)


def key_frame_report(out: Path, st: dict, fps: int) -> list[str]:
    types = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=pict_type",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout.split()
    keys = [k for k, t in enumerate(types) if t.startswith("I")]
    bad = [k for k in keys if k > 0 and not st["blank"][k]]
    gaps = np.diff(keys + [len(types)]) / fps
    return [f"key frames at {', '.join(f'{k / fps:.2f}' for k in keys)} s; on non-blank frames: {len(bad)}"
            + (f" ({', '.join(f'{k / fps:.2f} s' for k in bad)})" if bad else "")
            + f"; longest gap {gaps.max():.1f} s"]


def pops(st: dict, fps: int) -> list[str]:
    """Isolated one-frame jumps in the PNG frames, as report lines."""
    mean, visible, sharp = st["mean"], st["visible"], st["sharp"]
    found = []
    for k in range(len(mean)):
        near = [i for i in (k - 1, k + 1) if 0 <= i < len(mean)]
        # neighbours are judged by their visible changes (> 8 levels): in the middle of a fast fade a few more
        # pixels cross 24 levels than just before and after, but the neighbours still change visibly
        tm, ts = max(mean[i] for i in near), max(visible[i] for i in near)
        # a change of 8 grey levels or less is not visible, however large the area it covers
        if (mean[k] > 0.25 and mean[k] > 3 * tm and visible[k] > 1000) or (sharp[k] > 300 and sharp[k] > 6 * max(ts, 10)):
            found.append(f"  frame {k + 1} ({(k + 1) / fps:.2f} s): mean change {mean[k]:.2f} (neighbours {tm:.2f}), "
                         f"sharp pixels {sharp[k]} (neighbours {ts:.0f})")
    return found


def psnr(out: Path, frames: list[Path], fps: int) -> np.ndarray:
    log = out.with_suffix(".psnr.log")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-framerate", str(fps),
                    "-i", str(frames[0].parent / "%06d.png"), "-lavfi", f"[0:v][1:v]psnr=stats_file={log}",
                    "-f", "null", "-"], check=True)
    values = [float(m.group(1)) for m in re.finditer(r"psnr_y:([0-9.]+|inf)", log.read_text().replace("inf", "99"))]
    log.unlink()
    return np.array(values)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2:])
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_file", type=Path)
    ap.add_argument("scene")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, default=Path("build/manim-frames"))
    ap.add_argument("--quality", default="h", choices="lmhpk")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()

    frames = render_frames(a.scene_file, a.scene, a.frames_root, a.quality, a.fps)
    st = frame_stats(frames)
    encode(frames, a.out, a.fps, a.crf, key_frames(st))
    found = pops(st, a.fps)
    p = psnr(a.out, frames, a.fps)
    lines = [f"{a.out}: {len(frames)} frames, {len(frames) / a.fps:.2f} s, {a.out.stat().st_size / 1e6:.2f} MB",
             f"encoding: PSNR-Y median {np.median(p):.1f} dB, min {p.min():.1f} dB, "
             f"largest frame-to-frame swing {np.abs(np.diff(p)).max():.1f} dB",
             *key_frame_report(a.out, st, a.fps),
             f"pops in the scene: {len(found)}"]
    lines += found
    report = "\n".join(lines)
    print(report)
    a.out.with_suffix(".check.txt").write_text(report + "\n")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
