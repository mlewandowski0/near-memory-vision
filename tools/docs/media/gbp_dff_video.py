#!/usr/bin/env python3
"""Depth from focus with GBP on Cereals: the video for docs/workloads/gbp-dff.md.

A revision of tools/belief_propagation/render_dff_video.py for the CURRENT program (on-array focus
stage G1 + GBP program S8, queue-mode runner), whose video text was stale (old host-side focus cut,
"CEREALS FPGA", 6.4 ms). Differences from that script:

  * the focus measure, the running sharpest plane, the top-quarter threshold and the kept set are
    the array's integer contract (focus_fixed.streaming_focus, 10-bit), computed from the exact
    96x96 uint8 frames the KV260 received (focal_stack.raw of the board run, hash-checked);
  * the threshold is checked against the bundle manifest (34, 2,305 pixels kept);
  * the 8x8 and 48x48 stages come from the integer reference gbp_fixed (the array matches it at
    every level in the functional simulator; only the final 96x96 map is read back from the board);
  * the final map is the KV260 output of the S8 queue-mode run (3 Oct 2026), checked byte for byte
    against the expected frames and against the integer reference here;
  * no timing is baked into the video.

The RGB frames shown in the sweep are the simulator's 192x192 renders (run_fixed_point_poc.py,
unchanged), from which the 96x96 grey sensor frames were made; it needs h5py and the NYUv2 .mat.

Usage (system python3 with h5py, numpy, matplotlib; from the repository root):
  PYTHONPATH=tools/belief_propagation python3 tools/docs/media/gbp_dff_video.py \
      --out build/docs-media/gbp_dff_raw.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import build_nyuv2_dff_set as dff
import focus_fixed as ff
import gbp_fixed as fx

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "build/gbp-vs-discrete/nyuv2_v2_96/test/nyu0195.npz"
BOARD = ROOT / "build/gbp-fast/board/gbp-fast-20261003/out/work/S8q"
BUNDLE_MANIFEST = ROOT / "build/gbp-cereals-export/nyu0195-focus/manifest.json"
FROZEN_HASHES = ROOT / "research/paper/gbp_fast_20261003/raw.sha256"
STACK_SHA = "a6541cb92cf561f44b5007ebd2fe718b8445593b7c9f6abad8b15e951e2d6a38"
PROBE_COLOURS = ("#1b9e77", "#d95f02", "#7570b3")
LANES = [(a, b) for a in (0, 1) for b in (0, 1)]       # lane 2a + b holds pixel (2y + a, 2x + b)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def board_stack() -> np.ndarray:
    """The 32 x 96 x 96 uint8 frames the runner sent: slice-major, 4 lane frames of 48 x 48 each."""
    path = BOARD / "focal_stack.raw"
    if sha256(path) != STACK_SHA:
        raise SystemExit("focal_stack.raw does not match the frozen hash")
    raw = np.fromfile(path, np.uint8).reshape(32, 4, 48, 48)
    stack = np.zeros((32, 96, 96), np.uint8)
    for l, (a, b) in enumerate(LANES):
        stack[:, a::2, b::2] = raw[:, l]
    return stack


def board_output() -> np.ndarray:
    """KV260 output (labels * 8 per byte), checked against the expected frames and the frozen hashes."""
    frozen = {}
    for line in FROZEN_HASHES.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        frozen[name] = h
    out = np.zeros((96, 96), np.int64)
    for l, (a, b) in enumerate(LANES):
        got = BOARD / f"output_lane{l}.raw"
        want = BOARD / f"expected_lane{l}.raw"
        if got.read_bytes() != want.read_bytes():
            raise SystemExit(f"board output lane {l} differs from the expected frame")
        if frozen.get(f"./out/work/S8q/output_lane{l}.raw") != sha256(got):
            raise SystemExit(f"board output lane {l} does not match research/paper/gbp_fast_20261003/raw.sha256")
        out[a::2, b::2] = np.fromfile(got, np.uint8).reshape(48, 48)
    return out


def rgb_renders(index: int):
    """The simulator's 192x192 RGB render at each focus plane (display only)."""
    import h5py

    manifest = json.loads((CASE.parent.parent / "manifest.json").read_text())
    p = manifest["contract"]
    poc = dff.load_poc()
    with h5py.File(ROOT / "build/external/nyuv2/nyu_depth_v2_labeled.mat", "r") as mat:
        rgb_u8 = np.transpose(mat["images"][index], (2, 1, 0))
        depth_m = np.transpose(mat["depths"][index], (1, 0))
    rgb = poc.centre_square(rgb_u8[dff.EVAL_CROP].astype(np.float32) / 255.0)
    depth, _ = poc.normalize_depth(poc.centre_square(depth_m[dff.EVAL_CROP]))
    rgb = poc.resize_rgb(rgb, p["render_size"])
    depth = poc.resize_scalar(depth, p["render_size"])
    return rgb, poc.create_focal_stack(rgb, depth, p["labels"], p["layers"], p["blur_scale"], p["mask_sigma"])


def running_focus(stack):
    """Sharpest plane so far after each slice (what PE memory holds), first maximum wins."""
    peak = np.full(stack.shape[1:], -1, np.int64)
    label = np.zeros(stack.shape[1:], np.int64)
    responses, labels, peaks = [], [], []
    for k, frame in enumerate(stack):
        r = ff.laplacian_numerator(frame.astype(np.int64))
        better = r > peak
        label = np.where(better, k, label)
        peak = np.maximum(peak, r)
        responses.append(r); labels.append(label.copy()); peaks.append(peak.copy())
    return np.array(responses), np.array(labels), np.array(peaks)


def pick_probes(label, truth, observed, peak):
    n = truth.shape[0]
    inner = np.zeros_like(observed); inner[8:n - 8, 8:n - 8] = True
    err = np.abs(label - truth)
    a = np.unravel_index(np.argmax(np.where(inner & observed & (err == 0), peak, -1)), peak.shape)
    weak = inner & ~observed & (peak > 0)
    target = np.quantile(peak[weak], 0.2)
    b = np.unravel_index(np.argmin(np.where(weak, np.abs(peak - target), np.inf)), peak.shape)
    wrong = inner & observed & (err >= 3)
    c = np.unravel_index(np.argmax(np.where(wrong, peak, -1)), peak.shape)
    return [("A  kept, correct", a), ("B  dropped: weak texture", b), ("C  kept, but wrong", c)]


class Video:
    def __init__(self, path: Path, width: int, height: int, fps: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
             f"{width}x{height}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "16",
             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, fig, repeat: int):
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].tobytes()
        for _ in range(repeat):
            self.proc.stdin.write(frame)
        self.frames += repeat

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise SystemExit("ffmpeg failed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--plane-seconds", type=float, default=0.5)
    args = ap.parse_args()

    case = np.load(CASE)
    index, truth = int(case["nyu_index"]), case["truth"].astype(np.int64)
    stack = board_stack()
    focus = ff.streaming_focus(stack, response_bits=10)
    manifest = json.loads(BUNDLE_MANIFEST.read_text())["focus_stage"]
    if focus.threshold != manifest["reference_threshold"] or int(focus.observed.sum()) != manifest["reference_observed"]:
        raise SystemExit("focus contract does not reproduce the bundle's threshold / kept count")
    responses, run_label, run_peak = running_focus(stack)
    label, peak, kept = focus.label.astype(np.int64), focus.peak, focus.observed
    if not (np.array_equal(run_label[-1], label) and np.array_equal(run_peak[-1], peak)):
        raise SystemExit("running focus disagrees with focus_fixed")

    (g8, g48, g96), mu96 = fx.run_pipeline(kept, label)
    board = board_output()
    if not np.array_equal((mu96 >> 1) & 0xFF, board):
        raise SystemExit("integer reference does not reproduce the board output")
    filled = board / 8.0
    level8 = fx.up(g8.belief()[3], 12) / fx.Q        # 8x8 nodes shown on the 96x96 grid
    level48 = fx.up(g48.belief()[3], 2) / fx.Q
    rgb, rgb_stack = rgb_renders(index)

    L, n = 32, 96
    err_raw = np.abs(label - truth)
    mae = lambda m: float(np.mean(np.abs(np.clip(np.rint(m), 0, L - 1) - truth)))  # noqa: E731
    stats = dict(case=str(CASE.relative_to(ROOT)), nyu_index=index, threshold=int(focus.threshold),
                 kept_count=int(kept.sum()), kept_fraction=float(kept.mean()),
                 raw_exact=float((err_raw == 0).mean()), raw_mae=float(err_raw.mean()),
                 kept_exact=float((err_raw[kept] == 0).mean()), kept_mae=float(err_raw[kept].mean()),
                 mae_level8=mae(level8), mae_level48=mae(level48), mae_board=mae(filled),
                 board_output=str(BOARD.relative_to(ROOT)), stack_sha256=STACK_SHA)
    probes = pick_probes(label, truth, kept, peak)

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.28, wspace=0.12, left=0.04, right=0.98, top=0.86, bottom=0.07)
    title = fig.text(0.04, 0.955, "", fontsize=20, fontweight="bold", va="center")
    subtitle = fig.text(0.04, 0.905, "", fontsize=13.5, color="#445", va="center")
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    tax = fig.add_subplot(gs[1, :2]); iax = fig.add_subplot(gs[1, 2])
    lab = dict(cmap="turbo", vmin=0, vmax=L - 1, interpolation="nearest")
    rvmax = float(np.quantile(responses, 0.995))
    scale = rgb_stack.shape[1] / n
    chapters = []

    def chapter(label_text):
        chapters.append({"t": round(video.frames / args.fps, 1), "label": label_text})

    def clear():
        for ax in axes + [iax]:
            ax.clear(); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)

    def marks(ax, s=1.0):
        for (name, (y, x)), col in zip(probes, PROBE_COLOURS):
            ax.add_patch(Circle(((x + .5) * s - .5, (y + .5) * s - .5), 3.2 * s, fill=False, ec=col, lw=2.2))
            ax.text((x + .5) * s + 4 * s, (y + .5) * s - 3 * s, name[0], color=col, fontsize=13, fontweight="bold",
                    bbox=dict(fc="white", ec="none", alpha=.75, pad=1))

    def traces(k, final):
        tax.clear()
        planes = np.arange(L)
        top = 0
        for (name, (y, x)), col in zip(probes, PROBE_COLOURS):
            t = responses[:, y, x]; top = max(top, t.max())
            upto = planes <= k
            tax.plot(planes[upto], t[upto], "-o", color=col, lw=2.2, ms=4,
                     label=f"{name}: peak at {int(label[y, x])}, truth {truth[y, x]}")
            if final:
                tax.plot([label[y, x]], [peak[y, x]], "*", color=col, ms=18, mec="white", mew=1)
                tax.axvline(truth[y, x], color=col, ls=":", lw=1.4)
        tax.axvline(k, color="#223", lw=1.2, alpha=.35 if final else .8)
        if final:
            tax.axhline(focus.threshold, color="#c0392b", lw=1.6, ls="--")
            tax.text(L - .6, focus.threshold, f"threshold {focus.threshold}: keeps the strongest quarter",
                     color="#c0392b", ha="right", va="bottom", fontsize=11.5)
        tax.set_xlim(-.5, L - .5); tax.set_ylim(0, top * 1.12)
        tax.set_xlabel("focus plane = depth label (0 near … 31 far)", fontsize=12)
        tax.set_ylabel("focus response", fontsize=12)
        tax.set_title("Focus response of each probe pixel at every plane" + ("  (dotted: true depth)" if final else ""),
                      fontsize=13, loc="left")
        tax.legend(loc="upper left", fontsize=11, frameon=False)
        tax.grid(alpha=.25)

    def depth_bar(ax, k):
        ax.imshow(np.arange(L)[None], extent=(0, L, 0, 1), aspect="auto", **lab)
        ax.axvline(k + .5, color="black", lw=3); ax.axvline(k + .5, color="white", lw=1.2)
        ax.set_xticks([0, 8, 16, 24, 31]); ax.set_yticks([]); ax.tick_params(labelsize=10)

    def info(lines):
        iax.axis("off")
        iax.text(0, 1, "\n".join(lines), va="top", fontsize=13, linespacing=1.6, family="DejaVu Sans")

    video = Video(args.out, 1600, 900, args.fps)
    hold = max(1, round(args.plane_seconds * args.fps))
    grey = np.full((n, n, 3), .86)
    sparse = plt.get_cmap("turbo")(label / (L - 1))[..., :3]
    sparse = np.where(kept[..., None], sparse, np.ones(3))

    # 1. intro
    chapter("The scene and its true depth")
    clear()
    title.set_text(f"Depth from focus, NYUv2 image {index}")
    subtitle.set_text("Simulated camera: 32 focus planes rendered from RGB and depth; Cereals receives each plane "
                      "as a 96×96 8-bit grey frame")
    axes[0].imshow(rgb); axes[0].set_title("Scene (all-in-focus RGB)", fontsize=13, loc="left")
    axes[1].imshow(truth, **lab); axes[1].set_title("True depth (32 labels)", fontsize=13, loc="left")
    axes[2].imshow(grey); axes[2].set_title("Sharpest plane so far (empty)", fontsize=13, loc="left")
    marks(axes[1])
    traces(-1, False)
    info(["How it works", "The camera sweeps its focus from near to far.",
          "A surface looks sharp at the plane of its depth.",
          "Every PE measures the sharpness of its pixels",
          "(a Laplacian from its NEWS neighbours) and keeps",
          "the sharpest plane seen so far in its memory."])
    video.write(fig, round(4 * args.fps))

    # 2. sweep
    chapter("Focus sweep: 32 planes stream through the array")
    for k in range(L):
        clear()
        title.set_text(f"Focus sweep: plane {k} of {L - 1}")
        subtitle.set_text("Each frame enters the array, is measured and is discarded; only the running "
                          "maximum stays in PE memory")
        axes[0].imshow(rgb_stack[k]); axes[0].set_title(f"Camera image focused at depth label {k}", fontsize=13, loc="left")
        marks(axes[0], scale)
        inset = axes[0].inset_axes([0.0, -0.09, 1.0, 0.05]); depth_bar(inset, k)
        axes[1].imshow(responses[k], cmap="magma", vmin=0, vmax=rvmax, interpolation="nearest")
        axes[1].set_title("Focus response |2I−W−E| + |2I−N−S|", fontsize=13, loc="left")
        marks(axes[1])
        run = plt.get_cmap("turbo")(run_label[k] / (L - 1))[..., :3]
        run = np.where((run_peak[k] > 0)[..., None], run, grey)
        axes[2].imshow(run, interpolation="nearest")
        axes[2].set_title("Sharpest plane so far (held in PE memory)", fontsize=13, loc="left")
        marks(axes[2])
        traces(k, False)
        info([f"Focused at label {k}", f"Pixels whose sharpest plane is now {k}: {int((run_label[k] == k).sum()):,}",
              "", "Colour in the right panel is the plane at which",
              "each pixel has been sharpest so far."])
        video.write(fig, hold)

    # 3. raw argmax against truth
    chapter("Raw depth from focus against the truth")
    clear()
    title.set_text("Raw depth from focus: the sharpest plane of every pixel")
    subtitle.set_text("Where the surface has texture the peak is sharp and right; on blank surfaces the response "
                      "is flat and the peak is noise")
    axes[0].imshow(label, **lab); axes[0].set_title("Sharpest plane (all pixels)", fontsize=13, loc="left"); marks(axes[0])
    axes[1].imshow(truth, **lab); axes[1].set_title("True depth", fontsize=13, loc="left"); marks(axes[1])
    axes[2].imshow(err_raw, cmap="magma", vmin=0, vmax=10, interpolation="nearest")
    axes[2].set_title("|sharpest plane − truth| (0 … 10+ labels)", fontsize=13, loc="left"); marks(axes[2])
    traces(L - 1, True)
    info(["All pixels", f"exact label: {stats['raw_exact']:.0%}", f"mean error: {stats['raw_mae']:.2f} labels", "",
          "The height of the peak says how far", "to trust it: B's response is almost flat."])
    video.write(fig, round(5 * args.fps))

    # 4. confidence cut, computed in the array
    chapter("Keep the strongest quarter (threshold found in the array)")
    clear()
    title.set_text("Keep only confident measurements: the strongest quarter of focus peaks")
    subtitle.set_text(f"The array finds the threshold itself: ten count-and-compare steps, each an array-wide sum "
                      f"broadcast back to every PE. t = {focus.threshold}")
    axes[0].imshow(peak, cmap="magma", vmin=0, vmax=rvmax, interpolation="nearest")
    axes[0].contour(kept.astype(float), levels=[.5], colors="#2ecc71", linewidths=.8)
    axes[0].set_title("Peak height (green outline: kept)", fontsize=13, loc="left"); marks(axes[0])
    axes[1].imshow(sparse, interpolation="nearest")
    axes[1].set_title(f"Sparse measurement: {stats['kept_count']:,} pixels ({stats['kept_fraction']:.0%})", fontsize=13, loc="left")
    marks(axes[1])
    kerr = np.where(kept, err_raw, np.nan)
    axes[2].imshow(np.ones((n, n, 3))); axes[2].imshow(kerr, cmap="magma", vmin=0, vmax=10, interpolation="nearest")
    axes[2].set_title("|measurement − truth| on kept pixels", fontsize=13, loc="left"); marks(axes[2])
    traces(L - 1, True)
    info(["Kept pixels", f"exact label: {stats['kept_exact']:.0%}", f"mean error: {stats['kept_mae']:.2f} labels", "",
          "Everything else, including the blank", "fridge door, has to be filled in."])
    video.write(fig, round(6 * args.fps))

    # 5. coarse-to-fine GBP
    levels = [
        ("8 × 8 patch grid, 20 iterations", "One node per patch of 6×6 PEs (12×12 pixels): all 36 PEs hold a copy; a neighbour's values "
         "arrive by one NEWS hop and a patch broadcast", level8, "integer reference"),
        ("48 × 48, 40 iterations", "One node per PE, warm-started from the patch grid; messages travel over NEWS",
         level48, "integer reference"),
        ("96 × 96, 5 iterations", "Four nodes per PE (a 2×2 block); inside the PE a neighbour is read directly, "
         "outside it comes over NEWS", filled, "KV260 output"),
    ]
    for i, (name, how, depth_map, source) in enumerate(levels):
        chapter(f"Gaussian belief propagation: {name.split(',')[0]}")
        clear()
        title.set_text(f"Filled in by Gaussian belief propagation: {name}")
        subtitle.set_text(how)
        axes[0].imshow(sparse, interpolation="nearest"); axes[0].set_title("Input: sparse depth from focus", fontsize=13, loc="left")
        axes[1].imshow(depth_map, **lab)
        axes[1].set_title(f"Mean depth after this level ({source})", fontsize=13, loc="left")
        axes[2].imshow(truth, **lab); axes[2].set_title("True depth", fontsize=13, loc="left")
        tax.clear(); tax.axis("off")
        tax.text(0, .8, f"Mean error at this level: {mae(depth_map):.2f} labels over all {n * n:,} pixels", fontsize=16)
        if i < 2:
            tax.text(0, .55, "Coarse levels come from the integer reference, which the array matches exactly "
                             "at every level in simulation.", fontsize=13.5, color="#445")
        else:
            tax.text(0, .55, "Read back from the KV260: byte-identical to the integer reference.", fontsize=13.5, color="#445")
            tax.text(0, .32, f"From {stats['kept_count']:,} measurements ({stats['kept_fraction']:.0%} of pixels, "
                             f"mean error {stats['kept_mae']:.2f} labels where measured).", fontsize=13.5, color="#445")
        info([])
        video.write(fig, round((4 if i < 2 else 7) * args.fps))

    video.close()
    stats.update(probes={name: [int(v) for v in p] for name, p in probes},
                 duration_s=video.frames / args.fps, chapters=chapters)
    args.out.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
