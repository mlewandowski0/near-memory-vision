#!/usr/bin/env python3
"""Build a small, reproducible fixed-point belief-propagation proof of concept.

The input bundled with the upstream depth-inpainting repository is an RGB/depth
pair.  This script uses the repository's layerwise focal-stack construction,
extracts a sparse depth-from-focus measurement with a modified Laplacian, and
then performs in-place red/black min-sum BP with float and fixed-point messages.

This is a functional/quantization experiment.  Python execution time is not an
accelerator performance estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d, distance_transform_edt, gaussian_filter


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_many(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def load_rgb_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    rgb = np.asarray(data["img"])
    depth = np.asarray(data["depth"])
    if rgb.ndim == 3 and rgb.shape[0] in (1, 3, 4):
        rgb = np.moveaxis(rgb, 0, -1)
    if depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    rgb = np.clip(rgb[..., :3].astype(np.float32), 0.0, 1.0)
    depth = depth.astype(np.float32)
    return rgb, depth


def load_blender_stack(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Path]]:
    frame_paths = sorted(path.glob("focus_*.png"))
    if not frame_paths:
        raise ValueError(f"no focus_*.png frames found in {path}")
    rgb_path = path / "all_focus.png"
    depth_path = path / "true_depth.png"
    if not rgb_path.exists() or not depth_path.exists():
        raise ValueError(f"{path} must contain all_focus.png and true_depth.png")
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
    frames = [np.asarray(Image.open(item).convert("RGB"), dtype=np.float32) / 255.0 for item in frame_paths]
    stack = np.stack(frames, axis=0)
    linear_path = path / "true_depth_linear.npy"
    if linear_path.exists():
        depth = np.clip(np.load(linear_path).astype(np.float32), 0.0, 1.0)
        depth_inputs = [depth_path, linear_path]
    else:
        depth_raw = np.asarray(Image.open(depth_path))
        maximum = float(np.iinfo(depth_raw.dtype).max) if np.issubdtype(depth_raw.dtype, np.integer) else 1.0
        depth = np.clip(depth_raw.astype(np.float32) / maximum, 0.0, 1.0)
        depth_inputs = [depth_path]
    return rgb, depth, stack, [rgb_path, *depth_inputs, *frame_paths]


def centre_square(array: np.ndarray) -> np.ndarray:
    height, width = array.shape[:2]
    side = min(height, width)
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    return array[y0 : y0 + side, x0 : x0 + side]


def normalize_depth(depth: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        raise ValueError("depth input contains no positive finite values")
    low, high = np.percentile(depth[valid], [1.0, 99.0])
    normalized = np.clip((depth - low) / max(high - low, 1e-6), 0.0, 1.0)
    return normalized.astype(np.float32), {
        "normalization_percentile_low": float(low),
        "normalization_percentile_high": float(high),
    }


def resize_rgb(image: np.ndarray, size: int) -> np.ndarray:
    source = Image.fromarray((np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB")
    return np.asarray(source.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def resize_scalar(image: np.ndarray, size: int) -> np.ndarray:
    source = Image.fromarray(image.astype(np.float32), "F")
    return np.asarray(source.resize((size, size), Image.Resampling.BOX), dtype=np.float32)


def create_focal_stack(
    rgb: np.ndarray,
    depth: np.ndarray,
    planes: int,
    layers: int,
    blur_scale: float,
    mask_sigma: float,
) -> np.ndarray:
    """CPU version of the released layerwise focal-stack generator."""
    layer_masks: list[np.ndarray] = []
    layer_images: list[np.ndarray] = []
    layer_centres: list[float] = []
    edges = np.linspace(0.0, 1.0, layers + 1)
    for index in range(layers):
        if index + 1 == layers:
            mask = (depth >= edges[index]) & (depth <= edges[index + 1])
        else:
            mask = (depth >= edges[index]) & (depth < edges[index + 1])
        smooth = gaussian_filter(mask.astype(np.float32), mask_sigma)
        smooth = np.clip(smooth, 0.0, 1.0)
        layer_masks.append(smooth)
        layer_images.append(rgb * smooth[..., None])
        layer_centres.append(float((edges[index] + edges[index + 1]) * 0.5))

    stack: list[np.ndarray] = []
    for focus in np.linspace(0.0, 1.0, planes):
        composite = np.zeros_like(rgb)
        occlusion = np.ones(depth.shape, dtype=np.float32)
        for index in reversed(range(layers)):
            sigma = blur_scale * abs(layer_centres[index] - float(focus))
            layer = layer_images[index]
            if sigma > 1e-6:
                layer = gaussian_filter(layer, sigma=(sigma, sigma, 0.0))
            composite += layer * occlusion[..., None]
            occlusion *= 1.0 - layer_masks[index]
        stack.append(np.clip(composite, 0.0, 1.0))
    return np.stack(stack, axis=0)


def modified_laplacian(frame: np.ndarray) -> np.ndarray:
    gray = np.tensordot(frame * 255.0, np.array([0.299, 0.587, 0.114]), axes=([-1], [0]))
    fx = convolve1d(gray, np.array([-1.0, 2.0, -1.0]), axis=1, mode="nearest")
    fy = convolve1d(gray, np.array([-1.0, 2.0, -1.0]), axis=0, mode="nearest")
    return np.clip((np.abs(fx) + np.abs(fy)) / 4.0, 0.0, 255.0)


def make_dff_observation(
    stack: np.ndarray, array_size: int, keep_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    traces = []
    for frame in stack:
        response = modified_laplacian(frame)
        response = resize_scalar(response, array_size)
        traces.append(response)
    trace = np.stack(traces, axis=0)
    amplitude = np.max(trace, axis=0)
    measurement = np.argmax(trace, axis=0).astype(np.int16)
    positive = amplitude[amplitude > 0]
    threshold = float(np.quantile(positive, 1.0 - keep_fraction)) if positive.size else math.inf
    valid = amplitude >= threshold
    return measurement, amplitude, valid, threshold


def incoming_messages(messages: np.ndarray) -> np.ndarray:
    """Return messages arriving from N/S/W/E neighbours."""
    incoming = np.zeros_like(messages)
    incoming[0, 1:, :, :] = messages[1, :-1, :, :]
    incoming[1, :-1, :, :] = messages[0, 1:, :, :]
    incoming[2, :, 1:, :] = messages[3, :, :-1, :]
    incoming[3, :, :-1, :] = messages[2, :, 1:, :]
    return incoming


def target_mask(direction: int, height: int, width: int) -> np.ndarray:
    valid = np.ones((height, width), dtype=bool)
    if direction == 0:
        valid[0, :] = False
    elif direction == 1:
        valid[-1, :] = False
    elif direction == 2:
        valid[:, 0] = False
    else:
        valid[:, -1] = False
    return valid


def transform_float(cavity: np.ndarray) -> np.ndarray:
    """Exact O(L) transform for the released truncated pairwise potential."""
    labels = cavity.shape[-1]
    inf = np.full(cavity.shape[:-1], np.inf, dtype=np.float32)
    left = np.empty_like(cavity)
    running = inf
    left[..., 0] = inf
    for label in range(1, labels):
        running = np.minimum(cavity[..., label - 1] + 0.2, running + 0.4)
        left[..., label] = running
    right = np.empty_like(cavity)
    running = inf
    right[..., -1] = inf
    for label in range(labels - 2, -1, -1):
        running = np.minimum(cavity[..., label + 1] + 0.2, running + 0.4)
        right[..., label] = running
    floor = np.min(cavity, axis=-1, keepdims=True) - math.log(0.02)
    return np.minimum(np.minimum(cavity, left), np.minimum(right, floor))


def transform_integer(
    cavity: np.ndarray, maximum: int, first_step: int, later_step: int, pairwise_cap: int
) -> np.ndarray:
    """Integer transform for the released truncated pairwise potential."""
    labels = cavity.shape[-1]
    large = np.full(cavity.shape[:-1], 1 << 28, dtype=np.int32)
    left = np.empty_like(cavity, dtype=np.int32)
    running = large
    left[..., 0] = large
    for label in range(1, labels):
        running = np.minimum(cavity[..., label - 1] + first_step, running + later_step)
        left[..., label] = running
    right = np.empty_like(cavity, dtype=np.int32)
    running = large
    right[..., -1] = large
    for label in range(labels - 2, -1, -1):
        running = np.minimum(cavity[..., label + 1] + first_step, running + later_step)
        right[..., label] = running
    floor = np.min(cavity, axis=-1, keepdims=True) + pairwise_cap
    result = np.minimum(np.minimum(cavity, left), np.minimum(right, floor))
    result -= np.min(result, axis=-1, keepdims=True)
    return np.clip(result, 0, maximum).astype(np.int32)


def unary_float(
    measurement: np.ndarray, amplitude: np.ndarray, valid: np.ndarray, labels: int
) -> np.ndarray:
    grid = np.arange(labels, dtype=np.float32)[None, None, :]
    confidence = np.sqrt(np.clip(amplitude, 0.0, 255.0) / 255.0)
    cost = 0.5 * confidence[..., None] * (measurement[..., None] - grid) ** 2
    cost[~valid, :] = 0.0
    return cost.astype(np.float32)


def run_bp_float(unary: np.ndarray, iterations: int) -> tuple[np.ndarray, np.ndarray, float]:
    height, width, _ = unary.shape
    messages = np.zeros((4,) + unary.shape, dtype=np.float32)
    yy, xx = np.indices((height, width))
    start = perf_counter()
    for _ in range(iterations):
        for parity in (0, 1):
            active = ((yy + xx) & 1) == parity
            incoming = incoming_messages(messages)
            total = unary + np.sum(incoming, axis=0)
            for direction in range(4):
                cavity = total - incoming[direction]
                update = transform_float(cavity)
                update -= np.min(update, axis=-1, keepdims=True)
                chosen = active & target_mask(direction, height, width)
                messages[direction, chosen, :] = update[chosen, :]
    elapsed = perf_counter() - start
    belief = unary + np.sum(incoming_messages(messages), axis=0)
    return np.argmin(belief, axis=-1).astype(np.uint8), messages, elapsed


def run_bp_fixed(
    unary: np.ndarray, bits: int, iterations: int
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    height, width, _ = unary.shape
    maximum = (1 << bits) - 1
    # Use the available range for the pairwise truncation energy.  Normalized
    # outgoing messages can never exceed this cap, so this assigns additional
    # bits to precision instead of unused dynamic range.
    energy_lsb = -math.log(0.02) / maximum
    first_step = max(1, int(round(0.2 / energy_lsb)))
    later_step = max(1, int(round(0.4 / energy_lsb)))
    pairwise_cap = maximum
    quantized_unary = np.clip(np.rint(unary / energy_lsb), 0, maximum).astype(np.int32)
    messages = np.zeros((4,) + unary.shape, dtype=np.int32)
    yy, xx = np.indices((height, width))
    saturated = 0
    values = 0
    start = perf_counter()
    for _ in range(iterations):
        for parity in (0, 1):
            active = ((yy + xx) & 1) == parity
            incoming = incoming_messages(messages)
            total = quantized_unary + np.sum(incoming, axis=0, dtype=np.int32)
            for direction in range(4):
                cavity = total - incoming[direction]
                update = transform_integer(
                    cavity, maximum, first_step, later_step, pairwise_cap
                )
                chosen = active & target_mask(direction, height, width)
                selected = update[chosen, :]
                saturated += int(np.count_nonzero(selected == maximum))
                values += int(selected.size)
                messages[direction, chosen, :] = selected
    elapsed = perf_counter() - start
    belief = quantized_unary + np.sum(incoming_messages(messages), axis=0, dtype=np.int32)
    estimate = np.argmin(belief, axis=-1).astype(np.uint8)
    stats = {
        "python_seconds": elapsed,
        "stored_message_at_pairwise_cap_fraction": float(saturated / max(values, 1)),
        "energy_lsb": energy_lsb,
        "pairwise_first_step_integer": first_step,
        "pairwise_later_step_integer": later_step,
        "pairwise_cap_integer": pairwise_cap,
        "message_state_planes": 4 * unary.shape[-1] * bits,
        "explicit_unary_planes": unary.shape[-1] * bits,
        "total_persistent_planes_with_explicit_unary": 5 * unary.shape[-1] * bits,
    }
    return estimate, messages, stats


def label_metrics(estimate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    difference = estimate.astype(np.int16) - reference.astype(np.int16)
    absolute = np.abs(difference)
    return {
        "exact_fraction": float(np.mean(absolute == 0)),
        "within_1_fraction": float(np.mean(absolute <= 1)),
        "mae_labels": float(np.mean(absolute)),
        "rmse_labels": float(np.sqrt(np.mean(difference.astype(np.float32) ** 2))),
        "max_abs_labels": int(np.max(absolute)),
    }


def colorize(labels: np.ndarray, invalid: np.ndarray | None = None) -> np.ndarray:
    normalized = np.clip(labels.astype(np.float32) / 31.0, 0.0, 1.0)
    rgba = plt.get_cmap("turbo")(normalized)
    rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    if invalid is not None:
        rgb[invalid] = 0
    return rgb


def write_png(path: Path, image: np.ndarray, scale: int = 8) -> None:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if scale != 1:
        height, width = image.shape[:2]
        image = np.asarray(
            Image.fromarray(image).resize((width * scale, height * scale), Image.Resampling.NEAREST)
        )
    imageio.imwrite(path, image)


def render_summary(
    path: Path,
    rgb: np.ndarray,
    stack: np.ndarray,
    truth: np.ndarray,
    measurement: np.ndarray,
    valid: np.ndarray,
    nearest_fill: np.ndarray,
    float_result: np.ndarray,
    fixed: dict[int, np.ndarray],
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.5), constrained_layout=True)
    panels: list[tuple[str, np.ndarray, str | None]] = [
        ("All-in-focus RGB input", rgb, None),
        ("Near-focus frame", stack[0], None),
        ("Middle-focus frame", stack[len(stack) // 2], None),
        ("Far-focus frame", stack[-1], None),
        ("Ground-truth depth label", truth, "turbo"),
        (f"Sparse DFF input ({100*np.mean(valid):.1f}% pixels)", np.ma.masked_where(~valid, measurement), "turbo"),
        ("Nearest-observation fill", nearest_fill, "turbo"),
        ("Float red/black BP", float_result, "turbo"),
        ("4-bit BP", fixed[4], "turbo"),
        ("5-bit BP", fixed[5], "turbo"),
        ("6-bit BP", fixed[6], "turbo"),
        ("5-bit vs float error", np.abs(fixed[5].astype(int) - float_result.astype(int)), "magma"),
    ]
    for axis, (title, image, cmap) in zip(axes.flat, panels):
        if cmap is None:
            axis.imshow(image)
        else:
            vmax = 31 if cmap == "turbo" else max(1, int(np.max(image)))
            axis.imshow(image, cmap=cmap, vmin=0, vmax=vmax)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    fig.suptitle("Depth-from-focus inpainting: float and fixed-point BP proof of concept", fontsize=15)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_gallery(path: Path, metrics: dict) -> None:
    rows = []
    for bits in (4, 5, 6):
        item = metrics["fixed_point"][str(bits)]
        rows.append(
            "<tr>"
            f"<td>{bits}</td>"
            f"<td>{item['state']['total_persistent_planes_with_explicit_unary']}</td>"
            f"<td>{100*item['versus_float']['exact_fraction']:.1f}%</td>"
            f"<td>{item['versus_float']['mae_labels']:.3f}</td>"
            f"<td>{item['versus_truth']['mae_labels']:.3f}</td>"
            f"<td>{100*item['state']['stored_message_at_pairwise_cap_fraction']:.2f}%</td>"
            "</tr>"
        )
    cards = [
        ("Input", "rgb_input.png"),
        ("Focal stack", "focal_stack.mp4"),
        ("Sparse DFF measurement", "sparse_dff.png"),
        ("Ground truth", "truth.png"),
        ("Nearest-observation fill", "nearest_fill.png"),
        ("Float BP", "bp_float.png"),
        ("Float BP absolute error", "float_error.png"),
        ("4-bit BP", "bp_q4.png"),
        ("5-bit BP", "bp_q5.png"),
        ("6-bit BP", "bp_q6.png"),
        ("5-bit vs float error", "q5_vs_float_error.png"),
    ]
    media = []
    for title, filename in cards:
        if filename.endswith(".mp4"):
            body = f'<video controls loop muted preload="metadata" src="{filename}"></video>'
        else:
            body = f'<img src="{filename}" alt="{html.escape(title)}">'
        media.append(f'<article><h2>{html.escape(title)}</h2>{body}</article>')
    source_phrase = (
        "A Blender-rendered 32-plane focal stack"
        if metrics["input"]["kind"] == "blender_focal_stack"
        else "A released RGB-D input converted to a 32-plane focal stack"
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fixed-point BP proof of concept</title>
<style>
body{{margin:0;background:#10131a;color:#e9edf5;font:16px system-ui,sans-serif}}main{{max-width:1300px;margin:auto;padding:28px}}
h1{{margin-bottom:8px}}p{{color:#bac4d6;line-height:1.55}}.hero img{{width:100%;border-radius:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px}}article{{background:#181d27;padding:14px;border-radius:12px}}
article img,article video{{width:100%;image-rendering:pixelated;background:#000;border-radius:8px}}h2{{font-size:1rem}}table{{border-collapse:collapse;width:100%;margin:20px 0}}
th,td{{padding:9px;border-bottom:1px solid #323a4a;text-align:right}}th:first-child,td:first-child{{text-align:left}}code{{color:#8bd5ff}}
</style></head><body><main>
<h1>Fixed-point belief propagation proof of concept</h1>
<p>{source_phrase} supplies the input. Modified-Laplacian focus responses retain the strongest {100*metrics['input']['valid_fraction']:.1f}% of pixels; red/black min-sum BP fills the rest. The Python runtimes are diagnostic only.</p>
<section class="hero"><img src="summary.png" alt="Summary of input, depth and BP results"></section>
<h2>Quantization sweep</h2><table><thead><tr><th>Message bits</th><th>Persistent planes*</th><th>Exact vs float</th><th>MAE vs float</th><th>MAE vs truth</th><th>Values at pairwise cap</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>* Four directional message vectors plus an explicitly stored 32-label unary vector. Temporary arithmetic storage is not included.</p>
<section class="grid">{''.join(media)}</section>
</main></body></html>"""
    path.write_text(document)


def write_mp4(path: Path, frames: list[np.ndarray], fps: int) -> None:
    height, width = frames[0].shape[:2]
    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(path),
    ]
    payload = b"".join(np.ascontiguousarray(frame).tobytes() for frame in frames)
    subprocess.run(command, input=payload, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="released RGB/depth .npz input")
    source.add_argument("--stack-dir", type=Path, help="Blender all_focus/depth/focus-frame directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--array-size", type=int, default=48)
    parser.add_argument("--render-size", type=int, default=96)
    parser.add_argument("--labels", type=int, default=32)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--blur-scale", type=float, default=18.0)
    parser.add_argument("--mask-sigma", type=float, default=2.0)
    parser.add_argument("--keep-fraction", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.labels != 32:
        raise ValueError("the present fixed pairwise transform is frozen to 32 labels")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stack_dir is not None:
        rgb, depth, stack, source_paths = load_blender_stack(args.stack_dir)
        if len(stack) != args.labels:
            raise ValueError(f"expected {args.labels} focal frames, found {len(stack)}")
        rgb_source, depth_source = rgb, depth
        normalization = {"depth_mapping": "Blender camera-distance map supplied in true_depth.png"}
        stack_seconds = 0.0
        input_name = str(args.stack_dir)
        input_hash = sha256_many(source_paths)
        input_kind = "blender_focal_stack"
    else:
        rgb_source, depth_source = load_rgb_depth(args.input)
        rgb_source = centre_square(rgb_source)
        depth_source = centre_square(depth_source)
        depth_source, normalization = normalize_depth(depth_source)
        rgb = resize_rgb(rgb_source, args.render_size)
        depth = resize_scalar(depth_source, args.render_size)
        start = perf_counter()
        stack = create_focal_stack(
            rgb, depth, args.labels, args.layers, args.blur_scale, args.mask_sigma
        )
        stack_seconds = perf_counter() - start
        input_name = str(args.input)
        input_hash = sha256(args.input)
        input_kind = "released_rgbd_with_generated_focal_stack"
    measurement, amplitude, valid, threshold = make_dff_observation(
        stack, args.array_size, args.keep_fraction
    )
    depth_array = resize_scalar(depth, args.array_size)
    truth = np.clip(np.rint(depth_array * (args.labels - 1)), 0, args.labels - 1).astype(np.uint8)
    unary = unary_float(measurement, amplitude, valid, args.labels)
    _, nearest_indices = distance_transform_edt(~valid, return_indices=True)
    nearest_fill = measurement[tuple(nearest_indices)].astype(np.uint8)

    float_result, _, float_seconds = run_bp_float(unary, args.iterations)
    fixed_results: dict[int, np.ndarray] = {}
    fixed_metrics: dict[str, dict] = {}
    for bits in (4, 5, 6):
        estimate, _, state = run_bp_fixed(unary, bits, args.iterations)
        fixed_results[bits] = estimate
        fixed_metrics[str(bits)] = {
            "state": state,
            "versus_float": label_metrics(estimate, float_result),
            "versus_truth": label_metrics(estimate, truth),
        }

    observed_truth = label_metrics(measurement[valid], truth[valid])
    metrics = {
        "contract": {
            "array_shape": [args.array_size, args.array_size],
            "labels": args.labels,
            "iterations": args.iterations,
            "schedule": "in_place_red_black_four_neighbour_min_sum",
            "pairwise": "released truncated linear/quadratic potential, alpha=0.2, delta=1, floor=0.02",
            "fixed_energy_scaling": "q-bit range spans the released -log(0.02) pairwise cap",
            "fixed_arithmetic": "wide cavity accumulation; stored unary/messages saturated to q bits",
            "evidence": "functional Python simulation; no FPGA timing",
        },
        "input": {
            "kind": input_kind,
            "path": input_name,
            "sha256": input_hash,
            "source_shape": list(rgb_source.shape[:2]),
            "render_shape": list(rgb.shape[:2]),
            "focal_planes": args.labels,
            "layer_count": args.layers,
            "blur_scale": args.blur_scale,
            "mask_sigma": args.mask_sigma,
            "focus_threshold": threshold,
            "valid_fraction": float(np.mean(valid)),
            **normalization,
        },
        "raw_sparse_dff_versus_truth_on_observed_pixels": observed_truth,
        "nearest_observation_fill_versus_truth": label_metrics(nearest_fill, truth),
        "float_bp": {
            "python_seconds": float_seconds,
            "versus_truth": label_metrics(float_result, truth),
            "versus_truth_on_observed_pixels": label_metrics(float_result[valid], truth[valid]),
            "versus_truth_on_missing_pixels": label_metrics(float_result[~valid], truth[~valid]),
        },
        "fixed_point": fixed_metrics,
        "generation_python_seconds": stack_seconds,
    }

    np.savez_compressed(
        args.out / "poc_arrays.npz",
        rgb=rgb,
        depth=depth_array,
        focal_stack=stack,
        focus_measurement=measurement,
        focus_amplitude=amplitude,
        focus_valid=valid,
        truth=truth,
        nearest_fill=nearest_fill,
        bp_float=float_result,
        bp_q4=fixed_results[4],
        bp_q5=fixed_results[5],
        bp_q6=fixed_results[6],
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    write_png(args.out / "rgb_input.png", (rgb * 255.0).astype(np.uint8), scale=4)
    write_png(args.out / "truth.png", colorize(truth))
    write_png(args.out / "sparse_dff.png", colorize(measurement, ~valid))
    write_png(args.out / "nearest_fill.png", colorize(nearest_fill))
    write_png(args.out / "bp_float.png", colorize(float_result))
    float_error = np.abs(float_result.astype(np.int16) - truth.astype(np.int16))
    float_error_rgb = (plt.get_cmap("magma")(float_error / max(1, int(float_error.max())))[..., :3] * 255).astype(np.uint8)
    write_png(args.out / "float_error.png", float_error_rgb)
    for bits in (4, 5, 6):
        write_png(args.out / f"bp_q{bits}.png", colorize(fixed_results[bits]))
    q5_error = np.abs(fixed_results[5].astype(np.int16) - float_result.astype(np.int16))
    error_rgb = (plt.get_cmap("magma")(q5_error / max(1, int(q5_error.max())))[..., :3] * 255).astype(np.uint8)
    write_png(args.out / "q5_vs_float_error.png", error_rgb)
    render_summary(
        args.out / "summary.png", rgb, stack, truth, measurement, valid, nearest_fill,
        float_result, fixed_results,
    )
    frames = [(np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8) for frame in stack]
    write_mp4(args.out / "focal_stack.mp4", frames, fps=6)
    write_gallery(args.out / "index.html", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
