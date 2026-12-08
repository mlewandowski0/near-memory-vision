#!/usr/bin/env python3
"""Build a sparse depth-from-focus evaluation set from the official NYUv2 labeled release.

Every image follows the frozen proof-of-concept contract in
``run_fixed_point_poc.py``: centre square, per-image 1-99 percentile depth
normalization, 96 x 96 render, released layerwise 32-plane focal stack,
modified-Laplacian focus measure at the 48 x 48 array size and the strongest
25% of responses retained. Only the source differs: the NYUv2 labeled
``.mat`` with the standard evaluation crop removing the white border.

Splits: all 654 official test images, and a fixed random subset of the
official training images for parameter tuning. No parameter may be tuned on
the test split.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVAL_CROP = (slice(45, 471), slice(41, 601))  # rows, columns of the 480 x 640 frame


def load_poc():
    spec = importlib.util.spec_from_file_location("bp_poc", HERE / "run_fixed_point_poc.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def process(job):
    index, rgb_u8, depth_m, out, params = job
    poc = load_poc()
    rgb = poc.centre_square(rgb_u8[EVAL_CROP].astype(np.float32) / 255.0)
    depth, normalization = poc.normalize_depth(poc.centre_square(depth_m[EVAL_CROP]))
    rgb = poc.resize_rgb(rgb, params["render_size"])
    depth = poc.resize_scalar(depth, params["render_size"])
    stack = poc.create_focal_stack(rgb, depth, params["labels"], params["layers"],
                                   params["blur_scale"], params["mask_sigma"])
    measurement, amplitude, valid, threshold = poc.make_dff_observation(
        stack, params["array_size"], params["keep_fraction"])
    depth_array = poc.resize_scalar(depth, params["array_size"])
    truth = np.clip(np.rint(depth_array * (params["labels"] - 1)), 0, params["labels"] - 1).astype(np.uint8)
    # Sub-label features from the same focus traces make_dff_observation uses: a parabola
    # through the peak and its two neighbours gives a continuous focus position and curvature.
    trace = np.stack([poc.resize_scalar(poc.modified_laplacian(f), params["array_size"]) for f in stack]).astype(np.float64)
    k = np.clip(measurement.astype(np.int64), 1, params["labels"] - 2)
    left, centre, right = (np.take_along_axis(trace, (k + o)[None], 0)[0] for o in (-1, 0, 1))
    curvature = np.maximum(2.0 * centre - left - right, 1e-9)
    offset = np.clip(0.5 * (right - left) / curvature, -0.5, 0.5)
    interior = (measurement > 0) & (measurement < params["labels"] - 1)
    subpixel = np.where(interior, measurement + offset, measurement).astype(np.float32)
    np.savez_compressed(
        out, rgb=rgb, depth=depth_array, focus_measurement=measurement, focus_amplitude=amplitude,
        focus_valid=valid, truth=truth, nyu_index=index, depth_continuous_label=depth_array * (params["labels"] - 1),
        focus_subpixel=subpixel, focus_curvature=np.where(interior, curvature, 0.0).astype(np.float32),
        **{k: v for k, v in normalization.items()})
    return index, float(valid.mean()), float(np.mean((measurement == truth)[valid]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nyu", type=Path, default=Path("build/external/nyuv2"))
    parser.add_argument("--out", type=Path, default=Path("build/gbp-vs-discrete/nyuv2"))
    parser.add_argument("--tune-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--array-size", type=int, default=48)
    parser.add_argument("--render-size", type=int, default=None, help="default: 2 x array size")
    parser.add_argument("--test-count", type=int, default=None, help="optional prefix of the sorted test split")
    args = parser.parse_args()

    import h5py
    import scipy.io

    render = args.render_size or 2 * args.array_size
    # Blur and mask widths are in render pixels; scale them so the optics match the 96-pixel contract.
    params = dict(array_size=args.array_size, render_size=render, labels=32, layers=32,
                  blur_scale=18.0 * render / 96, mask_sigma=2.0 * render / 96, keep_fraction=0.25)
    splits = scipy.io.loadmat(args.nyu / "splits.mat")
    test = sorted(int(i) - 1 for i in splits["testNdxs"].ravel())
    train = sorted(int(i) - 1 for i in splits["trainNdxs"].ravel())
    tune = sorted(np.random.default_rng(args.seed).choice(train, args.tune_count, replace=False).tolist())
    if args.test_count:
        test = test[: args.test_count]

    mat = h5py.File(args.nyu / "nyu_depth_v2_labeled.mat", "r")
    summary = {}
    for split, indices in (("tune", tune), ("test", test)):
        folder = args.out / split
        folder.mkdir(parents=True, exist_ok=True)
        jobs = []
        for index in indices:
            rgb = np.transpose(mat["images"][index], (2, 1, 0))  # stored as (3, W, H)
            depth = np.transpose(mat["depths"][index], (1, 0))
            jobs.append((index, rgb, depth, folder / f"nyu{index:04d}.npz", params))
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(process, jobs))
        summary[split] = {
            "count": len(rows),
            "nyu_indices_zero_based": [r[0] for r in rows],
            "mean_observed_fraction": float(np.mean([r[1] for r in rows])),
            "mean_observed_exact_label_fraction": float(np.mean([r[2] for r in rows])),
        }
        print(f"{split}: {len(rows)} images, observed-pixel DFF exact label {summary[split]['mean_observed_exact_label_fraction']:.1%}")

    manifest = {
        "source": {
            "labeled_mat": "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
            "labeled_mat_sha256": sha256(args.nyu / "nyu_depth_v2_labeled.mat"),
            "splits_sha256": sha256(args.nyu / "splits.mat"),
            "evaluation_crop_rows_cols": [[45, 471], [41, 601]],
        },
        "contract": {**params, "pipeline": "run_fixed_point_poc.py functions, unchanged"},
        "tune_seed": args.seed,
        "splits": summary,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
