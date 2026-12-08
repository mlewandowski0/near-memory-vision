#!/usr/bin/env python3
"""WP1 resolution audit and predeclared two-format tune accuracy gate.

The gate reference is float grayscale at sensor resolution, zero-filled edges,
legacy positive-only percentile and the fixed 20/40/5 float GBP schedule.
This separates the optical-resolution change from finite sensor/arithmetic
precision. The nearest-border variant is also reported, never used to choose
a more favourable gate. Candidates, in order: 8-bit (numerator >> 2), then
exact 10-bit response on uint8 sensor frames. No test selection is allowed.
Optical caches and generated results live under build/. This is numerical
evidence only, not a fabric kernel or performance measurement.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import h5py
import numpy as np

import build_nyuv2_dff_set as dff
import focus_fixed as focus
import gbp_fixed as fx
import gbp_grid_models as gm

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = {
    "version": 1, "input": "32 x 96 x 96 grayscale uint8; round-to-nearest-even, clipped 0..255",
    "optics": "unchanged 192x192 RGB render, luminance then BOX average to 96x96 before Laplacian",
    "border": "zero", "window": "none", "tie": "first maximum",
    "endpoint_neighbour": 0, "threshold": "largest t with count(peak >= t) >= ceil(N/4); also require peak>0",
    "iterations": [20, 40, 5], "smoothness": 0.03, "candidate_response_bits": [8, 10],
    "gate_reference": "sensor_float_zero", "gate_limit_labels": 0.05,
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile_mask(peak):
    positive = peak[peak > 0]
    threshold = np.quantile(positive, .75) if positive.size else np.inf
    return peak >= threshold


def float_observation(stack, border):
    trace = np.stack([focus.laplacian_numerator(f.astype(np.float64), border=border) for f in stack])
    return trace.argmax(axis=0), percentile_mask(trace.max(axis=0))


def score_float(z, obs, truth):
    lam = obs.astype(float)
    out, _ = gm.multires_solve(lam*z, lam, gm.Model(.03, 0), [8,48,96], [20,40], (5,))
    return gm.mae_against(out[5], truth)[0]


def score_integer(z, obs, truth):
    _, mu = fx.run_pipeline(obs, z)
    return gm.mae_against(mu / fx.Q, truth)[0]


def optical_case(case_path, nyu, manifest, cache_dir):
    poc = dff.load_poc()
    params = manifest["contract"]
    case_hash = digest(case_path)
    contract_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    generator_hash = digest(ROOT / "tools/belief_propagation/run_fixed_point_poc.py")
    with np.load(case_path) as c:
        index = int(c["nyu_index"])
        truth, legacy_z, legacy_obs = c["truth"].copy(), c["focus_measurement"].copy(), c["focus_valid"].copy()
    cache = Path(cache_dir) / f"nyu{index:04d}.npz"
    key = ":".join((case_hash, contract_hash, generator_hash, "sensor-optics-v1"))
    if cache.exists():
        with np.load(cache) as c:
            if str(c["cache_key"]) != key:
                raise ValueError(f"stale optical cache: {cache}; use a new --out directory")
            sensor_float = c["sensor_float"].copy()
    else:
        with h5py.File(Path(nyu) / "nyu_depth_v2_labeled.mat", "r") as mat:
            rgb_u8 = np.transpose(mat["images"][index], (2,1,0))
            depth_m = np.transpose(mat["depths"][index], (1,0))
        rgb = poc.centre_square(rgb_u8[dff.EVAL_CROP].astype(np.float32) / 255)
        depth, _ = poc.normalize_depth(poc.centre_square(depth_m[dff.EVAL_CROP]))
        rgb = poc.resize_rgb(rgb, params["render_size"])
        depth = poc.resize_scalar(depth, params["render_size"])
        stack = poc.create_focal_stack(rgb, depth, params["labels"], params["layers"], params["blur_scale"], params["mask_sigma"])
        z, _, obs, _ = poc.make_dff_observation(stack, params["array_size"], params["keep_fraction"])
        if not np.array_equal(z, legacy_z) or not np.array_equal(obs, legacy_obs):
            raise ValueError(f"{case_path}: regenerated observations differ from frozen dataset")
        sensor_float = np.stack([poc.resize_scalar(np.tensordot(f*255., [0.299,0.587,0.114], axes=([-1],[0])),96) for f in stack])
        np.savez_compressed(cache, sensor_float=sensor_float, cache_key=key)
    sensor_u8 = np.clip(np.rint(sensor_float), 0, 255).astype(np.uint8)
    return index, truth, legacy_z, legacy_obs, sensor_float, sensor_u8, case_hash


def evaluate(job):
    case_path, nyu, manifest, cache, selected_bits = job
    index, truth, old_z, old_obs, sf, su8, case_hash = optical_case(case_path, nyu, manifest, cache)
    scores = {"legacy_render_float": score_float(old_z, old_obs, truth)}
    obs_stats = {}
    for name, stack, border in (("sensor_float_nearest",sf,"nearest"), ("sensor_float_zero",sf,"zero"),
                                ("sensor_u8_float_zero",su8,"zero")):
        z, obs = float_observation(stack, border)
        scores[name] = score_float(z, obs, truth)
        obs_stats[name] = {"observed_fraction":float(obs.mean()), "raw_mae":float(np.abs(z-truth).mean())}
    for bits in selected_bits:
        r = focus.streaming_focus(su8, bits)
        scores[f"integer_{bits}"] = score_integer(r.label, r.observed, truth)
        legacy_mask = percentile_mask(r.peak)
        scores[f"integer_{bits}_percentile"] = score_integer(r.label, legacy_mask, truth)
        obs_stats[f"integer_{bits}"] = {"observed_fraction":float(r.observed.mean()), "threshold":r.threshold,
            "mask_changed_pixels":int(np.count_nonzero(r.observed != legacy_mask)),
            "raw_mae":float(np.abs(r.label.astype(int)-truth).mean())}
    return {"nyu_index":index,"case_sha256":case_hash,"mae":scores,"observations":obs_stats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("build/gbp-vs-discrete/nyuv2_v2_96"))
    p.add_argument("--nyu",type=Path,default=Path("build/external/nyuv2"))
    p.add_argument("--out",type=Path,default=Path("build/gbp-paper/wp1-focus"))
    p.add_argument("--split",choices=("tune","test"),default="tune")
    p.add_argument("--frozen-tune",type=Path,help="required for test; must be a complete passing tune gate")
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--limit",type=int,help="smoke check only; cannot pass the gate")
    args = p.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    if manifest["contract"]["array_size"] != 96 or manifest["contract"]["labels"] != 32:
        p.error("requires the frozen 96x96, 32-plane set")
    if digest(args.nyu / "nyu_depth_v2_labeled.mat") != manifest["source"]["labeled_mat_sha256"]:
        p.error("NYUv2 source hash differs from the frozen manifest")
    if digest(args.nyu / "splits.mat") != manifest["source"]["splits_sha256"]:
        p.error("NYUv2 split hash differs from the frozen manifest")
    bits = [8,10]
    if args.split == "test":
        if args.frozen_tune is None:
            p.error("test requires --frozen-tune; never select on test")
        frozen = json.loads(args.frozen_tune.read_text())
        if frozen["split"] != "tune" or not frozen["gate"]["passed"] or frozen["contract"] != CONTRACT:
            p.error("complete passing tune gate with identical contract required")
        bits = [frozen["gate"]["selected_response_bits"]]
    paths = sorted((args.data/args.split).glob("*.npz"))
    expected = manifest["splits"][args.split]["nyu_indices_zero_based"]
    if [int(x.stem[3:]) for x in paths] != expected or (args.split == "tune" and (len(paths) != 100 or manifest["tune_seed"] != 20260927)):
        p.error("dataset files do not match the frozen split")
    if args.limit:
        paths = paths[:args.limit]
    args.out.mkdir(parents=True,exist_ok=True)
    cache = args.out / "optical_cache"
    cache.mkdir(exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(str(f),str(args.nyu),manifest,str(cache),bits) for f in paths]
        for row in pool.map(evaluate,jobs):
            rows.append(row)
            print(f"{args.split} {len(rows)}/{len(paths)} nyu{row['nyu_index']:04d}: {row['mae']}",flush=True)
    means = {key:float(np.mean([r["mae"][key] for r in rows])) for key in rows[0]["mae"]}
    deltas = {str(b):means[f"integer_{b}"]-means[CONTRACT["gate_reference"]] for b in bits}
    complete = args.limit is None
    selected = next((b for b in bits if deltas[str(b)] <= .05),None)
    sources = ["audit_focus_resolution.py","focus_fixed.py","gbp_fixed.py","gbp_grid_models.py","run_fixed_point_poc.py","build_nyuv2_dff_set.py"]
    result = {"contract":CONTRACT,"split":args.split,"count":len(rows),"mean_mae":means,
        "gate":{"eligible":complete and args.split=="tune","passed":complete and selected is not None,
                "selected_response_bits":selected if complete else None,"delta_labels":deltas},
        "kind":"functional-sim","commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "source_sha256":{s:digest(Path(__file__).parent/s) for s in sources},
        "command":shlex.join([sys.executable,*sys.argv]),"date":datetime.now(timezone.utc).isoformat(),
        "dataset_manifest_sha256":digest(args.data/"manifest.json"),
        "frozen_tune_sha256":digest(args.frozen_tune) if args.frozen_tune else None,"cases":rows}
    out = args.out / (args.split + ("_smoke" if args.limit else "") + ".json")
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"out":str(out),"mean_mae":means,"gate":result["gate"]},indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
