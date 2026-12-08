#!/usr/bin/env python3
"""Endpoint error of lkpyr's flow fields against the drone simulator's ground truth.

The truth is the forward flow (frame t -> t + 1) of software/common/data/flow_stats.py (the same projection: unproject
frame t's depth, move the vehicle's pixels with it, project with frame t + 1's view), as a per-pixel vector
field. lkpyr returns one vector per PE, i.e. per 3 x 3-pixel block: u = Fu / 128 - 16 px (x), v = Fv / 128 - 16
px (y). Each block is compared with the mean truth vector of its valid pixels (seg >= 0); blocks without a
valid pixel are skipped. Stream unit u is the pair (u, u + 1).

    python software/pyrlk/reference/accuracy.py <out_dir> <drone_truth.npz> [--json out.json]

<out_dir> holds out_NNNNN.u8 (../cereals/main_iob.cpp file mode, stream). Reported: EPE median / p95 / mean
over all blocks of all units, the median over units of the per-unit median and p95, the same within the
shake window (0.6 s <= t < 0.75 s) and outside it, with the two pairs that cross the shake window's edges
excluded (their step does not scale with N; software/common/data/DRONE.md), plus the truth magnitude (= the EPE of a
zero field) as context.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def truth_flow(z, t):
    """Per-pixel forward flow (dy, dx) of pair (t, t+1) in pixels, and the valid mask."""
    V = z["views"].reshape(-1, 4, 4).transpose(0, 2, 1)
    P = z["proj"].reshape(4, 4).T
    Pinv = np.linalg.inv(P)
    depth, seg, car_pos = z["depth"], z["seg"], z["car_pos"]
    car_id, n = int(z["car_id"]), int(z["n"])
    yy, xx = np.mgrid[0:n, 0:n]
    cx = (xx + 0.5) / n * 2 - 1; cy = 1 - (yy + 0.5) / n * 2
    valid = seg[t] >= 0
    clip = np.stack([cx, cy, 2 * depth[t].astype(np.float64) - 1, np.ones_like(cx, dtype=np.float64)], -1)[valid]
    eye = clip @ Pinv.T; eye /= eye[:, 3:]
    world = eye @ np.linalg.inv(V[t]).T
    car = seg[t][valid] == car_id
    world[car, :3] += car_pos[t + 1] - car_pos[t]
    c = world @ (P @ V[t + 1]).T; c /= c[:, 3:]
    y1 = (1 - c[:, 1]) / 2 * n - 0.5; x1 = (c[:, 0] + 1) / 2 * n - 0.5
    dy = np.zeros((n, n)); dx = np.zeros((n, n))
    dy[valid] = y1 - yy[valid]; dx[valid] = x1 - xx[valid]
    return dy, dx, valid


def block_mean(a, valid, r=3):
    n = a.shape[0]; m = n // r
    s = np.where(valid, a, 0).reshape(m, r, m, r).sum(axis=(1, 3))
    c = valid.reshape(m, r, m, r).sum(axis=(1, 3))
    return s / np.maximum(c, 1), c > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir"); ap.add_argument("truth"); ap.add_argument("--json")
    a = ap.parse_args()
    z = np.load(a.truth)
    n, fps = int(z["n"]), float(z["fps"])
    m = n // 3
    files = sorted(Path(a.out_dir).glob("out_*.u8"))
    units = len(files)
    shake = [(u / fps >= 0.6) and (u / fps < 0.75) for u in range(units)]
    # the two pairs that cross the shake window's edges: t -> t+1 with exactly one of them inside
    inside = lambda t: 0.6 <= t / fps < 0.75
    edge = [inside(u) != inside(u + 1) for u in range(units)]
    per_unit, pooled = [], {"all": [], "shake": [], "no_shake": []}
    zero = {"all": [], "shake": [], "no_shake": []}
    for u in range(units):
        f = np.fromfile(files[u], "<u2").reshape(m, m, 2).astype(np.float64)
        eu = f[..., 0] / 128 - 16; ev = f[..., 1] / 128 - 16
        dy, dx, valid = truth_flow(z, u)
        ty, ok = block_mean(dy, valid); tx, _ = block_mean(dx, valid)
        epe = np.hypot(eu - tx, ev - ty)[ok]
        mag = np.hypot(tx, ty)[ok]
        per_unit.append((u, float(np.median(epe)), float(np.percentile(epe, 95)), float(epe.mean()),
                         float(np.median(mag)), shake[u], edge[u]))
        if edge[u]:
            continue
        for k in ("all", "shake" if shake[u] else "no_shake"):
            pooled[k].append(epe); zero[k].append(mag)

    def summ(key):
        e = np.concatenate(pooled[key]); zr = np.concatenate(zero[key])
        rows = [p for p in per_unit if not p[6] and (key == "all" or p[5] == (key == "shake"))]
        return {"units": len(rows), "blocks": int(e.size),
                "epe_median": float(np.median(e)), "epe_p95": float(np.percentile(e, 95)), "epe_mean": float(e.mean()),
                "unit_median_of_median": float(np.median([r[1] for r in rows])),
                "unit_median_of_p95": float(np.median([r[2] for r in rows])),
                "truth_median": float(np.median(zr)), "truth_p95": float(np.percentile(zr, 95)),
                "zero_flow_epe_mean": float(zr.mean())}
    res = {"n": n, "fps": fps, "units": units, "edge_pairs_excluded": [u for u in range(units) if edge[u]],
           **{k: summ(k) for k in ("all", "no_shake", "shake")}}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
        np.savetxt(Path(a.json).with_suffix(".csv"), np.array([p[:5] for p in per_unit]), delimiter=",", fmt="%.6f",
                   header="unit,epe_median_px,epe_p95_px,epe_mean_px,truth_median_px")


if __name__ == "__main__":
    main()
