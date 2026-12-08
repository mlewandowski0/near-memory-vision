"""Ground-truth forward flow (frame t -> t+1) from drone_truth.npz; per-pair stats in pixels."""
import sys, json
import numpy as np

def flow_stats(npz):
    z = np.load(npz)
    V = z["views"].reshape(-1, 4, 4).transpose(0, 2, 1)
    P = z["proj"].reshape(4, 4).T
    Pinv = np.linalg.inv(P)
    depth, seg, car_pos = z["depth"], z["seg"], z["car_pos"]
    car_id, n, fps = int(z["car_id"]), int(z["n"]), float(z["fps"])
    yy, xx = np.mgrid[0:n, 0:n]
    cx = (xx + 0.5) / n * 2 - 1; cy = 1 - (yy + 0.5) / n * 2
    rows = []
    for t in range(len(V) - 1):
        valid = seg[t] >= 0
        clip = np.stack([cx, cy, 2 * depth[t].astype(np.float64) - 1, np.ones_like(cx)], -1)[valid]
        eye = clip @ Pinv.T; eye /= eye[:, 3:]
        world = eye @ np.linalg.inv(V[t]).T
        car = (seg[t][valid] == car_id)
        world[car, :3] += car_pos[t + 1] - car_pos[t]
        c = world @ (P @ V[t + 1]).T; c /= c[:, 3:]
        y1 = (1 - c[:, 1]) / 2 * n - 0.5; x1 = (c[:, 0] + 1) / 2 * n - 0.5
        m = np.hypot(y1 - yy[valid], x1 - xx[valid])
        rows.append((t / fps, np.median(m), np.percentile(m, 95), m.max(),
                     np.median(m[car]) if car.any() else np.nan, valid.mean()))
    return np.array(rows), n, fps

out = {}
for path in sys.argv[1:]:
    r, n, fps = flow_stats(path)
    np.savetxt(path.replace(".npz", "_flowstats.csv"), r, delimiter=",", fmt="%.6f",
               header="t_s,median_px,p95_px,max_px,car_median_px,valid_frac")
    shake = (r[:, 0] >= 0.6) & (r[:, 0] < 0.75)
    def s(sel):
        return {"pairs": int(sel.sum()), "median_of_median": float(np.median(r[sel, 1])),
                "median_of_p95": float(np.median(r[sel, 2])), "max_p95": float(r[sel, 2].max()),
                "max_max": float(r[sel, 3].max()), "car_median_max": float(np.nanmax(r[sel, 4])) if np.isfinite(r[sel, 4]).any() else None,
                "min_valid_frac": float(r[sel, 5].min())}
    out[f"{n}@{fps:.3f}"] = {"all": s(np.ones(len(r), bool)), "shake": s(shake), "no_shake": s(~shake)}
print(json.dumps(out, indent=1))
