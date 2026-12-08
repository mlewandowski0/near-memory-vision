"""The GBP-DFF case generator: NYU Depth v2 scenes -> 32-slice focal stacks at N x N (N = 120 measured, 96 regression).

Pipeline position: the first step of every GBP-DFF result. Its case files (OUT/n{N}/nyu{index:04d}.npz) feed
../cereals/export.py (the Cereals bundles) and, through those bundles, software/common/a53_harness/cereals_v1.py
(the A53 bundles). Read README.md in this folder first (the data contract and the selection).

Per scene, exactly as the hardware path sees it:
  * optics of build_nyuv2_dff_set.py: the RGB image and its depth, centre-cropped (EVAL_CROP, then the centre square),
    rendered at 2N into 32 slices with blur 18 * 2N / 96 and mask 2 * 2N / 96
    (run_fixed_point_poc.create_focal_stack);
  * truth: the depth at N, normalised and quantised to labels 0..31;
  * sensor frames (audit_focus_resolution.optical_case): luminance (0.299, 0.587, 0.114), box-resized to N, kept as
    float (sensor_float); the bytes the array and the A53 receive are clip(rint(sensor_float), 0, 255);
  * the focus result focus_fixed.streaming_focus(sensor, 10): observed, label, threshold (export.py re-derives and
    checks them).
Fields: truth, observed, label, threshold, sensor_float (32 x N x N float32), nyu_index; at N = 96 also legacy_z and
legacy_obs (the legacy observation, to check against the frozen nyuv2_v2_96 set). Repository files are only
imported (tools/belief_propagation/run_fixed_point_poc.py, focus_fixed.py), never written.

Selection: the sorted official test split, every 27th image, plus nyu0195 (the timed case): 26 scenes, recorded in
OUT/selection.json. From the 120 x 120 convergence study (24 Oct 2026), which chose the 20 / 40 / 5 schedule on these
cases.

    /path/to/python-with-h5py software/gbp_dff/reference/gen_cases.py [OUT=build/gbp-dff-iob60/cases] [N ...]

Needs h5py, scipy and build/external/nyuv2/{nyu_depth_v2_labeled.mat, splits.mat} (CEREALS_NYUV2 overrides).
"""
import sys, json, importlib.util, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

REPO = Path(__file__).resolve().parents[3]
TOOLS = REPO / "tools/belief_propagation"
NYU = Path(os.environ.get("CEREALS_NYUV2", REPO / "build/external/nyuv2"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].isdigit() else REPO / "build/gbp-dff-iob60/cases"
EVAL_CROP = (slice(45, 471), slice(41, 601))


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def job(args):
    index, n = args
    import h5py
    poc = load("run_fixed_point_poc"); ff = load("focus_fixed")
    out = OUT / f"n{n}" / f"nyu{index:04d}.npz"
    if out.exists():
        return index, n, "cached"
    render = 2 * n
    with h5py.File(NYU / "nyu_depth_v2_labeled.mat", "r") as mat:
        rgb_u8 = np.transpose(mat["images"][index], (2, 1, 0))
        depth_m = np.transpose(mat["depths"][index], (1, 0))
    rgb = poc.centre_square(rgb_u8[EVAL_CROP].astype(np.float32) / 255.0)
    depth, _ = poc.normalize_depth(poc.centre_square(depth_m[EVAL_CROP]))
    rgb = poc.resize_rgb(rgb, render)
    depth = poc.resize_scalar(depth, render)
    stack = poc.create_focal_stack(rgb, depth, 32, 32, 18.0 * render / 96, 2.0 * render / 96)
    truth = np.clip(np.rint(poc.resize_scalar(depth, n) * 31), 0, 31).astype(np.uint8)
    sensor_float = np.stack([poc.resize_scalar(np.tensordot(f * 255., [0.299, 0.587, 0.114], axes=([-1], [0])), n)
                             for f in stack])
    sensor = np.clip(np.rint(sensor_float), 0, 255).astype(np.uint8)
    r = ff.streaming_focus(sensor, 10)
    extra = {}
    if n == 96:   # legacy observation, to check against the frozen nyuv2_v2_96 set
        z, _, obs, _ = poc.make_dff_observation(stack, n, 0.25)
        extra = dict(legacy_z=z, legacy_obs=obs)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, truth=truth, observed=r.observed, label=r.label, threshold=r.threshold,
                        sensor_float=sensor_float.astype(np.float32), nyu_index=index, **extra)
    return index, n, "built"


if __name__ == "__main__":
    import scipy.io
    splits = scipy.io.loadmat(NYU / "splits.mat")
    test = sorted(int(i) - 1 for i in splits["testNdxs"].ravel())
    sel = test[::27]
    if 195 not in sel:
        sel = sorted(sel + [195])
    (OUT / "selection.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps({"rule": "sorted official test split, every 27th (test[::27]) + nyu0195 (benchmark case)",
                                                   "nyu_indices_zero_based": sel}, indent=1))
    sizes = [int(s) for s in sys.argv[1:] if s.isdigit()] or [96, 120]
    jobs = [(i, n) for n in sizes for i in sel]
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(job, jobs):
            print(*r, flush=True)
