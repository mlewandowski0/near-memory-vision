#!/usr/bin/env python3
"""GBP-DFF stage S11 at 120 x 120 on the 60 x 60 iob60 array: build, check, cost and export one case.

Pipeline position: step 1 of 3 of the Cereals program (export.py -> build.sh -> gbp_iob60_runner.cpp). Its
output bundle is everything the host runner needs. Read README.md sections 1-2 first, then build_and_check()
and main() below; the generators it calls stay in tools/belief_propagation/ (see ../README.md, "Where the code
lives").

The program is tools/belief_propagation's S11 (gbp_cereals_fast.FastPipelineBuilder("S11")) followed by
the focus stage (focus_cereals.FocusStage), built for a FabricConfig with 10 x 10 patches. Nothing in
those generators changes with the array size: the levels become the patch grid (10 x 10), one node per
PE (60 x 60) and four pixels per PE (120 x 120); every coarse node still sums 12 x 12 pixels, so the
register widths and the 1,024-plane map are those of the 48 x 48 program. Only the focus threshold's
constants follow N (14,400 responses: target 3,600). Segment names keep the 48 x 48 spelling
(level8 = 10 x 10, level48 = 60 x 60, level96 = 120 x 120).

Before anything is written, the program runs in the Python functional simulator with the iob60 build's
removed instructions rejected (SYS.STEP, PATCH.E / PATCH.HOPS), checked against
  * focus_fixed.streaming_focus(stack, 10)  -- label, peak, left, right, observed, threshold, and the PE
    state and predicate the four GBP LOAD segments would leave,
  * gbp_fixed (lock-step): restriction, patch-grid, 60 x 60 and 120 x 120 messages, read-out, the four
    output frames,
  * gbp_fixed.run_pipeline(observed, label, iters) at N = 120 (independently re-run here), and the
    case's own stored observed / label / threshold when present.
The export stops on any difference.

Bundle (--out): program.bin, gbp_program.hpp, focal_stack.raw (32 x N x N uint8, raster, slice-major:
what a sensor leaves in DRAM), expected_lane{0..3}.raw (lane 2a+b = pixel (2y+a, 2x+b), byte = mean
labels * 8), manifest.json (hashes, checks, cycle model and list-timeline model).

    PYTHONPATH=simulation:tools/belief_propagation .venv/bin/python software/gbp_dff/cereals/export.py \\
        --case CASE.npz --out build/gbp-dff-iob60/nyu0195 [--ppa 10] [--iterations 20 40 5]

CASE.npz: sensor_float (32 x N x N; the stack is clip(rint(.)) to uint8, as audit_focus_resolution makes
it) or stack (uint8); optional observed, label, threshold, truth, nyu_index. N = 2 * 6 * ppa.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "simulation"), str(ROOT / "tools/belief_propagation"), str(HERE)]

from cereals import FabricConfig  # noqa: E402
from sim.build_features import build_without  # noqa: E402
import export_gbp_pipeline as ex  # noqa: E402
import focus_cereals as fc  # noqa: E402
import focus_fixed as ff  # noqa: E402
import gbp_cereals_fast as fast  # noqa: E402
import gbp_cereals_pipeline as gp  # noqa: E402
import gbp_fixed as fx  # noqa: E402
import list_model as lm  # noqa: E402

STAGE = "S11"


def iob60_config(ppa: int = 10) -> FabricConfig:
    """The iob60 / cereals-v1 image: issue register, no driver MOV gaps, 200 MHz, ppa x ppa patches."""
    return dataclasses.replace(FabricConfig.deployed_kv260(), patches_per_side=ppa, issue_register=True,
                               driver_mov_gaps=False, clock_hz=200e6)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_stack(case: Path, n: int) -> tuple[np.ndarray, dict]:
    with np.load(case) as c:
        if "stack" in c.files:
            stack = c["stack"].astype(np.uint8)
        elif "sensor_float" in c.files:
            stack = np.clip(np.rint(c["sensor_float"]), 0, 255).astype(np.uint8)
        else:
            raise SystemExit(f"{case}: needs 'stack' or 'sensor_float'")
        meta = {k: c[k] for k in ("observed", "label", "threshold", "truth", "nyu_index") if k in c.files}
    if stack.shape != (fc.SLICES, n, n):
        raise SystemExit(f"{case}: stack {stack.shape}, expected {(fc.SLICES, n, n)} for this array")
    return stack, meta


def build_and_check(stack: np.ndarray, cfg: FabricConfig, iters, meta: dict | None = None):
    """Functional run (removed iob60 instructions rejected) + every check; returns (report, mu_ref, want,
    built, checks)."""
    with build_without("systolic", "patch_move"):
        report, mu_ref, want, built = fc.run_full(stack, iters=tuple(iters), config=cfg,
                                                  builder=fast.builder(STAGE))
        words = built["kernel"].rtl_words(cfg)       # encodes every word: a removed one would raise here
    checks = dict(report["mismatches"])
    _, mu_pipe = fx.run_pipeline(want.observed, want.label.astype(np.int64), tuple(iters))
    checks["run_pipeline final mean vs lock-step reference"] = int(np.count_nonzero(mu_pipe != mu_ref))
    if meta:
        for key, val in (("observed", want.observed), ("label", want.label)):
            if key in meta:
                checks[f"focus {key} vs case file"] = int(np.count_nonzero(meta[key] != val))
        if "threshold" in meta:
            checks["focus threshold vs case file"] = int(int(meta["threshold"]) != want.threshold)
    return report, mu_ref, want, built, words, checks


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ppa", type=int, default=10, help="patches per side: 10 (60 x 60, N = 120) or 8 (48 x 48, N = 96)")
    p.add_argument("--iterations", type=int, nargs=3, default=[20, 40, 5])
    args = p.parse_args()
    cfg = iob60_config(args.ppa)
    n = 2 * cfg.grid_side
    stack, meta = load_stack(args.case, n)
    report, mu_ref, want, built, words, checks = build_and_check(stack, cfg, args.iterations, meta)
    if any(checks.values()):
        print(json.dumps(checks, indent=1))
        raise SystemExit("functional check failed, nothing exported")
    pb, kernel = built["pb"], built["kernel"]
    model = lm.model(kernel, pb.segments, cfg, args.iterations, split_slice=True)
    joined = lm.model(kernel, pb.segments, cfg, args.iterations, split_slice=False)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    program = b"".join(int(w).to_bytes(4, "little") for w in words)
    (out / "program.bin").write_bytes(program)
    hpp = ex.header(words, pb.segments, args.iterations, focus=True)
    s3 = pb.segments["focus.load3"]
    hpp = hpp.replace("static const std::uint32_t WORDS[] = {",
                      "// focus.load3 alone (FOCUS_LOAD[3] = focus.load3 + focus.slice): the runner launches them apart.\n"
                      f"constexpr int FOCUS_LOAD3_WORDS = {s3[1] - s3[0]};\n"
                      f"constexpr int ARRAY_SIDE = {cfg.grid_side}, IMAGE_SIDE = {n};\n"
                      "static const std::uint32_t WORDS[] = {", 1)
    (out / "gbp_program.hpp").write_text(hpp)
    files = {}
    raw = np.ascontiguousarray(stack).tobytes()
    (out / "focal_stack.raw").write_bytes(raw)
    files["focal_stack.raw"] = sha256(raw)
    for l, frame in enumerate(gp.expected_output_frames(mu_ref)):
        (out / f"expected_lane{l}.raw").write_bytes(frame.tobytes())
        files[f"expected_lane{l}.raw"] = sha256(frame.tobytes())
    manifest = {
        "case": str(args.case), "case_sha256": sha256(args.case.read_bytes()),
        "nyu_index": int(meta["nyu_index"]) if "nyu_index" in meta else None,
        "array": f"{cfg.grid_side} x {cfg.grid_side} ({cfg.patches_per_side} x {cfg.patches_per_side} patches)",
        "image_side": n, "levels": [n // 12, n // 2, n], "iterations": args.iterations,
        "gbp_program_stage": STAGE, "program_words": len(words), "program_sha256": sha256(program),
        "segments": {k: list(v) for k, v in pb.segments.items()}, "files": files,
        "focus": {"threshold": int(want.threshold), "observed": int(want.observed.sum()),
                  "responses": int(want.observed.size)},
        "memory_high_water_plane": report["memory_high_water"],
        "checks": checks,
        "contract": "focus_fixed.streaming_focus(stack, 10) -> gbp_fixed.run_pipeline(observed, label, iterations); "
                    "output byte = (MU >> 1) & 255 per pixel, as 4 lane frames",
        "removed_instructions_rejected": ["SYS.STEP", "PATCH.E", "PATCH.HOPS"],
        "model": model,
        "model_joined_slice_launch": {k: joined[k] for k in ("list", "launches", "array_cycles", "timeline")},
        "requires": "iob60 / cereals-v1 image (no MOV gaps, DIVSTEP + XOP, 8,192 IMEM words), "
                    f"{cfg.grid_side} x {cfg.grid_side}",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    t = model["timeline"]
    print(f"wrote {out}: {len(words)} words, functional check exact ({sum(1 for _ in checks)} checks); "
          f"array {model['array_cycles']:,} cycles, list makespan {t['makespan_cycles']:,.0f} cycles "
          f"= {t['makespan_us']:.1f} us at 200 MHz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
