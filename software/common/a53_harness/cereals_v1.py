#!/usr/bin/env python3
"""Cereals v1 CPU-baseline bundles: the inputs and expected outputs the 60 x 60 array is checked against.

  .venv/bin/python software/common/a53_harness/cereals_v1.py bundles [--out build/baselines-v1/bundles]
  .venv/bin/python software/common/a53_harness/cereals_v1.py package [--bundles ...] [--bin-dir ...] [--out <tar.gz>]

`bundles` writes one directory per workload and size (the ones `a53-<workload> <app> <bundle> ...` reads):

  dip-s10-240-drone   build/data/drone_240 (834 frames)          expected = reference.py expect (NumPy, S10)
  dip-s10-240-synth   reference.py synth --n 240 (60 frames)
  dip-s10-144-drone   build/data/drone_144 (500 frames)          the old DIP size, for the per-frame work ratio
  dip-s10-144-synth   reference.py synth --n 144 (60 frames)
  pyrlk-180           build/optical_flow60/drone180 (625 frames, 624 fields; reference.py stream --size 180)
  pyrlk-144           build/optical_flow60/drone144 (500 frames, 499 fields; the Table V expectation)
  gbp-dff-120         26 NYU cases, build/gbp-dff-iob60/n120/*: focal_stack.raw + expected_lane*.raw
  gbp-dff-96          the same 26 cases at 96 (48 x 48 regression)
  fvit-stt-p6 / -p3   fViT tinySTT v4 layout A (build/fvit/tinystt_v4_layoutA.bin, sha256 60d26b1b...), 6 / 3 passes:
                      the archive carries the weights and every tv.* test vector (fvit_tinystt.hpp, app fvit-stt)

DIP: frames.u8, expected.sha256 (per frame: SHA-256 of the n*n feature bytes, then the n*n descriptors with
feature-free cells zeroed: reference.py's canonical bytes), and symlinks to the NumPy planes (expected.u8,
expected-descriptors.u8) for the full comparison on the workstation. GBP: shape.txt, stacks.u8, expected.u8 (the
array's expected bytes, de-interleaved from its four lane frames), expected_mu.u16 (focus_fixed + gbp_fixed, full
16-bit mean; its (MU >> 1) & 255 must equal the lane bytes, checked here). Missing NumPy expectations are generated.

`package` collects the cross-built static binaries (bin/a53-<workload> from software/<workload>/ARM_A53, `make cross`;
bin/legacy-a53, the superseded baselines, from examples/baselines `make cross-a53`), run_v1.sh, run.py / sampling.py /
summarize.py and the bundles (without the full DIP planes, which only the workstation check uses) into one archive for
the KV260, with SHA-256 sums.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parent
ROOT = HARNESS.parents[2]
WORKLOADS = ("dip", "pyrlk", "gbp_dff", "pixelrnn", "fvit")   # software/<workload>/ARM_A53 -> bin/a53-<workload>
DIP = ROOT / "software/dip/reference"
DIPOUT = ROOT / "build/descriptor_in_pixel/test"
GBP_TOOLS = ROOT / "tools/belief_propagation"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def link(dst: Path, src: Path):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def numpy_expect(clip: Path, n: int, frames: int, stem: Path):
    if not (Path(f"{stem}.u8").exists() and Path(f"{stem}-descriptors.u8").exists()):
        stem.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(DIP / "reference.py"), "expect", str(clip), str(n), str(frames), str(stem),
                        "--setting", "s10"], check=True)
    return Path(f"{stem}.u8"), Path(f"{stem}-descriptors.u8")


def dip_bundle(out: Path, clip: Path, n: int, stem: Path, synth: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if synth and not clip.exists():
        subprocess.run([sys.executable, str(DIP / "reference.py"), "synth", str(clip), "--n", str(n), "--frames", "60"],
                       check=True)
    nn = n * n
    frames = clip.stat().st_size // nn
    if clip.stat().st_size != frames * nn:
        raise SystemExit(f"{clip}: not a whole number of {n} x {n} frames")
    ef, ed = numpy_expect(clip, n, frames, stem)
    F = np.fromfile(ef, np.uint8).reshape(frames, nn)
    D = np.fromfile(ed, np.uint8).reshape(frames, nn)
    if np.any(D[F == 0]):
        raise SystemExit(f"{ed}: descriptors not zeroed where there is no feature")
    allh = hashlib.sha256()
    with open(out / "expected.sha256", "wb") as f:
        for t in range(frames):
            canon = F[t].tobytes() + D[t].tobytes()
            f.write(hashlib.sha256(canon).digest())
            allh.update(canon)
    link(out / "frames.u8", clip)
    link(out / "expected.u8", ef)
    link(out / "expected-descriptors.u8", ed)
    info = dict(workload="dip-s10", n=n, frames=frames, frames_sha256=sha256(clip), expected=str(ef),
                expected_sha256=sha256(ef), expected_descriptors_sha256=sha256(ed),
                canonical_sha256=allh.hexdigest(), features_per_frame=float(F.sum()) / frames)
    (out / "bundle.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def pyrlk_bundle(out: Path, src: Path, n: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    frames, expected = src / "frames.u8", src / "expected_stream.bin"
    nc = n // 3
    units = frames.stat().st_size // (n * n) - 1
    if expected.stat().st_size != units * nc * nc * 4:
        raise SystemExit(f"{expected}: size does not match {units} fields of {nc} x {nc}")
    link(out / "frames.u8", frames)
    link(out / "expected_stream.bin", expected)
    info = dict(workload="pyrlk", n=n, field=nc, units=units, frames_sha256=sha256(frames),
                expected_stream_sha256=sha256(expected), source=str(src))
    (out / "bundle.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def gbp_bundle(out: Path, src: Path, n: int) -> dict:
    sys.path.insert(0, str(GBP_TOOLS))
    import focus_fixed  # noqa: E402
    import gbp_fixed  # noqa: E402
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p for p in src.iterdir() if (p / "focal_stack.raw").exists())
    nn = n * n
    stacks, exp, mus, names = [], [], [], []
    for case in cases:
        stack = np.fromfile(case / "focal_stack.raw", np.uint8)
        if stack.size != 32 * nn:
            raise SystemExit(f"{case}: focal stack is not 32 x {n} x {n}")
        lanes = [np.fromfile(case / f"expected_lane{l}.raw", np.uint8).reshape(n // 2, n // 2) for l in range(4)]
        img = np.zeros((n, n), np.uint8)
        for l, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):    # lane 2a + b = pixel (2y + a, 2x + b)
            img[a::2, b::2] = lanes[l]
        fr = focus_fixed.streaming_focus(stack.reshape(32, n, n), response_bits=10)
        _, mu = gbp_fixed.run_pipeline(fr.observed, fr.label, (20, 40, 5))
        if mu.max() > 0xFFFF or mu.min() < 0:
            raise SystemExit(f"{case}: mean outside uint16")
        if not np.array_equal(((mu >> 1) & 255).astype(np.uint8), img):
            raise SystemExit(f"{case}: gbp_fixed mean disagrees with the array's expected lanes")
        stacks.append(stack); exp.append(img.reshape(-1)); mus.append(mu.astype("<u2").reshape(-1)); names.append(case.name)
    np.concatenate(stacks).tofile(out / "stacks.u8")
    np.concatenate(exp).tofile(out / "expected.u8")
    np.concatenate(mus).tofile(out / "expected_mu.u16")
    (out / "shape.txt").write_text(f"{len(cases)} {n}\n")
    (out / "cases.txt").write_text("".join(f"{name}\n" for name in names))
    info = dict(workload="gbp-dff", n=n, levels=[n // 12, n // 2, n], iterations=[20, 40, 5], cases=names,
                source=str(src), lanes_equal_gbp_fixed=True,
                stacks_sha256=sha256(out / "stacks.u8"), expected_sha256=sha256(out / "expected.u8"),
                expected_mu_sha256=sha256(out / "expected_mu.u16"))
    (out / "bundle.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


FVIT_ARCHIVE = ROOT / "build/fvit/tinystt_v4_layoutA.bin"   # software/fvit/reference/fetch_archive.sh puts it there
FVIT_SHA256 = "60d26b1b2aa24a8494882f83841723b398ba4116f9bdd59198e949ab772b5930"


def fvit_bundle(out: Path, passes: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if sha256(FVIT_ARCHIVE) != FVIT_SHA256:
        raise SystemExit(f"{FVIT_ARCHIVE}: sha256 is not {FVIT_SHA256}")
    link(out / "tinystt_v4_layoutA.bin", FVIT_ARCHIVE)
    (out / "passes.txt").write_text(f"{passes}\n")
    (out / "archive.sha256").write_text(FVIT_SHA256 + "\n")
    info = dict(workload="fvit-stt", passes=passes, archive=str(FVIT_ARCHIVE), archive_sha256=FVIT_SHA256,
                timed="padded int8 token-picture rows (100 x 112) in RAM -> 100 x 16 int8 latent in RAM "
                      "(tokeniser and layout preparation not timed)")
    (out / "bundle.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def bundles(args):
    out = args.out
    if args.only == "fvit":
        for p in (6, 3):
            print(f"fvit-stt-p{p}", fvit_bundle(out / f"fvit-stt-p{p}", p)["archive_sha256"])
        return
    data = ROOT / "build/data"
    made = {}
    made["dip-s10-240-drone"] = dip_bundle(out / "dip-s10-240-drone", data / "drone_240/frames.u8", 240, DIPOUT / "exp_drone240")
    made["dip-s10-240-synth"] = dip_bundle(out / "dip-s10-240-synth", DIPOUT / "clip240.u8", 240, DIPOUT / "expected240_s10", synth=True)
    made["dip-s10-144-drone"] = dip_bundle(out / "dip-s10-144-drone", data / "drone_144/frames.u8", 144,
                                           ROOT / "build/baselines-v1/numpy/exp_drone144")
    made["dip-s10-144-synth"] = dip_bundle(out / "dip-s10-144-synth", DIPOUT / "clip144.u8", 144,
                                           ROOT / "build/baselines-v1/numpy/exp_synth144", synth=True)
    made["pyrlk-180"] = pyrlk_bundle(out / "pyrlk-180", ROOT / "build/optical_flow60/drone180", 180)
    made["pyrlk-144"] = pyrlk_bundle(out / "pyrlk-144", ROOT / "build/optical_flow60/drone144", 144)
    made["gbp-dff-120"] = gbp_bundle(out / "gbp-dff-120", ROOT / "build/gbp-dff-iob60/n120", 120)
    made["gbp-dff-96"] = gbp_bundle(out / "gbp-dff-96", ROOT / "build/gbp-dff-iob60/n96", 96)
    made["fvit-stt-p6"] = fvit_bundle(out / "fvit-stt-p6", 6)
    made["fvit-stt-p3"] = fvit_bundle(out / "fvit-stt-p3", 3)
    (out / "bundles.json").write_text(json.dumps(made, indent=1) + "\n")
    for k, v in made.items():
        print(k, {key: v[key] for key in v if key in ("n", "frames", "units", "canonical_sha256", "features_per_frame")}
              or len(v.get("cases", [])))


BOARD_FILES = {   # files of each bundle that go to the board (no full DIP planes: the digests cover them)
    "dip": ("frames.u8", "expected.sha256", "bundle.json"),
    "pyrlk": ("frames.u8", "expected_stream.bin", "bundle.json"),
    "gbp": ("shape.txt", "cases.txt", "stacks.u8", "expected.u8", "expected_mu.u16", "bundle.json"),
    "pixelrnn": ("weights.i8", "decoder.f32", "inputs.f32", "expected.i8"),
    "fvit": ("tinystt_v4_layoutA.bin", "passes.txt", "archive.sha256", "bundle.json"),
}


def package(args):
    files = {}
    for b in sorted(args.bundles.iterdir()):
        if not b.is_dir():
            continue
        kind = ("dip" if b.name.startswith("dip") else "pyrlk" if b.name.startswith("pyrlk") else
                "fvit" if b.name.startswith("fvit") else "gbp")
        for name in BOARD_FILES[kind]:
            files[f"bundles/{b.name}/{name}"] = (b / name).resolve()
    for name in BOARD_FILES["pixelrnn"]:
        files[f"bundles/pixelrnn-packed/{name}"] = (ROOT / "build/pixelrnn-packed" / name).resolve()
    for w in WORKLOADS:
        files[f"bin/a53-{w}"] = (args.bin_dir / f"a53-{w}").resolve()
    files["bin/legacy-a53"] = args.legacy_bin.resolve()
    for name in ("run_v1.sh", "run.py", "sampling.py", "summarize.py"):
        files[name] = HARNESS / name
    missing = [k for k, p in files.items() if not p.is_file()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    sums = {k: sha256(p) for k, p in files.items()}
    stage = args.out.with_suffix("").with_suffix("")
    manifest = dict(files=sums, git_head=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                    capture_output=True, text=True).stdout.strip())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out, "w:gz") as tar:
        top = stage.name
        for k, p in sorted(files.items()):
            tar.add(p, arcname=f"{top}/{k}")
        listing = "".join(f"{h}  {k}\n" for k, h in sorted(sums.items())).encode()
        info = tarfile.TarInfo(f"{top}/SHA256SUMS"); info.size = len(listing); info.mode = 0o644
        tar.addfile(info, io.BytesIO(listing))
    args.out.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(args.out, sha256(args.out), f"{args.out.stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundles")
    b.add_argument("--out", type=Path, default=ROOT / "build/baselines-v1/bundles")
    b.add_argument("--only", choices=["fvit"], help="make only these bundles (the others are left as they are)")
    k = sub.add_parser("package")
    k.add_argument("--bundles", type=Path, default=ROOT / "build/baselines-v1/bundles")
    k.add_argument("--bin-dir", type=Path, default=ROOT / "build/software_a53/aarch64-static")
    k.add_argument("--legacy-bin", type=Path, default=ROOT / "build/baselines-legacy/aarch64-static/cpu-a53")
    k.add_argument("--out", type=Path, default=ROOT / "build/software_a53/cereals-v1-cpu.tar.gz")
    args = p.parse_args()
    bundles(args) if args.cmd == "bundles" else package(args)


if __name__ == "__main__":
    main()
