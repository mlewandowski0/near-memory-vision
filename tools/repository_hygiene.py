#!/usr/bin/env python3
"""Fail when reproducible build products or local editor state are tracked."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

PROHIBITED_PREFIXES = (
    "build/",
    "media/",
    "tests/reports/",
    "tmp/",
    "output/",
    "work/",
    "wvfs/",
    "sim_build/",
    "tools/web_viewer_v2/dist/",
    "research/presentations/cereals_talk_25min/assets/manim_cache/",
    "hardware/fpga/sw_old/",
    "hardware/fpga/demo_sw/platform/",
    "hardware/fpga/vitis_sw/",
    "hardware/fpga/fpga_impl.cache/",
    "hardware/fpga/fpga_impl.gen/",
    "hardware/fpga/fpga_impl.hw/",
    "hardware/fpga/fpga_impl.ip_user_files/",
    "hardware/fpga/fpga_impl.runs/",
    "hardware/fpga/fpga_impl.sim/",
    "hardware/fpga/linux/build/",
    "hardware/asic/build/",
    "hardware/asic/work/",
    "hardware/asic/reports/area_audit/",
    "simulation/prototypes/cereals_cpp/build/",
    "research/experiments/data/MNIST/",
    "docs-src/",
    "plans/",
)
PROHIBITED_COMPONENTS = {".idea", ".vscode", ".pytest_cache", "__pycache__", ".cache", "_ide"}
ROOT_EDA = re.compile(
    r"^(?:vivado.*\.(?:jou|log)|.*\.(?:jou|rpx)|"
    r"(?:input_bank.*_vivado|synth_audit.*|synth_patch_profile.*|patch_profile.*)\.log|"
    r"(?:timing_.*|util.*|utilization_.*|impl_log|report|connectivity|debugging)\.txt|"
    r"_synth_.*_constraints\.xdc)$"
)


def tracked_files() -> list[str]:
    data = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return sorted(item.decode() for item in data.split(b"\0") if item)


def released_image(p: PurePosixPath) -> bool:
    """A bitstream/XSA directly inside hardware/fpga/release_*/ whose SHA256SUMS lists it.

    Named, board-validated release images are committed so others can reproduce
    their results; every other implementation binary stays out of Git.
    """
    if len(p.parts) != 4 or p.parts[:2] != ("hardware", "fpga") or not p.parts[2].startswith("release_"):
        return False
    manifest = ROOT / p.parent / "SHA256SUMS"
    if not manifest.is_file() or not (ROOT / p).is_file():
        return False
    digest = hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    return f"{digest}  {p.name}" in manifest.read_text().splitlines()


def reason(path: str) -> str | None:
    p = PurePosixPath(path)
    parts = set(p.parts)
    if p.parts and p.parts[0].startswith("sim_build_"):
        return "generated simulator build"
    if path == "main.pdf":
        return "generated manuscript PDF"
    if path.endswith("/.DS_Store") or path == ".DS_Store":
        return "operating-system metadata"
    if path.endswith(".pyc") or path.endswith(".pyo"):
        return "Python bytecode"
    if p.suffix.lower() in {".bit", ".xsa"} or path.endswith(".bit.bin"):
        if not released_image(p):
            return "generated FPGA image outside a hash-listed hardware/fpga/release_*/ directory"
    if p.suffix.lower() in {".dcp", ".pptx"}:
        return "generated binary implementation or presentation export"
    if path.startswith("research/experiments/runs/") and p.suffix.lower() in {".pt", ".pth"}:
        return "generated training checkpoint"
    if (ROOT / path).is_file() and (ROOT / path).stat().st_size > 20 * 1024 * 1024:
        return "tracked file exceeds 20 MiB; use a release/archive and retain a hash manifest"
    if path.endswith("compile_commands.json") and path.startswith("hardware/fpga/"):
        return "generated Vitis compilation database"
    if path.endswith(".egg-info/PKG-INFO") or ".egg-info" in parts:
        return "generated Python package metadata"
    if any(path.startswith(prefix) for prefix in PROHIBITED_PREFIXES):
        return "generated directory"
    if parts & PROHIBITED_COMPONENTS:
        return "cache, IDE, or generated application state"
    if len(p.parts) >= 4 and p.parts[:3] == ("hardware", "fpga", "sw") and p.parts[3].startswith("cereals_v1_"):
        return "generated Vitis platform"
    if len(p.parts) == 1 and ROOT_EDA.match(path):
        return "root EDA output"
    # docs/includes/ holds HTML fragments that pages pull in with pymdownx.snippets (--8<--); they are sources,
    # generated from the explainer by tools/docs/build_explainer.py and committed so the site builds without it.
    if path.startswith("docs/") and path.endswith(".html") and not path.startswith("docs/includes/"):
        return "rendered documentation; build it under build/docs-site"
    return None


def main() -> int:
    failures = [(path, why) for path in tracked_files() if (why := reason(path))]
    if failures:
        print("repository hygiene: FAIL", file=sys.stderr)
        for path, why in failures:
            print(f"  {path}: {why}", file=sys.stderr)
        return 1
    print(f"repository hygiene: PASS ({len(tracked_files()):,} tracked files checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
