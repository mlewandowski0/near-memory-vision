"""Where things live: the repository root, the recorded traces of the deployed programs, and the output folder."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

#: The repository root (this file is ``software/common/readable/paths.py``).
REPO = Path(__file__).resolve().parents[3]

#: Instruction traces of one output of every deployed Cereals v1 program, recorded with the C++ host simulator on
#: 29 October 2026 (cereals-benchmarks ``experiments/cycle_model_accuracy/model``; its README says how).
#: Override with ``CEREALS_TRACES`` if the benchmarks checkout lives elsewhere.
TRACES = Path(os.environ.get(
    "CEREALS_TRACES",
    REPO / "preprint/cereals-benchmarks/experiments/cycle_model_accuracy/model/traces",
))

#: Generated reports and figures go here (``build/`` is not committed), one folder per workload.
BUILD = REPO / "build" / "readable"


def trace_path(name: str) -> Path:
    """The trace file of one deployed program, e.g. ``trace_path("dip")``."""
    path = TRACES / f"{name}.itrace.gz"
    if not path.exists():
        raise FileNotFoundError(f"no trace {path}; set CEREALS_TRACES to the folder that holds {name}.itrace.gz")
    return path


def out_dir(workload: str) -> Path:
    """``build/readable/<workload>/``, created if needed."""
    path = BUILD / workload
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head() -> str:
    """The repository commit, with ``+dirty`` when the working tree has changes (for report provenance)."""
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=10", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
