"""Freeze the words of the two measured CNN programs into ``<net>.json``, from the benchmarks checkout (read only).

    CEREALS_HW=$PWD PYTHONPATH=simulation:software/common .venv/bin/python \\
        software/cnns/readable/deployed/export_deployed.py

What was measured. The board runs of 30 October 2026 (cereals-benchmarks ``experiments/cnn_workloads``, session
``raw/kv260_20261030T0019Z``) ran the bundles that ``cnn_workloads/cereals_export.py`` writes from chip_head_to_head's
programs (``programs.program("bose2l")`` = ``bose_ll.Bose2L``, ``programs.program("retine")`` = ``retine_ll.Retine``)
built from ``chip_head_to_head/weights/<net>.npz``. Each bundle's ``program.bin`` is every launch's deployed words
(``Kernel.rtl_words`` through the driver transform, ``lltk.deployed_words``), concatenated; its SHA-256 is recorded in
``cnn_workloads/results/cereals_hostsim_check.csv``, and every launch's SHA-256 and RTL cycle count in
``chip_head_to_head/results/rtl_launches.csv``. This script regenerates those words with the same code and refuses to
write unless both recorded hashes are reproduced, so the JSON files are the measured program.

The resident planes (weights, masks and zero planes loaded once before the first digit) are frozen only by their
hash, in the packing of the bundle's ``resident.bin`` (``cereals_export.resident_frames``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BENCH = Path(os.environ.get("CEREALS_BENCHMARKS", REPO / "preprint" / "cereals-benchmarks"))
EXPERIMENTS = BENCH / "experiments"
NETS = ("bose2l", "retine")


def words_sha256(words) -> str:
    return hashlib.sha256(b"".join(int(w).to_bytes(4, "little") for w in words)).hexdigest()


def recorded_program_sha256() -> dict[str, str]:
    path = EXPERIMENTS / "cnn_workloads" / "results" / "cereals_hostsim_check.csv"
    return {r["net"]: r["program_sha256"] for r in csv.DictReader(path.open())}


def recorded_launches() -> dict[str, list[dict]]:
    path = EXPERIMENTS / "chip_head_to_head" / "results" / "rtl_launches.csv"
    out: dict[str, list[dict]] = {}
    for r in csv.DictReader(path.open()):
        out.setdefault(r["program"], []).append(r)
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(BENCH), *args], capture_output=True, text=True, check=True).stdout.strip()


def build(net: str):
    """The benchmarks' generator object of ``net`` (imports from the checkout, writes nothing)."""
    os.environ.setdefault("CEREALS_HW", str(REPO))
    sys.dont_write_bytecode = True
    if str(EXPERIMENTS) not in sys.path:
        sys.path.insert(0, str(EXPERIMENTS))
    from chip_head_to_head import programs  # noqa: PLC0415

    return programs.program(net)


def resident_bin_sha256(resident: dict) -> str:
    """SHA-256 of the bundle's resident.bin: runs of up to 8 consecutive planes packed into one 3,600-byte frame."""
    import numpy as np  # noqa: PLC0415
    from cnn_workloads.cereals_export import resident_frames  # noqa: PLC0415

    frames = resident_frames(resident)
    return hashlib.sha256(np.stack([f for _, _, f in frames]).tobytes()).hexdigest()


def export(net: str) -> dict:
    g = build(net)
    from chip_head_to_head import lltk  # noqa: PLC0415

    rows = lltk.timing(g.b)
    rtl = recorded_launches()[net]
    launches, all_words = [], []
    for i, (launch, row) in enumerate(zip(g.b.launches, rows)):
        words = lltk.deployed_words(launch)
        sha = words_sha256(words)
        if sha != rtl[i]["sha256"] or launch.label != rtl[i]["label"]:
            raise SystemExit(f"{net} launch {i} ({launch.label}): words differ from rtl_launches.csv")
        launches.append(dict(label=launch.label, sha256=sha, cycles_model=row["cycles"],
                             cycles_rtl=int(rtl[i]["cycles_rtl"]), words=[f"{w:08x}" for w in words]))
        all_words += words
    program_sha = words_sha256(all_words)
    if program_sha != recorded_program_sha256()[net]:
        raise SystemExit(f"{net}: program.bin SHA-256 {program_sha} differs from cereals_hostsim_check.csv")
    return dict(
        net=net,
        source=f"cereals-benchmarks experiments/chip_head_to_head programs.program({net!r}), lltk.deployed_words",
        benchmarks_commit=git("rev-parse", "HEAD"),
        benchmarks_changes_in_sources=git("status", "--porcelain", "experiments/chip_head_to_head",
                                          "experiments/cnn_workloads", "experiments/common"),
        command="CEREALS_HW=$PWD PYTHONPATH=simulation:software/common .venv/bin/python "
                "software/cnns/readable/deployed/export_deployed.py",
        program_sha256=program_sha,
        program_sha256_recorded_in="experiments/cnn_workloads/results/cereals_hostsim_check.csv",
        launch_sha256_recorded_in="experiments/chip_head_to_head/results/rtl_launches.csv",
        resident_planes=len(g.b.resident),
        resident_bin_sha256=resident_bin_sha256(g.b.resident),
        model_cycles_total=lltk.total_cycles(rows),
        model_cycles_convention="sum of command cycles plus one queue seam per launch (lltk.total_cycles)",
        launches=launches,
    )


def main() -> None:
    for net in NETS:
        record = export(net)
        (HERE / f"{net}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"{net}: {len(record['launches'])} launches, program.bin {record['program_sha256'][:16]}... "
              f"reproduced; {record['model_cycles_total']} model cycles")


if __name__ == "__main__":
    main()
