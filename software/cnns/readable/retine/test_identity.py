"""Proof that the readable RETINE CNN program is the measured one, and that it computes the reference network.

    PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/cnns/readable

1. Word identity: every launch of one inference equals the measured bundle's launch, word for word, in order
   (``deployed/retine.json``, whose words reproduce the SHA-256 of the board bundle's ``program.bin`` recorded by
   cereals-benchmarks, and every launch's SHA-256 in ``rtl_launches.csv``).
2. The resident planes equal the bundle's ``resident.bin`` (by its SHA-256).
3. Cycles: the shared cycle model gives every launch the command cycles that the v1 RTL ran.
4. Function: on the first MNIST test digits, the Python functional simulator's three hidden layers (a1, a2, a3)
   and logits equal chip_head_to_head's NumPy integer reference bit for bit.
"""

from __future__ import annotations

import csv
import os

import cnn_common
import pytest
from readable import cost, identity

from retine import program

NET = "retine"
DIGITS = int(os.environ.get("CNN_READABLE_DIGITS", "16"))


@pytest.fixture(scope="module")
def built() -> program.Program:
    return program.build()


def test_launches_are_the_measured_program(built):
    result = identity.check_launches(built.readable_launches(), cnn_common.deployed_run(NET))
    result.raise_if_failed()


def test_frozen_words_reproduce_the_recorded_hashes():
    record = cnn_common.load_deployed(NET)
    words = [int(w, 16) for launch in record["launches"] for w in launch["words"]]
    assert cnn_common.words_sha256(words) == record["program_sha256"]
    for launch in record["launches"]:
        assert cnn_common.words_sha256([int(w, 16) for w in launch["words"]]) == launch["sha256"]
    recorded = cnn_common.EXPERIMENTS / "cnn_workloads" / "results" / "cereals_hostsim_check.csv"
    if not recorded.exists():
        pytest.skip(f"{recorded} not available")
    assert {r["net"]: r["program_sha256"] for r in csv.DictReader(recorded.open())}[NET] == record["program_sha256"]


def test_frozen_words_equal_the_benchmarks_generator():
    """Regenerate the measured program with the benchmarks' own code (read only) and compare with the frozen words."""
    if not (cnn_common.EXPERIMENTS / "chip_head_to_head" / "retine_ll.py").exists():
        pytest.skip("cereals-benchmarks checkout not available")
    programs = cnn_common.benchmarks_module("programs")
    lltk = cnn_common.benchmarks_module("lltk")
    generated = [lltk.deployed_words(launch) for launch in programs.program(NET).b.launches]
    frozen = [[int(w, 16) for w in launch["words"]] for launch in cnn_common.load_deployed(NET)["launches"]]
    assert generated == frozen


def test_resident_planes_are_the_bundle(built):
    record = cnn_common.load_deployed(NET)
    assert len(built.resident) == record["resident_planes"] == built.layout.resident_planes
    assert cnn_common.resident_bin_sha256(built.resident) == record["resident_bin_sha256"]


def test_cycles_equal_the_rtl(built):
    record = cnn_common.load_deployed(NET)
    for launch, deployed in zip(built.launches, record["launches"]):
        assert cost.kernel_cost(launch.words).command_cycles == deployed["cycles_rtl"], launch.name
        assert sum(cnn_common.part_cycles(launch).values()) == deployed["cycles_rtl"]
        assert "?" not in launch.parts, f"{launch.name}: an instruction without a part"
    total = sum(d["cycles_rtl"] for d in record["launches"]) + len(record["launches"])   # one queue seam each
    assert total == record["model_cycles_total"]


def test_logits_equal_the_integer_reference(built):
    try:
        check = cnn_common.functional_check(built, NET, DIGITS)
    except (FileNotFoundError, ModuleNotFoundError, SystemExit) as exc:
        pytest.skip(f"MNIST or the benchmarks reference not available: {exc}")
    assert check.ok, check
    assert check.values_checked["logits"] == 10 * DIGITS


def test_fields_alive_together_never_share_a_plane():
    """``layout.LIVE``: what holds a value during each launch; ``layout.build`` refuses overlaps (and the widths
    of the accumulators must be the ones the weights need, which ``program.build`` checks)."""
    from retine import layout

    built_layout = layout.build()
    for launch, alive in layout.LIVE.items():
        cnn_common.check_disjoint([built_layout[n] for n in alive], launch)
    widths = {k: built_layout[k].bits for k in ("acc1", "acc2", "acc3")}
    assert layout.accumulator_bits(cnn_common.weights(NET)) == widths
