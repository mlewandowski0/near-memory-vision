"""Self-tests of the shared readable tools against the recorded deployed programs.

    PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/common/readable
"""

from __future__ import annotations

import csv

import pytest

from readable import cost, disasm, identity, paths, trace

TRACES = ["dip", "pyrlk", "gbp", "pixelrnn", "fvit_x2tokf_p6", "fvit_x2tokf_p3"]
LAUNCHES_CSV = paths.TRACES.parent / "results" / "launches.csv"


@pytest.mark.parametrize("name", TRACES)
def test_cost_reproduces_recorded_v1_cycles(name):
    """cost.kernel_cost equals the RTL-exact command cycles recorded for every launch of every workload."""
    if not LAUNCHES_CSV.exists():
        pytest.skip(f"{LAUNCHES_CSV} not available")
    recorded = [r for r in csv.DictReader(LAUNCHES_CSV.open()) if r["trace"] == name]
    run = trace.load(paths.trace_path(name))
    assert len(recorded) == len(run.launches)
    for launch, row in zip(run.launches, recorded):
        assert launch.program == row["program"]
        assert cost.kernel_cost(run.words(launch)).command_cycles == int(row["command_cycles_v1"])


@pytest.mark.parametrize("name", TRACES)
def test_every_instruction_has_a_group(name):
    run = trace.load(paths.trace_path(name))
    for words in run.programs.values():
        for mnemonic in disasm.mnemonics(words):
            cost.group_of(mnemonic)


def test_identity_detects_a_changed_word():
    run = trace.load(paths.trace_path("dip"))
    readable = [("s", f"k{i}", list(run.words(i))) for i in range(len(run.launches))]
    assert identity.check_launches(readable, run).ok
    readable[3][2][5] ^= 1
    result = identity.check_launches(readable, run)
    assert not result.ok and result.mismatches[0][0] == 3 and result.mismatches[0][2].pc == 5


def test_keyword_builder_matches_a_deployed_dip_kernel():
    """The public KernelBuilder emits the same words as the C++ generator (DIP's first layout kernel)."""
    from cereals import KernelBuilder

    b = KernelBuilder("k_start", reserved_planes=())
    nf, f, m, i8 = (b.reg(n, 1, address=a) for n, a in (("NF", 3), ("F", 61), ("M", 0), ("I8", 21)))
    b.setp()
    with b.repeat(16, destination_stride=63, source_stride=63):
        b.not_(nf, f)
    with b.repeat(16, destination_stride=63, source_stride=63):
        b.mov(m, f)
    with b.repeat(16, destination_stride=63, source_stride=0):
        b.movi(i8, 0)
    run = trace.load(paths.trace_path("dip"))
    assert identity.compare_words(b.build().rtl_words(cost.V1), run.words(0)) is None
