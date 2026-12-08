"""The C++ estimate must retain the RTL-calibrated optional fence deltas."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest
from sim.simulator_ir import Program, ReductionOp

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ required")
    output = tmp_path_factory.mktemp("hostsim-issue") / "check"
    host = ROOT / "hardware/fpga/hostsim/driver48"
    subprocess.run([
        compiler, "-O1", "-std=c++17", "-DCEREALS_HOST_SIM",
        "-DCEREALS_IMEM_WORDS=8192", "-DCEREALS_KC_BASE=64",
        "-I", str(ROOT / "hardware/fpga/hostsim/xinc"), "-I", str(host),
        str(ROOT / "tests/sim/hostsim_issue_register_main.cpp"),
        str(ROOT / "hardware/fpga/hostsim/sim_backend.cpp"), "-o", str(output),
    ], check=True, capture_output=True, text=True)
    return output


@pytest.mark.parametrize("program,delta", [
    (Program().setp().movi(rd=0, imm=7, bits=8), 0),
    (Program().setp().stg(rs1=0, bit_index=0), 1),
    (Program().setp().stg_async(rs1=0, bit_index=0), 1),
    (Program().setp().reduction(ReductionOp.SUM, rs1=0, bits=8, slot=0), 1),
    (Program().setp().reduction(ReductionOp.SUM_ROW, rs1=0, bits=8, slot=0), 1),
    (Program().setp().reduction(ReductionOp.SUM, rs1=0, bits=8, slot=0)
     .broadcast(rd=40, mem_src=0, bits=8), 1),
    (Program().setp().stg(rs1=0, bit_index=0).stg(rs1=1, bit_index=1), 2),
])
def test_optional_fence(binary, program, delta):
    cycles = []
    for enabled in ("0", "1"):
        env = dict(os.environ, CEREALS_SIM_ISSUE_REG=enabled,
                   CEREALS_SIM_CYCLES="1", CEREALS_SIM_STRICT="1")
        output = subprocess.run(
            [str(binary), *[f"{word:x}" for word in program.to_words()]],
            env=env, check=True, capture_output=True, text=True, timeout=30,
        ).stdout
        cycles.append(int(re.search(r"ISSUE_MODEL_CYCLES=(\d+)", output)[1]))
    assert cycles[1] - cycles[0] == delta
