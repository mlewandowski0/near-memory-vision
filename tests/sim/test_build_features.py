"""Builds without SYS.STEP / PATCH.E (iob60, hardware/rtl).

The 10 x 10 single-BRAM io-boost image removes the systolic step (CEREALS_NO_SYSTOLIC) and the patch move
(CEREALS_NO_PATCH_MOVE). Its RTL retires such a word as a one-cycle NOP and sets the sticky REMOVED_OP status
(tests/rtl/removed_ops_test.py). The Python model must reject those instructions for that build, and the native
host simulator must treat them as the RTL does and abort in strict mode -- never run them silently.
"""
from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sim.build_features import RemovedInstructionError, build_without, removed_features, word_feature
from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
from sim.simulator_ir import Instruction, InstructionKind, Program, Type2Op

from tests.sim.test_hostsim_isa_differential import (  # noqa: F401  (session fixture)
    DATA_WORDS, MAGIC, NPE, PLANES, ROOT, _state, hostsim_differential_binary)


def _patch_e():
    return Program().patch_hops(2).patch_move(rd=100, rs1=200, bits=4)


def _sys_step():
    return Program().type2(Type2Op.SYS_STEP, rd=0, rs1=0)


def test_default_build_keeps_everything():
    assert removed_features() == frozenset() or os.getenv("CEREALS_NO_SYSTOLIC") or os.getenv("CEREALS_NO_PATCH_MOVE")
    with build_without():
        assert len(_patch_e().to_words()) == 2
        assert len(_sys_step().to_words()) == 1


def test_python_model_rejects_removed_words_when_encoding():
    with build_without("systolic", "patch_move"):
        with pytest.raises(RemovedInstructionError, match="PATCH.E"):
            Program().patch_hops(2).to_words()
        with pytest.raises(RemovedInstructionError, match="PATCH.E"):
            Program().patch_move(rd=100, rs1=200, bits=4).to_words()
        with pytest.raises(RemovedInstructionError, match="SYS.STEP"):
            _sys_step().to_words()
        # SYS.INIT / SYS.DRAIN are START / SCALE_CLIP: ordinary Type-2 ops in this build
        assert len(Program().type2(Type2Op.START, rd=0, rs1=0).to_words()) == 1
        assert len(Program().type2(Type2Op.SCALE_CLIP, rd=0, rs1=0).to_words()) == 1
    with build_without("systolic"):
        assert len(_patch_e().to_words()) == 2          # only the removed feature is refused


def test_python_model_rejects_removed_words_when_executing():
    sim = FunctionalCPUSimulatorGridNumpy(PPA_size=8, N_number_in_grid=6, K_bits_at_clk_cycle=1, L=1024, RREG=1,
                                          WORD_SIZE_ISA=10, IMM_WIDTH=10, record_program=False, trace_enabled=False)
    with build_without("patch_move"):
        with pytest.raises(RemovedInstructionError):
            sim._execute_instruction(Instruction(InstructionKind.PATCH_HOPS, imm=2, bits=1))


def test_environment_selects_the_build(monkeypatch):
    monkeypatch.setenv("CEREALS_NO_SYSTOLIC", "1")
    monkeypatch.delenv("CEREALS_NO_PATCH_MOVE", raising=False)
    assert removed_features() == {"systolic"}
    with pytest.raises(RemovedInstructionError):
        _sys_step().to_words()


def test_word_classifier():
    with build_without():
        hops, move = _patch_e().to_words()
        (step,) = _sys_step().to_words()
    assert word_feature(hops) == word_feature(move) == "patch_move"
    assert word_feature(step) == "systolic"
    assert word_feature(0) is None
    assert word_feature(move, after_repeat_header=True) is None


def _run_hostsim(binary: Path, tmp_path: Path, words: list[int], env_extra: dict) -> np.ndarray:
    initial = _state(4242)
    words_array = np.asarray(words, dtype="<u4")
    inp, out = tmp_path / "in.bin", tmp_path / "out.bin"
    with inp.open("wb") as stream:
        stream.write(struct.pack("<III", MAGIC, len(words_array), 1))
        words_array.tofile(stream)
        np.ascontiguousarray(initial.memory, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.predicate, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.capture, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.input_frame, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.data_buffer, dtype="<u4").tofile(stream)
    env = {k: v for k, v in os.environ.items() if k not in ("CEREALS_SIM_STRICT", "CEREALS_NO_SYSTOLIC",
                                                              "CEREALS_NO_PATCH_MOVE")}
    env.update(CEREALS_SIM_CYCLES="0", **env_extra)
    proc = subprocess.run([str(binary), str(inp), str(out)], cwd=ROOT, env=env, check=True,
                          capture_output=True, text=True, timeout=60)
    assert "REMOVED INSTRUCTION" in proc.stderr
    raw = np.fromfile(out, dtype=np.uint8)
    assert raw.size == PLANES * NPE + 2 * NPE + 4 * DATA_WORDS
    assert np.array_equal(raw[:PLANES * NPE].reshape(PLANES, 48, 48), initial.memory), "removed word changed state"
    return raw


def test_hostsim_retires_removed_words_as_nops(hostsim_differential_binary: Path, tmp_path: Path):
    with build_without():
        words = _patch_e().to_words() + _sys_step().to_words()
    _run_hostsim(hostsim_differential_binary, tmp_path, words,
                 {"CEREALS_NO_SYSTOLIC": "1", "CEREALS_NO_PATCH_MOVE": "1"})


def test_hostsim_strict_mode_aborts_on_removed_words(hostsim_differential_binary: Path, tmp_path: Path):
    with build_without():
        words = _sys_step().to_words()
    with pytest.raises(subprocess.CalledProcessError):
        _run_hostsim(hostsim_differential_binary, tmp_path, words,
                     {"CEREALS_NO_SYSTOLIC": "1", "CEREALS_SIM_STRICT": "1"})
