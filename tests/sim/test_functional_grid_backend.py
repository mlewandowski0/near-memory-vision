import json

import numpy as np

from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
from sim.golden_module import ALUOps, NEWS_DIR
from sim.simulator_ir import (
    Instruction,
    InstructionKind,
    PredicateStateOp,
    Program,
    ReductionOp,
    Type2Op,
)


def make_sim(ppa=2, n=2):
    return FunctionalCPUSimulatorGridNumpy(
        PPA_size=ppa,
        N_number_in_grid=n,
        K_bits_at_clk_cycle=1,
        L=8,
        RREG=8,
        WORD_SIZE_ISA=10,
        IMM_WIDTH=16,
        record_program=False,
    )


def test_import_without_plotting_and_register_setter():
    sim = make_sim(ppa=1, n=2)
    sim.set_register_content_single_reg(0, 4, 2, 7)
    flat = sim.get_memory_state(0, 4).reshape(-1)
    assert flat[2] == 7
    assert np.sum(flat) == 7


def test_predicate_store_eval_and_ldg_predication():
    sim = make_sim(ppa=1, n=2)
    sim.CLEAR_PRED_ALL()
    sim.MOV_Rd_Imm(0, 3, 2)
    sim.EVALP_OP(0, 1, ALUOps.XOR)
    assert int(sim.pred.sum()) == 0

    sim.SET_PRED_ALL()
    sim.SET_ADDR_FROM_PRED(5)
    assert int(sim.mem[5].sum()) == sim.ALU_count

    sim.CLEAR_PRED_ALL()
    sim.mem[6] = 0
    sim.LDG_DATA(np.ones((sim.TOTAL_H, sim.TOTAL_W), dtype=np.uint8))
    sim.LDG_PE(6)
    assert int(sim.mem[6].sum()) == 0

    sim.SET_PRED_ALL()
    sim.LDG_PE(6)
    assert int(sim.mem[6].sum()) == sim.ALU_count


def test_reductions_are_predicate_masked_and_word_wise():
    sim = make_sim(ppa=1, n=2)
    sim.SET_PRED_ALL()
    values = np.array([[1, 2], [3, 7]], dtype=np.int64)
    sim.set_register_content_ints_grid(0, 3, values)
    sim.pred = np.array([[1, 0], [1, 0]], dtype=np.uint8)

    assert sim.RED_SUM(0, 3) == 4
    assert sim.RED_OR(0, 3) == 3
    assert sim.RED_XOR(0, 3) == 2
    assert sim.RED_AND(0, 3) == 1


def test_program_backend_execute_write_instruction_and_trace(tmp_path):
    sim = make_sim(ppa=1, n=2)
    program = Program().movi(0, 5, 3).clrp().reduction(ReductionOp.SUM, 0, 3)
    sim.load_program(program)
    sim.write_instruction(1, Instruction(InstructionKind.PREDICATE_STATE, op=PredicateStateOp.SET))
    sim.execute()

    assert sim.last_reduction_result == 20
    assert sim.cycle_estimate >= 3 + 1 + 3
    assert len(sim.trace) == 3
    assert sim.trace[-1]["instruction"]["kind"] == "reduction"

    out = tmp_path / "trace.jsonl"
    sim.export_trace_jsonl(out)
    lines = out.read_text().splitlines()
    assert json.loads(lines[0])["source"] == "functional"
    assert json.loads(lines[-1])["last_reduction"]["result"] == 20


def test_news_and_snapshot_include_debug_state():
    sim = make_sim(ppa=1, n=2)
    sim.SET_PRED_ALL()
    sim.set_register_content_ints_grid(0, 2, [[1, 2], [3, 0]])
    sim.execute_the_NEWS(4, 0, NEWS_DIR.NORTH, 2)
    np.testing.assert_array_equal(sim.get_memory_state(4, 2), np.array([[3, 0], [0, 0]], dtype=np.uint64))

    snap = sim.snapshot({"bitplanes": [4], "registers": [{"address": 4, "depth": 2}]})
    assert snap["backend"] == "numpy-functional"
    assert "4" in snap["bitplanes"]
    assert "4:2" in snap["registers"]
    assert snap["last_news"]["direction"] == "NORTH"


def test_type2_import_compute_export_patch_mask():
    sim = make_sim(ppa=2, n=2)
    sim.SET_PRED_ALL()
    values = np.arange(sim.TOTAL_H * sim.TOTAL_W, dtype=np.int64).reshape(sim.TOTAL_H, sim.TOTAL_W)
    sim.set_register_content_ints_grid(0, 5, values)

    mask = [[1, 0], [0, 1]]
    program = Program()
    program.type2(Type2Op.IMPORT_T1, rd=10, rs1=0, bits=5, patch_mask=mask)
    program.type2(Type2Op.PATCH_SUM, rd=11, rs1=10, patch_mask=mask)
    program.type2(Type2Op.EXPORT_T1, rd=20, rs1=11, bits=8, patch_mask=mask)
    sim.load_program(program)
    sim.execute()

    exported = sim.get_memory_state(20, 8)
    expected = np.zeros_like(exported)
    expected[:2, :2] = np.sum(values[:2, :2])
    expected[2:, 2:] = np.sum(values[2:, 2:])
    np.testing.assert_array_equal(exported, expected)
    assert sim.last_type2_details["op"] == "export_t1"
