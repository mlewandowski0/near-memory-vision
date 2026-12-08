"""Cycle-estimate audit for the functional grid simulator.

These check the functional simulator's issue/stream estimates, calibrated to
production-profile cocotb measurements. They do NOT prove complete-kernel
timing: resource stalls, terminal fences and launch/loop overhead require RTL.

| Instruction class             | Cycles                                  |
|-------------------------------|-----------------------------------------|
| ALU R / RR / SI               | bits                                    |
| Predicate single-bit ops      | 1                                       |
| NEWS shift                    | bits (WEST: 2*bits)                      |
| NOP                           | 1                                       |
| SEXT.PE                       | bits                                    |
| NEG.PE                        | bits                                    |
| ABS.PE                        | bits + 1   (sign-capture + bit-ops)     |
| BROADCAST.PE                  | bits + 1                                |
| BCAST.PATCH.{NW,NE,SW,SE}     | bits                                    |
| LDG.PE                        | PPA_SIZE + 2                            |
| STG.PE / STG_ASYNC.PE issue   | PPA_SIZE + 1                            |
| RED.{SUM,AND,OR,XOR}[.ROW]    | PPA_SIZE + 4 + PPA_SIZE*bits             |

Default 48×48: LDG=10, both STG forms=9 issue, REDUCE=12+8b stream.
Other grid sizes use the model's geometry extrapolation, not measured claims.
"""

import numpy as np
import pytest

from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
from sim.simulator_ir import PatchCorner


def _new_sim(PPA_size=8, N=6, flush=7):
    return FunctionalCPUSimulatorGridNumpy(
        PPA_size=PPA_size, N_number_in_grid=N,
        K_bits_at_clk_cycle=1, L=1000, RREG=10,
        WORD_SIZE_ISA=10, IMM_WIDTH=16,
        INIT_ZERO=True, record_program=True,
        reduction_flush_cycles=flush,
    )


def _cycles_of(fn, *args, **kwargs):
    sim = _new_sim()
    before = sim.cycle_estimate
    fn(sim, *args, **kwargs)
    return sim.cycle_estimate - before


# ---------------------------------------------------------------------------
# ALU R / RR / SI (rtl/patch_2b.sv — instr_type S_TYPE_OP / SI_TYPE_OP)
# Bit-serial: one bit-plane per cycle.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [1, 8, 16, 32])
def test_alu_R_type_is_bits(bits):
    """ADD_Rd_Rs1 over `bits` bit-planes should take exactly `bits` cycles."""
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.ADD_Rd_Rs1(dest_addr=0, src1_addr=10, bits_to_process=bits)
    assert sim.cycle_estimate == bits


@pytest.mark.parametrize("bits", [1, 8, 16, 32])
def test_alu_SI_type_is_bits(bits):
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.ADD_Rd_Imm(dest_addr=0, Imm=5, bits_to_process=bits)
    assert sim.cycle_estimate == bits


# ---------------------------------------------------------------------------
# Predicate single-bit ops (rtl/patch_2b.sv — P_OP / PI_OP, 1 cycle each)
# ---------------------------------------------------------------------------
def test_set_pred_all_is_one_cycle():
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.SET_PRED_ALL()
    assert sim.cycle_estimate == 1


def test_set_pred_from_addr_is_one_cycle():
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.SET_PRED_FROM_ADDR(address=0)
    assert sim.cycle_estimate == 1


def test_inv_pred_is_one_cycle():
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.INV_PRED()
    assert sim.cycle_estimate == 1


# ---------------------------------------------------------------------------
# NEWS shift (rtl/patch_2b.sv — COMM_OP, bit-serial)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [1, 8, 16, 32])
@pytest.mark.parametrize("direction_name", ["NORTH", "EAST", "SOUTH", "WEST"])
def test_news_issue_cost(bits, direction_name):
    from sim.golden_module import NEWS_DIR
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.execute_the_NEWS(Rd=0, Rs=10, direction=getattr(NEWS_DIR, direction_name), bits=bits)
    assert sim.cycle_estimate == bits * (2 if direction_name == "WEST" else 1)


# ---------------------------------------------------------------------------
# NOP, NEG, SEXT, BROADCAST.PE, BCAST.PATCH — all `bits` cycles
# (rtl/sequencer.sv S_OP family + rtl/patch_2b.sv).
# ABS adds 1 extra sign-capture cycle (rtl/patch_2b.sv:188-189).
# ---------------------------------------------------------------------------
def test_nop_is_one_cycle():
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.NOP()
    assert sim.cycle_estimate == 1


@pytest.mark.parametrize("bits", [1, 8, 16, 32])
def test_neg_is_bits(bits):
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.NEG_PE(Rd=0, Rs=10, bits=bits)
    assert sim.cycle_estimate == bits


@pytest.mark.parametrize("bits", [8, 16])
def test_abs_is_bits_plus_one(bits):
    """ABS.PE has a sign-capture cycle followed by `bits` bit-op cycles."""
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.ABS_PE(Rd=0, Rs=10, bits=bits)
    assert sim.cycle_estimate == bits + 1


@pytest.mark.parametrize("bits", [1, 8, 16])
def test_sext_is_bits(bits):
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.SEXT_PE(Rd=10, Rs=0, bits=bits)
    assert sim.cycle_estimate == bits


@pytest.mark.parametrize("bits", [1, 8, 16])
def test_broadcast_pe_is_bits_plus_one(bits):
    """BROADCAST.PE pays a 1-cycle stall while data_buffer's BRAM sync read
    settles (see broadcast_stall_done in rtl/sequencer.sv)."""
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.BROADCAST_PE(Rd=0, mem_src=0, bits=bits)
    assert sim.cycle_estimate == bits + 1


@pytest.mark.parametrize("bits", [1, 8, 16])
@pytest.mark.parametrize("corner", list(PatchCorner))
def test_bcast_patch_is_bits(bits, corner):
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.BROADCAST_PATCH_PE(Rd=0, Rs=10, bits=bits, corner=corner)
    assert sim.cycle_estimate == bits


# ---------------------------------------------------------------------------
# LDG and scheduler-managed STG issue costs; not capture completion latency.
# ---------------------------------------------------------------------------
def test_ldg_pe_matches_rtl_fsm():
    sim = _new_sim()
    # Seed host_input_buffer to allow LDG to extract a plane.
    sim.load_input(np.zeros((sim.TOTAL_H, sim.TOTAL_W), dtype=np.uint8))
    sim.cycle_estimate = 0
    sim.LDG_PE(Rd=0, bit_index=0)
    assert sim.cycle_estimate == 10, (
        f"LDG.PE cycle estimate diverged from RTL FSM trace: "
        f"got {sim.cycle_estimate}, expected 10"
    )


def test_stg_pe_matches_rtl_fsm():
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.STG_PE(Rs=0)
    assert sim.cycle_estimate == 9, (
        f"STG.PE cycle estimate diverged from RTL: "
        f"got {sim.cycle_estimate}, expected 9 issue cycles"
    )


def test_stg_async_pe_matches_rtl_fsm():
    sim = _new_sim()
    sim.cycle_estimate = 0
    sim.STG_ASYNC_PE(Rs=0)
    assert sim.cycle_estimate == 9, (
        f"STG_ASYNC.PE cycle estimate diverged from RTL: "
        f"got {sim.cycle_estimate}, expected 9"
    )


def test_io_cycles_scale_with_grid_width():
    """Check the model's extrapolation; production timing is measured separately."""
    sim = _new_sim(PPA_size=4, N=6)
    assert sim._ldg_cycles_per_op() == 6
    assert sim._stg_cycles_per_op() == 5
    assert sim._stg_async_cycles_per_op() == 5


# ---------------------------------------------------------------------------
# Central reducer stream; late row writes / consumer waits are not modeled.
# ---------------------------------------------------------------------------
def test_red_sum_global_stream_cost():
    sim = _new_sim(flush=7)
    sim.cycle_estimate = 0
    sim.RED_SUM(Rs=0, bits=8)
    assert sim.cycle_estimate == 12 + 8 * 8


@pytest.mark.parametrize("red_fn", ["RED_AND", "RED_OR", "RED_XOR"])
def test_red_logic_global_stream_cost(red_fn):
    sim = _new_sim()
    sim.cycle_estimate = 0
    getattr(sim, red_fn)(Rs=0, bits=8)
    assert sim.cycle_estimate == 12 + 8 * 8


def test_red_sum_row_stream_cost():
    sim = _new_sim(PPA_size=8, flush=7)
    sim.cycle_estimate = 0
    from sim.simulator_ir import Instruction, InstructionKind, ReductionOp
    instr = Instruction(
        kind=InstructionKind.REDUCTION,
        op=ReductionOp.SUM_ROW,
        rd=0, rs1=0, bits=8,
    )
    sim._execute_reduction_instr(instr)
    assert sim.cycle_estimate == 12 + 8 * 8
