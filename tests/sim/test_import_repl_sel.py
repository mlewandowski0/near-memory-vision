"""IMPORT.REPL.SEL (Type-2 sub-op 8, cereals-v1): functional model and cycle model.

RTL: hardware/rtl/patch_1b.sv, tests/rtl/test_type2_import_sel.py (17 cycles per
word against 26 for BCAST.SELECT + BCAST.LOCAL + IMPORT.REPL, measured execute to READY)."""
import numpy as np

from cereals import FabricConfig
from cereals.timing import model_words
from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
from sim.simulator_ir import Program, Type2Op


def _sim():
    return FunctionalCPUSimulatorGridNumpy(PPA_size=2, N_number_in_grid=6, K_bits_at_clk_cycle=1, L=1024, RREG=1,
                                           WORD_SIZE_ISA=10, IMM_WIDTH=10, record_program=False)


def test_sel_equals_bcast_local_then_import_repl_and_advances():
    sim = _sim()
    rng = np.random.default_rng(3)
    values = rng.integers(0, 256, size=(12, 12), dtype=np.uint8)
    for b in range(8):
        sim.mem[b] = (values >> b) & 1
    prog = Program().setp().broadcast_select(34)
    for i in range(3):
        prog.type2(Type2Op.IMPORT_REPL_SEL, rd=100 + i, rs1=0)
    for i, pe in enumerate((34, 35, 0)):
        prog.broadcast_select(pe).broadcast_local(20, 0, 8).type2(Type2Op.IMPORT_REPL, rd=200 + i, rs1=20)
    prog.broadcast_select(34).type2(Type2Op.IMPORT_REPL_SEL, rd=110, rs1=0).type2(Type2Op.IMPORT_REPL_SEL, rd=111, rs1=0)
    sim.load_program(prog)
    sim.execute()
    for i in range(3):
        np.testing.assert_array_equal(sim.type2_mem[:, :, 100 + i], sim.type2_mem[:, :, 200 + i])
    np.testing.assert_array_equal(sim.type2_mem[:, :, 110], sim.type2_mem[:, :, 200])
    assert sim.broadcast_pe_index == 0


def test_cycle_model_17_per_word_against_26():
    cfg = FabricConfig(patch_size=6, patches_per_side=8, bcast_indexed=True, driver_mov_gaps=False)

    def cycles(kind, reps=6):
        p = Program().setp().broadcast_select(0)
        for i in range(reps):
            if kind == "repl":
                p.type2(Type2Op.IMPORT_REPL, rd=100 + 9 * i, rs1=0)
            elif kind == "sel":
                p.type2(Type2Op.IMPORT_REPL_SEL, rd=100 + 9 * i, rs1=0)
            elif kind == "old":
                p.broadcast_select(i).broadcast_local(20, 0, 8).type2(Type2Op.IMPORT_REPL, rd=100 + 9 * i, rs1=20)
        for _ in range(8):
            p.nop()
        return model_words(p.to_words(), cfg, transform_driver=False).command_cycles

    base = cycles("base")
    assert (cycles("sel") - base) / 6 == (cycles("repl") - base) / 6 == 17
    assert (cycles("old") - base) / 6 == 26
