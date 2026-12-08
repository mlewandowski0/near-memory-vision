"""M0 golden-sim Type-2 numerics — the bit-identical anchor the M2 RTL must match.

Covers the new ops/numerics added for Type-2 DSP MAC:
  * fused T2.MAC  (rd += rs1*rs2, the DSP P-reg accumulate)
  * T2.SCALE_CLIP (signed round-half-up >> s, then saturate to width)
  * accumulator wrap at TYPE2_ACC_BITS (24; was 48, a DSP48E2 P-register artefact)
  * DSP_PER_PATCH-parameterised cycle model (bake-off rungs 1/4/8)
"""
import numpy as np

from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
from sim.simulator_ir import Program, Type2Op


def make_sim(ppa=1, n=2):
    return FunctionalCPUSimulatorGridNumpy(
        PPA_size=ppa, N_number_in_grid=n, K_bits_at_clk_cycle=1,
        L=8, RREG=8, WORD_SIZE_ISA=10, IMM_WIDTH=16, record_program=False,
    )


def test_mac_fused_accumulate():
    """rd += rs1*rs2, signed, per lane."""
    sim = make_sim(ppa=1, n=2)
    rs1 = np.array([[3, -4], [5, 7]], dtype=np.int64)
    rs2 = np.array([[2, 6], [-1, 0]], dtype=np.int64)
    sim.type2_mem[0, 0, 10] = rs1
    sim.type2_mem[0, 0, 11] = rs2
    sim.type2_mem[0, 0, 12] = np.full((2, 2), 100, dtype=np.int64)  # acc seed
    sim.load_program(Program().type2(Type2Op.MAC, rd=12, rs1=10, rs2=11, patch_mask=[[1]]))
    sim.execute()
    np.testing.assert_array_equal(sim.type2_mem[0, 0, 12], 100 + rs1 * rs2)


def test_mac_chain_equals_dot_product():
    """A run of MACs accumulates a dot product exactly (the in-channel inner loop)."""
    sim = make_sim(ppa=1, n=2)
    a = [np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]]), np.array([[-1, -2], [0, 9]])]
    b = [np.array([[2, 2], [2, 2]]), np.array([[1, 0], [3, 1]]), np.array([[4, 4], [4, 4]])]
    sim.type2_mem[0, 0, 30] = np.zeros((2, 2), dtype=np.int64)  # acc
    prog = Program()
    for k in range(3):
        sim.type2_mem[0, 0, 10 + k] = a[k].astype(np.int64)
        sim.type2_mem[0, 0, 20 + k] = b[k].astype(np.int64)
        prog.type2(Type2Op.MAC, rd=30, rs1=10 + k, rs2=20 + k, patch_mask=[[1]])
    sim.load_program(prog)
    sim.execute()
    expected = sum(a[k] * b[k] for k in range(3))
    np.testing.assert_array_equal(sim.type2_mem[0, 0, 30], expected)


def test_scale_clip_round_half_up_and_saturate():
    """s=6, int8: temp = (x + 32) >> 6 (arithmetic), then clip to [-128, 127]."""
    sim = make_sim(ppa=1, n=3)
    xs = np.array([[0,     32,   31],
                   [96,   -32,  -33],
                   [8192, 8160, -8256]], dtype=np.int64)
    exp = np.array([[0,    1,    0],     # 0->0, 0.5->1, just-under->0
                    [2,    0,   -1],     # 1.5->2, -0.5->0, just-over-neg->-1
                    [127,  127, -128]],  # +overflow clip, 127.5->clip, -overflow clip
                   dtype=np.int64)
    sim.type2_mem[0, 0, 5] = xs
    sim.load_program(Program().type2(Type2Op.SCALE_CLIP, rd=6, rs1=5, shift=6, width=8, patch_mask=[[1]]))
    sim.execute()
    np.testing.assert_array_equal(sim.type2_mem[0, 0, 6], exp)


def test_scale_clip_width_param():
    """width is configurable (int4 here): clip to [-8, 7]."""
    sim = make_sim(ppa=1, n=2)
    sim.type2_mem[0, 0, 5] = np.array([[0, 7], [8, -100]], dtype=np.int64)
    sim.load_program(Program().type2(Type2Op.SCALE_CLIP, rd=6, rs1=5, shift=0, width=4, patch_mask=[[1]]))
    sim.execute()
    np.testing.assert_array_equal(sim.type2_mem[0, 0, 6], np.array([[0, 7], [7, -8]], dtype=np.int64))


def test_acc_wraps_at_accumulator_width():
    """The accumulator is TYPE2_ACC_BITS-wide signed: (2^(w-1) - 1) + 1 wraps to -2^(w-1).

    Width-agnostic on purpose. It tracks the simulator's TYPE2_ACC_BITS, which in
    turn must track T2_ACCW in rtl/patch_2b.sv (24 bits; was 48, a DSP48E2
    artefact). Hard-coding 48 here would silently stop testing the real hardware
    width the moment the RTL changed.
    """
    sim = make_sim(ppa=1, n=2)
    w = sim.TYPE2_ACC_BITS
    sim.type2_mem[0, 0, 10] = np.full((2, 2), (1 << (w - 1)) - 1, dtype=np.int64)
    sim.type2_mem[0, 0, 11] = np.ones((2, 2), dtype=np.int64)
    sim.load_program(Program().type2(Type2Op.ADD, rd=12, rs1=10, rs2=11, patch_mask=[[1]]))
    sim.execute()
    np.testing.assert_array_equal(
        sim.type2_mem[0, 0, 12], np.full((2, 2), -(1 << (w - 1)), dtype=np.int64)
    )


def test_dsp_per_patch_cycle_model():
    """Elementwise Type-2 op = ceil(N*N / DSP_PER_PATCH) cycles. 36 lanes: 1/4/8 -> 36/9/5."""
    for dsp, expected in [(1, 36), (4, 9), (8, 5)]:
        sim = make_sim(ppa=1, n=6)
        sim.dsp_per_patch = dsp
        sim.type2_mem[0, 0, 0] = np.ones((6, 6), dtype=np.int64)
        sim.type2_mem[0, 0, 1] = np.ones((6, 6), dtype=np.int64)
        sim.load_program(Program().type2(Type2Op.MUL, rd=2, rs1=0, rs2=1, patch_mask=[[1]]))
        sim.execute()
        assert sim.cycle_estimate == expected, f"dsp={dsp}: got {sim.cycle_estimate}, want {expected}"
