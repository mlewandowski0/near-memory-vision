import os
import random
import numpy as np
from sim.functional_cpu_simulator_unit import FunctionalCPUModelUnit, ensure_arr

def test_ctype():
    N_number_in_grid = 6
    K_bits_at_clk_cycle = 1
    ALU_COUNT = N_number_in_grid * N_number_in_grid
    L = 10
    RREG = 10
    WORD_SIZE_ISA = 4
    IMM_WIDTH = 10
    W = N_number_in_grid * N_number_in_grid

    # path = os.path.join("data", f"N={N_number_in_grid}_K={K_bits_at_clk_cycle}_L={L}_RREG={RREG}.npy")
    # INIT_FILE = path
    INIT_FILE = ""
    INIT_ZERO = True

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    whole_pred_reg = hw_system.get_predicate_register()

    assert whole_pred_reg == ensure_arr(0, bits=W), ""

    values = []
    for i in range(5):
        content_at_i = [random.getrandbits(1) for _ in range(ALU_COUNT)]
        hw_system.set_word(i, content_at_i)
        values.append(content_at_i)


    for i in range(5):
        hw_system.SET_PRED_FROM_ADDR(i)
        predicate = hw_system.get_predicate_register()
        assert predicate == values[i]

    hw_system.SET_PRED_ALL()
    register = hw_system.get_predicate_register()
    assert register == [1] * 36, "SET_PRED_ALL() should return all ones"

    hw_system.CLEAR_PRED_ALL()
    register = hw_system.get_predicate_register()
    assert register == [0] * 36, "CLEAR_PRED_ALL() should return all ones"

    for i in range(5):
        hw_system.CLEAR_PRED_ALL()
        hw_system.OR_PRED_Rs1(i)
        register = hw_system.get_predicate_register()
        assert register == values[i], "OR_Pred_Rs1 did not return correct value"

        hw_system.SET_PRED_ALL()
        hw_system.AND_PRED_Rs1(i)
        register = hw_system.get_predicate_register()
        assert register == values[i], "AND_PRED_Rs1 did not return correct value"

        hw_system.XOR_PRED_Rs1(i)
        register = hw_system.get_predicate_register()
        assert register == [0] * ALU_COUNT, "XOR_PRED_Rs1 did not return correct value"

    print(hw_system.get_recorded_program())