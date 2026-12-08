import os
import random
import numpy as np
from sim.functional_cpu_simulator_unit import FunctionalCPUModelUnit, ensure_arr
from sim.golden_module import NEWS_DIR


def test_NEWS_north_pred_all():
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
    hw_system.SET_PRED_ALL()
    whole_pred_reg = hw_system.get_predicate_register()

    arr = [[0,1,2,3,4,5],
           [6,7,8,9,10,11],
           [12,13,14,15,16,17],
           [18,19,20,21,22,23],
           [24,25,26,27,28,29],
           [30, 31,32,33,34,35]]

    expected = [[6,7,8,9,10,11],
                [12,13,14,15,16,17],
                [18,19,20,21,22,23],
                [24,25,26,27,28,29],
                [30, 31,32,33,34,35],
                [0, 0, 0, 0, 0, 0]]

    hw_system.set_register_content_ints_grid(address=0,
                                             depth=6,
                                             values=arr)


    hw_system.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.NORTH, bits=6)

    dest = hw_system.get_register_as_int(address=10, depth=10, grid=True)
    assert dest == expected, "the move to north is not done correctly"
    print(hw_system.get_recorded_program())

def test_NEWS_south_pred_all():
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
    hw_system.SET_PRED_ALL()
    whole_pred_reg = hw_system.get_predicate_register()

    arr = [[0,1,2,3,4,5],
           [6,7,8,9,10,11],
           [12,13,14,15,16,17],
           [18,19,20,21,22,23],
           [24,25,26,27,28,29],
           [30, 31,32,33,34,35]]

    expected = [[0,0,0,0,0,0],
                [0,1,2,3,4,5],
                [6,7,8,9,10,11],
                [12,13,14,15,16,17],
                [18,19,20,21,22,23],
                [24,25,26,27,28,29],]

    hw_system.set_register_content_ints_grid(address=0,
                                             depth=6,
                                             values=arr)


    hw_system.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.SOUTH, bits=6)

    dest = hw_system.get_register_as_int(address=10, depth=10, grid=True)
    assert dest == expected, "the move to north is not done correctly"
    print(hw_system.get_recorded_program())

def test_NEWS_west_pred_all():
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
    hw_system.SET_PRED_ALL()
    whole_pred_reg = hw_system.get_predicate_register()

    arr = [[0,1,2,3,4,5],
           [6,7,8,9,10,11],
           [12,13,14,15,16,17],
           [18,19,20,21,22,23],
           [24,25,26,27,28,29],
           [30, 31,32,33,34,35]]

    expected = [[1,2,3,4,5, 0],
                [7,8,9,10,11, 0],
                [13,14,15,16,17, 0],
                [19,20,21,22,23, 0],
                [25,26,27,28,29, 0],
                [31,32,33,34,35, 0]]


    hw_system.set_register_content_ints_grid(address=0,
                                             depth=6,
                                             values=arr)


    hw_system.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.WEST, bits=6)

    dest = hw_system.get_register_as_int(address=10, depth=10, grid=True)
    assert dest == expected, "the move to north is not done correctly"
    print(hw_system.get_recorded_program())

def test_NEWS_east_pred_all():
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
    hw_system.SET_PRED_ALL()
    whole_pred_reg = hw_system.get_predicate_register()

    arr = [[0,1,2,3,4,5],
           [6,7,8,9,10,11],
           [12,13,14,15,16,17],
           [18,19,20,21,22,23],
           [24,25,26,27,28,29],
           [30, 31,32,33,34,35]]

    expected = [[0,0,1,2,3,4],
               [0,6,7,8,9,10],
               [0,12,13,14,15,16],
               [0,18,19,20,21,22],
               [0,24,25,26,27,28],
               [0,30, 31,32,33,34]]



    hw_system.set_register_content_ints_grid(address=0,
                                             depth=6,
                                             values=arr)


    hw_system.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.EAST, bits=6)

    dest = hw_system.get_register_as_int(address=10, depth=10, grid=True)
    assert dest == expected, "the move to north is not done correctly"
    print(hw_system.get_recorded_program())