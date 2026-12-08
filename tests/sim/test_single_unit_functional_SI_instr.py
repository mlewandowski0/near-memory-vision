import os
import random
import numpy as np
from sim.functional_cpu_simulator_unit import FunctionalCPUModelUnit, ensure_arr


def ones_of_width(w):
    return (1 << w) - 1

def test_move_4bits_with_predicate():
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


    DEPTH = 4


    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(value=0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    random.seed(10101)
    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    pred_vect = []
    for i in range(ALU_COUNT):
        if random.random() >= 0.5:
            pred_to_set |= (1 << i)
            pred_vect.append(1)
        else:
            pred_vect.append(0)

    hw_system.set_predicate_register(pred_vect)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_vect, f"Predicate register should be {pred_vect}, but got {reg}"

    Imm_addr0 = 0b0001
    Imm_addr5 = 0b0011
    Imm_addr10 = 0b0111
    Imm_addr15 = 0b1111
    Imm_addr20 = 0b1010
    Imm_addr25 = 0b0110
    Imm_addr30 = 0b1001

    hw_system.MOV_Rd_Imm(dest_addr=0, Imm=Imm_addr0, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Imm(dest_addr=5, Imm=Imm_addr5, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Imm(dest_addr=10, Imm=Imm_addr10, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Imm(dest_addr=15, Imm=Imm_addr15, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Imm(dest_addr=20, Imm=Imm_addr20, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Imm(dest_addr=25, Imm=Imm_addr25, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Imm(dest_addr=30, Imm=Imm_addr30, bits_to_process=DEPTH, wait_until_finish=True)

    addresses = [0, 5, 10, 15, 20, 25, 30]
    immediates = [Imm_addr0, Imm_addr5, Imm_addr10, Imm_addr15, Imm_addr20, Imm_addr25, Imm_addr30]

    for addr, imm in zip(addresses, immediates):
        integers = hw_system.get_register_as_int(addr, DEPTH)

        for i, integer in enumerate(integers):
            if pred_vect[i] == 1:
                assert integer == imm, f"At address {addr}, integer index {i}, expected {imm} but got {integer}"
            else:
                assert integer == 0, f"At address {addr}, integer index {i}, expected 0 but got {integer}"

    hw_system.print_whole_memory(partition=False)

    print(hw_system.get_recorded_program())

def test_move_8bits_with_predicate():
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

    DEPTH = 8

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)


    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(value=0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = ensure_arr(ones_of_width(W) - 15, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    content = [i for i in range(36)]
    hw_system.set_register_content_ints(0, DEPTH, content)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values = [0 for _ in range(len(vals_addr_at_0))]
    for i, v in enumerate(reg):
        true_values[i] = int(v) * vals_addr_at_0[i]

    hw_system.MOV_Rd_Rs1(dest_addr=8, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Rs1(dest_addr=16, src1_addr=8, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Rs1(dest_addr=24, src1_addr=16, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Rs1(dest_addr=48, src1_addr=16, bits_to_process=DEPTH, wait_until_finish=True)

    vals_addr_at_8 = hw_system.get_register_as_int(8, DEPTH)
    vals_addr_at_16 = hw_system.get_register_as_int(16, DEPTH)
    vals_addr_at_24 = hw_system.get_register_as_int(24, DEPTH)
    vals_addr_at_48 = hw_system.get_register_as_int(48, DEPTH)

    assert true_values == vals_addr_at_8, f"Values at addr 0 and 8 should be equal, but got {vals_addr_at_0} and {vals_addr_at_8}"
    assert true_values == vals_addr_at_16, f"Values at addr 0 and 16 should be equal, but got {vals_addr_at_0} and {vals_addr_at_16}"
    assert true_values == vals_addr_at_24, f"Values at addr 0 and 24 should be equal, but got {vals_addr_at_0} and {vals_addr_at_24}"
    assert true_values == vals_addr_at_48, f"Values at addr 0 and 48 should be equal, but got {vals_addr_at_0} and {vals_addr_at_48}"

    hw_system.print_whole_memory(partition=False)

def test_move_16bits_with_predicate():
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
    DEPTH = 15

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(ALU_COUNT):
        if i % 2 == 1:
            pred_to_set |= (1 << i)
    pred_to_set = ensure_arr(pred_to_set, W)

    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    content = [i for i in range(36)]
    hw_system.set_register_content_ints(0, DEPTH, content)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values = [0 for _ in range(len(vals_addr_at_0))]
    for i, v in enumerate(reg):
        true_values[i] = int(v) * vals_addr_at_0[i]

    hw_system.MOV_Rd_Rs1(dest_addr=16, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Rs1(dest_addr=32, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Rs1(dest_addr=64, src1_addr=32, bits_to_process=DEPTH, wait_until_finish=True)
    hw_system.MOV_Rd_Rs1(dest_addr=80, src1_addr=64, bits_to_process=DEPTH, wait_until_finish=True)

    vals_addr_at_8 = hw_system.get_register_as_int(16, DEPTH)
    vals_addr_at_32 = hw_system.get_register_as_int(32, DEPTH)
    vals_addr_at_64 = hw_system.get_register_as_int(64, DEPTH)
    vals_addr_at_80 = hw_system.get_register_as_int(80, DEPTH)

    assert true_values == vals_addr_at_8, f"Values at addr 0 and 8 should be equal, but got {vals_addr_at_0} and {vals_addr_at_8}"
    assert true_values == vals_addr_at_32, f"Values at addr 0 and 32 should be equal, but got {vals_addr_at_0} and {vals_addr_at_32}"
    assert true_values == vals_addr_at_64, f"Values at addr 0 and 64 should be equal, but got {vals_addr_at_0} and {vals_addr_at_64}"
    assert true_values == vals_addr_at_80, f"Values at addr 0 and 96 should be equal, but got {vals_addr_at_0} and {vals_addr_at_80}"

    hw_system.print_whole_memory(partition=False)

def test_or_10bits_with_predicate():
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

    DEPTH = 10

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(36):
        if i % 2 == 0:
            pred_to_set |= (1 << i)

    pred_to_set = ensure_arr(pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(2345)
    src_content_init = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_10 = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_20 = [0b1111111111 for i in range(36)]
    content_addr_30 = [0b0000000000 for i in range(36)]
    content_addr_40 = [0b1010101010 for i in range(36)]
    content_addr_50 = [0b0101010101 for i in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_content_init)
    hw_system.set_register_content_ints(10, DEPTH, content_addr_10)
    hw_system.set_register_content_ints(20, DEPTH, content_addr_20)
    hw_system.set_register_content_ints(30, DEPTH, content_addr_30)
    hw_system.set_register_content_ints(40, DEPTH, content_addr_40)
    hw_system.set_register_content_ints(50, DEPTH, content_addr_50)

    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values_at_10 = []
    true_values_at_20 = []
    true_values_at_30 = []
    true_values_at_40 = []
    true_values_at_50 = []

    for i, v in enumerate(reg):
        if v == 0:
            true_values_at_10.append(content_addr_10[i])
            true_values_at_20.append(content_addr_20[i])
            true_values_at_30.append(content_addr_30[i])
            true_values_at_40.append(content_addr_40[i])
            true_values_at_50.append(content_addr_50[i])
        else:
            true_values_at_10.append(content_addr_10[i] | src_content_init[i])
            true_values_at_20.append(content_addr_20[i] | src_content_init[i])
            true_values_at_30.append(content_addr_30[i] | src_content_init[i])
            true_values_at_40.append(content_addr_40[i] | src_content_init[i])
            true_values_at_50.append(content_addr_50[i] | src_content_init[i])

    trues = [true_values_at_10, true_values_at_20, true_values_at_30, true_values_at_40, true_values_at_50]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute NOT instruction
        hw_system.OR_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address 10
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        # check if the values at address 10 are correct
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    hw_system.print_whole_memory(partition=False)
    hw_system.get_recorded_program()

def test_not_4bits_with_predicate():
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

    DEPTH = 4

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)


    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = ones_of_width(W) - 15
    pred_to_set = ensure_arr(pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    content = [i % 16 for i in range(36)]
    hw_system.set_register_content_ints(0, DEPTH, content)
    hw_system.set_register_content_ints(10, DEPTH, content)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values = []
    for i, v in enumerate(reg):
        if v == 0:
            true_values.append(content[i])
        else:
            true_values.append((2 ** DEPTH) - content[i] - 1)

    # execute NOT instruction
    hw_system.NOT_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

    # get the values at address 10
    vals_addr_at_10 = hw_system.get_register_as_int(10, DEPTH)

    # check if the values at address 10 are correct
    assert true_values == vals_addr_at_10, f"Values at addr 0 and 10 should be equal, but got {vals_addr_at_0} and {vals_addr_at_10}"

    # compute the true value for movement from addr 10 to addr 20
    true_values2 = []
    for i, v in enumerate(reg):
        if v == 0:
            true_values2.append(0)
        else:
            true_values2.append(content[i])

    hw_system.NOT_Rd_Rs1(dest_addr=20, src1_addr=10, bits_to_process=DEPTH, wait_until_finish=True)

    data_at_addr_20 = hw_system.get_register_as_int(20, DEPTH)
    assert true_values2 == data_at_addr_20, f"Values at addr 0 and 20 should be equal, but got {vals_addr_at_0} and {data_at_addr_20}"

    hw_system.print_whole_memory(partition=False)

def test_not_10bits_with_predicate():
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

    DEPTH = 10

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = ones_of_width(W) - 15
    pred_to_set = ensure_arr(pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(1234)
    content = [random.getrandbits(DEPTH) for i in range(36)]
    hw_system.set_register_content_ints(0, DEPTH, content)
    hw_system.set_register_content_ints(10, DEPTH, content)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values = []
    for i, v in enumerate(reg):
        if v == 0:
            true_values.append(content[i])
        else:
            true_values.append((2 ** DEPTH) - content[i] - 1)

    # execute NOT instruction
    hw_system.NOT_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

    # get the values at address 10
    vals_addr_at_10 = hw_system.get_register_as_int(10, DEPTH)

    # check if the values at address 10 are correct
    assert true_values == vals_addr_at_10, f"Values at addr 0 and 4 should be equal, but got {vals_addr_at_0} and {vals_addr_at_10}"

    # compute the true value for movement from addr 10 to addr 20
    true_values2 = []
    for i, v in enumerate(reg):
        if v == 0:
            true_values2.append(0)
        else:
            true_values2.append(content[i])

    hw_system.NOT_Rd_Rs1(dest_addr=20, src1_addr=10, bits_to_process=DEPTH, wait_until_finish=True)

    data_at_addr_20 = hw_system.get_register_as_int(20, DEPTH)
    assert true_values2 == data_at_addr_20, f"Values at addr 0 and 20 should be equal, but got {vals_addr_at_0} and {data_at_addr_20}"

    hw_system.print_whole_memory(partition=False)

def test_and_4bits_with_predicate():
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

    DEPTH = 4

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(value=0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(36):
        if i % 2 == 1:
            pred_to_set |= (1 << i)

    pred_to_set = ensure_arr(pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(2345)
    src_content_init = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_10 = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_20 = [0b1111 for i in range(36)]
    content_addr_30 = [0b0000 for i in range(36)]
    content_addr_40 = [0b1010 for i in range(36)]
    content_addr_50 = [0b0101 for i in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_content_init)
    hw_system.set_register_content_ints(10, DEPTH, content_addr_10)
    hw_system.set_register_content_ints(20, DEPTH, content_addr_20)
    hw_system.set_register_content_ints(30, DEPTH, content_addr_30)
    hw_system.set_register_content_ints(40, DEPTH, content_addr_40)
    hw_system.set_register_content_ints(50, DEPTH, content_addr_50)

    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values_at_10 = []
    true_values_at_20 = []
    true_values_at_30 = []
    true_values_at_40 = []
    true_values_at_50 = []

    for i, v in enumerate(reg):
        if v == 0:
            true_values_at_10.append(content_addr_10[i])
            true_values_at_20.append(content_addr_20[i])
            true_values_at_30.append(content_addr_30[i])
            true_values_at_40.append(content_addr_40[i])
            true_values_at_50.append(content_addr_50[i])
        else:
            true_values_at_10.append(content_addr_10[i] & src_content_init[i])
            true_values_at_20.append(content_addr_20[i] & src_content_init[i])
            true_values_at_30.append(content_addr_30[i] & src_content_init[i])
            true_values_at_40.append(content_addr_40[i] & src_content_init[i])
            true_values_at_50.append(content_addr_50[i] & src_content_init[i])

    trues = [true_values_at_10, true_values_at_20, true_values_at_30, true_values_at_40, true_values_at_50]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute NOT instruction
        hw_system.AND_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address 10
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        # check if the values at address 10 are correct
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    hw_system.print_whole_memory(partition=False)

def test_and_10bits_with_predicate():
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

    DEPTH = 10

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)


    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(value=0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(36):
        if i % 2 == 0:
            pred_to_set |= (1 << i)

    pred_to_set = ensure_arr(value=pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(2345)
    src_content_init = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_10 = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_20 = [0b1111111111 for i in range(36)]
    content_addr_30 = [0b0000000000 for i in range(36)]
    content_addr_40 = [0b1010101010 for i in range(36)]
    content_addr_50 = [0b0101010101 for i in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_content_init)
    hw_system.set_register_content_ints(10, DEPTH, content_addr_10)
    hw_system.set_register_content_ints(20, DEPTH, content_addr_20)
    hw_system.set_register_content_ints(30, DEPTH, content_addr_30)
    hw_system.set_register_content_ints(40, DEPTH, content_addr_40)
    hw_system.set_register_content_ints(50, DEPTH, content_addr_50)

    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values_at_10 = []
    true_values_at_20 = []
    true_values_at_30 = []
    true_values_at_40 = []
    true_values_at_50 = []

    for i, v in enumerate(reg):
        if v == 0:
            true_values_at_10.append(content_addr_10[i])
            true_values_at_20.append(content_addr_20[i])
            true_values_at_30.append(content_addr_30[i])
            true_values_at_40.append(content_addr_40[i])
            true_values_at_50.append(content_addr_50[i])
        else:
            true_values_at_10.append(content_addr_10[i] & src_content_init[i])
            true_values_at_20.append(content_addr_20[i] & src_content_init[i])
            true_values_at_30.append(content_addr_30[i] & src_content_init[i])
            true_values_at_40.append(content_addr_40[i] & src_content_init[i])
            true_values_at_50.append(content_addr_50[i] & src_content_init[i])

    trues = [true_values_at_10, true_values_at_20, true_values_at_30, true_values_at_40, true_values_at_50]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute NOT instruction
        hw_system.AND_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address 10
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        # check if the values at address 10 are correct
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    hw_system.print_whole_memory(partition=False)

def test_or_4bits_with_predicate():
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

    DEPTH = 4

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(value=0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(36):
        if i % 2 == 1:
            pred_to_set |= (1 << i)
    pred_to_set = ensure_arr(pred_to_set, bits=W)

    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(2345)
    src_content_init = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_10 = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_20 = [0b1111 for i in range(36)]
    content_addr_30 = [0b0000 for i in range(36)]
    content_addr_40 = [0b1010 for i in range(36)]
    content_addr_50 = [0b0101 for i in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_content_init)
    hw_system.set_register_content_ints(10, DEPTH, content_addr_10)
    hw_system.set_register_content_ints(20, DEPTH, content_addr_20)
    hw_system.set_register_content_ints(30, DEPTH, content_addr_30)
    hw_system.set_register_content_ints(40, DEPTH, content_addr_40)
    hw_system.set_register_content_ints(50, DEPTH, content_addr_50)

    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values_at_10 = []
    true_values_at_20 = []
    true_values_at_30 = []
    true_values_at_40 = []
    true_values_at_50 = []

    for i, v in enumerate(reg):
        if v == 0:
            true_values_at_10.append(content_addr_10[i])
            true_values_at_20.append(content_addr_20[i])
            true_values_at_30.append(content_addr_30[i])
            true_values_at_40.append(content_addr_40[i])
            true_values_at_50.append(content_addr_50[i])
        else:
            true_values_at_10.append(content_addr_10[i] | src_content_init[i])
            true_values_at_20.append(content_addr_20[i] | src_content_init[i])
            true_values_at_30.append(content_addr_30[i] | src_content_init[i])
            true_values_at_40.append(content_addr_40[i] | src_content_init[i])
            true_values_at_50.append(content_addr_50[i] | src_content_init[i])

    trues = [true_values_at_10, true_values_at_20, true_values_at_30, true_values_at_40, true_values_at_50]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute NOT instruction
        hw_system.OR_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address 10
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        # check if the values at address 10 are correct
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    hw_system.print_whole_memory(partition=False)

def test_or_10bits_with_predicate():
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

    DEPTH = 10

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(36):
        if i % 2 == 0:
            pred_to_set |= (1 << i)
    pred_to_set = ensure_arr(pred_to_set, bits=W)

    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(2345)
    src_content_init = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_10 = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_20 = [0b1111111111 for i in range(36)]
    content_addr_30 = [0b0000000000 for i in range(36)]
    content_addr_40 = [0b1010101010 for i in range(36)]
    content_addr_50 = [0b0101010101 for i in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_content_init)
    hw_system.set_register_content_ints(10, DEPTH, content_addr_10)
    hw_system.set_register_content_ints(20, DEPTH, content_addr_20)
    hw_system.set_register_content_ints(30, DEPTH, content_addr_30)
    hw_system.set_register_content_ints(40, DEPTH, content_addr_40)
    hw_system.set_register_content_ints(50, DEPTH, content_addr_50)

    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values_at_10 = []
    true_values_at_20 = []
    true_values_at_30 = []
    true_values_at_40 = []
    true_values_at_50 = []

    for i, v in enumerate(reg):
        if v == 0:
            true_values_at_10.append(content_addr_10[i])
            true_values_at_20.append(content_addr_20[i])
            true_values_at_30.append(content_addr_30[i])
            true_values_at_40.append(content_addr_40[i])
            true_values_at_50.append(content_addr_50[i])
        else:
            true_values_at_10.append(content_addr_10[i] | src_content_init[i])
            true_values_at_20.append(content_addr_20[i] | src_content_init[i])
            true_values_at_30.append(content_addr_30[i] | src_content_init[i])
            true_values_at_40.append(content_addr_40[i] | src_content_init[i])
            true_values_at_50.append(content_addr_50[i] | src_content_init[i])

    trues = [true_values_at_10, true_values_at_20, true_values_at_30, true_values_at_40, true_values_at_50]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute NOT instruction
        hw_system.OR_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address 10
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        # check if the values at address 10 are correct
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    hw_system.print_whole_memory(partition=False)

def test_xor_4bits_with_predicate():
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
    DEPTH = 4

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(36):
        if i % 2 == 1:
            pred_to_set |= (1 << i)
    pred_to_set = ensure_arr(pred_to_set, bits=W)

    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(2345)
    src_content_init = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_10 = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_20 = [0b1111 for i in range(36)]
    content_addr_30 = [0b0000 for i in range(36)]
    content_addr_40 = [0b1010 for i in range(36)]
    content_addr_50 = [0b0101 for i in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_content_init)
    hw_system.set_register_content_ints(10, DEPTH, content_addr_10)
    hw_system.set_register_content_ints(20, DEPTH, content_addr_20)
    hw_system.set_register_content_ints(30, DEPTH, content_addr_30)
    hw_system.set_register_content_ints(40, DEPTH, content_addr_40)
    hw_system.set_register_content_ints(50, DEPTH, content_addr_50)

    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values_at_10 = []
    true_values_at_20 = []
    true_values_at_30 = []
    true_values_at_40 = []
    true_values_at_50 = []

    for i, v in enumerate(reg):
        if v == 0:
            true_values_at_10.append(content_addr_10[i])
            true_values_at_20.append(content_addr_20[i])
            true_values_at_30.append(content_addr_30[i])
            true_values_at_40.append(content_addr_40[i])
            true_values_at_50.append(content_addr_50[i])
        else:
            true_values_at_10.append(content_addr_10[i] ^ src_content_init[i])
            true_values_at_20.append(content_addr_20[i] ^ src_content_init[i])
            true_values_at_30.append(content_addr_30[i] ^ src_content_init[i])
            true_values_at_40.append(content_addr_40[i] ^ src_content_init[i])
            true_values_at_50.append(content_addr_50[i] ^ src_content_init[i])

    trues = [true_values_at_10, true_values_at_20, true_values_at_30, true_values_at_40, true_values_at_50]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute NOT instruction
        hw_system.XOR_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address 10
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        # check if the values at address 10 are correct
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    hw_system.print_whole_memory(partition=False)

def test_xor_10bits_with_predicate():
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

    DEPTH = 10

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = 0
    for i in range(36):
        if i % 2 == 0:
            pred_to_set |= (1 << i)
    pred_to_set = ensure_arr(0, bits=W)

    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    # set the memory
    random.seed(2345)
    src_content_init = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_10 = [random.getrandbits(DEPTH) for i in range(36)]
    content_addr_20 = [0b1111111111 for i in range(36)]
    content_addr_30 = [0b0000000000 for i in range(36)]
    content_addr_40 = [0b1010101010 for i in range(36)]
    content_addr_50 = [0b0101010101 for i in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_content_init)
    hw_system.set_register_content_ints(10, DEPTH, content_addr_10)
    hw_system.set_register_content_ints(20, DEPTH, content_addr_20)
    hw_system.set_register_content_ints(30, DEPTH, content_addr_30)
    hw_system.set_register_content_ints(40, DEPTH, content_addr_40)
    hw_system.set_register_content_ints(50, DEPTH, content_addr_50)

    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    true_values_at_10 = []
    true_values_at_20 = []
    true_values_at_30 = []
    true_values_at_40 = []
    true_values_at_50 = []

    for i, v in enumerate(reg):
        if v == 0:
            true_values_at_10.append(content_addr_10[i])
            true_values_at_20.append(content_addr_20[i])
            true_values_at_30.append(content_addr_30[i])
            true_values_at_40.append(content_addr_40[i])
            true_values_at_50.append(content_addr_50[i])
        else:
            true_values_at_10.append(content_addr_10[i] ^ src_content_init[i])
            true_values_at_20.append(content_addr_20[i] ^ src_content_init[i])
            true_values_at_30.append(content_addr_30[i] ^ src_content_init[i])
            true_values_at_40.append(content_addr_40[i] ^ src_content_init[i])
            true_values_at_50.append(content_addr_50[i] ^ src_content_init[i])

    trues = [true_values_at_10, true_values_at_20, true_values_at_30, true_values_at_40, true_values_at_50]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute NOT instruction
        hw_system.XOR_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address 10
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        # check if the values at address 10 are correct
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    hw_system.print_whole_memory(partition=False)

def test_add_4bits_with_predicate():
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
    DEPTH = 4

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = ones_of_width(W) - 63
    pred_to_set = ensure_arr(pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    random.seed(2345)
    src_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(0, DEPTH, src_contents)

    addr_10_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(10, DEPTH, addr_10_contents)

    addr_20_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(20, DEPTH, addr_20_contents)

    addr_30_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(30, DEPTH, addr_30_contents)

    addr_40_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(40, DEPTH, addr_40_contents)

    addr_50_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(50, DEPTH, addr_50_contents)

    # debug proint

    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    addr_10_after = addr_10_contents.copy()
    addr_20_after = addr_20_contents.copy()
    addr_30_after = addr_30_contents.copy()
    addr_40_after = addr_40_contents.copy()
    addr_50_after = addr_50_contents.copy()

    for i, v in enumerate(reg):
        if v == 1:
            addr_10_after[i] = (addr_10_contents[i] + vals_addr_at_0[i]) & 0b1111
            addr_20_after[i] = (addr_20_contents[i] + vals_addr_at_0[i]) & 0b1111
            addr_30_after[i] = (addr_30_contents[i] + vals_addr_at_0[i]) & 0b1111
            addr_40_after[i] = (addr_40_contents[i] + vals_addr_at_0[i]) & 0b1111
            addr_50_after[i] = (addr_50_contents[i] + vals_addr_at_0[i]) & 0b1111

    trues = [addr_10_after, addr_20_after, addr_30_after, addr_40_after, addr_50_after]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute ADD instruction
        hw_system.ADD_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)

def test_add_10bits_with_predicate():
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

    DEPTH = 10

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = ones_of_width(W) - 63
    pred_to_set = ensure_arr(pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    random.seed(2345)
    src_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(0, DEPTH, src_contents)

    addr_10_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(10, DEPTH, addr_10_contents)

    addr_20_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(20, DEPTH, addr_20_contents)

    addr_30_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(30, DEPTH, addr_30_contents)

    addr_40_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(40, DEPTH, addr_40_contents)

    addr_50_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    hw_system.set_register_content_ints(50, DEPTH, addr_50_contents)

    # debug print
    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    addr_10_after = addr_10_contents.copy()
    addr_20_after = addr_20_contents.copy()
    addr_30_after = addr_30_contents.copy()
    addr_40_after = addr_40_contents.copy()
    addr_50_after = addr_50_contents.copy()

    for i, v in enumerate(reg):
        if v == 1:
            addr_10_after[i] = (addr_10_contents[i] + vals_addr_at_0[i]) & 0b1111111111
            addr_20_after[i] = (addr_20_contents[i] + vals_addr_at_0[i]) & 0b1111111111
            addr_30_after[i] = (addr_30_contents[i] + vals_addr_at_0[i]) & 0b1111111111
            addr_40_after[i] = (addr_40_contents[i] + vals_addr_at_0[i]) & 0b1111111111
            addr_50_after[i] = (addr_50_contents[i] + vals_addr_at_0[i]) & 0b1111111111

    trues = [addr_10_after, addr_20_after, addr_30_after, addr_40_after, addr_50_after]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute ADD instruction
        hw_system.ADD_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)

def test_sub_4bits_with_predicate():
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

    DEPTH = 4

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)


    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = ones_of_width(W)
    pred_to_set = ensure_arr(pred_to_set, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    random.seed(2345)

    src_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_10_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_20_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_30_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_40_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_50_contents = [random.getrandbits(DEPTH) for _ in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_contents)
    hw_system.set_register_content_ints(10, DEPTH, addr_10_contents)
    hw_system.set_register_content_ints(20, DEPTH, addr_20_contents)
    hw_system.set_register_content_ints(30, DEPTH, addr_30_contents)
    hw_system.set_register_content_ints(40, DEPTH, addr_40_contents)
    hw_system.set_register_content_ints(50, DEPTH, addr_50_contents)

    # debug proint

    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    addr_10_after = addr_10_contents.copy()
    addr_20_after = addr_20_contents.copy()
    addr_30_after = addr_30_contents.copy()
    addr_40_after = addr_40_contents.copy()
    addr_50_after = addr_50_contents.copy()

    max_v = 2 ** DEPTH

    for i, v in enumerate(reg):
        if v == 1:
            addr_10_after[i] = (addr_10_contents[i] - vals_addr_at_0[i]) & 0b1111
            addr_20_after[i] = (addr_20_contents[i] - vals_addr_at_0[i]) & 0b1111
            addr_30_after[i] = (addr_30_contents[i] - vals_addr_at_0[i]) & 0b1111
            addr_40_after[i] = (addr_40_contents[i] - vals_addr_at_0[i]) & 0b1111
            addr_50_after[i] = (addr_50_contents[i] - vals_addr_at_0[i]) & 0b1111

    trues = [addr_10_after, addr_20_after, addr_30_after, addr_40_after, addr_50_after]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute ADD instruction
        hw_system.SUB_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        print("vals after : ", vals_addr_at)
        print("true vals : ", true_values)
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)

def test_sub_10bits_with_predicate():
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
    DEPTH = 10

    # initialize the simulation wrapper
    hw_system = FunctionalCPUModelUnit(N_number_in_grid=N_number_in_grid,
                                       K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                       L=L, RREG=RREG,
                                       WORD_SIZE_ISA=WORD_SIZE_ISA,
                                       IMM_WIDTH=IMM_WIDTH,
                                       INIT_FILE=INIT_FILE,
                                       INIT_ZERO=INIT_ZERO)

    # check initial predicate register
    reg = hw_system.get_predicate_register()

    assert reg == ensure_arr(value=0, bits=W), f"Initial predicate register should be 0, but got {reg}"

    # set the predicate register to all ones except last 4 bits
    pred_to_set = ones_of_width(W)
    pred_to_set = ensure_arr(value=0, bits=W)
    hw_system.set_predicate_register(pred_to_set)

    # debug print
    hw_system.print_whole_memory(partition=False)

    random.seed(2345)

    src_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_10_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_20_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_30_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_40_contents = [random.getrandbits(DEPTH) for _ in range(36)]
    addr_50_contents = [random.getrandbits(DEPTH) for _ in range(36)]

    hw_system.set_register_content_ints(0, DEPTH, src_contents)
    hw_system.set_register_content_ints(10, DEPTH, addr_10_contents)
    hw_system.set_register_content_ints(20, DEPTH, addr_20_contents)
    hw_system.set_register_content_ints(30, DEPTH, addr_30_contents)
    hw_system.set_register_content_ints(40, DEPTH, addr_40_contents)
    hw_system.set_register_content_ints(50, DEPTH, addr_50_contents)

    # debug proint
    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)

    # get the predicate register and check if is set correctly
    reg = hw_system.get_predicate_register()
    assert reg == pred_to_set, f"Predicate register should be {pred_to_set}, but got {reg}"

    # compute the true value
    vals_addr_at_0 = hw_system.get_register_as_int(0, DEPTH)
    addr_10_after = addr_10_contents.copy()
    addr_20_after = addr_20_contents.copy()
    addr_30_after = addr_30_contents.copy()
    addr_40_after = addr_40_contents.copy()
    addr_50_after = addr_50_contents.copy()

    max_v = 2 ** DEPTH

    for i, v in enumerate(reg):
        if v == 1:
            addr_10_after[i] = (addr_10_contents[i] - vals_addr_at_0[i]) & 0b1111111111
            addr_20_after[i] = (addr_20_contents[i] - vals_addr_at_0[i]) & 0b1111111111
            addr_30_after[i] = (addr_30_contents[i] - vals_addr_at_0[i]) & 0b1111111111
            addr_40_after[i] = (addr_40_contents[i] - vals_addr_at_0[i]) & 0b1111111111
            addr_50_after[i] = (addr_50_contents[i] - vals_addr_at_0[i]) & 0b1111111111

    trues = [addr_10_after, addr_20_after, addr_30_after, addr_40_after, addr_50_after]
    dest_addresses = [10, 20, 30, 40, 50]

    for dest_addr, true_values in zip(dest_addresses, trues):
        # execute ADD instruction
        hw_system.SUB_Rd_Rs1(dest_addr=dest_addr, src1_addr=0, bits_to_process=DEPTH, wait_until_finish=True)

        # get the values at address
        vals_addr_at = hw_system.get_register_as_int(dest_addr, DEPTH)

        print("vals after : ", vals_addr_at)
        print("true vals : ", true_values)
        assert true_values == vals_addr_at, f"true values were not as expected at address {dest_addr}, got {true_values} and {vals_addr_at}"

    print(f"ADDR 0 : ", hw_system.get_register_as_int(0, DEPTH))
    print(f"ADDR 10 : ", hw_system.get_register_as_int(10, DEPTH))
    print(f"ADDR 20 : ", hw_system.get_register_as_int(20, DEPTH))
    print(f"ADDR 30 : ", hw_system.get_register_as_int(30, DEPTH))
    print(f"ADDR 40 : ", hw_system.get_register_as_int(40, DEPTH))
    print(f"ADDR 50 : ", hw_system.get_register_as_int(50, DEPTH))
    hw_system.print_whole_memory(partition=False)
