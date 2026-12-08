from sim.functional_gpu_simulator_grid import FunctionalGPUSimulatorGridCupy
import os

def test_threshold():
    """
        Execute thresholding on an image : load the image into the grid, then execute thresholding

        Program :

        - 1. Load Image (8-bit) into memory at addresss 0
        - 2. set the predicate to all 1s
        - 3. subtract 128 from each pixel
        - 4. if result < 0, write 0
        - 5. otherwise, write 255

    """

    PPA_size = 3
    N_number_in_grid = 6
    K_bits_at_clk_cycle = 1
    L = 100
    RREG = 10
    WORD_SIZE_ISA = 10
    IMM_WIDTH = 10
    INIT_FILE = ""
    INIT_ZERO = True
    record_program = True

    hw_simulator = FunctionalGPUSimulatorGridCupy(PPA_size=PPA_size,
                                                   N_number_in_grid=N_number_in_grid,
                                                   K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                                   L=L,
                                                   RREG=RREG,
                                                   WORD_SIZE_ISA=WORD_SIZE_ISA,
                                                   IMM_WIDTH=IMM_WIDTH,
                                                   INIT_FILE=INIT_FILE,
                                                   INIT_ZERO=INIT_ZERO,
                                                   record_program=record_program)

    # 1. load image into memory at address 0 (simulation helper function)
    # load the image into the grid
    image_path = os.path.join("tests", "data", "glyph_18x18.npy")
    hw_simulator.load_image(path=image_path, address=0, depth=8)


    # 1. debug step
    # see the memory state at address 0
    print("Memory state at address 0 before thresholding:")
    print("Address 0 to 7 content:")
    state = hw_simulator.get_memory_state(address=0, depth=8)
    print(state)

    # 2. set all predicates to 1
    hw_simulator.SET_PRED_ALL()

    # 3. subtract 128 from each pixel
    hw_simulator.MOV_Rd_Rs1(dest_addr=10,
                            src1_addr=0,
                            bits_to_process=8)
    hw_simulator.SUB_Rd_Imm(dest_addr=10,
                            Imm=128,
                            bits_to_process=8)

    # 3. debug step
    # check the content of memory at address 10
    print("Memory state at address 10 after subtracting:")
    print("Address 10 to 17 content:")
    state = hw_simulator.get_memory_state(address=10, depth=8)
    print(state)

    # 4. if result < 0, write 0
    hw_simulator.SET_PRED_FROM_ADDR(address=17)
    hw_simulator.MOV_Rd_Imm(dest_addr=0,
                               Imm=0,
                               bits_to_process=8,
                               wait_until_finish=True)

    # 5 if result > 0 write 255
    hw_simulator.INV_PRED()
    hw_simulator.MOV_Rd_Imm(dest_addr=0,
                            Imm=255,
                            bits_to_process=8)

    # final memory state at address 10
    print("Memory state after subtracting and thresholding:")
    print("Address 0 to 7 content:")
    state = hw_simulator.get_memory_state(address=0, depth=8)
    print(state)


    print(hw_simulator.get_recorded_program())
