from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
import cv2
import os
import numpy as np

from sim.golden_module import NEWS_DIR, ALUOps


def test_threshold(tmp_path):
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

    hw_simulator = FunctionalCPUSimulatorGridNumpy(PPA_size=PPA_size,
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
    hw_simulator.load_image(path=image_path, address=0, depth=10)


    # 1. debug step
    # see the memory state at address 0
    print("Memory state at address 0 before thresholding:")
    print("Address 0 to 7 content:")
    state = hw_simulator.get_memory_state(address=0, depth=10)
    print(state)

    # 2. set all predicates to 1
    hw_simulator.SET_PRED_ALL()

    # 3. subtract 128 from each pixel
    hw_simulator.MOV_Rd_Rs1(dest_addr=10,
                            src1_addr=0,
                            bits_to_process=10)
    hw_simulator.SUB_Rd_Imm(dest_addr=10,
                            Imm=128,
                            bits_to_process=10)

    # 3. debug step
    # check the content of memory at address 10
    print("Memory state at address 10 after subtracting:")
    print("Address 10 to 17 content:")
    state = hw_simulator.get_memory_state_signed(address=10, depth=10)
    print(state)

    # 4. if result < 0, write 0
    hw_simulator.SET_PRED_FROM_ADDR(address=19)
    hw_simulator.MOV_Rd_Imm(dest_addr=0,
                               Imm=0,
                               bits_to_process=10,
                               wait_until_finish=True)

    # 5 if result > 0 write 255
    hw_simulator.INV_PRED()
    hw_simulator.MOV_Rd_Imm(dest_addr=0,
                            Imm=255,
                            bits_to_process=10)

    # final memory state at address 10
    print("Memory state after subtracting and thresholding:")
    print("Address 0 to 7 content:")
    state = hw_simulator.get_memory_state(address=0, depth=8)
    hw_simulator.memory_state_to_image(address=0, depth=8, path=str(tmp_path / "binarized.jpg"))
    print(state)


    print(hw_simulator.get_recorded_program())


def compute_reference_laplacian(input_path, output_path):
    # 1. Load the image in Grayscale
    # Your simulator works on single-channel intensity data
    image = np.load(input_path)

    # 2. Define your specific kernel
    # [ 0, -1,  0]
    # [-1,  4, -1]
    # [ 0, -1,  0]
    kernel = np.array([
        [0, -1, 0],
        [-1, 4, -1],
        [0, -1, 0]
    ])

    # 3. Apply the filter
    # CRITICAL: We use ddepth=cv2.CV_64F (float) because the result can be negative
    # (e.g. 0 - 255 = -255) or exceed 255 (4*255 = 1020).
    # If we used default depth (-1), values would be clamped and result would be wrong.
    laplacian_result = cv2.filter2D(src=image, ddepth=cv2.CV_64F, kernel=kernel)

    # 4. Compute Absolute Value
    # This matches your simulator's logic:
    #   if result < 0: result = -result
    laplacian_abs = np.absolute(laplacian_result)

    # 5. Normalize/Convert back to uint8 for saving
    # We clip values > 255 to 255 and cast to unsigned 8-bit integer
    final_image = np.uint8(np.clip(laplacian_abs, 0, 255))

    # 6. Save the result
    cv2.imwrite(output_path, final_image)
    print(f"Saved reference Laplacian to: {output_path}")
    return

def test_edge_detection(tmp_path):

    """
        Execute the [0, -1, 0]
                    [-1, 4, -1]
                    [0, -1, 0]
                kernel

    :return:
    """

    PPA_size = 10
    N_number_in_grid = 6
    K_bits_at_clk_cycle = 1
    L = 100
    RREG = 10
    register_size    = 12
    WORD_SIZE_ISA = 16
    IMM_WIDTH = 16
    INIT_FILE = ""
    INIT_ZERO = True
    record_program = True

    hw_simulator = FunctionalCPUSimulatorGridNumpy(PPA_size=PPA_size,
                                                   N_number_in_grid=N_number_in_grid,
                                                   K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                                   L=L,
                                                   RREG=RREG,
                                                   WORD_SIZE_ISA=WORD_SIZE_ISA,
                                                   IMM_WIDTH=IMM_WIDTH,
                                                   INIT_FILE=INIT_FILE,
                                                   INIT_ZERO=INIT_ZERO,
                                                   record_program=record_program)

    intensity_dat_addr = 0
    from_south_addr    = 12
    from_north_addr    = 24
    from_west_addr     = 36
    from_east_addr     = 48
    imm_addr           = 60
    destination_addr   = 80

    # 1. load image into memory at address 0 (simulation helper function)
    # load the image into the grid
    image_path = os.path.join("tests", "data", "scene_60x60.npy")

    compute_reference_laplacian(input_path=image_path, output_path=str(tmp_path / "ref_img.jpg"))

    hw_simulator.load_image(path=image_path, address=0, depth=8)
    hw_simulator.memory_state_to_image(address=intensity_dat_addr, depth=register_size, path=str(tmp_path / "inp_img.jpg"))

    hw_simulator.SET_PRED_ALL()

    # shift the data :
    hw_simulator.execute_the_NEWS(Rd=from_south_addr, Rs=intensity_dat_addr, direction=NEWS_DIR.NORTH, bits=register_size)
    hw_simulator.execute_the_NEWS(Rd=from_north_addr, Rs=intensity_dat_addr, direction=NEWS_DIR.SOUTH, bits=register_size)
    hw_simulator.execute_the_NEWS(Rd=from_west_addr, Rs=intensity_dat_addr, direction=NEWS_DIR.EAST, bits=register_size)
    hw_simulator.execute_the_NEWS(Rd=from_east_addr, Rs=intensity_dat_addr, direction=NEWS_DIR.WEST, bits=register_size)

    # mov 0 to 100
    hw_simulator.MOV_Rd_Imm(dest_addr=destination_addr, Imm=0, bits_to_process=register_size)

    # Current - south
    hw_simulator.MOV_Rd_Rs1(dest_addr=imm_addr, src1_addr=intensity_dat_addr, bits_to_process=register_size)
    hw_simulator.SUB_Rd_Rs1(dest_addr=imm_addr, src1_addr=from_south_addr, bits_to_process=register_size)
    hw_simulator.ADD_Rd_Rs1(dest_addr=destination_addr, src1_addr=imm_addr, bits_to_process=register_size)

    # Current - north
    hw_simulator.MOV_Rd_Rs1(dest_addr=imm_addr, src1_addr=intensity_dat_addr, bits_to_process=register_size)
    hw_simulator.SUB_Rd_Rs1(dest_addr=imm_addr, src1_addr=from_north_addr, bits_to_process=register_size)
    hw_simulator.ADD_Rd_Rs1(dest_addr=destination_addr, src1_addr=imm_addr, bits_to_process=register_size)

    # Current - west
    hw_simulator.MOV_Rd_Rs1(dest_addr=imm_addr, src1_addr=intensity_dat_addr, bits_to_process=register_size)
    hw_simulator.SUB_Rd_Rs1(dest_addr=imm_addr, src1_addr=from_west_addr, bits_to_process=register_size)
    hw_simulator.ADD_Rd_Rs1(dest_addr=destination_addr, src1_addr=imm_addr, bits_to_process=register_size)

    # Current - east
    hw_simulator.MOV_Rd_Rs1(dest_addr=imm_addr, src1_addr=intensity_dat_addr, bits_to_process=register_size)
    hw_simulator.SUB_Rd_Rs1(dest_addr=imm_addr, src1_addr=from_east_addr, bits_to_process=register_size)
    hw_simulator.ADD_Rd_Rs1(dest_addr=destination_addr, src1_addr=imm_addr, bits_to_process=register_size)

    # compute the absolute value
    # check for sign and invert if so
    hw_simulator.SET_PRED_FROM_ADDR(address=destination_addr+register_size-1)
    hw_simulator.INV_Rd(dest_addr=destination_addr, bits_to_process=register_size)
    hw_simulator.ADD_Rd_Imm(dest_addr=destination_addr, Imm=1, bits_to_process=register_size)

    print(hw_simulator.get_memory_state(address=destination_addr, depth=register_size))
    hw_simulator.memory_state_to_image(address=destination_addr,depth=register_size, clip=255, path=str(tmp_path / "laplacian.jpg"))

def test_shifting():
    """
        simple test testing the systolic array shift and the patch level shift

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

    hw_simulator = FunctionalCPUSimulatorGridNumpy(PPA_size=PPA_size,
                                                   N_number_in_grid=N_number_in_grid,
                                                   K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                                   L=L,
                                                   RREG=RREG,
                                                   WORD_SIZE_ISA=WORD_SIZE_ISA,
                                                   IMM_WIDTH=IMM_WIDTH,
                                                   INIT_FILE=INIT_FILE,
                                                   INIT_ZERO=INIT_ZERO,
                                                   record_program=record_program)

    hw_simulator.load_image(os.path.join("tests", "data", "init.npy"), 0, 10)

    print()
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.systolic_rotate(dest_addr=0, src_addr=0, bits_to_process=10)

    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.SET_PRED_ALL()

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.NORTH)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.SOUTH)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.SOUTH)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.NORTH)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.EAST)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.WEST)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.WEST)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.patch_rotate(dest_addr=0, src_addr=0, bits_to_process=10, direction=NEWS_DIR.EAST)
    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.systolic_rotate(dest_addr=0, src_addr=0, bits_to_process=10)

    print("\n")
    print(hw_simulator.get_memory_state(0, 10))

    hw_simulator.systolic_rotate(dest_addr=0, src_addr=0, bits_to_process=10)

    print("\n")
    print(hw_simulator.get_memory_state(0, 10))


def test_predicate_imm_setting():
    """
        simple test testing the systolic array shift and the patch level shift

    """

    PPA_size = 2
    N_number_in_grid = 6
    K_bits_at_clk_cycle = 1
    L = 100
    RREG = 10
    WORD_SIZE_ISA = 10
    IMM_WIDTH = 10
    INIT_FILE = ""
    INIT_ZERO = True
    record_program = True

    hw_simulator = FunctionalCPUSimulatorGridNumpy(PPA_size=PPA_size,
                                                   N_number_in_grid=N_number_in_grid,
                                                   K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                                   L=L,
                                                   RREG=RREG,
                                                   WORD_SIZE_ISA=WORD_SIZE_ISA,
                                                   IMM_WIDTH=IMM_WIDTH,
                                                   INIT_FILE=INIT_FILE,
                                                   INIT_ZERO=INIT_ZERO,
                                                   record_program=record_program)

    print(hw_simulator.pred)

    hw_simulator.SETPRED_IMM(imm1=[1,0,1,0,1,0], imm2=[1,1,0,0,1,1], operation=ALUOps.OR)
    print()
    print(hw_simulator.pred)

    hw_simulator.SETPRED_IMM(imm1=[1,0,1,0,1,0], imm2=[1,1,0,0,1,1], operation=ALUOps.AND)
    print()
    print(hw_simulator.pred)

    hw_simulator.SETPRED_IMM(imm1=[1,0,1,0,1,0], imm2=[1,1,0,0,1,1], operation=ALUOps.XOR)
    print()
    print(hw_simulator.pred)

    hw_simulator.SETPRED_IMM(imm1=[1,0,1,0,1,0], imm2=[1,0,1,0,1,0], operation=ALUOps.XOR)
    print()
    print(hw_simulator.pred)
