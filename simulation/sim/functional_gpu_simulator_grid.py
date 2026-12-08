from .golden_module import GridSimulationInterface, ALUOps, NEWS_DIR
import numpy as np
from typing import List
import matplotlib.pyplot
import numpy as np
try:
    import cupy as cp
    HAS_GPU = True
except ImportError:
    HAS_GPU = False

class FunctionalGPUSimulatorGridCupy(GridSimulationInterface):
    """fast functional CPU simulator that threats the entrie grid as one numpy tensor

    """

    def __init__(self,
                 PPA_size: int,
                 N_number_in_grid: int,
                 K_bits_at_clk_cycle: int,
                 L: int,
                 RREG: int,
                 WORD_SIZE_ISA: int,
                 IMM_WIDTH: int,
                 INIT_FILE: str = "",
                 INIT_ZERO: bool = True,
                 record_program = True,
                 use_gpu = True):

        assert K_bits_at_clk_cycle == 1, "The simulator works now only for bit-serial architecture"

        if use_gpu and HAS_GPU:
            self.xp = cp  # 'xp' is a common convention for "numpy or cupy"
            self.on_gpu = True
        else:
            self.xp = np
            self.on_gpu = False

        self.PPA_size = PPA_size
        self.N = N_number_in_grid
        self.K = K_bits_at_clk_cycle
        self.L = L
        self.RREG = RREG
        self.WORD_SIZE_ISA = WORD_SIZE_ISA
        self.IMM_WIDTH = IMM_WIDTH

        # Dimensions of the full grid
        self.TOTAL_H = PPA_size * N_number_in_grid
        self.TOTAL_W = PPA_size * N_number_in_grid

        self.MEMORY_SIZE = L * RREG
        self.ALU_count = self.TOTAL_H * self.TOTAL_W

        # state tensor of shape [Memory depth, total height, total width]
        self.mem = self.xp.zeros((self.MEMORY_SIZE, self.TOTAL_H, self.TOTAL_W), dtype=self.xp.int8)

        # predicate register plane (Height, Wdith)
        self.pred = self.xp.zeros((self.TOTAL_H, self.TOTAL_W), dtype=self.xp.uint8)

        # Carry state plane (height, width_ for stateful ALU ops
        self.carry = self.xp.zeros((self.TOTAL_H, self.TOTAL_W), dtype=self.xp.int8)

        # Initialization
        if not INIT_ZERO and INIT_FILE:
            self._load_init_file(INIT_FILE)

        self.record_program = record_program
        self.executed_program = []

    def _load_init_file(self, path):
        # Implementation depends on file format, assuming numpy dump
        data = self.xp.load(path)
        # Resize/Reshape logic here if needed
        pass

    def _run_alu_op(self, dest_addr, d_plane, s_plane, op_type, first_bit):
        """
        Perform the alu op
        :param dest_addr: destination address
        :param d_plane: destination plane
        :param s_plane: scalar plane or immediate
        :param op_type: what operation to perform
        :param first_bit: is first bit
        :return:
        """

        # calculate input carry (for ADD/SUB)
        if op_type == ALUOps.ADD:
            cin = 0 if first_bit else self.carry
        elif op_type == ALUOps.SUB:
            cin = 1 if first_bit else self.carry
        else:
            cin = self.carry

        if op_type == ALUOps.OR:
            res = d_plane | s_plane

        elif op_type == ALUOps.AND:
            res = d_plane & s_plane

        elif op_type == ALUOps.XOR:
            res = d_plane ^ s_plane

        elif op_type == ALUOps.ADD:

            total = d_plane + s_plane + cin
            res = total & 0b1

            # update carry
            self.carry = (total >> 1)

        elif op_type == ALUOps.SUB:
            inv_s = 1 - s_plane

            total = d_plane + inv_s + cin
            res = total % 2

            # Update Carry (State)
            self.carry = total // 2

        # write back with predicate
        current_mem_val = self.mem[dest_addr]
        self.mem[dest_addr] = self.xp.where(self.pred == 1, res, current_mem_val)

    def execute_S_type(self, dest_addr, src1_addr, bits_to_process, dest_all_ones, op):
        for i in range(bits_to_process):
            dest_addr_i = dest_addr + i
            src_addr_i = src1_addr + i

            s_plane = self.mem[src_addr_i]

            if dest_all_ones:
                d_plane = 1
            else:
                d_plane = self.mem[dest_addr_i]

            self._run_alu_op(dest_addr=dest_addr_i,
                               d_plane=d_plane,
                               s_plane=s_plane,
                               op_type=op,
                               first_bit=(i == 0))

    def OR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"OR_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            op=ALUOps.OR)

    def AND_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"AND_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            op=ALUOps.AND)

    def ADD_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"ADD_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            op=ALUOps.ADD)

    def SUB_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"SUB_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            op=ALUOps.SUB)

    def MOV_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"MOV_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=True,
                            op=ALUOps.AND)

    def XOR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"XOR_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            op=ALUOps.XOR)

    def NOT_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"NOT_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=True,
                            op=ALUOps.XOR)


    def execute_SI_type(self, dest_addr, immediate, bits_to_process, dest_all_ones, op):
        for i in range(bits_to_process):
            imm_bit = (immediate >> i) & 1

            dest_addr_i = dest_addr + i

            if dest_all_ones:
                d_plane = 1
            else:
                d_plane = self.mem[dest_addr_i]

            self._run_alu_op(dest_addr=dest_addr_i,
                             d_plane=d_plane,
                             s_plane=imm_bit,
                             op_type=op,
                             first_bit=(i==0))

    def INV_Rd(self, dest_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"INV_Rd dest={dest_addr} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             immediate=(2 ** bits_to_process) - 1,
                             bits_to_process=bits_to_process,
                             dest_all_ones=True,
                             op=ALUOps.XOR)

    def MOV_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"MOV_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=True,
                             op=ALUOps.AND)

    def OR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"OR_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             op=ALUOps.OR)

    def AND_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"AND_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             op=ALUOps.AND)

    def ADD_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"ADD_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             op=ALUOps.ADD)

    def SUB_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"SUB_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             op=ALUOps.SUB)

    def XOR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        if self.record_program:
            self.executed_program.append(f"XOR_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             op=ALUOps.XOR)

    def _execute_news_step(self, Rd, Rs, direction):
        src = self.mem[Rs]
        shifted = self.xp.zeros_like(src)

        if direction == NEWS_DIR.NORTH:
            shifted = self.xp.roll(src, shift=-1, axis=0)
            shifted[-1, :] = 0
        elif direction == NEWS_DIR.SOUTH:
            shifted = self.xp.roll(src, shift=1, axis=0)
            shifted[0, :] = 0
        elif direction == NEWS_DIR.EAST:
            shifted = self.xp.roll(src, shift=1, axis=1)
            shifted[:, 0] = 0
        elif direction == NEWS_DIR.WEST:
            shifted = self.xp.roll(src, shift=-1, axis=1)
            shifted[:, -1] = 0

        old_val = self.mem[Rd]
        self.mem[Rd] = self.xp.where(self.pred == 1, shifted, old_val)

    def execute_the_NEWS(self, Rd, Rs, direction, bits):
        for i in range(bits):
            self._execute_news_step(Rd + i, Rs + i, direction)

    def load_image(self, path, address, depth):
        img = self.xp.load(path)

        for i in range(depth):
            bit_plane = (img >> i) & 1
            self.mem[address + i] = bit_plane

    def SET_PRED_FROM_ADDR(self, address: int):
        if self.record_program:
            self.executed_program.append(f"SET_PRED addr={address}")

        self.pred = self.mem[address]

    def INV_PRED(self):
        if self.record_program:
            self.executed_program.append(f"INVPRED")
        self.pred = 1 - self.pred

    def AND_PRED_Rs1(self, src1_addr: int):
        if self.record_program:
            self.executed_program.append(f"AND pred src1_addr={src1_addr}")

        self.pred = self.pred & self.mem[src1_addr]

    def OR_PRED_Rs1(self, src1_addr: int):
        if self.record_program:
            self.executed_program.append(f"OR pred src1_addr={src1_addr}")

        self.pred = self.pred | self.mem[src1_addr]

    def XOR_PRED_Rs1(self, src1_addr: int):
        if self.record_program:
            self.executed_program.append(f"XOR pred src1_addr={src1_addr}")
        self.pred = self.pred ^ self.mem[src1_addr]

    def SET_PRED_ALL(self):
        if self.record_program:
            self.executed_program.append(f"SETPRED")

        self.pred = self.xp.ones_like(self.pred)

    def CLEAR_PRED_ALL(self):
        if self.record_program:
            self.executed_program.append(f"CLEARPRED")

        self.pred = self.xp.zeros_like(self.pred)

    def get_memory_state(self, address, depth):
        data = (self.mem[address:address + depth]).transpose(1, 2, 0)
        b = (1 << self.xp.arange(0, depth))[None, None]
        return self.xp.sum(data * b, axis=-1)

    def get_recorded_program(self) -> str:
        program_str = []
        for i, instr in enumerate(self.executed_program):
            program_str.append(f"{i} : {instr}")

        return "\n".join(program_str)