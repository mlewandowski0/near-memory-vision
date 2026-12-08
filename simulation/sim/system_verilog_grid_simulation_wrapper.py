from .system_verilog_unit_wrapper import SystemVerilogSingleUnitSimulationWrapper
from .golden_module import GridSimulationInterface
import numpy as np
from cocotb.triggers import RisingEdge, Timer, FallingEdge
from cocotb.clock import Clock
import cocotb
from .golden_module import ALUOps
from typing import List
from .utils import pred_grid_to_int, pred_list_to_int
import matplotlib.pyplot as plt

class SystemVerilogGridSimulationWrapper(GridSimulationInterface):
    def __init__(self,
                 dut,
                 PPA_size : int,
                 N_number_in_grid : int,
                 K_bits_at_clk_cycle : int,
                 L : int,
                 RREG : int,
                 WORD_SIZE_ISA : int,
                 IMM_WIDTH : int,
                 INIT_FILE : str = "",
                 INIT_ZERO : bool = True):
        
        self.dut = dut 
        self.PPA_size = PPA_size
        self.N = N_number_in_grid
        self.K = K_bits_at_clk_cycle
        self.L = L
        self.RREG = RREG
        self.WORD_SIZE_ISA = WORD_SIZE_ISA
        self.IMM_WIDTH = IMM_WIDTH
        self.INIT_FILE = INIT_FILE
        self.INIT_ZERO = INIT_ZERO
        self.units = []
        
        self.MEMORY_SIZE = self.L * self.RREG
        self.ALU_count = self.N * self.N 
        self.WORD_SIZE = self.ALU_count * self.K
        
        self.total_ALU_X = self.PPA_size * self.N
        self.total_ALU_Y = self.PPA_size * self.N
        
        self.WORD_SIZE_WIDTH = (2 ** WORD_SIZE_ISA) - 1
        
        for y in range(PPA_size):
            row = []
            for x in range(PPA_size):
                row.append(SystemVerilogSingleUnitSimulationWrapper(dut=self.dut.ROW[x].COL[y].u_unit,
                                                                N_number_in_grid=N_number_in_grid,
                                                                K_bits_at_clk_cycle=K_bits_at_clk_cycle,
                                                                L=L, RREG=RREG,
                                                                WORD_SIZE_ISA=WORD_SIZE_ISA,
                                                                IMM_WIDTH=IMM_WIDTH,
                                                                INIT_FILE=INIT_FILE,
                                                                INIT_ZERO=INIT_ZERO))
            self.units.append(row)
            
        # setup clock 
        clock = Clock(self.dut.clk, 10, unit="ns")
        cocotb.start_soon(clock.start())  # Start the clock
        if hasattr(self.dut, "clk2x"):
            cocotb.start_soon(Clock(self.dut.clk2x, 5, unit="ns").start())
    

    async def load_image(self, path : str, address : int, depth : int):
        img = np.load(path)
        shape = img.shape 
        
        assert shape[0] == self.total_ALU_Y, "Image height does not match total ALU Y size"
        assert shape[1] == self.total_ALU_X, "Image width does not match total ALU X size"
        
        for y in range(self.PPA_size):
            for x in range(self.PPA_size):
                sub_image = img[y*self.N:(y+1)*self.N, x*self.N:(x+1)*self.N]
                
                await self.units[y][x].set_register_content_ints_grid(address=address,
                                                                      depth=depth,
                                                                      values=sub_image)

        await self.refresh_mem_after_setting()
        
    async def refresh_mem_after_setting(self):
        await RisingEdge(self.dut.clk)
                
    def get_memory_state(self, address : int, depth : int):
        all_data = []
        
        for y in range(self.PPA_size):
            row = []
            for x in range(self.PPA_size):
                unit_data = self.units[y][x].get_register_as_int(address = address, depth = depth, grid=True)
                row.append(unit_data)
            all_data.append(np.concatenate(row, axis=1))
        
        return np.concatenate(all_data, axis=0)    

    def save_memory_state_as_image(self, address : int, depth : int, path : str):
        state = self.get_memory_state(address, depth)
        plt.imsave(path, state, cmap='gray', vmin=0, vmax=(2**depth) - 1)
    
    def set_write_enable_at_yx(self, write_enable : bool, y : int, x : int):
        self.units[y][x].set_pred_imm_wen(write_enable)
    
    def clear_write_enables(self):
        self.set_write_enables(False)
                
    def set_write_enables(self, write_enable : bool):
        for y in range(self.PPA_size):
            for x in range(self.PPA_size):
                self.units[y][x].set_pred_imm_wen(write_enable)
                
    def set_write_enable_grid(self, arr): 
        for y in range(self.PPA_size):
            for x in range(self.PPA_size):
                self.units[y][x].set_pred_imm_wen(arr[y][x])
    
    
    async def set_all_predicates_from_int(self, new_predicate : int):
        self.set_write_enables(True)
        self.dut.pred_imm.value = new_predicate
        await RisingEdge(self.dut.clk)
        self.clear_write_enables()
        await RisingEdge(self.dut.clk)
                
    async def set_all_predicates_from_grid(self, new_predicate : List[List[int]]):
        new_predicate_int = pred_grid_to_int(new_predicate)
        await self.set_all_predicates_from_int(new_predicate_int)

    async def set_all_predicates_from_list(self, new_predicate : List[int]):
        new_predicate_int = pred_list_to_int(new_predicate)
        await self.set_all_predicates_from_int(new_predicate_int)
                    
    async def set_predicate_register_at_yx(self, new_predicate :int, y : int, x : int):
        
        assert 0 <= y < self.PPA_size, "Y coordinate out of range"
        assert 0 <= x < self.PPA_size, "X coordinate out of range"
        
        unit = self.units[y][x]
        self.clear_write_enables()
        self.set_write_enable_at_yx(True, y, x)
        await unit.set_predicate_register(new_predicate)   
        self.clear_write_enables()

    async def set_predicate_list_register_at_yx(self, new_predicate : List[int], y : int, x : int):
        assert len(new_predicate) == self.ALU_count, "Predicate list length does not match ALU count"
        
        new_predicate_int = pred_list_to_int(new_predicate)
        
        assert 0 <= y < self.PPA_size, "Y coordinate out of range"
        assert 0 <= x < self.PPA_size, "X coordinate out of range"
        
        unit = self.units[y][x]
        self.clear_write_enables()
        self.set_write_enable_at_yx(True, y, x)
        await unit.set_predicate_register(new_predicate_int)   
        self.clear_write_enables()

    async def set_predicate_grid_register_at_yx(self, new_predicate : List[List[int]], y : int, x : int):
        assert len(new_predicate) == self.N, "Predicate grid Y size does not match N"
        for row in new_predicate:
            assert len(row) == self.N, "Predicate grid X size does not match N"
        
        new_predicate_int = pred_grid_to_int(new_predicate)
        
        assert 0 <= y < self.PPA_size, "Y coordinate out of range"
        assert 0 <= x < self.PPA_size, "X coordinate out of range"
        
        unit = self.units[y][x]
        self.clear_write_enables()
        self.set_write_enable_at_yx(True, y, x)
        await unit.set_predicate_register(new_predicate_int)   
        self.clear_write_enables()
     
    def get_register_as_int_at_yx(self, address, depth, y, x, grid=False):
        
        assert 0 <= y < self.PPA_size, "Y coordinate out of range"
        assert 0 <= x < self.PPA_size, "X coordinate out of range"
        
        unit = self.units[y][x]
        
        return unit.get_register_as_int(address, depth, grid)
        
    def setup_signals(self):
        self.dut.rst_n.value                     = 0
        self.dut.start.value                     = 0
        self.dut.operation.value                 = 0
        self.dut.is_type_S.value                 = 0
        self.dut.is_type_SI.value                = 0
        self.dut.is_type_R.value                 = 0
        self.dut.is_type_RI.value                = 0
        self.dut.is_NEWS.value                   = 0
        self.dut.NEWS_direction.value            = 0
        self.dut.type2_dest.value                = 0
        self.dut.type2_src1.value                = 0
        self.dut.type2_src2.value                = 0
        self.dut.how_many_bits_to_process.value  = 0
        self.dut.immediate.value                 = 0
        self.dut.is_type_CI.value                = 0
        self.dut.is_type_C.value                 = 0
        self.dut.pred_imm.value                  = 0
        self.dut.alu_b_all_ones.value            = 0
    
        self.dut.from_north.value                = [0]*self.PPA_size
        self.dut.from_east.value                 = [0]*self.PPA_size
        self.dut.from_south.value                = [0]*self.PPA_size
        self.dut.from_west.value                 = [0]*self.PPA_size
    
    async def reset_device(self):
        self.dut.rst_n.value = 0
        await RisingEdge(self.dut.clk)
        self.dut.rst_n.value = 1
        await RisingEdge(self.dut.clk)
        
    async def execute_signals_for_S_instruction(self,
                                                opcode: ALUOps,
                                                dest_addr: int,
                                                src1_addr: int,
                                                bits_to_process: int,
                                                alu_b_all_ones: bool,
                                                wait_until_finish : bool = True):
        
        assert dest_addr < self.MEMORY_SIZE, "Destination address exceeds memory size"
        assert src1_addr < self.MEMORY_SIZE, "Source 1 has to be taken from memory, and needs to be from memory size"
        assert bits_to_process <= self.WORD_SIZE_WIDTH, f"bits_to_process must be less than or equal to {self.WORD_SIZE_WIDTH}"
        assert bits_to_process >= 0, "bits_to_process must be greater than 0"
        
        # set the control signals 
        self.dut.is_type_S.value                    = 1
        self.dut.is_type_SI.value                   = 0
        self.dut.is_type_R.value                    = 0
        self.dut.is_type_RI.value                   = 0        
        self.dut.is_type_CI.value                   = 0
        self.dut.is_type_C.value                    = 0

        self.dut.operation.value                    = opcode.value
        self.dut.how_many_bits_to_process.value     = bits_to_process
        self.dut.type2_dest.value                   = dest_addr
        self.dut.type2_src1.value                   = src1_addr
        self.dut.alu_b_all_ones.value               = 1 if alu_b_all_ones else 0
        self.dut.start.value                        = 1
        
        await RisingEdge(self.dut.clk)
        
        self.dut.start.value = 0
        await RisingEdge(self.dut.clk)
        
        if wait_until_finish:
            await RisingEdge(self.dut.finished_instruction)
            await FallingEdge(self.dut.finished_instruction)

    async def OR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.OR,
                                                        dest_addr=dest_addr,
                                                        src1_addr=src1_addr,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)

    async def AND_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.AND,
                                                        dest_addr=dest_addr,
                                                        src1_addr=src1_addr,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)

    async def ADD_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.ADD,
                                                        dest_addr=dest_addr,
                                                        src1_addr=src1_addr,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)

    async def SUB_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.SUB,
                                                        dest_addr=dest_addr,
                                                        src1_addr=src1_addr,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)

    async def MOV_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.AND,
                                                        dest_addr=dest_addr,
                                                        src1_addr=src1_addr,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=True,
                                                        wait_until_finish=wait_until_finish)

    async def XOR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.XOR,
                                                        dest_addr=dest_addr,
                                                        src1_addr=src1_addr,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)

    async def NOT_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.XOR,
                                                        dest_addr=dest_addr,
                                                        src1_addr=src1_addr,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=True,
                                                        wait_until_finish=wait_until_finish)

    async def INV_Rd(self, dest_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_S_instruction(opcode=ALUOps.XOR,
                                                        dest_addr=dest_addr,
                                                        src1_addr=0,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=True,
                                                        wait_until_finish=wait_until_finish)

    async def execute_signals_for_SI_instruction(self,
                                                opcode: ALUOps,
                                                dest_addr: int,
                                                immediate: int,
                                                bits_to_process: int,
                                                alu_b_all_ones: bool,
                                                wait_until_finish : bool = True):

        assert dest_addr < self.MEMORY_SIZE, "Destination address exceeds memory size"
        assert immediate < 2**self.IMM_WIDTH, "immediate has to be smaller than IMM_WIDTH"
        assert bits_to_process < self.IMM_WIDTH, f"bits_to_process must be less than or equal to the size of immediate (is {self.IMM_WIDTH})"
        assert bits_to_process >= 0, "bits_to_process must be greater than 0"

        # set the control signals
        self.dut.is_type_S.value                    = 0
        self.dut.is_type_SI.value                   = 1
        self.dut.is_type_R.value                    = 0
        self.dut.is_type_RI.value                   = 0        
        self.dut.is_type_C.value                    = 0
        self.dut.is_type_CI.value                   = 0
        
        self.dut.operation.value                    = opcode.value
        self.dut.how_many_bits_to_process.value     = bits_to_process
        self.dut.type2_dest.value                   = dest_addr
        self.dut.immediate.value                    = immediate
        self.dut.alu_b_all_ones.value               = 1 if alu_b_all_ones else 0
        self.dut.start.value                        = 1
        await RisingEdge(self.dut.clk)
        
        self.dut.start.value = 0
        await RisingEdge(self.dut.clk)
        
        if wait_until_finish:
            await RisingEdge(self.dut.finished_instruction)
            await FallingEdge(self.dut.finished_instruction)

    async def MOV_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_SI_instruction(opcode=ALUOps.AND,
                                                        dest_addr=dest_addr,
                                                        immediate=Imm,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=True,
                                                        wait_until_finish=wait_until_finish)

    async def OR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_SI_instruction(opcode=ALUOps.OR,
                                                        dest_addr=dest_addr,
                                                        immediate=Imm,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)
        
    async def AND_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_SI_instruction(opcode=ALUOps.AND,
                                                        dest_addr=dest_addr,
                                                        immediate=Imm,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)
    
    async def ADD_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_SI_instruction(opcode=ALUOps.ADD,
                                                        dest_addr=dest_addr,
                                                        immediate=Imm,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)
        

    async def SUB_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_SI_instruction(opcode=ALUOps.SUB,
                                                        dest_addr=dest_addr,
                                                        immediate=Imm,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)
    
    async def XOR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        await self.execute_signals_for_SI_instruction(opcode=ALUOps.XOR,
                                                        dest_addr=dest_addr,
                                                        immediate=Imm,
                                                        bits_to_process=bits_to_process,
                                                        alu_b_all_ones=False,
                                                        wait_until_finish=wait_until_finish)
    
    
    async def execute_signals_for_C_instruction(self, address, 
                                                alu_b_all_ones,
                                                pred_mux_all_ones,
                                                opcode: ALUOps):
        assert address < self.MEMORY_SIZE, "Address exceeds memory size"

        # set the control signals
        self.dut.is_type_S.value                    = 0
        self.dut.is_type_SI.value                   = 0
        self.dut.is_type_R.value                    = 0
        self.dut.is_type_RI.value                   = 0
        self.dut.is_type_C.value                    = 1
        self.dut.is_type_CI.value                   = 0

        self.dut.is_NEWS.value                      = 0
        self.dut.NEWS_direction.value               = 0

        
        self.dut.type2_dest.value                   = address
        self.dut.type2_src1.value                   = 0        
                
        self.dut.how_many_bits_to_process.value     = 10


        self.dut.operation.value                    = opcode.value
        self.dut.alu_b_all_ones.value               = 1 if alu_b_all_ones else 0
        self.dut.pred_mux_all_ones.value            = 1 if pred_mux_all_ones else 0


        self.dut.start.value                        = 1
        await RisingEdge(self.dut.clk)
        self.dut.start.value = 0

        await RisingEdge(self.dut.finished_instruction)
        await FallingEdge(self.dut.finished_instruction)
        
        
    async def SET_PRED_FROM_ADDR(self, address: int):
        await self.execute_signals_for_C_instruction(address=address,
                                                     alu_b_all_ones=False,
                                                     pred_mux_all_ones=True,
                                                     opcode=ALUOps.AND)
    
    async def INV_PRED(self):
        await self.execute_signals_for_C_instruction(address=0,
                                                     alu_b_all_ones=True,
                                                     pred_mux_all_ones=False,
                                                     opcode=ALUOps.XOR)
        
    async def AND_PRED_Rs1(self, src1_addr: int):
        await self.execute_signals_for_C_instruction(address=src1_addr,
                                                     alu_b_all_ones=False,
                                                     pred_mux_all_ones=False,
                                                     opcode=ALUOps.AND)
    
    async def OR_PRED_Rs1(self, src1_addr: int):
        await self.execute_signals_for_C_instruction(address=src1_addr,
                                                     alu_b_all_ones=False,
                                                     pred_mux_all_ones=False,
                                                     opcode=ALUOps.OR)
        
    async def XOR_PRED_Rs1(self, src1_addr: int):
        await self.execute_signals_for_C_instruction(address=src1_addr,
                                                     alu_b_all_ones=False,
                                                     pred_mux_all_ones=False,
                                                     opcode=ALUOps.XOR)
        
    async def SET_PRED_ALL(self):
        await self.execute_signals_for_C_instruction(address=0,
                                                     alu_b_all_ones=True,
                                                     pred_mux_all_ones=True,
                                                     opcode=ALUOps.AND)
        
    async def CLEAR_PRED_ALL(self):
        await self.execute_signals_for_C_instruction(address=0,
                                                     alu_b_all_ones=True,
                                                     pred_mux_all_ones=True,
                                                     opcode=ALUOps.XOR)
    
    