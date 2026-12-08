
from .golden_module import UnitSimulationInterface, is_valid_word, is_valid_bit, ALUOps, NEWS_DIR
from cocotb.triggers import RisingEdge, FallingEdge, Timer, ReadOnly, Edge
from cocotb.clock import Clock 
from typing import List
import cocotb
from cocotb.types import LogicArray
from enum import Enum
from .utils import build_word_from_int
from sim.rtl_hierarchy import mem_array

class SystemVerilogSinglePatchSimulationWrapper(UnitSimulationInterface):

    def __init__(self,
                 dut,
                 N_number_in_grid: int,
                 K_bits_at_clk_cycle: int,
                 MEM_DEPTH : int,
                 INIT_FILE: str = "",
                 INIT_ZERO: bool = True):

        self.dut = dut
        self.memory_arr = mem_array(self.dut.scratchpad)
        self.N = N_number_in_grid
        self.K = K_bits_at_clk_cycle
        self.MEMORY_SIZE = MEM_DEPTH

        self.ALU_count = self.N * self.N
        self.WORD_SIZE = self.ALU_count * self.K

        self.INIT_FILE = INIT_FILE
        self.INIT_ZERO = INIT_ZERO

        self.cin_state = ['0' for _ in range(self.ALU_count)]
        
        self.c = Clock(self.dut.clk, 5, unit="ns")
        cocotb.start_soon(self.c.start())
        
        self.init_memory()
        self.init_signals()

    def is_value_unknown(self, value : str) -> bool:
        return 'X' in str(value)

    # implement the memory interface
    def init_memory(self):
        if self.INIT_ZERO:
            for addr in range(self.MEMORY_SIZE):
                self.set_word(addr, 0)

    def init_signals(self):
        self.dut.in_valid.value = 0
        
        self.dut.in_instruction_type.value = 0
        self.dut.in_ALU_operation.value = 0
        self.dut.in_state_operation.value = 0

        self.dut.in_dest_addr.value = 0
        self.dut.in_operand.value = 0

        self.dut.in_sel_alu_b_all_ones.value = 0
        self.dut.in_sel_pred_mux_all_ones.value = 0
        self.dut.in_sel_inpa_or_pred_mux.value = 0
        self.set_inputs(from_north = 0, 
                        from_south = 0, 
                        from_east = 0, 
                        from_west = 0)

    def set_inputs(self, from_north = 0, from_south = 0, from_east = 0, from_west = 0):
        self.dut.from_north.value = from_north
        self.dut.from_south.value = from_south
        self.dut.from_east.value = from_east
        self.dut.from_west.value = from_west
        
    async def reset_design(self):
        self.dut.rst_n.value = 0
        self.init_signals()
        for _ in range(4):
            await RisingEdge(self.dut.clk)
        self.dut.rst_n.value = 1
        await RisingEdge(self.dut.clk)
    

    def fetch_word(self, address: int):
        assert address < self.MEMORY_SIZE, "Address exceeds memory size"
        return self.memory_arr[address].value

    def set_word(self, address: int, new_word: int):
        assert address < self.MEMORY_SIZE, "Address exceeds memory size"
        if isinstance(new_word, int):
            self.memory_arr[address].value = new_word
        elif isinstance(new_word, str):
            self.memory_arr[address].value = LogicArray(new_word, range=self.WORD_SIZE)
        elif isinstance(new_word, LogicArray):
            self.memory_arr[address].value = new_word
        elif isinstance(new_word, list):
            self.memory_arr[address].value = LogicArray(''.join(new_word), range=self.WORD_SIZE)
        
    def fetch_PE_Kbits(self, address, PE_index):
        assert PE_index < self.ALU_count, f"PE_index must be in range of [0, {self.ALU_count}]"
        assert address < self.MEMORY_SIZE, "Address exceeds memory size"
        return self.memory_arr[address].value[PE_index]

    def set_PE_Kbits(self, address, PE_index, new_Kbits):
        assert PE_index < self.ALU_count, f"PE_index must be in range of [0, {self.ALU_count}]"
        assert address < self.MEMORY_SIZE, "Address exceeds memory size"
        if isinstance(new_Kbits, int):
            self.memory_arr[address].value[PE_index] = new_Kbits
        elif isinstance(new_Kbits, str):
            self.memory_arr[address].value = LogicArray(new_Kbits, range=self.WORD_SIZE)
        elif isinstance(new_Kbits, LogicArray):
            self.memory_arr[address].value = new_Kbits
        elif isinstance(new_Kbits, list):
            self.memory_arr[address].value = LogicArray(''.join(new_Kbits), range=self.WORD_SIZE)

    async def refresh_mem_after_setting(self):
        await self.issue_bubble()
        
    async def wait_for_next_clock_cycle(self, N):
        for i in range(N):
            await RisingEdge(self.dut.clk)

    async def set_predicate_register(self, predicate):
        self.dut.predicate_reg.value = predicate
        await self.issue_bubble()        
        
    async def wait_clock_cycles(self, num_cycles: int = 1):
        for _ in range(num_cycles):
            await RisingEdge(self.dut.clk)
            
    async def idle_state_for_cycles(self, num_cycles: int = 1):
        for _ in range(num_cycles):
            await self.issue_bubble()

    async def set_predicate_register_bit(self, index: int, value: str):
        
        self.dut.predicate_reg.value = self.dut.predicate_reg.value | (1 << index) if value == '1' else self.dut.predicate_reg.value & ~(1 << index)
        await self.issue_bubble()


    async def set_register_content_single_reg(self, address: int, depth: int, PE_index: int, value: int):
        for bit_position in range(depth):
            h = self.memory_arr[address + bit_position]  
            s = h.value.binstr
            if not s:  
                s = "x" * len(h)
            lst = list(s)
            pos = len(lst) - 1 - PE_index            
            lst[pos] = '1' if (value >> bit_position) & 1 else '0'
            h.setimmediatevalue(LogicArray(''.join(lst))) 

    async def set_register_content_ints(self, address: int, depth: int, values: list[int]):
        """
        values[pe] bit i -> mem[address+i][pe]
        """
        W = len(self.memory_arr[address].value)  # width
        for bit_position in range(depth):
            h = self.memory_arr[address + bit_position]
            s = h.value.binstr or ("x" * W)
            lst = list(s)

            # set all PE bits for this word
            for pe, v in enumerate(values):
                pos = W - 1 - pe
                lst[pos] = '1' if ((v >> bit_position) & 1) else '0'

            h.setimmediatevalue(LogicArray(''.join(lst[::-1])))
    
    async def set_register_content_ints_grid(self,
                                       address : int,
                                       depth : int,
                                       values : List[List[int]]):  
        
        values_new = []
        for i in range(self.N):
            for j in range(self.N):
                values_new.append(values[i][j])
        
        await self.set_register_content_ints(address, depth, values_new)
        
        
    def get_predicate_register(self):
        return self.dut.predicate_reg.value
    
    
    async def issue_S_microinstruction(self, 
                                   ALU_operation : ALUOps,
                                   started_processing_bit : int,
                                   Rd : int, 
                                   Rs : int):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b00,
                                           in_ALU_operation=ALU_operation.value,
                                           in_state_operation=started_processing_bit,
                                           in_dest_addr=Rd,
                                           in_operand=Rs,
                                           in_sel_alu_b_all_ones=0,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0)

    async def issue_SI_microinstruction(self, 
                                   ALU_operation : ALUOps,
                                   started_processing_bit : int,
                                   Rd : int, 
                                   Imm_bit : int):
    
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b01,
                                          in_ALU_operation=ALU_operation.value,
                                          in_state_operation=started_processing_bit,
                                          in_dest_addr=Rd,
                                          in_operand=Imm_bit,
                                          in_sel_alu_b_all_ones=0,
                                          in_sel_pred_mux_all_ones=0,
                                          in_sel_inpa_or_pred_mux=0)
                                   
    async def issue_microinstruction(self,
                                     in_valid, 
                                     in_write_latched_data,
                                     in_instruction_type,
                                     in_ALU_operation,
                                     in_state_operation,
                                     in_dest_addr,
                                     in_operand,
                                     in_sel_alu_b_all_ones,
                                     in_sel_pred_mux_all_ones,
                                     in_sel_inpa_or_pred_mux):

        self.dut.in_valid.value = in_valid
        self.dut.in_write_latched_data.value = in_write_latched_data
        self.dut.in_instruction_type.value = in_instruction_type
        self.dut.in_ALU_operation.value = in_ALU_operation
        self.dut.in_state_operation.value = in_state_operation
        self.dut.in_dest_addr.value = in_dest_addr
        self.dut.in_operand.value = in_operand
        self.dut.in_sel_alu_b_all_ones.value = in_sel_alu_b_all_ones
        self.dut.in_sel_pred_mux_all_ones.value = in_sel_pred_mux_all_ones
        self.dut.in_sel_inpa_or_pred_mux.value = in_sel_inpa_or_pred_mux
    
        await RisingEdge(self.dut.clk)
    
        self.dut.in_valid.value = 0  # De-assert after one cycle
    
    async def issue_bubble(self):
        self.dut.in_valid.value = 0
        self.dut.in_write_latched_data.value = 0
        await RisingEdge(self.dut.clk)
        
    async def mov_bit_microinstruction(self,
                                   Rd : int,
                                   Imm : int):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b01,
                                           in_ALU_operation=ALUOps.AND.value,
                                           in_state_operation=0,
                                           in_dest_addr=Rd,
                                           in_operand=Imm,
                                           in_sel_alu_b_all_ones=1,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 

    async def OR_Imm_microinstruction(self,
                                   Rd : int,
                                   Imm : int):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b01,
                                           in_ALU_operation=ALUOps.OR.value,
                                           in_state_operation=0,
                                           in_dest_addr=Rd,
                                           in_operand=Imm,
                                           in_sel_alu_b_all_ones=0,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 
        
    async def AND_Imm_microinstruction(self,
                                   Rd : int,
                                   Imm : int):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b01,
                                           in_ALU_operation=ALUOps.AND.value,
                                           in_state_operation=0,
                                           in_dest_addr=Rd,
                                           in_operand=Imm,
                                           in_sel_alu_b_all_ones=0,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 

    async def XOR_Imm_microinstruction(self,
                                   Rd : int,
                                   Imm : int):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b01,
                                           in_ALU_operation=ALUOps.XOR.value,
                                           in_state_operation=0,
                                           in_dest_addr=Rd,
                                           in_operand=Imm,
                                           in_sel_alu_b_all_ones=0,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 

    async def ADD_Imm_microinstruction(self,
                                   Rd : int,
                                   Imm : int,
                                   start : bool):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b01,
                                           in_ALU_operation=ALUOps.ADD.value,
                                           in_state_operation=not start,
                                           in_dest_addr=Rd,
                                           in_operand=Imm,
                                           in_sel_alu_b_all_ones=0,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 


    async def SUB_Imm_microinstruction(self,
                                   Rd : int,
                                   Imm : int,
                                   start : bool):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b01,
                                           in_ALU_operation=ALUOps.SUB.value,
                                           in_state_operation=not start,
                                           in_dest_addr=Rd,
                                           in_operand=Imm,
                                           in_sel_alu_b_all_ones=0,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 

    async def mov_Rs_microinstruction(self,
                                      Rd : int,
                                      Rs : int):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b00,
                                           in_ALU_operation=ALUOps.AND.value,
                                           in_state_operation=0,
                                           in_dest_addr=Rd,
                                           in_operand=Rs,
                                           in_sel_alu_b_all_ones=1,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 

    async def mov_not_Rs_microinstruction(self,
                                      Rd : int,
                                      Rs : int):
    
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=0,
                                           in_instruction_type=0b00,
                                           in_ALU_operation=ALUOps.XOR.value,
                                           in_state_operation=0,
                                           in_dest_addr=Rd,
                                           in_operand=Rs,
                                           in_sel_alu_b_all_ones=1,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0) 
                                   
    async def issue_write_instruction(self,
                                      Rd : int,
                                      prefetch_Rs : int = 0):
        
        await self.issue_microinstruction( in_valid=1,
                                           in_write_latched_data=1,
                                           in_instruction_type=0b10,
                                           in_ALU_operation=0,
                                           in_state_operation=0,
                                           in_dest_addr=Rd,
                                           in_operand=prefetch_Rs,
                                           in_sel_alu_b_all_ones=0,
                                           in_sel_pred_mux_all_ones=0,
                                           in_sel_inpa_or_pred_mux=0)
    async def issue_NEWS(self, 
                         Rd,
                         Rs, 
                         direction : NEWS_DIR):
        
        await self.issue_microinstruction(in_valid=1,
                                    in_write_latched_data=1,
                                    in_instruction_type=0b011,
                                    in_ALU_operation=direction.value,
                                    in_state_operation=0,
                                    in_dest_addr=Rd,
                                    in_operand=Rs,
                                    in_sel_alu_b_all_ones=1,
                                    in_sel_pred_mux_all_ones=0,
                                    in_sel_inpa_or_pred_mux=0)

    async def issue_to_north(self,
                         Rd,
                         Rs,
                         from_south=0):
        
        self.set_inputs(from_south=from_south)
        await self.issue_NEWS(Rd, Rs, NEWS_DIR.NORTH)
        
    async def issue_to_south(self,
                         Rd,
                         Rs,
                         from_north=0):
        self.set_inputs(from_north=from_north)
        await self.issue_NEWS(Rd, Rs, NEWS_DIR.SOUTH)
        
    async def issue_to_west(self,
                            Rd,
                            Rs,
                            from_east=0):
        self.set_inputs(from_east=from_east)
        await self.issue_NEWS(Rd, Rs, NEWS_DIR.WEST)
        
    async def issue_to_east(self,
                            Rd,
                            Rs,
                            from_west=0):  
        
        self.set_inputs(from_west=from_west)
        # TODO: can this be done smarter ? 
        await self.issue_S_microinstruction(ALUOps.OR, 0, Rd, Rs)  # dummy instruction to avoid issues
        await self.issue_NEWS(Rd, Rs, NEWS_DIR.EAST)
        
    async def issue_NEWS_instruction(self, Rd, Rs, direction : NEWS_DIR, number_of_bits : int):
        for i in range(number_of_bits):
            if direction == NEWS_DIR.NORTH:
                await self.issue_to_north(Rd + i, Rs + i)
            elif direction == NEWS_DIR.SOUTH:
                await self.issue_to_south(Rd + i, Rs + i)
            elif direction == NEWS_DIR.EAST:
                await self.issue_to_east(Rd + i, Rs + i)
            elif direction == NEWS_DIR.WEST:
                await self.issue_to_west(Rd + i, Rs + i)
            await self.issue_bubble()
        
    async def issue_predicate_imm(self, 
                                  rows : int,
                                  cols : int,
                                  op : ALUOps):
        
        
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b101,
                                          in_ALU_operation=op.value,
                                          in_state_operation=0,
                                          in_dest_addr=rows,
                                          in_operand=cols,
                                          in_sel_alu_b_all_ones=0,
                                          in_sel_pred_mux_all_ones=0,
                                          in_sel_inpa_or_pred_mux=0)
        
    async def issue_predicate_register(self,
                                       Rs : int,
                                       op : ALUOps):
        
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                          in_ALU_operation=op.value,
                                          in_state_operation=0,
                                          in_dest_addr=Rs,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=0,
                                          in_sel_pred_mux_all_ones=0,
                                          in_sel_inpa_or_pred_mux=1)
           
    async def OR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, issue_bubble:bool=True):

        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.OR,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=dest_addr+i,
                                                Rs=src1_addr+i)
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)
            await self.issue_bubble()

        if issue_bubble:
            await self.issue_bubble()
            
    async def OR_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, issue_bubble:bool=True):
        
        if issue_bubble:
            await self.issue_bubble()

        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.OR,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=src1_addr+i,
                                                Rs=src2_addr+i)
            
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)              
            await self.issue_bubble()

      
    async def AND_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, issue_bubble:bool=True):

        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.AND,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=dest_addr+i,
                                                Rs=src1_addr+i)
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)              
            await self.issue_bubble()

        if issue_bubble:
            await self.issue_bubble()
            
    async def AND_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, issue_bubble:bool=True):
        
        if issue_bubble:
            await self.issue_bubble()

        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.AND,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=src1_addr+i,
                                                Rs=src2_addr+i)
            
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)              
            await self.issue_bubble()
    
    async def ADD_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, issue_bubble:bool=True):
    
        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.ADD,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=dest_addr+i,
                                                Rs=src1_addr+i)
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)
            await self.issue_bubble()

        if issue_bubble:
            await self.issue_bubble()
    
            
    async def ADD_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, issue_bubble:bool=True):
        
        if issue_bubble:
            await self.issue_bubble()

        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.ADD,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=src1_addr+i,
                                                Rs=src2_addr+i)
            
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)  
            await self.issue_bubble()
    
    async def SUB_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, issue_bubble:bool=True):

        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.SUB,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=dest_addr+i,
                                                Rs=src1_addr+i)
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)
            await self.issue_bubble()

        if issue_bubble:
            await self.issue_bubble()

            
    async def SUB_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, issue_bubble:bool=True):
        
        if issue_bubble:
            await self.issue_bubble()

        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.SUB,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=src1_addr+i,
                                                Rs=src2_addr+i)
            
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)  
            await self.issue_bubble()
    
    async def XOR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, issue_bubble:bool=True):
    
        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.XOR,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=dest_addr+i,
                                                Rs=src1_addr+i)
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)
            await self.issue_bubble()

        if issue_bubble:
            await self.issue_bubble()

            
    async def XOR_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, issue_bubble:bool=True):
        
        for i in range(0, bits_to_process):
            await self.issue_S_microinstruction(ALUOps.XOR,
                                                started_processing_bit= 0 if i == 0 else 1,
                                                Rd=src1_addr+i,
                                                Rs=src2_addr+i)
            
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)  
            await self.issue_bubble()

        if issue_bubble:
            await self.issue_bubble()

    async def MOV_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, issue_bubble:bool=True):

        for i in range(0, bits_to_process):
            await self.mov_Rs_microinstruction(Rd=dest_addr+i,
                                               Rs=src1_addr+i)
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)    
        if issue_bubble:
            await self.issue_bubble()
                      
    async def NOT_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, issue_bubble:bool=True):

        for i in range(0, bits_to_process):
            await self.mov_not_Rs_microinstruction(Rd=dest_addr+i,
                                                   Rs=src1_addr+i)
            await self.issue_write_instruction(Rd=dest_addr+i,
                                               prefetch_Rs=src1_addr+i+1)              
            await self.issue_bubble()

        if issue_bubble:
            await self.issue_bubble()

    async def INV_Rd(self, dest_addr: int, bits_to_process: int, issue_bubble:bool=True):
        await self.NOT_Rd_Rs1(dest_addr, dest_addr, bits_to_process, issue_bubble)
    
    async def MOV_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, issue_bubble:bool=True,
                         issue_write : bool = True):
            
        for i in range(0, bits_to_process):
            bit = (Imm >> i) & 1
            
            await self.mov_bit_microinstruction(Rd=dest_addr+i,
                                                  Imm=bit)
            
            if issue_write:
                await self.issue_write_instruction(Rd=dest_addr+i,
                                                   prefetch_Rs=0)

        if issue_bubble:
            await self.issue_bubble()
            
    async def OR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, issue_bubble:bool=True, 
                        issue_write : bool = True):
            
        for i in range(0, bits_to_process):
            bit = (Imm >> i) & 1
            
            await self.OR_Imm_microinstruction(Rd=dest_addr+i,
                                                  Imm=bit)

            if issue_write:
                await self.issue_write_instruction(Rd=dest_addr+i,
                                                   prefetch_Rs=0)
                
        if issue_bubble:
            await self.issue_bubble()
    
    async def AND_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, issue_bubble:bool=True,
                        issue_write : bool = True):
            
        for i in range(0, bits_to_process):
            bit = (Imm >> i) & 1
            
            await self.AND_Imm_microinstruction(Rd=dest_addr+i,
                                                  Imm=bit)
            
            if issue_write:
                await self.issue_write_instruction(Rd=dest_addr+i,
                                                   prefetch_Rs=0)

        if issue_bubble:
            await self.issue_bubble()

    
    async def ADD_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, issue_bubble:bool=True,
                        issue_write : bool = True):

        for i in range(0, bits_to_process):
            bit = (Imm >> i) & 1
            
            await self.ADD_Imm_microinstruction(Rd=dest_addr+i,
                                                Imm=bit,
                                                start = (i==0)) 
            if issue_write:
                await self.issue_write_instruction(Rd=dest_addr+i,
                                                   prefetch_Rs=0)

        if issue_bubble:
            await self.issue_bubble()
    
    async def SUB_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, issue_bubble:bool=True,
                        issue_write : bool = True):
        
        for i in range(0, bits_to_process):
            bit = (Imm >> i) & 1
            
            await self.SUB_Imm_microinstruction(Rd=dest_addr+i,
                                                Imm=bit,
                                                start = (i==0)) 
            
            if issue_write:
                await self.issue_write_instruction(Rd=dest_addr+i,
                                                   prefetch_Rs=0)
        
        if issue_bubble:
            await self.issue_bubble()
            
                    
    async def XOR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, issue_bubble:bool=True,
                        issue_write : bool = True):
            
        for i in range(0, bits_to_process):
            bit = (Imm >> i) & 1
            
            await self.XOR_Imm_microinstruction(Rd=dest_addr+i,
                                                  Imm=bit) 

            if issue_write:
                await self.issue_write_instruction(Rd=dest_addr+i,
                                                   prefetch_Rs=0)

        if issue_bubble:
            await self.issue_bubble()
                
    async def SET_PRED_FROM_ADDR(self, address: int, issue_bubble: bool = True):
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                          in_ALU_operation=ALUOps.AND.value,
                                          in_state_operation=0,
                                          in_dest_addr=address,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=0,
                                          in_sel_pred_mux_all_ones=1,
                                          in_sel_inpa_or_pred_mux=1)
        
    
        if issue_bubble:
            await self.issue_bubble()
            
    async def INV_PRED(self):
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                          in_ALU_operation=ALUOps.XOR.value,
                                          in_state_operation=0,
                                          in_dest_addr=0,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=1,
                                          in_sel_pred_mux_all_ones=0,
                                          in_sel_inpa_or_pred_mux=1)
    
    async def AND_PRED_Rs1(self, src1_addr: int):
        await self.issue_predicate_register(src1_addr, ALUOps.AND)
        
        """
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                         in_ALU_operation=ALUOps.AND.value,
                                          in_state_operation=0,
                                          in_dest_addr=src1_addr,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=0,
                                          in_sel_pred_mux_all_ones=0,
                                          in_sel_inpa_or_pred_mux=1)
        """
    
    async def OR_PRED_Rs1(self, src1_addr: int):
        """
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                          in_ALU_operation=ALUOps.OR.value,
                                          in_state_operation=0,
                                          in_dest_addr=src1_addr,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=0,
                                          in_sel_pred_mux_all_ones=0,
                                          in_sel_inpa_or_pred_mux=1)
        """
        await self.issue_predicate_register(src1_addr, ALUOps.OR)

    async def XOR_PRED_Rs1(self, src1_addr: int):
        await self.issue_predicate_register(src1_addr, ALUOps.XOR)
        """
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                          in_ALU_operation=ALUOps.XOR.value,
                                          in_state_operation=0,
                                          in_dest_addr=src1_addr,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=0,
                                          in_sel_pred_mux_all_ones=0,
                                          in_sel_inpa_or_pred_mux=1)
        """
    
    async def SET_PRED_ALL(self):
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                          in_ALU_operation=ALUOps.OR.value,
                                          in_state_operation=0,
                                          in_dest_addr=0,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=1,
                                          in_sel_pred_mux_all_ones=1,
                                          in_sel_inpa_or_pred_mux=1)
            
    async def CLEAR_PRED_ALL(self):
        await self.issue_microinstruction(in_valid=1,
                                          in_write_latched_data=0,
                                          in_instruction_type=0b100,
                                          in_ALU_operation=ALUOps.XOR.value,
                                          in_state_operation=0,
                                          in_dest_addr=0,
                                          in_operand=0,
                                          in_sel_alu_b_all_ones=1,
                                          in_sel_pred_mux_all_ones=1,
                                          in_sel_inpa_or_pred_mux=1)
        
        
    async def execute_signals_for_NEWS_instruction(self, 
                                                   direction : NEWS_DIR,
                                                   dest_addr : int,
                                                   src1_addr  : int,
                                                   from_north : int,
                                                   from_south :int,
                                                   from_east  : int,
                                                   from_west  : int,
                                                   bits_to_process : int,
                                                   issue_bubble: bool = True):
        
        self.set_inputs(from_north=from_north,
                        from_south=from_south,
                        from_east=from_east,
                        from_west=from_west)
        
        await self.issue_NEWS_instruction(Rd=dest_addr,
                                    Rs=src1_addr,
                                    direction=direction,
                                    number_of_bits=bits_to_process)
        
        if  issue_bubble:
            await self.issue_bubble()
