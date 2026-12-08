from .golden_module import UnitSimulationInterface, is_valid_word, is_valid_bit, ALUOps, NEWS_DIR
from cocotb.triggers import RisingEdge, FallingEdge, Timer, ReadOnly, Edge
from cocotb.clock import Clock 
from typing import List
import cocotb
from cocotb.types import LogicArray
from enum import Enum
from .utils import build_word_from_int

class SystemVerilogSingleUnitSimulationWrapper(UnitSimulationInterface):

    def __init__(self,
                 dut,
                 N_number_in_grid: int,
                 K_bits_at_clk_cycle: int,
                 L: int,
                 RREG: int,
                 WORD_SIZE_ISA: int,
                 IMM_WIDTH: int,
                 INIT_FILE: str = "",
                 INIT_ZERO: bool = True):

        self.dut = dut
        self.memory_arr = self.dut.memory.mem
        self.N = N_number_in_grid
        self.K = K_bits_at_clk_cycle
        self.L = L
        self.RREG = RREG
        self.MEMORY_SIZE = self.L * self.RREG
        self.ALU_count = self.N * self.N
        self.WORD_SIZE = self.ALU_count * self.K

        self.WORD_SIZE_ISA = WORD_SIZE_ISA
        self.IMM_WIDTH = IMM_WIDTH

        self.INIT_FILE = INIT_FILE
        self.INIT_ZERO = INIT_ZERO

        self.WORD_SIZE_WIDTH = (2 ** WORD_SIZE_ISA) - 1

        self.cin_state = ['0' for _ in range(self.ALU_count)]
        
        self.c = Clock(self.dut.clk, 5, unit="ns")
        cocotb.start_soon(self.c.start())
        
        self.init_memory()

    def is_value_unknown(self, value : str) -> bool:
        return 'X' in str(value)

    def set_pred_imm_wen(self, value: bool):
        self.dut.is_type_CI.value = 1 if value else 0

    # implement the memory interface
    def init_memory(self):
        if self.INIT_ZERO:
            for addr in range(self.MEMORY_SIZE):
                self.memory_arr[addr].value = 0

    def init_signals(self):
        self.dut.is_type_C.value = 0
        self.dut.is_type_CI.value = 0
        self.dut.start.value = 0
        self.dut.rst_n.value = 1
        self.dut.operation.value = 0
        self.dut.is_type_S.value = 0
        self.dut.is_type_SI.value = 0
        self.dut.is_type_R.value = 0
        self.dut.is_type_RI.value = 0
        
        self.dut.is_NEWS.value                      = 0
        self.dut.NEWS_direction.value               = 0
        self.dut.from_north.value                   = 0
        self.dut.from_south.value                   = 0
        self.dut.from_east.value                    = 0
        self.dut.from_west.value                    = 0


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
        await RisingEdge(self.dut.clk)

    async def reset_design(self):
        self.init_signals()
        self.dut.rst_n.value = 0
        await RisingEdge(self.dut.clk)
        self.dut.rst_n.value = 1
        await RisingEdge(self.dut.clk)

    async def set_predicate_register(self, predicate):
        self.dut.is_type_C.value = 0
        self.dut.is_type_CI.value = 1
        
        self.dut.pred_imm.value = predicate
        await RisingEdge(self.dut.clk)

        self.dut.is_type_C.value = 0
        self.dut.is_type_CI.value = 0
        await RisingEdge(self.dut.clk)
    
    async def wait_clock_cycles(self, num_cycles: int = 1):
        for _ in range(num_cycles):
            await RisingEdge(self.dut.clk)

    async def set_predicate_register_bit(self, index: int, value: str):
        self.dut.is_type_C.value = 0
        self.dut.is_type_CI.value = 1

        self.dut.pred_imm.value = self.dut.pred_reg.value | (1 << index) if value == '1' else self.dut.pred_reg.value & ~(1 << index)
        await RisingEdge(self.dut.clk)

        self.dut.is_type_C.value = 0
        self.dut.is_type_CI.value = 0
        await RisingEdge(self.dut.clk)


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
        self.dut.is_type_C.value                    = 0
        self.dut.is_type_CI.value                   = 0

        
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

        
        self.dut.pred_mux_all_ones.value            = 0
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
    
    
    async def execute_signals_for_NEWS_instruction(self,
                                                    direction: NEWS_DIR,
                                                    dest_addr: int,
                                                    src1_addr: int,
                                                    from_north : int,
                                                    from_south : int,
                                                    from_east  : int,
                                                    from_west  : int,
                                                    
                                                    bits_to_process: int,
                                                    wait_until_finish : bool = True):

        assert dest_addr < self.MEMORY_SIZE, "Destination address exceeds memory size"
        assert src1_addr < self.MEMORY_SIZE, "Source 1 has to be taken from memory, and needs to be from memory size"
        assert bits_to_process < self.IMM_WIDTH, f"bits_to_process must be less than or equal to the size of immediate (is {self.IMM_WIDTH})"
        assert bits_to_process >= 0, "bits_to_process must be greater than 0"

        # set the control signals
        self.dut.is_type_S.value                    = 0
        self.dut.is_type_SI.value                   = 0
        self.dut.is_type_R.value                    = 0
        self.dut.is_type_RI.value                   = 0

        self.dut.is_NEWS.value                      = 1
        self.dut.NEWS_direction.value               = direction.value
        self.dut.from_north.value                   = from_north
        self.dut.from_south.value                   = from_south
        self.dut.from_east.value                    = from_east
        self.dut.from_west.value                    = from_west
        
        self.dut.type2_dest.value                   = dest_addr
        self.dut.type2_src1.value                   = src1_addr        
        self.dut.pred_mux_all_ones.value            = 0
                
        self.dut.is_type_C.value                    = 0
        self.dut.is_type_CI.value                   = 0
        self.dut.how_many_bits_to_process.value     = bits_to_process
        self.dut.type2_dest.value                   = dest_addr

        self.dut.start.value                        = 1
        await RisingEdge(self.dut.clk)
        
        self.dut.start.value = 0
        await RisingEdge(self.dut.clk)
        
        if wait_until_finish:
            await RisingEdge(self.dut.finished_instruction)
            await FallingEdge(self.dut.finished_instruction)


    def set_NEWS_signals(self, from_north : int, from_south : int, from_east : int, from_west : int):
        self.dut.from_north.value                   = from_north
        self.dut.from_south.value                   = from_south
        self.dut.from_east.value                    = from_east
        self.dut.from_west.value                    = from_west
        
        
    async def move_data_for_NEWS_instruction_raw(self,
                                                 direction: NEWS_DIR,
                                                 dest_addr: int,
                                                 src1_addr: int,
                                                 from_north : List[int],
                                                 from_south : List[int],
                                                 from_east  : List[int],
                                                 from_west  : List[int],
                                                    
                                                 bits_to_process: int,
                                                 wait_until_finish : bool = True):

        assert dest_addr < self.MEMORY_SIZE, "Destination address exceeds memory size"
        assert src1_addr < self.MEMORY_SIZE, "Source 1 has to be taken from memory, and needs to be from memory size"
        assert bits_to_process < self.IMM_WIDTH, f"bits_to_process must be less than or equal to the size of immediate (is {self.IMM_WIDTH})"
        assert bits_to_process >= 0, "bits_to_process must be greater than 0"
        
        assert len(from_north) == bits_to_process, "from_north length must match bits_to_process"
        assert len(from_south) == bits_to_process, "from_south length must match bits_to_process"
        assert len(from_east) == bits_to_process, "from_east length must match bits_to_process"
        assert len(from_west) == bits_to_process, "from_west length must match bits_to_process"

        # set the control signals
        self.dut.is_type_S.value                    = 0
        self.dut.is_type_SI.value                   = 0
        self.dut.is_type_R.value                    = 0
        self.dut.is_type_RI.value                   = 0
        self.dut.pred_mux_all_ones.value            = 0

        self.dut.is_NEWS.value                      = 1
        self.dut.NEWS_direction.value               = direction.value
        self.set_NEWS_signals(from_north=from_south[0],
                              from_east=from_west[0],
                              from_west=from_east[0],
                              from_south=from_north[0])
        
        self.dut.type2_dest.value                   = dest_addr
        self.dut.type2_src1.value                   = src1_addr        
                
        self.dut.is_type_C.value                    = 0
        self.dut.is_type_CI.value                   = 0
        self.dut.how_many_bits_to_process.value     = bits_to_process
        self.dut.type2_dest.value                   = dest_addr

        self.dut.start.value                        = 1
        await RisingEdge(self.dut.clk)
        
        self.dut.start.value = 0
        
        for i in range(1, bits_to_process):        
            await Edge(self.dut.current_bit_reg)
            self.set_NEWS_signals(from_north=from_south[i],
                                from_east=from_west[i],
                                from_west=from_east[i],
                                from_south=from_north[i])

        if wait_until_finish:
            await RisingEdge(self.dut.finished_instruction)
            await FallingEdge(self.dut.finished_instruction)
            
    async def move_data_for_NEWS_instruction_ints(self,
                                                  direction: NEWS_DIR,
                                                  dest_addr: int,
                                                  src1_addr: int,
                                                  from_north : List[int],
                                                  from_south : List[int],
                                                  from_east  : List[int],
                                                  from_west  : List[int],
                                                    
                                                  bits_to_process: int,
                                                  wait_until_finish : bool = True):

        assert dest_addr < self.MEMORY_SIZE, "Destination address exceeds memory size"
        assert src1_addr < self.MEMORY_SIZE, "Source 1 has to be taken from memory, and needs to be from memory size"
        assert bits_to_process < self.IMM_WIDTH, f"bits_to_process must be less than or equal to the size of immediate (is {self.IMM_WIDTH})"
        assert bits_to_process >= 0, "bits_to_process must be greater than 0"
        
        assert len(from_north) == self.N, "for `move_data_for_NEWS_instruction_ints` you need to pass N integers, which will be transmitted (from_north wrong)"
        assert len(from_south) == self.N, "for `move_data_for_NEWS_instruction_ints` you need to pass N integers, which will be transmitted (from_south wrong)"
        assert len(from_east) == self.N, "for `move_data_for_NEWS_instruction_ints` you need to pass N integers, which will be transmitted (from_east wrong)"
        assert len(from_west) == self.N, "for `move_data_for_NEWS_instruction_ints` you need to pass N integers, which will be transmitted (from_west wrong)"

        # reverse the outputs 
        from_north = from_north[::-1]
        from_south = from_south[::-1]
        from_east  = from_east[::-1]
        from_west  = from_west[::-1]

        # set the control signals
        self.dut.is_type_S.value                    = 0
        self.dut.is_type_SI.value                   = 0
        self.dut.is_type_R.value                    = 0
        self.dut.is_type_RI.value                   = 0
        self.dut.pred_mux_all_ones.value            = 0

        self.dut.is_NEWS.value                      = 1
        self.dut.NEWS_direction.value               = direction.value
        self.set_NEWS_signals(from_north=build_word_from_int(from_south,bit=0),
                              from_east=build_word_from_int(from_west,bit=0),
                              from_west=build_word_from_int(from_east,bit=0),
                              from_south=build_word_from_int(from_north,bit=0))
        
        self.dut.type2_dest.value                   = dest_addr
        self.dut.type2_src1.value                   = src1_addr        
                
        self.dut.is_type_C.value                    = 0
        self.dut.is_type_CI.value                   = 0
        self.dut.how_many_bits_to_process.value     = bits_to_process
        self.dut.type2_dest.value                   = dest_addr

        self.dut.start.value                        = 1
        await RisingEdge(self.dut.clk)
        
        self.dut.start.value = 0
        
        for i in range(1, bits_to_process):        
            await Edge(self.dut.current_bit_reg)
            self.set_NEWS_signals(from_north=build_word_from_int(from_south,bit=i),
                                  from_east=build_word_from_int(from_west,bit=i),
                                  from_west=build_word_from_int(from_east,bit=i),
                                  from_south=build_word_from_int(from_north,bit=i))

        if wait_until_finish:
            await RisingEdge(self.dut.finished_instruction)
            await FallingEdge(self.dut.finished_instruction)
            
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
        self.dut.from_north.value                   = 0
        self.dut.from_south.value                   = 0
        self.dut.from_east.value                    = 0
        self.dut.from_west.value                    = 0
        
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
    
    