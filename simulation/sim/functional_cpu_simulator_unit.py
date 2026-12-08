from __future__ import annotations

from .golden_module import UnitSimulationInterface, ALUOps, NEWS_DIR
from typing import List, Optional
import numpy as np

def is_valid_bit(value: int) -> bool:    
    return value in [0, 1, -1]

def is_valid_kword(value : List[int], K : int) -> bool:
    if not isinstance(value, list) or len(value) != K:
        return False 
    
    for char in value:
        if is_valid_bit(char) == False:
            return False
    return True

def is_valid_word(value : List[int], ALU_count : int, K : int) -> bool:
    if not isinstance(value, list) or len(value) != ALU_count * K:
        return False 
    
    for char in value:
        if is_valid_bit(char) == False:
            return False
    return True

def ensure_arr(value : int | List[int], bits : int, reverse_int=True) -> List[int]:
    if isinstance(value, int):
        # convert to list of bits
        ret_bits = []
        for _ in range(bits):
            ret_bits.append(value & 1)
            value = value >> 1
        return ret_bits[::-1] if reverse_int else ret_bits
    return value


def execute_ALU_operation(op1_bits : List[int], 
                          op2_bits : List[int],
                          current_state : List[int],
                          ALU_operation : ALUOps,
                          first_bit : bool) -> tuple[List[int], bool, List[int]]:
    K = len(op1_bits)
    result_bits = [-1] * K
    assert len(op2_bits) == K, "Operand 2 has incorrect bit length"
    update_state = False
    new_state = current_state.copy()
    
    for i in range(K):
        bit1 = op1_bits[i]
        bit2 = op2_bits[i]
        inv_bit2 = 1 if bit2 == 0 else 0 if bit2 == 1 else -1
        
        if bit1 == -1 or bit2 == -1:
            result_bits[i] = -1
            continue
        
        if ALU_operation == ALUOps.OR:
            result_bits[i] = bit1 | bit2
        
        elif ALU_operation == ALUOps.AND:
            result_bits[i] = bit1 & bit2
        
        elif ALU_operation == ALUOps.XOR:
            result_bits[i] = bit1 ^ bit2
        
        elif ALU_operation == ALUOps.ADD:
            # For addition, we need to handle carry; here we do bitwise addition without carry for simplicity
            if first_bit:
                cin = 0
            else:
                cin = current_state[0]
            
            # do the compute
            result_bits[i] = (bit1 + bit2 + cin) % 2

            # update the state to reflect carry out
            update_state = True 
            new_state[0] = (bit1 + bit2 + cin) // 2
            
        elif ALU_operation == ALUOps.SUB:

            if first_bit:
                cin = 1
            else:
                cin = current_state[0]

            # For subtraction, we do bitwise subtraction without borrow for simplicity
            result_bits[i] = (bit1 + inv_bit2 + cin) % 2

            # update the state to reflect borrow out
            update_state = True
            new_state[0] = (bit1 + inv_bit2 + cin) // 2
        
        else:
            raise ValueError("Unsupported ALU operation")
    
    
    return result_bits, update_state, new_state
    

    
class FunctionalCPUModelUnit(UnitSimulationInterface):
    """
    
        Functional CPU Model Unit for simulating the Cereals architecture at a high level.
        The class extends the Instruction Set Interface, which is a class which allows to execute
        all the instructions supported by the architecture.
        
        Here, the memory is modelled as a list of words, where each word is a list of K-bits values : 
        to make it easier, each value is is represented as integer : 0 represents logical 0, 1 represents logical 1, -1 represents unknown value 'x' .
        
        Memory layout :
        
        Addr 0 : [ PE0 K-bits, PE1 K-bits, ..., PE(ALU_count-1) K-bits ]  --> Register file at address 0
        Addr 1 : [ PE0 K-bits, PE1 K-bits, ..., PE(ALU_count-1) K-bits ]  --> Register file at address 1
    
        Parameters : 
        - N_number_in_grid : int : Number of PEs in a single "unit"
        - K_bits_at_clk_cycle : int : Number of bits processed at each clock cycle by each PE
        - L : int : Number of registers in the register file
        - RREG : int : Depth of each register in the register file
        - WORD_SIZE_ISA : int 
        - IMM_WIDTH : int : Width of the immediate values in bits
        - INIT_FILE : str : Path to the initialization file for memory content
        - INIT_ZERO : bool : If True, initialize memory to zeros; if False, initialize
    """
    
    
    def __init__(self, 
                 N_number_in_grid : int,
                 K_bits_at_clk_cycle : int,
                 L : int,
                 RREG : int,
                 WORD_SIZE_ISA : int,
                 IMM_WIDTH : int,
                 INIT_FILE : str,
                 INIT_ZERO : bool,

                 north_neighbour  = None,
                 east_neighbour  = None,
                 west_neighbour = None,
                 south_neighbour = None,

                 record_program : bool = True) -> None:
        super().__init__()
        
        self.N = N_number_in_grid
        self.K = K_bits_at_clk_cycle
        self.L = L
        self.RREG = RREG
        self.WORD_SIZE_ISA = WORD_SIZE_ISA
        self.IMM_WIDTH = IMM_WIDTH
        self.INIT_FILE = INIT_FILE
        self.INIT_ZERO = INIT_ZERO
        
        self.MEMORY_SIZE = self.L * self.RREG
        self.ALU_count = N_number_in_grid * N_number_in_grid      
        
        self.predicate_reg = [0] * self.ALU_count 
        self.state = [[0] for _ in range(self.ALU_count)]  # ALU state
        self.MEMORY_WIDTH = self.ALU_count * self.K

        self.north_neighbour = north_neighbour
        self.from_north = [0] * self.N * self.K

        self.east_neighbour = east_neighbour
        self.from_east = [0] * self.N * self.K

        self.west_neighbour = west_neighbour
        self.from_west = [0] * self.N * self.K

        self.south_neighbour = south_neighbour
        self.from_south = [0] * self.N * self.K

        self.NEWS_new_word = [0] * (self.K * self.ALU_count)
        
        self.record_program = record_program
        self.executed_program = [] 
        
        self.init_memory()
        
    def init_memory(self):
        if self.INIT_ZERO:
            self.MEMORY = [[0 * self.K] * self.ALU_count for _ in range(self.MEMORY_SIZE)]
            
        elif self.INIT_FILE != "":
            self.MEMORY = np.load(self.INIT_FILE).tolist()
            assert len(self.MEMORY) == self.MEMORY_SIZE, "Initialization file has incorrect memory size"
            for word in self.MEMORY:
                assert is_valid_word(word, self.ALU_count, self.K), "Initialization file has invalid word format"

        else:
            self.MEMORY = [[-1 * self.K] * self.ALU_count for _ in range(self.MEMORY_SIZE)]        
            self.MEMORY = np.concatenate(self.MEMORY, axis=1).tolist()

    def get_recorded_program(self) -> str:
        program_str = []
        for i, instr in enumerate(self.executed_program):
            program_str.append(f"{i} : {instr}")

        return "\n".join(program_str)

    def fetch_word(self, address: int) -> List[int]:
        assert 0 <= address < self.MEMORY_SIZE, "Address out of bounds"
        return self.MEMORY[address]
    
    def set_word(self, address: int, new_word: List[int] | int):
        assert 0 <= address < self.MEMORY_SIZE, "Address out of bounds"        
        new_word = ensure_arr(new_word, bits=self.MEMORY_WIDTH)
        
        assert is_valid_word(new_word, self.ALU_count, self.K), "New word is not valid"
        
        self.MEMORY[address] = new_word
    
    def fetch_PE_Kbits(self, address: int, PE_index: int):
        assert 0 <= address < self.MEMORY_SIZE, "Address out of bounds"
        assert 0 <= PE_index < self.ALU_count, "PE index out of bounds"
        
        return self.MEMORY[address][PE_index*self.K:(PE_index+1)*self.K]
    
    def set_PE_Kbits(self, address: int, PE_index: int, new_Kbits: list[int]):
        assert 0 <= address < self.MEMORY_SIZE, "Address out of bounds"
        assert 0 <= PE_index < self.ALU_count, "PE index out of bounds"

        assert is_valid_kword(new_Kbits, self.K), "New K-bits value is not valid"
        self.MEMORY[address][PE_index*self.K:(PE_index+1)*self.K] = new_Kbits
    
    def set_predicate_register(self, new_predicate: list[int] | int):
        
        new_predicate = ensure_arr(new_predicate, bits=self.ALU_count)
        assert isinstance(new_predicate, list) and len(new_predicate) == self.ALU_count, "Predicate register must be a list of length ALU_count"
        is_valid_word(new_predicate, self.ALU_count, 1)
        self.predicate_reg = new_predicate
    
    def set_predicate_register_bit(self, index: int, value: int):
        assert 0 <= index < self.ALU_count, "Predicate register index out of bounds"
        assert is_valid_bit(value), "Predicate register value is not valid"
        self.predicate_reg[index] = value
    
    def get_predicate_register(self) -> List[str]:
        return self.predicate_reg.copy()
    
    def is_value_unknown(self, value: int) -> bool:
        return value == -1
    
    def set_register_content_single_reg(self, address: int, depth: int, PE_index: int, value: int):
        assert 0 <= address < self.MEMORY_SIZE, "Address out of bounds"
        assert 0 <= PE_index < self.ALU_count, "PE index out of bounds"

        value = ensure_arr(value, bits=depth, reverse_int=False)

        for i in range(depth):
            self.MEMORY[address + i][PE_index*self.K:(PE_index+1)*self.K] = value[i * self.K:(i + 1) * self.K]

    # execute S type instruction 
    def execute_S_type(self, dest_addr : int, 
                       src1_addr : int, 
                       bits_to_process : int, 
                       dest_all_ones : bool,
                       ALU_operation : ALUOps):
        
        for i in range(bits_to_process):
            dest_addr_at_i = dest_addr + i 
            src1_addr_at_i = src1_addr + i
            
            # for  
            for j in range(self.ALU_count):
                
                if dest_all_ones:
                    ith_kbits_at_dest = [1] * self.K
                else:
                    ith_kbits_at_dest = self.fetch_PE_Kbits(dest_addr_at_i, j)
                
                ith_kbits_at_src1 = self.fetch_PE_Kbits(src1_addr_at_i, j)
                ith_current_state = self.state[j]
                  
                new_result_bits, update_state, new_state = execute_ALU_operation(
                    op1_bits=ith_kbits_at_dest,
                    op2_bits=ith_kbits_at_src1,
                    current_state=ith_current_state,
                    ALU_operation=ALU_operation,
                    first_bit= (i == 0)
                )
                
                if self.predicate_reg[j] == 1:
                  self.set_PE_Kbits(dest_addr_at_i, j, new_result_bits)
                
                # TODO: 
                # the state is bunch of ffs inside the alu bunch 
                # no matter the predicate, the state will be updated
                # because there is no connection to predicate register
                if update_state:
                    self.state[j] = new_state

    
    
    def OR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"OR_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        
        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            ALU_operation=ALUOps.OR)
    
    def AND_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"AND_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            ALU_operation=ALUOps.AND)
    
    def ADD_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"ADD_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            ALU_operation=ALUOps.ADD)
    
    def SUB_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"SUB_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            ALU_operation=ALUOps.SUB)
    
    def MOV_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"MOV_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=True,
                            ALU_operation=ALUOps.AND)
    
    def XOR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"XOR_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=False,
                            ALU_operation=ALUOps.XOR)
    
    def NOT_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"NOT_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")

        self.execute_S_type(dest_addr=dest_addr,
                            src1_addr=src1_addr,
                            bits_to_process=bits_to_process,
                            dest_all_ones=True,
                            ALU_operation=ALUOps.XOR)

    # execute S type instruction
    def execute_SI_type(self, dest_addr: int,
                       Immediate: int,
                       bits_to_process: int,
                       dest_all_ones: bool,
                       ALU_operation: ALUOps):

        assert Immediate <= 2 ** self.IMM_WIDTH, "length of the immediate has to be at most self.IMM_WIDTH"

        k = 0
        for i in range(bits_to_process):

            immediate_kbits = []
            for j in range(self.K):
                immediate_kbits.append(Immediate & 0b1)
                Immediate >>= 1

            dest_addr_at_i = dest_addr + i

            # for
            for j in range(self.ALU_count):

                if dest_all_ones:
                    ith_kbits_at_dest = [1] * self.K
                else:
                    ith_kbits_at_dest = self.fetch_PE_Kbits(dest_addr_at_i, j)

                ith_kbits_at_src1 = immediate_kbits
                ith_current_state = self.state[j]

                new_result_bits, update_state, new_state = execute_ALU_operation(
                    op1_bits=ith_kbits_at_dest,
                    op2_bits=ith_kbits_at_src1,
                    current_state=ith_current_state,
                    ALU_operation=ALU_operation,
                    first_bit=(i == 0)
                )

                if self.predicate_reg[j] == 1:
                    self.set_PE_Kbits(dest_addr_at_i, j, new_result_bits)

                # TODO:
                # the state is bunch of ffs inside the alu bunch
                # no matter the predicate, the state will be updated
                # because there is no connection to predicate register
                if update_state:
                    self.state[j] = new_state

    def INV_Rd(self, dest_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"INV_Rd dest={dest_addr} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             Immediate=(2**bits_to_process)-1,
                             bits_to_process=bits_to_process,
                             dest_all_ones=True,
                             ALU_operation=ALUOps.XOR)

    def MOV_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"MOV_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             Immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=True,
                             ALU_operation=ALUOps.AND)
    
    def OR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"OR_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             Immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             ALU_operation=ALUOps.OR)
    
    def AND_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"AND_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             Immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             ALU_operation=ALUOps.AND)
    
    def ADD_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"ADD_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             Immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             ALU_operation=ALUOps.ADD)
    
    def SUB_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"SUB_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             Immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             ALU_operation=ALUOps.SUB)
    
    def XOR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        if self.record_program:
            self.executed_program.append(f"XOR_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")

        self.execute_SI_type(dest_addr=dest_addr,
                             Immediate=Imm,
                             bits_to_process=bits_to_process,
                             dest_all_ones=False,
                             ALU_operation=ALUOps.XOR)
    
    def SET_PRED_FROM_ADDR(self, address: int):
        if self.record_program:
            self.executed_program.append(f"SET_PRED addr={address}")

        assert self.K == 1, "SET PRED works now only for the bit-serial !"
        self.set_predicate_register(self.fetch_word(address))
    
    def INV_PRED(self):
        if self.record_program:
            self.executed_program.append(f"INVPRED")

        self.predicate_reg = [0 if pred_bit else 1 for pred_bit in self.predicate_reg]

    def execute_pred_rsw(self, pred : List[int], addr : int, operation : ALUOps ):
        assert self.K == 1, "execute_pred_rsw works only for the bit-serial !"

        word = self.fetch_word(addr)
        new_pred = [0] * len(pred)

        for i, (b1, b2) in enumerate(zip(pred, word)):

            if operation == ALUOps.AND:
                new_pred[i] = b1 & b2
            elif operation == ALUOps.OR:
                new_pred[i] = b1 | b2
            elif operation == ALUOps.XOR:
                new_pred[i] = b1 ^ b2

        return new_pred

    def AND_PRED_Rs1(self, src1_addr: int):
        if self.record_program:
            self.executed_program.append(f"AND pred src1_addr={src1_addr}")

        self.predicate_reg = self.execute_pred_rsw(pred = self.predicate_reg, addr=src1_addr, operation=ALUOps.AND)

    def OR_PRED_Rs1(self, src1_addr: int):
        if self.record_program:
            self.executed_program.append(f"OR pred src1_addr={src1_addr}")

        self.predicate_reg = self.execute_pred_rsw(pred = self.predicate_reg, addr=src1_addr, operation=ALUOps.OR)
    
    def XOR_PRED_Rs1(self, src1_addr: int):
        if self.record_program:
            self.executed_program.append(f"XOR pred src1_addr={src1_addr}")

        self.predicate_reg = self.execute_pred_rsw(pred = self.predicate_reg, addr=src1_addr, operation=ALUOps.XOR)
    
    def SET_PRED_ALL(self):
        if self.record_program:
            self.executed_program.append(f"SETPRED")

        self.predicate_reg = [1] * self.ALU_count
    
    def CLEAR_PRED_ALL(self):
        if self.record_program:
            self.executed_program.append(f"CLEARPRED")

        self.predicate_reg = [0] * self.ALU_count

    def move_NEWS_single_bit(self, Rd : int, Rs : int, direction : NEWS_DIR):
        if self.record_program:
            self.executed_program.append(f"MOVE_NEWS Rd={Rd} Rs={Rs} direction={direction}")

        assert self.K == 1, "NEWS works only for the bit-serial"

        word = np.array(self.fetch_word(Rs).copy())
        word_grid = word.reshape((self.N, self.N))

        # get the neighbours
        to_north = word_grid[0, :].copy()  # Top row
        to_south = word_grid[-1, :].copy()  # Bottom row
        to_west = word_grid[:, 0].copy()  # Left col
        to_east = word_grid[:, -1].copy()  # Right col

        # technically, in the RTL, we always send this data : sending to the values to neighbours not aliging with direction
        # is wasteful, but models the RTL
        if self.north_neighbour:
            self.north_neighbour.from_south = to_north

        if self.south_neighbour:
            self.south_neighbour.from_north = to_south

        if self.west_neighbour:
            self.west_neighbour.from_east = to_west

        if self.east_neighbour:
            self.east_neighbour.from_west = to_east

        # 4. Shift Internal Data
        new_grid = np.zeros_like(word_grid)

        if direction == NEWS_DIR.NORTH:
            new_grid[:-1, :] = word_grid[1:, :]  # Shift Up
            new_grid[-1, :] = self.from_south  # Fill bottom from south input

        elif direction == NEWS_DIR.SOUTH:
            new_grid[1:, :] = word_grid[:-1, :]  # Shift Down
            new_grid[0, :] = self.from_north  # Fill top from north input

        elif direction == NEWS_DIR.WEST:
            new_grid[:, :-1] = word_grid[:, 1:]  # Shift Left
            new_grid[:, -1] = self.from_east  # Fill right from east input

        elif direction == NEWS_DIR.EAST:
            new_grid[:, 1:] = word_grid[:, :-1]  # Shift Right
            new_grid[:, 0] = self.from_west  # Fill left from west input (Fixed Bug)

        # Flatten back to list
        self.NEWS_new_word = new_grid.flatten().tolist()

    def synchronize_NEWS(self, Rd: int):
        assert 0 <= Rd < self.MEMORY_SIZE
        current_rd = self.fetch_word(Rd)

        final_word = []

        for i in range(self.ALU_count):
            if self.predicate_reg[i] == 1:
                final_word.append(self.NEWS_new_word[i])
            else:
                final_word.append(current_rd[i])

        self.set_word(Rd, final_word)

    def execute_the_NEWS(self, Rd : int, Rs : int, direction : NEWS_DIR, bits : int):
        for i in range(bits):
            self.move_NEWS_single_bit(Rd=Rd+i, Rs=Rs+i, direction=direction)
            self.synchronize_NEWS(Rd=Rd+i)
