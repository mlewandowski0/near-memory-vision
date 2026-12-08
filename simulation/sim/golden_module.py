from enum import Enum
from typing import List
from abc import ABC, abstractmethod

def is_valid_bit(value: str) -> bool:
    if not isinstance(value, str) or len(value) != 1:
        return False
    
    return value in ['0', '1', 'x', 0, 1, 'X', -1]

def is_valid_word(value : str, ALU_count : int) -> bool:
    if not isinstance(value, str) or len(value) != ALU_count:
        return False 
    
    for char in value:
        if is_valid_bit(char) == False:
            return False 
    
    return True    


class ALUOps(Enum):
    OR  = 0b0000
    AND = 0b0001
    XOR = 0b0010
    ADD = 0b0011
    SUB = 0b0100
    # NEG: Rd <- -Rs1. Single-pass two's complement in `bits` cycles via the
    # S-type bit-serial path: ALU computes (~input_a) + cin with cin=1 on the
    # first bit. Replaces the legacy NOT+ADD#1 sequence (2*bits cycles) used
    # by the foveated transformer's per-MAC sign-restore.
    NEG = 0b1100
    # DIVSTEP Rd, Rs (io-boost): one non-restoring division step on the
    # `bits`-plane window at Rd. s = sign of Rd (its top plane) before the
    # step; Rd <- Rd + Rs if s else Rd - Rs. bits + 1 cycles (sign capture).
    DIVSTEP = 0b0110

class NEWS_DIR(Enum):
    SOUTH  = 0
    WEST   = 1
    NORTH  = 2
    EAST   = 3
                
class MemoryInterfaceUnit(ABC):
    MEMORY_SIZE : int
    ALU_count : int
    N : int 
    
    
    @abstractmethod 
    def init_memory(self):
        pass 
    
    @abstractmethod
    def fetch_word(self, address : int):
        pass 

    @abstractmethod 
    def set_word(self, address : int, new_word : List[str]):
        pass        
    
    @abstractmethod 
    def fetch_PE_Kbits(self, address : int, PE_index : int):
        pass 
                        
    @abstractmethod 
    def set_PE_Kbits(self, address : int, PE_index : int, new_Kbits : str):
        pass
    
    @abstractmethod 
    def set_predicate_register(self, new_predicate : str):
        pass 
    
    @abstractmethod
    def set_predicate_register_bit(self, index : int, value : str):
        pass
    
    @abstractmethod 
    def get_predicate_register(self) -> List[str]:
        pass 
    
    @abstractmethod
    def is_value_unknown(self, value : str) -> bool:
        pass
    
    @abstractmethod
    def set_register_content_single_reg(self, 
                                        address : int , 
                                        depth : int,
                                        PE_index : int, 
                                        value : int):
        
        pass
    
class InstructionSetInterface(ABC):

    #############################################################################################################
    # DATA MOVEMENT 

    #@abstractmethod
    def MOV_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def MOV_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 
    
    def MOV_Rd_Immb(self, dest_addr : int, Imm : int, bits_to_process : int, wait_until_finish:bool=True):
        pass 
    
    #############################################################################################################
    # LOGICAL OPERATIONS

    #@abstractmethod
    def ADD_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass
    
    def ADD_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass

    #@abstractmethod
    def SUB_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def SUB_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr : int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def ADD_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 
 
    #@abstractmethod
    def ADD_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 
    
    #@abstractmethod
    def SUB_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def SUB_Rd_Rs1_Imm(self, dest_addr: int, src2_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def OR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish:bool=True):
        pass

    def OR_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, wait_until_finish:bool=True):
        pass
            
    #@abstractmethod
    def AND_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass

    #@abstractmethod
    def AND_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass
    
    #@abstractmethod
    def XOR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def XOR_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 
    
    #@abstractmethod
    def NOT_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass
    
    #@abstractmethod
    def OR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

   #@abstractmethod
    def OR_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def AND_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod
    def AND_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 
    
    #@abstractmethod 
    def XOR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 

    #@abstractmethod 
    def XOR_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 
    
    #@abstractmethod
    def INV_Rd(self, dest_addr: int, bits_to_process: int,wait_until_finish:bool=True):
        pass 
    
    #############################################################################################################
    # LOGICAL OPERATIONS
    #@abstractmethod

    def SET_PRED_ALL(self):
        pass 
    
    #@abstractmethod
    def CLEAR_PRED_ALL(self):
        pass 

    #@abstractmethod
    def INV_PRED(self):
        pass 
    
    #@abstractmethod
    def SET_PRED_FROM_ADDR(self, address: int):
        pass
    
    def SET_ADDR_FROM_PRED(self, dest_addr: int):
        pass
    
    def SETPRED_IMM(self, imm1 : List[int], imm2 : List[int], operation : ALUOps):
        pass
        
    #@abstractmethod
    def AND_PRED_Rs1(self, src1_addr: int):
        pass 
    
    #@abstractmethod
    def OR_PRED_Rs1(self, src1_addr: int):
        pass 
    
    #@abstractmethod
    def XOR_PRED_Rs1(self, src1_addr: int):
        pass 
    
    def MOVPI_AND(self, imm1: int,  imm2: int):
        pass 
    
    def MOVPI_OR(self, imm1: int,  imm2: int):
        pass 
    
    def MOVPI_XOR(self, imm1: int,  imm2: int):
        pass 
    
    def EVALP_OP(self, Rs1 : int, Rs2 : int, operation : ALUOps):
        pass 
    
    #############################################################################################################
    # SPATIAL OPERATIONS
    def execute_the_NEWS(self, Rd : int, Rs : int, direction : NEWS_DIR, bits : int):
        pass 
    
    #############################################################################################################
    # GLOBAL DATA TRANSFER 
    def LDG_DATA(self, binary_map):
        pass 

    def STG_DATA(self, address):
        pass 
    
    def LDG_PE(self, Rd : int):
        pass 
    
    def STG_PE(self, Rs : int):
        pass 
    
    #############################################################################################################
    # GLOBAL DATA TRANSFER 
    def RED_SUM(self, Rs : int, bits : int):
        pass 
    
    def RED_AND(self, Rs : int, bits : int):
        pass
    
    def RED_OR (self, Rs : int, bits : int):
        pass
    
    def RED_XOR(self, Rs : int, bits : int):
        pass
    
    #############################################################################################################
    # Control flow & Synchronization
    def NOP(self):
        pass 
            
class GridInstructionSetInterface(InstructionSetInterface, ABC):
    pass

class UnitSimulationInterface(InstructionSetInterface, MemoryInterfaceUnit, ABC):
    def print_whole_memory(self, partition : bool = False):
        
        addr_size = len(str(self.MEMORY_SIZE))
        
        for i in range(self.MEMORY_SIZE):
            word = self.fetch_word(i)
            cur_size = len(str(i))
            
            to_print = f"Addr {' ' * (addr_size - cur_size)}{i} : "
            if partition:
                word_as_str = []
                for el in word:
                    word_as_str.append(str(el))
                to_print += ' | '.join(word_as_str)
            else:
                to_print += ''.join([str(ch) for ch in word])
            print(to_print, end="\n")
    
    def is_value_unknown(self, value : str) -> bool:
        return 'x' in value
    
    def get_register_as_int(self, address : int, depth : int, grid=False):
        assert address + depth <= self.MEMORY_SIZE, "Address + depth exceeds memory size"
        
        register = [self.fetch_word(address + i) for i in range(0, depth)]
        registers_as_ints = [0] * self.ALU_count 
        
        
        for i, word in enumerate(register):
            for j, part in enumerate(word):
                
                if part not in ['0', '1']:
                    part = str(part)
                
                if self.is_value_unknown(part):
                    registers_as_ints[j] = None
                    
                elif registers_as_ints[j] is not None:
                    registers_as_ints[j] += (part == '1') << i
            
        if not grid:       
            return registers_as_ints
        
        else:
            grid = []
            for i in range(self.N):
                grid.append(registers_as_ints[i*self.N:(i+1)*self.N])
                
            return grid    
        
    def get_register_as_bits(self, address : int, depth : int, grid=False):
        register_map = self.get_register_as_int(address, depth, grid)
        
        if not grid:
            register_bits = []
            for reg_value in register_map:
                if reg_value is None:
                    register_bits.append('x' * depth)
                else:
                    bits = ''
                    for bit_position in range(depth):
                        bits += '1' if (reg_value & (1 << bit_position)) != 0 else '0'
                    register_bits.append(bits)
            return register_bits
        else:
            register_bits_grid = []
            for row in register_map:
                bits_row = []
                for reg_value in row:
                    if reg_value is None:
                        bits_row.append('x' * depth)
                    else:
                        bits = ''
                        for bit_position in range(depth):
                            bits += '1' if (reg_value & (1 << bit_position)) != 0 else '0'
                        bits_row.append(bits)
                register_bits_grid.append(bits_row)
            return register_bits_grid
        
    
    def set_register_content_ints(self, 
                                  address : int , 
                                  depth : int, 
                                  values : List[int]):
        
        for alu_index in range(self.ALU_count):
            self.set_register_content_single_reg(address, depth, alu_index, values[alu_index])
    
    def set_register_content_ints_grid(self,
                                       address : int,
                                       depth : int,
                                       values : List[List[int]]):  
        
        for i in range(self.N):
            for j in range(self.N):
                self.set_register_content_single_reg(address, depth, i * self.N + j, values[i][j])        

            
    def set_register_content_values(self, adress : int,
                                    depth : int,
                                    values : List[int]):
        assert len(values) == self.ALU_count, f"Values must be a list of length {self.ALU_count}"
        
        for i in range(self.ALU_count):
            if values[i] is not None:
                self.set_register_content_single_reg(adress, depth, i, values[i])

class GridSimulationInterface(GridInstructionSetInterface, ABC):
    def print_whole_memory(self, partition: bool = False):

        addr_size = len(str(self.MEMORY_SIZE))

        for i in range(self.MEMORY_SIZE):
            word = self.fetch_word(i)
            cur_size = len(str(i))

            to_print = f"Addr {' ' * (addr_size - cur_size)}{i} : "
            if partition:
                word_as_str = []
                for el in word:
                    word_as_str.append(str(el))
                to_print += ' | '.join(word_as_str)
            else:
                to_print += ''.join([str(ch) for ch in word])
            print(to_print)

    def is_value_unknown(self, value: str) -> bool:
        return 'x' in value

    def get_register_as_int(self, address: int, depth: int, grid=False):
        assert address + depth <= self.MEMORY_SIZE, "Address + depth exceeds memory size"

        register = [self.fetch_word(address + i) for i in range(0, depth)]
        registers_as_ints = [0] * self.ALU_count

        for i, word in enumerate(register):
            for j, part in enumerate(word):

                if part not in ['0', '1']:
                    part = str(part)

                if self.is_value_unknown(part):
                    registers_as_ints[j] = None

                elif registers_as_ints[j] is not None:
                    registers_as_ints[j] += (part == '1') << i

        if not grid:
            return registers_as_ints

        else:
            grid = []
            for i in range(self.N):
                grid.append(registers_as_ints[i * self.N:(i + 1) * self.N])

            return grid

    def get_register_as_bits(self, address: int, depth: int, grid=False):
        register_map = self.get_register_as_int(address, depth, grid)

        if not grid:
            register_bits = []
            for reg_value in register_map:
                if reg_value is None:
                    register_bits.append('x' * depth)
                else:
                    bits = ''
                    for bit_position in range(depth):
                        bits += '1' if (reg_value & (1 << bit_position)) != 0 else '0'
                    register_bits.append(bits)
            return register_bits
        else:
            register_bits_grid = []
            for row in register_map:
                bits_row = []
                for reg_value in row:
                    if reg_value is None:
                        bits_row.append('x' * depth)
                    else:
                        bits = ''
                        for bit_position in range(depth):
                            bits += '1' if (reg_value & (1 << bit_position)) != 0 else '0'
                        bits_row.append(bits)
                register_bits_grid.append(bits_row)
            return register_bits_grid

    def set_register_content_ints(self,
                                  address: int,
                                  depth: int,
                                  values: List[int]):

        for alu_index in range(self.ALU_count):
            self.set_register_content_single_reg(address, depth, alu_index, values[alu_index])

    def set_register_content_ints_grid(self,
                                       address: int,
                                       depth: int,
                                       values: List[List[int]]):

        for i in range(self.N):
            for j in range(self.N):
                self.set_register_content_single_reg(address, depth, i * self.N + j, values[i][j])

    def set_register_content_values(self, adress: int,
                                    depth: int,
                                    values: List[int]):
        assert len(values) == self.ALU_count, f"Values must be a list of length {self.ALU_count}"

        for i in range(self.ALU_count):
            if values[i] is not None:
                self.set_register_content_single_reg(adress, depth, i, values[i])

    def set_register_content_single_reg(self, address, depth, alu_index, param):
        pass

