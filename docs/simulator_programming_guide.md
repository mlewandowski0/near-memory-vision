> **Current scope (9 September 2026):** This guide describes the Python functional
> API. Use [the ISA](ISA.md) for encodable hardware operations and
> [the architecture](architecture.md) for the deployed configuration.
> Wider functional Type2Op operations are not automatically supported in RTL.
> Functional and host-simulator timing is not measured FPGA latency. The NumPy
> grid backend executes `SYS.STEP`; the full-grid RTL differential remains the
> cycle-level hardware authority. The deployed Cereals v1 image does not build
> `SYS.STEP` or `PATCH.E`; the model rejects them only under `sim.build_features`
> (see [algorithm development](algorithm_development.md)).

# Simulator Programming Guide

> For new algorithm work, start with `docs/algorithm_development.md` and the
> public `cereals` package. This page documents the lower-level simulator API
> retained for existing mappings and detailed ISA work.

> **2026-08-30 status:** the package was renamed `hw_simulation` -> `sim`; the imports below were corrected on this date. This guide covers only the ALU/NEWS/predicate subset — it does **not** cover `LDG`/`LDG.TILE`/`STG`/`STG_ASYNC`, `REDUCE`, `REPEAT`, the broadcasts, or any of the 7 Type-2 sub-ops. For the complete instruction set with cycle costs see `docs/ISA.md`; for the fluent program builder used by every RTL test see `simulation/sim/simulator_ir.py`.


## Overview

This simulator implements a **massively parallel, bit-serial SIMD architecture** inspired by SCAMP5. The architecture consists of a grid of Processing Elements (PEs), each with local memory and the ability to perform bit-serial operations. Programs are written by calling instruction methods on the simulator object.

## Architecture Concepts

### Key Parameters
- **PPA_size**: Size of each processing unit patch
- **N_number_in_grid**: Number of units in the grid (creates N×N grid of units)
- **K_bits_at_clk_cycle**: Bits processed per clock (currently only K=1 supported)
- **L**: Number of registers in register file
- **RREG**: Depth of each register (bits per register)
- **Total Grid Size**: `(PPA_size × N) × (PPA_size × N)` PEs

### Memory Model
- Memory is organized as a 3D tensor: `[MEMORY_SIZE, TOTAL_H, TOTAL_W]`
- Each address contains a bit-plane (one bit per PE)
- Multi-bit values are stored across consecutive addresses
- Memory size = `L × RREG`

### Predicate Register
- Each PE has a predicate bit that controls whether operations execute
- Operations only write results where predicate = 1
- Used for conditional execution across the grid

## Getting Started

### 1. Choose Your Simulator

You have two main options:

**For CPU (Numpy-based):**
```python
from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
```

**For GPU (CuPy-based, if available):**
```python
from sim.functional_gpu_simulator_grid import FunctionalGPUSimulatorGridCupy
```

**For single unit (smaller scale):**
```python
from sim.functional_cpu_simulator_unit import FunctionalCPUModelUnit
```

### 2. Initialize the Simulator

```python
# Grid simulator example
sim = FunctionalCPUSimulatorGridNumpy(
    PPA_size=3,              # Size of processing patch
    N_number_in_grid=6,      # Creates 6×6 grid of units
    K_bits_at_clk_cycle=1,   # Bit-serial (must be 1)
    L=100,                   # Number of registers
    RREG=10,                 # Bits per register
    WORD_SIZE_ISA=10,        # local address width; encoded instructions are 32 bits
    IMM_WIDTH=10,            # Immediate value width
    INIT_FILE="",            # Optional: path to initialization file
    INIT_ZERO=True,          # Initialize memory to zeros
    record_program=True       # Record executed instructions
)
```

## Instruction Set

### S-Type Instructions (Register-to-Register)

These operate on register addresses:

```python
# Move: Rd = Rs
sim.MOV_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8)

# Logical operations
sim.OR_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8)   # Rd = Rd | Rs
sim.AND_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8) # Rd = Rd & Rs
sim.XOR_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8) # Rd = Rd ^ Rs
sim.NOT_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8)  # Rd = ~Rs

# Arithmetic operations
sim.ADD_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8)  # Rd = Rd + Rs
sim.SUB_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8)  # Rd = Rd - Rs
```

**Parameters:**
- `dest_addr`: Destination register address
- `src1_addr`: Source register address
- `bits_to_process`: Number of bits to process (e.g., 8 for 8-bit values)

### SI-Type Instructions (Immediate)

These operate with immediate values:

```python
# Move immediate
sim.MOV_Rd_Imm(dest_addr=10, Imm=128, bits_to_process=8)

# Logical with immediate
sim.OR_Rd_Imm(dest_addr=10, Imm=0xFF, bits_to_process=8)
sim.AND_Rd_Imm(dest_addr=10, Imm=0x0F, bits_to_process=8)
sim.XOR_Rd_Imm(dest_addr=10, Imm=0xAA, bits_to_process=8)

# Arithmetic with immediate
sim.ADD_Rd_Imm(dest_addr=10, Imm=42, bits_to_process=8)
sim.SUB_Rd_Imm(dest_addr=10, Imm=128, bits_to_process=8)

# Invert (XOR with all 1s)
sim.INV_Rd(dest_addr=10, bits_to_process=8)
```

### Predicate Instructions

Control which PEs execute operations:

```python
# Set predicate from memory address
sim.SET_PRED_FROM_ADDR(address=0)  # pred = mem[0]

# Predicate operations
sim.SET_PRED_ALL()      # Set all predicates to 1
sim.CLEAR_PRED_ALL()    # Set all predicates to 0
sim.INV_PRED()          # Invert all predicates

# Combine predicates with memory
sim.AND_PRED_Rs1(src1_addr=0)  # pred = pred & mem[0]
sim.OR_PRED_Rs1(src1_addr=0)   # pred = pred | mem[0]
sim.XOR_PRED_Rs1(src1_addr=0)  # pred = pred ^ mem[0]
```

### NEWS Instructions (Neighbor Communication)

Shift data between neighboring PEs:

```python
from sim.golden_module import NEWS_DIR

# Shift data in cardinal directions
sim.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.NORTH, bits=8)  # Shift up
sim.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.SOUTH, bits=8)    # Shift down
sim.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.EAST, bits=8)    # Shift right
sim.execute_the_NEWS(Rd=10, Rs=0, direction=NEWS_DIR.WEST, bits=8)    # Shift left
```

**Parameters:**
- `Rd`: Destination register address
- `Rs`: Source register address
- `direction`: NEWS_DIR enum (NORTH, SOUTH, EAST, WEST)
- `bits`: Number of bits to shift

## Helper Functions

### Loading Data

```python
# Load image from numpy file
sim.load_image(path="research/experiments/data/image.npy", address=0, depth=8)
```

### Reading Memory

```python
# Get memory state as integers
state = sim.get_memory_state(address=0, depth=8)  # Returns numpy array

# Get signed memory state
signed_state = sim.get_memory_state_signed(address=0, depth=8)

# Save memory state as image
sim.memory_state_to_image(address=0, depth=8, path="output.png")
```

### Debugging

```python
# Print all memory
sim.print_whole_memory(partition=False)

# Get recorded program
program = sim.get_recorded_program()
print(program)
```

## Programming Patterns

### Pattern 1: Simple Arithmetic

```python
# Add two 8-bit values: result = a + b
sim.MOV_Rd_Rs1(dest_addr=20, src1_addr=0, bits_to_process=8)  # result = a
sim.ADD_Rd_Rs1(dest_addr=20, src1_addr=10, bits_to_process=8)  # result += b
```

### Pattern 2: Conditional Operations

```python
# Only update PEs where condition is true
sim.SET_PRED_FROM_ADDR(address=15)  # Set predicate from condition
sim.MOV_Rd_Imm(dest_addr=0, Imm=255, bits_to_process=8)  # Only writes where pred=1
```

### Pattern 3: Image Thresholding

```python
# Load image
sim.load_image(path="research/experiments/data/image.npy", address=0, depth=8)

# Set all predicates
sim.SET_PRED_ALL()

# Subtract threshold
sim.MOV_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=8)
sim.SUB_Rd_Imm(dest_addr=10, Imm=128, bits_to_process=8)

# Check sign bit (bit 7 for 8-bit)
sim.SET_PRED_FROM_ADDR(address=17)  # Sign bit of result

# If negative, write 0
sim.MOV_Rd_Imm(dest_addr=0, Imm=0, bits_to_process=8)

# If positive, write 255
sim.INV_PRED()
sim.MOV_Rd_Imm(dest_addr=0, Imm=255, bits_to_process=8)
```

### Pattern 4: Convolution/Filtering

```python
# Example: Laplacian edge detection
# Kernel: [0, -1, 0]
#         [-1, 4, -1]
#         [0, -1, 0]

sim.SET_PRED_ALL()

# Shift neighbors
sim.execute_the_NEWS(Rd=12, Rs=0, direction=NEWS_DIR.NORTH, bits=12)  # North
sim.execute_the_NEWS(Rd=24, Rs=0, direction=NEWS_DIR.SOUTH, bits=12)  # South
sim.execute_the_NEWS(Rd=36, Rs=0, direction=NEWS_DIR.EAST, bits=12)   # East
sim.execute_the_NEWS(Rd=48, Rs=0, direction=NEWS_DIR.WEST, bits=12)    # West

# Initialize result
sim.MOV_Rd_Imm(dest_addr=80, Imm=0, bits_to_process=12)

# Compute: 4*current - north - south - east - west
sim.MOV_Rd_Rs1(dest_addr=60, src1_addr=0, bits_to_process=12)
sim.ADD_Rd_Rs1(dest_addr=60, src1_addr=0, bits_to_process=12)  # 2*current
sim.ADD_Rd_Rs1(dest_addr=60, src1_addr=60, bits_to_process=12)  # 4*current

# Subtract neighbors
sim.SUB_Rd_Rs1(dest_addr=60, src1_addr=12, bits_to_process=12)  # -north
sim.ADD_Rd_Rs1(dest_addr=80, src1_addr=60, bits_to_process=12)  # Add to result
# ... repeat for other neighbors
```

### Pattern 5: Multi-bit Operations

```python
# For operations on N-bit values, process N bits
DEPTH = 10  # 10-bit values

# Add two 10-bit numbers
sim.ADD_Rd_Rs1(dest_addr=20, src1_addr=0, bits_to_process=DEPTH)
```

## Complete Example: Image Thresholding

```python
from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
import os

# Initialize simulator
sim = FunctionalCPUSimulatorGridNumpy(
    PPA_size=3,
    N_number_in_grid=6,
    K_bits_at_clk_cycle=1,
    L=100,
    RREG=10,
    WORD_SIZE_ISA=10,
    IMM_WIDTH=10,
    INIT_ZERO=True,
    record_program=True
)

# 1. Load image
image_path = os.path.join("data", "mnist_cropped_18x18.npy")
sim.load_image(path=image_path, address=0, depth=10)

# 2. Set all predicates
sim.SET_PRED_ALL()

# 3. Copy image to temp location
sim.MOV_Rd_Rs1(dest_addr=10, src1_addr=0, bits_to_process=10)

# 4. Subtract threshold (128)
sim.SUB_Rd_Imm(dest_addr=10, Imm=128, bits_to_process=10)

# 5. Check sign bit (bit 9 for 10-bit signed)
sim.SET_PRED_FROM_ADDR(address=19)  # Sign bit

# 6. If negative (< 128), write 0
sim.MOV_Rd_Imm(dest_addr=0, Imm=0, bits_to_process=10)

# 7. If positive (>= 128), write 255
sim.INV_PRED()
sim.MOV_Rd_Imm(dest_addr=0, Imm=255, bits_to_process=10)

# 8. Save result
sim.memory_state_to_image(address=0, depth=8, 
                          path=os.path.join("build", "examples", "simulator", "thresholded.jpg"))

# 9. Print program
print(sim.get_recorded_program())
```

## Important Notes

1. **Bit-Serial Processing**: Operations process one bit at a time. For an 8-bit add, it takes 8 clock cycles.

2. **Memory Layout**: 
   - Address 0-7 might store an 8-bit value (one bit per address)
   - Address 0 = LSB, Address 7 = MSB (for little-endian interpretation)

3. **Predicate Register**: 
   - Initially all zeros
   - Operations only write where predicate = 1
   - Always set predicate before operations unless you want conditional execution

4. **Signed Arithmetic**: 
   - Use `get_memory_state_signed()` for signed interpretation
   - Sign bit is typically the MSB

5. **NEWS Communication**:
   - Shifts data between neighboring PEs
   - Useful for convolution, filtering, and spatial operations
   - Boundary PEs receive zeros from outside

6. **Register Allocation**: 
   - Plan your memory layout carefully
   - Leave space for intermediate results
   - Remember: each bit of a multi-bit value uses one address

## Tips

- Start with simple operations (MOV, ADD) before complex algorithms
- Use `print_whole_memory()` to debug memory state
- Record programs to see what instructions were executed
- Test with small grid sizes first
- Use helper functions like `load_image()` for convenience
- Remember that operations are conditional on predicate register

## See Also

- `examples/simulator_examples.py` - Runnable thresholding and edge-detection examples
- `tests/sim/test_grid_simple_cpu.py` - The tested example implementations
- `tests/sim/` - Simulator test suite
- `docs/ISA.md` - Instruction set documentation
- `docs/architecture.md` - Architecture details

