"""Hardware-accurate sequencer model for the REPEAT instruction.

Two-phase operation:

1. **Emit**: layout code calls methods on :class:`InstructionEmitter`,
   which appends instruction records to a flat buffer. No PE memory
   is touched — the emitter is an append-only instruction memory.

2. **Execute**: :class:`HardwareSequencerSim` reads the buffer, decodes
   REPEAT instructions, applies strides from the enable masks, and
   dispatches to the real ``FunctionalCPUSimulatorGridNumpy``. This
   models what the RTL sequencer will do — if a stride or enable
   mask is wrong, the output will diverge and the bit-exact check
   will catch it.

The instruction count equals ``len(emitter.buffer)`` minus host ops.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from sim.simulator_ir import PatchCorner


# =========================================================================
# Instruction Emitter — append-only instruction buffer
# =========================================================================

class InstructionEmitter:
    """Append-only instruction buffer. Mirrors the FPGA instruction memory.

    Each method has the same signature as the corresponding
    ``FunctionalCPUSimulatorGridNumpy`` method but only records the
    instruction — it does NOT execute anything.
    """

    def __init__(self):
        self.buffer: list[dict] = []

    @property
    def instruction_count(self) -> int:
        """Number of stored SIMD instruction words (excludes host ops)."""
        return sum(1 for i in self.buffer if not i['op'].startswith('HOST_'))

    # -- ALU reg-reg --

    def MOV_Rd_Rs1(self, dest_addr, src1_addr, bits_to_process, **kw):
        self.buffer.append({'op': 'MOV_Rd_Rs1', 'dest': dest_addr, 'src': src1_addr, 'bits': bits_to_process})

    def ADD_Rd_Rs1(self, dest_addr, src1_addr, bits_to_process, **kw):
        self.buffer.append({'op': 'ADD_Rd_Rs1', 'dest': dest_addr, 'src': src1_addr, 'bits': bits_to_process})

    def SUB_Rd_Rs1(self, dest_addr, src1_addr, bits_to_process, **kw):
        self.buffer.append({'op': 'SUB_Rd_Rs1', 'dest': dest_addr, 'src': src1_addr, 'bits': bits_to_process})

    def OR_Rd_Rs1(self, dest_addr, src1_addr, bits_to_process, **kw):
        self.buffer.append({'op': 'OR_Rd_Rs1', 'dest': dest_addr, 'src': src1_addr, 'bits': bits_to_process})

    def AND_Rd_Rs1(self, dest_addr, src1_addr, bits_to_process, **kw):
        self.buffer.append({'op': 'AND_Rd_Rs1', 'dest': dest_addr, 'src': src1_addr, 'bits': bits_to_process})

    def XOR_Rd_Rs1(self, dest_addr, src1_addr, bits_to_process, **kw):
        self.buffer.append({'op': 'XOR_Rd_Rs1', 'dest': dest_addr, 'src': src1_addr, 'bits': bits_to_process})

    def NOT_Rd_Rs1(self, dest_addr, src1_addr, bits_to_process, **kw):
        self.buffer.append({'op': 'NOT_Rd_Rs1', 'dest': dest_addr, 'src': src1_addr, 'bits': bits_to_process})

    # -- ALU immediate --

    def MOV_Rd_Imm(self, dest_addr, Imm, bits_to_process, **kw):
        self.buffer.append({'op': 'MOV_Rd_Imm', 'dest': dest_addr, 'imm': Imm, 'bits': bits_to_process})

    def ADD_Rd_Imm(self, dest_addr, Imm, bits_to_process, **kw):
        self.buffer.append({'op': 'ADD_Rd_Imm', 'dest': dest_addr, 'imm': Imm, 'bits': bits_to_process})

    def SUB_Rd_Imm(self, dest_addr, Imm, bits_to_process, **kw):
        self.buffer.append({'op': 'SUB_Rd_Imm', 'dest': dest_addr, 'imm': Imm, 'bits': bits_to_process})

    # -- Predicate ops --

    def SET_PRED_ALL(self):
        self.buffer.append({'op': 'SET_PRED_ALL'})

    def SET_PRED_FROM_ADDR(self, address):
        self.buffer.append({'op': 'SET_PRED_FROM_ADDR', 'dest': address})

    def AND_PRED_Rs1(self, src1_addr):
        self.buffer.append({'op': 'AND_PRED_Rs1', 'dest': src1_addr})

    def OR_PRED_Rs1(self, src1_addr):
        self.buffer.append({'op': 'OR_PRED_Rs1', 'dest': src1_addr})

    # -- S_OP family --

    def LDG_PE(self, Rd, bit_index=0):
        self.buffer.append({'op': 'LDG_PE', 'dest': Rd, 'src': bit_index})

    def STG_PE(self, Rs):
        self.buffer.append({'op': 'STG_PE', 'dest': Rs})

    def ABS_PE(self, Rd, Rs, bits):
        self.buffer.append({'op': 'ABS_PE', 'dest': Rd, 'src': Rs, 'bits': bits})

    def NEG_PE(self, Rd, Rs, bits):
        self.buffer.append({'op': 'NEG_PE', 'dest': Rd, 'src': Rs, 'bits': bits})

    def SEXT_PE(self, Rd, Rs, bits):
        self.buffer.append({'op': 'SEXT_PE', 'dest': Rd, 'src': Rs, 'bits': bits})

    def BROADCAST_PATCH_PE(self, Rd, Rs, bits, corner=PatchCorner.NW):
        self.buffer.append({'op': 'BROADCAST_PATCH_PE', 'dest': Rd, 'src': Rs,
                            'bits': bits, 'corner': corner})

    def BROADCAST_PE(self, Rd, mem_src, bits):
        self.buffer.append({'op': 'BROADCAST_PE', 'dest': Rd, 'src': mem_src, 'bits': bits})

    # -- NEWS --

    def execute_the_NEWS(self, Rd, Rs, direction, bits):
        self.buffer.append({'op': 'NEWS', 'dest': Rd, 'src': Rs, 'bits': bits,
                            'direction': direction})

    # -- REPEAT --

    def REPEAT_L0(self, iter_count, body_len, dest_stride, src_stride,
                  dest_enable_mask=0xFFFFFFFF, src_enable_mask=0xFFFFFFFF):
        self.buffer.append({'op': 'REPEAT_L0', 'iter': iter_count,
                            'body_len': body_len, 'ds': dest_stride,
                            'ss': src_stride, 'de': dest_enable_mask,
                            'se': src_enable_mask})

    def REPEAT_L1(self, iter_count, body_len, dest_stride, src_stride,
                  dest_enable_mask=0xFFFFFFFF, src_enable_mask=0xFFFFFFFF):
        self.buffer.append({'op': 'REPEAT_L1', 'iter': iter_count,
                            'body_len': body_len, 'ds': dest_stride,
                            'ss': src_stride, 'de': dest_enable_mask,
                            'se': src_enable_mask})

    # -- Host operations (not instruction words) --

    def host_load_input(self, image):
        """Host DMA: push image into the PE array's input buffer."""
        self.buffer.append({'op': 'HOST_LOAD_INPUT', 'image': image})

    def host_write_planes(self, addr, bits, grid):
        """Host writes a multi-bit plane into PE memory (AXI-Lite path)."""
        self.buffer.append({'op': 'HOST_WRITE_PLANES', 'addr': addr,
                            'bits': bits, 'grid': grid})

    def host_callback(self, fn: Callable, label: str = ''):
        """Host-side computation that reads/writes PE state.

        ``fn`` receives the underlying ``FunctionalCPUSimulatorGridNumpy``
        as its sole argument and may call any method on it (read memory,
        write planes, run LUT computations, etc.). Used for operations
        like softmax-LUT and variance→inv_std that the ARM CPU handles.
        """
        self.buffer.append({'op': 'HOST_CALLBACK', 'fn': fn, 'label': label})


# =========================================================================
# Hardware Sequencer Model
# =========================================================================

class HardwareSequencerSim:
    """Reads instructions from an :class:`InstructionEmitter` buffer and
    executes them on a real PE-array simulator, including REPEAT stride
    application.

    Models the RTL sequencer's PC, 2-level loop frames, and per-body-
    instruction stride enable masks exactly. If a stride or mask is
    wrong, the output diverges and the bit-exact check catches it.
    """

    def __init__(self, sim):
        self.sim = sim
        self.pc = 0
        self.L0: Optional[dict] = None
        self.L1: Optional[dict] = None

    def run(self, buffer: list[dict]):
        self.pc = 0
        while self.pc < len(buffer):
            instr = buffer[self.pc]
            op = instr['op']

            if op.startswith('HOST_'):
                self._dispatch_host(instr)
                self.pc += 1
                continue

            if op in ('REPEAT_L0', 'REPEAT_L1'):
                self._enter_repeat(instr)
                self.pc += 1
                continue

            self._execute_with_strides(instr)
            self._advance_pc()

    # -- REPEAT machinery (PC-based body tracking) --

    def _enter_repeat(self, instr):
        level = 0 if instr['op'] == 'REPEAT_L0' else 1
        body_start = self.pc + 1
        frame = {
            'active': True,
            'iter_remaining': instr['iter'] - 1,
            'body_len': instr['body_len'],
            'ds': instr['ds'],
            'ss': instr['ss'],
            'de': instr['de'],
            'se': instr['se'],
            'dest_accum': 0,
            'src_accum': 0,
            'body_start_pc': body_start,
            'body_end_pc': body_start + instr['body_len'],
        }
        if level == 0:
            self.L0 = frame
        else:
            self.L1 = frame

    def _body_index(self, frame):
        """Current instruction's index within a loop frame's body (0-based)."""
        return self.pc - frame['body_start_pc']

    def _execute_with_strides(self, instr):
        dest_off = 0
        src_off = 0

        if self.L1 and self.L1['active']:
            bi = self._body_index(self.L1)
            if 0 <= bi < self.L1['body_len']:
                if (self.L1['de'] >> bi) & 1:
                    dest_off += self.L1['dest_accum']
                if (self.L1['se'] >> bi) & 1:
                    src_off += self.L1['src_accum']

        if self.L0 and self.L0['active']:
            bi = self._body_index(self.L0)
            if 0 <= bi < self.L0['body_len']:
                if (self.L0['de'] >> bi) & 1:
                    dest_off += self.L0['dest_accum']
                if (self.L0['se'] >> bi) & 1:
                    src_off += self.L0['src_accum']

        modified = dict(instr)
        if 'dest' in modified:
            modified['dest'] = instr['dest'] + dest_off
        if 'src' in modified:
            modified['src'] = instr['src'] + src_off

        self._dispatch(modified)

    def _advance_pc(self):
        self.pc += 1

        # Check L0 end-of-body (innermost first)
        if self.L0 and self.L0['active']:
            if self.pc >= self.L0['body_end_pc']:
                if self.L0['iter_remaining'] > 0:
                    self.L0['iter_remaining'] -= 1
                    self.L0['dest_accum'] += self.L0['ds']
                    self.L0['src_accum'] += self.L0['ss']
                    self.pc = self.L0['body_start_pc']
                else:
                    self.L0['active'] = False
                    self.L0 = None
                    self._check_l1_end()
            return

        # Check L1 end-of-body
        if self.L1 and self.L1['active']:
            self._check_l1_end()

    def _check_l1_end(self):
        if not (self.L1 and self.L1['active']):
            return
        if self.pc >= self.L1['body_end_pc']:
            if self.L1['iter_remaining'] > 0:
                self.L1['iter_remaining'] -= 1
                self.L1['dest_accum'] += self.L1['ds']
                self.L1['src_accum'] += self.L1['ss']
                self.pc = self.L1['body_start_pc']
            else:
                self.L1['active'] = False
                self.L1 = None

    # -- Dispatch to real simulator --

    def _dispatch(self, instr):
        op = instr['op']
        sim = self.sim

        # ALU reg-reg
        if op == 'MOV_Rd_Rs1':
            sim.MOV_Rd_Rs1(instr['dest'], instr['src'], instr['bits'])
        elif op == 'ADD_Rd_Rs1':
            sim.ADD_Rd_Rs1(instr['dest'], instr['src'], instr['bits'])
        elif op == 'SUB_Rd_Rs1':
            sim.SUB_Rd_Rs1(instr['dest'], instr['src'], instr['bits'])
        elif op == 'OR_Rd_Rs1':
            sim.OR_Rd_Rs1(instr['dest'], instr['src'], instr['bits'])
        elif op == 'AND_Rd_Rs1':
            sim.AND_Rd_Rs1(instr['dest'], instr['src'], instr['bits'])
        elif op == 'XOR_Rd_Rs1':
            sim.XOR_Rd_Rs1(instr['dest'], instr['src'], instr['bits'])
        elif op == 'NOT_Rd_Rs1':
            sim.NOT_Rd_Rs1(instr['dest'], instr['src'], instr['bits'])

        # ALU immediate
        elif op == 'MOV_Rd_Imm':
            sim.MOV_Rd_Imm(instr['dest'], instr['imm'], instr['bits'])
        elif op == 'ADD_Rd_Imm':
            sim.ADD_Rd_Imm(instr['dest'], instr['imm'], instr['bits'])
        elif op == 'SUB_Rd_Imm':
            sim.SUB_Rd_Imm(instr['dest'], instr['imm'], instr['bits'])

        # Predicate
        elif op == 'SET_PRED_ALL':
            sim.SET_PRED_ALL()
        elif op == 'SET_PRED_FROM_ADDR':
            sim.SET_PRED_FROM_ADDR(instr['dest'])
        elif op == 'AND_PRED_Rs1':
            sim.AND_PRED_Rs1(instr['dest'])
        elif op == 'OR_PRED_Rs1':
            sim.OR_PRED_Rs1(instr['dest'])

        # S_OP family
        elif op == 'LDG_PE':
            sim.LDG_PE(Rd=instr['dest'], bit_index=instr['src'])
        elif op == 'STG_PE':
            sim.STG_PE(Rs=instr['dest'])
        elif op == 'ABS_PE':
            sim.ABS_PE(Rd=instr['dest'], Rs=instr['src'], bits=instr['bits'])
        elif op == 'NEG_PE':
            sim.NEG_PE(Rd=instr['dest'], Rs=instr['src'], bits=instr['bits'])
        elif op == 'SEXT_PE':
            sim.SEXT_PE(Rd=instr['dest'], Rs=instr['src'], bits=instr['bits'])
        elif op == 'BROADCAST_PATCH_PE':
            sim.BROADCAST_PATCH_PE(Rd=instr['dest'], Rs=instr['src'],
                                    bits=instr['bits'], corner=instr['corner'])
        elif op == 'BROADCAST_PE':
            sim.BROADCAST_PE(Rd=instr['dest'], mem_src=instr['src'],
                              bits=instr['bits'])

        # NEWS
        elif op == 'NEWS':
            sim.execute_the_NEWS(Rd=instr['dest'], Rs=instr['src'],
                                  direction=instr['direction'],
                                  bits=instr['bits'])

        else:
            raise ValueError(f"Unknown opcode in dispatch: {op}")

    def _dispatch_host(self, instr):
        op = instr['op']
        if op == 'HOST_LOAD_INPUT':
            self.sim.load_input(instr['image'])
        elif op == 'HOST_WRITE_PLANES':
            self.sim._write_int_plane_to_bits(instr['addr'], instr['bits'],
                                               instr['grid'])
        elif op == 'HOST_CALLBACK':
            instr['fn'](self.sim)
        else:
            raise ValueError(f"Unknown host op: {op}")
