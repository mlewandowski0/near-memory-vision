from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .golden_module import ALUOps, GridSimulationInterface, NEWS_DIR
from .simulator_ir import (
    ALU_MOV,
    ALU_NOT,
    Instruction,
    InstructionKind,
    PatchCorner,
    PredicateIOOp,
    PredicateStateOp,
    Program,
    ReductionOp,
    RepeatLevel,
    Type2Op,
    apply_repeat_offsets,
)


class FunctionalCPUSimulatorGridNumpy(GridSimulationInterface):
    """ISA-level Numpy simulator for the patch grid.

    The simulator keeps the Type-1 state in bitplane layout because that is the
    architectural memory model. Higher-level helpers reconstruct integer planes
    only at the API/debug boundary.
    """

    backend_name = "numpy-functional"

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
                 record_program: bool = True,
                 trace_enabled: bool = True,
                 type2_latency: Optional[Dict[str, int]] = None,
                 reduction_flush_cycles: int = 7):

        assert K_bits_at_clk_cycle == 1, "The simulator currently models the bit-serial K=1 architecture"

        self.PPA_size = PPA_size
        self.N = N_number_in_grid
        self.K = K_bits_at_clk_cycle
        self.L = L
        self.RREG = RREG
        self.WORD_SIZE_ISA = WORD_SIZE_ISA
        self.IMM_WIDTH = IMM_WIDTH

        self.TOTAL_H = PPA_size * N_number_in_grid
        self.TOTAL_W = PPA_size * N_number_in_grid
        self.MEMORY_SIZE = L * RREG
        self.ALU_count = self.TOTAL_H * self.TOTAL_W

        self.mem = np.zeros((self.MEMORY_SIZE, self.TOTAL_H, self.TOTAL_W), dtype=np.uint8)
        self.pred = np.ones((self.TOTAL_H, self.TOTAL_W), dtype=np.uint8)
        self.carry = np.zeros((self.TOTAL_H, self.TOTAL_W), dtype=np.uint8)

        self.data_register = np.zeros((self.PPA_size, self.PPA_size, self.N, self.N), dtype=np.uint8)
        self.load_buffer = np.zeros((self.TOTAL_H, self.TOTAL_W), dtype=np.uint8)
        self.host_input_buffer = np.zeros((self.TOTAL_H, self.TOTAL_W), dtype=np.uint64)
        self.host_output_buffer = np.zeros((self.TOTAL_H, self.TOTAL_W), dtype=np.uint64)
        # Tracks whether host_input_buffer holds host-staged image bytes the
        # LDG family should slice into (set by load_input). Cleared by reset
        # only. When False, LDG_PE falls back to whatever the data_register
        # currently holds — mirroring the RTL where input_column_memory does
        # not refresh data_register if no AXI input was received, so an
        # STG-then-LDG sequence round-trips the STG'd value rather than
        # overwriting with zeros from the empty input pump.
        self._input_loaded = False
        self._input_tile_buffer: Optional[np.ndarray] = None
        # S_OP 13 selects a local PE (row-major within each patch) for the
        # following indexed-broadcast operations. Reset value matches patch_2b.sv.
        self.broadcast_pe_index = 0
        # PATCH.HOPS sets the sticky hop count of PATCH.E (sequencer register, reset 1).
        self.patch_hops = 1

        # Sequencer-side data buffer. Same shape as the instruction buffer
        # (uint32 × INSTR_MEM_DEPTH); mapped after the instruction region in
        # the AXI-Lite slave's address space. BROADCAST.PE reads one 32-bit
        # word at a host-supplied index, then indexes its bits cycle-by-cycle
        # to write the broadcast value into every PE's scratchpad.
        self.DATA_BUFFER_DEPTH = 1024
        self.data_buffer = np.zeros(self.DATA_BUFFER_DEPTH, dtype=np.uint32)

        self.type2_mem = np.zeros((self.PPA_size, self.PPA_size, self.MEMORY_SIZE, self.N, self.N), dtype=np.int64)
        self.type2_kernels: Dict[str, Callable[..., np.ndarray]] = {}
        # RTL SYS.* state.  Each patch owns a 2x2 output tile in the four
        # shared Type-2 accumulators plus one packed A pair and B pair in the
        # dedicated systolic operand registers.  These arrays model that state
        # directly; ordinary Type-2 exploration operations continue to use the
        # unpacked ``type2_mem`` view above.
        self._systolic_acc = np.zeros(
            (self.PPA_size, self.PPA_size, 2, 2), dtype=np.int64
        )
        self._systolic_a = np.zeros(
            (self.PPA_size, self.PPA_size, 2), dtype=np.int64
        )
        self._systolic_b = np.zeros(
            (self.PPA_size, self.PPA_size, 2), dtype=np.int64
        )
        self._systolic_active = False
        # DSPs per patch — sets the elementwise Type-2 cycle cost (ceil(N*N/dsp)).
        # Bake-off rungs {1,4,8}; 4 = port-A only (Type-1's read path), 8 = all 4
        # patch read ports. See research/archive/development_notes/type2_systolic_virtual_patching_spec.md.
        self.dsp_per_patch = 4
        # Width of the Type-2 MAC accumulator. Must track T2_ACCW in
        # rtl/patch_2b.sv or the differential tests stop being a bit-exactness
        # anchor: Type-2 arithmetic wraps mod 2^TYPE2_ACC_BITS (signed) to match
        # the hardware exactly.
        #
        # Was 48 — the width of a Xilinx DSP48E2 `P` register, a device artefact.
        # 24 bits covers K <= 256 accumulated int8 products against a worst case
        # of K = 128, and saves 23% of patch area on ASIC. See hardware/asic/RESULTS.md.
        self.TYPE2_ACC_BITS = 24
        self.type2_latency = {
            Type2Op.START.value: 1,
            Type2Op.SYS_INIT.value: 1,
            Type2Op.SYS_STEP.value: 1,
            Type2Op.IMPORT_T1.value: 1,
            Type2Op.IMPORT_REPL.value: 1,
            Type2Op.IMPORT_REPL_SEL.value: 1,
            Type2Op.EXPORT_T1.value: 1,
            Type2Op.COPY.value: 1,
            Type2Op.ADD.value: 1,
            Type2Op.SUB.value: 1,
            Type2Op.MUL.value: 3,
            Type2Op.MAC.value: 3,
            Type2Op.SCALE_CLIP.value: 2,
            Type2Op.DIV.value: 8,
            Type2Op.PATCH_SUM.value: 4,
            Type2Op.PATCH_MAX.value: 4,
            Type2Op.PATCH_MIN.value: 4,
            Type2Op.LUT.value: 2,
            Type2Op.APPLY.value: 4,
        }
        if type2_latency:
            self.type2_latency.update(type2_latency)

        self.reduction_flush_cycles = reduction_flush_cycles
        self.last_reduction_result: Optional[int] = None
        self.last_reduction_details: Optional[Dict[str, Any]] = None
        self.last_type2_details: Optional[Dict[str, Any]] = None
        self.last_news_details: Optional[Dict[str, Any]] = None

        self.program = Program()
        self.pc = 0
        self._execute_end: Optional[int] = None
        self._repeat_frames: Dict[RepeatLevel, Dict[str, int]] = {}
        self.cycle_estimate = 0
        self.trace_enabled = trace_enabled
        self.trace: List[Dict[str, Any]] = []
        self.record_program = record_program
        self.executed_program: List[str] = []

        if not INIT_ZERO and INIT_FILE:
            self._load_init_file(INIT_FILE)

    # ------------------------------------------------------------------
    # Validation and conversion helpers
    # ------------------------------------------------------------------
    def _check_addr(self, address: int, bits: int = 1) -> None:
        if address < 0 or address + max(bits, 1) > self.MEMORY_SIZE:
            raise ValueError(f"address {address}+{bits} exceeds memory size {self.MEMORY_SIZE}")

    def _check_imm(self, imm: int) -> None:
        if imm < 0 or imm >= (1 << self.IMM_WIDTH):
            raise ValueError(f"immediate {imm} exceeds IMM_WIDTH={self.IMM_WIDTH}")

    def _record(self, text: str) -> None:
        if self.record_program:
            self.executed_program.append(text)

    def _patch_view(self, full_plane: np.ndarray) -> np.ndarray:
        return full_plane.reshape(self.PPA_size, self.N, self.PPA_size, self.N).transpose(0, 2, 1, 3)

    def _unpatch_view(self, patch_plane: np.ndarray) -> np.ndarray:
        return patch_plane.transpose(0, 2, 1, 3).reshape(self.TOTAL_H, self.TOTAL_W)

    def _patch_mask_array(self, patch_mask: Optional[Sequence[Sequence[int]]]) -> np.ndarray:
        if patch_mask is None:
            return np.ones((self.PPA_size, self.PPA_size), dtype=bool)
        mask = np.asarray(patch_mask, dtype=bool)
        if mask.shape != (self.PPA_size, self.PPA_size):
            raise ValueError(f"patch_mask must have shape {(self.PPA_size, self.PPA_size)}")
        return mask

    def _bits_to_int_plane(self, address: int, bits: int, signed: bool = False) -> np.ndarray:
        self._check_addr(address, bits)
        data = self.mem[address:address + bits].astype(np.uint64)
        weights = (np.uint64(1) << np.arange(bits, dtype=np.uint64))[:, None, None]
        out = np.sum(data * weights, axis=0, dtype=np.uint64)
        if signed and bits > 0:
            sign_bit = np.uint64(1) << np.uint64(bits - 1)
            modulus = np.uint64(1) << np.uint64(bits)
            signed_out = out.astype(np.int64)
            mask = (out & sign_bit) != 0
            signed_out[mask] = (out[mask] - modulus).astype(np.int64)
            return signed_out
        return out

    def _write_int_plane_to_bits(self, address: int, bits: int, values: np.ndarray,
                                 predicated: bool = False) -> None:
        self._check_addr(address, bits)
        values = np.asarray(values, dtype=np.int64)
        if values.shape != (self.TOTAL_H, self.TOTAL_W):
            raise ValueError(f"values must have shape {(self.TOTAL_H, self.TOTAL_W)}")
        mask = (1 << bits) - 1 if bits < 63 else (1 << 63) - 1
        unsigned = (values & mask).astype(np.uint64)
        for i in range(bits):
            plane = ((unsigned >> np.uint64(i)) & np.uint64(1)).astype(np.uint8)
            if predicated:
                self.mem[address + i] = np.where(self.pred == 1, plane, self.mem[address + i])
            else:
                self.mem[address + i] = plane

    def _load_init_file(self, path: str) -> None:
        data = np.load(path)
        if data.shape == self.mem.shape:
            self.mem = (data & 1).astype(np.uint8, copy=True)
            return
        if data.shape == (self.TOTAL_H, self.TOTAL_W):
            self._write_int_plane_to_bits(0, min(self.IMM_WIDTH, self.MEMORY_SIZE), data)
            return
        if data.ndim == 3 and data.shape[1:] == (self.TOTAL_H, self.TOTAL_W):
            depth = min(data.shape[0], self.MEMORY_SIZE)
            self.mem[:depth] = (data[:depth] & 1).astype(np.uint8)
            return
        raise ValueError(f"unsupported init file shape {data.shape}")

    # ------------------------------------------------------------------
    # Trace and backend protocol
    # ------------------------------------------------------------------
    def load_program(self, program: Program) -> None:
        program.validate(memory_size=self.MEMORY_SIZE, imm_width=self.IMM_WIDTH)
        self.program = program
        self.pc = 0
        self._repeat_frames.clear()

    def write_instruction(self, addr: int, instr: Instruction) -> None:
        instr.validate(memory_size=self.MEMORY_SIZE, imm_width=self.IMM_WIDTH)
        self.program.write(addr, instr)

    def load_data_buffer(self, values: Sequence[int], start_addr: int = 0) -> None:
        """Upload uint32 constants into the sequencer data buffer.

        Used in conjunction with BROADCAST.PE instructions: the instruction
        specifies a data-buffer word address and a bit count; the simulator
        reads `bits` LSBs of `data_buffer[addr]` and writes each bit into
        every PE's scratchpad as a predicate-masked MOV-immediate.
        """
        arr = np.asarray(list(values), dtype=np.uint32)
        if start_addr < 0 or start_addr + arr.size > self.DATA_BUFFER_DEPTH:
            raise ValueError("data buffer overflow")
        self.data_buffer[start_addr:start_addr + arr.size] = arr

    def load_input(self, buffer: np.ndarray) -> None:
        """Stage a full frame or one tile-typed frame.

        A normal frame has ``TOTAL_H × TOTAL_W`` bytes.  The deployed input
        path also accepts a ``N × TOTAL_W`` (288-byte on S6) tile frame and
        replicates those rows on write.  Keeping the replicated full view here
        makes plain LDG and LDG.TILE match input_column_memory.sv.
        """
        arr = np.asarray(buffer)
        full_shape = (self.TOTAL_H, self.TOTAL_W)
        tile_shape = (self.N, self.TOTAL_W)
        if arr.shape == tile_shape:
            self._input_tile_buffer = arr.astype(np.uint64, copy=True)
            staged = np.tile(self._input_tile_buffer, (self.PPA_size, 1))
        elif arr.shape == full_shape:
            self._input_tile_buffer = None
            staged = arr.astype(np.uint64, copy=True)
        else:
            raise ValueError(
                f"input buffer must have full-frame shape {full_shape} or "
                f"tile-frame shape {tile_shape}, got {arr.shape}"
            )
        self.host_input_buffer = staged
        self._input_loaded = True
        # data_register / load_buffer are 1-bit-plane views the LDG/STG
        # family operate on. Seed them with bit 0 so legacy single-bit-plane
        # callers see the right initial state; multi-bit LDGs reach into
        # host_input_buffer directly via LDG_PE(bit_index=…).
        self.LDG_DATA((staged & 1).astype(np.uint8))

    def execute(self, start: int = 0, end: Optional[int] = None) -> None:
        self.pc = start
        self._execute_end = len(self.program) if end is None else end
        self._repeat_frames.clear()
        self._xop = None                        # a prefix never crosses kernels
        while self.pc < self._execute_end:
            self.step()

    def _enter_repeat(self, instruction: Instruction, pc: int) -> Optional[Dict[str, Any]]:
        if pc + 1 >= len(self.program):
            raise ValueError(f"REPEAT header at pc {pc} has no stride word")
        stride = self.program[pc + 1]
        if stride.kind != InstructionKind.REPEAT_STRIDE:
            raise ValueError(f"REPEAT header at pc {pc} is not followed by a stride word")
        level = instruction.op if isinstance(instruction.op, RepeatLevel) else RepeatLevel(instruction.op)
        if level in self._repeat_frames:
            raise RuntimeError(f"REPEAT.{level.name} re-entered while active")
        body_start = pc + 2
        body_length = int(instruction.metadata["body_length"])
        self._repeat_frames[level] = {
            "remaining": int(instruction.metadata["iterations"]) - 1,
            "body_start": body_start,
            "body_end": body_start + body_length,
            "destination_stride": int(stride.metadata.get("destination_stride", 0)),
            "source_stride": int(stride.metadata.get("source_stride", 0)),
            "destination_offset": 0,
            "source_offset": 0,
        }
        before = self.cycle_estimate
        # The header and raw stride word each occupy one sequencer cycle. They
        # do not advance any array pipeline or decode the stride as an opcode.
        self.cycle_estimate += 2
        self.pc = body_start
        self._trace_event(instruction, pc, {
            "cycles_delta": self.cycle_estimate - before,
            "repeat": {
                "level": level.name,
                "iterations": int(instruction.metadata["iterations"]),
                "body_length": body_length,
                "destination_stride": self._repeat_frames[level]["destination_stride"],
                "source_stride": self._repeat_frames[level]["source_stride"],
            },
        })
        return self.trace[-1] if self.trace else None

    def _advance_repeat_pc(self) -> None:
        self.pc += 1
        inner = self._repeat_frames.get(RepeatLevel.L0)
        if inner is not None and self.pc >= inner["body_end"]:
            if inner["remaining"] > 0:
                inner["remaining"] -= 1
                inner["destination_offset"] += inner["destination_stride"]
                inner["source_offset"] += inner["source_stride"]
                self.pc = inner["body_start"]
                return
            del self._repeat_frames[RepeatLevel.L0]

        outer = self._repeat_frames.get(RepeatLevel.L1)
        if outer is not None and self.pc >= outer["body_end"]:
            if outer["remaining"] > 0:
                outer["remaining"] -= 1
                outer["destination_offset"] += outer["destination_stride"]
                outer["source_offset"] += outer["source_stride"]
                self.pc = outer["body_start"]
                return
            del self._repeat_frames[RepeatLevel.L1]

    def step(self) -> Optional[Dict[str, Any]]:
        if self.pc >= len(self.program):
            return None
        instr = self.program[self.pc]
        pc = self.pc
        if instr.kind == InstructionKind.REPEAT:
            self._xop = None                    # a REPEAT header consumes a prefix
            return self._enter_repeat(instr, pc)
        if instr.kind == InstructionKind.REPEAT_STRIDE:
            raise ValueError(f"orphan REPEAT stride word reached at pc {pc}")
        destination_offset = sum(
            frame["destination_offset"] for frame in self._repeat_frames.values()
        )
        source_offset = sum(
            frame["source_offset"] for frame in self._repeat_frames.values()
        )
        effective = apply_repeat_offsets(instr, destination_offset, source_offset)
        self._execute_instruction(effective, pc=pc)
        self._advance_repeat_pc()
        return self.trace[-1] if self.trace else None

    def read_memory(self, address: int, depth: int, signed: bool = False) -> np.ndarray:
        return self.get_memory_state_signed(address, depth) if signed else self.get_memory_state(address, depth)

    def read_predicate(self) -> np.ndarray:
        """Return the predicate register as an (H, W) uint8 array.

        Provided for API symmetry with
        :class:`SystemVerilogHardwareAcceleratorWrapper.read_predicate`.
        """
        return self.pred.astype(np.uint8, copy=True)

    def read_output(self) -> np.ndarray:
        return self.host_output_buffer.copy()

    def snapshot(self, watch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        watch = watch or {}
        bitplanes = {}
        for addr in watch.get("bitplanes", []):
            bitplanes[str(addr)] = self.mem[addr].astype(int).tolist()

        registers = {}
        for spec in watch.get("registers", []):
            addr, depth = spec["address"], spec["depth"]
            registers[f"{addr}:{depth}"] = self.get_memory_state(addr, depth).astype(int).tolist()

        return {
            "backend": self.backend_name,
            "cycle_estimate": self.cycle_estimate,
            "pc": self.pc,
            "pred": self.pred.astype(int).tolist(),
            "carry": self.carry.astype(int).tolist(),
            "bitplanes": bitplanes,
            "registers": registers,
            "data_register": self.data_register.astype(int).tolist(),
            "input_buffer": self.host_input_buffer.astype(int).tolist(),
            "output_buffer": self.host_output_buffer.astype(int).tolist(),
            "last_reduction": self.last_reduction_details,
            "last_news": self.last_news_details,
            "last_type2": self.last_type2_details,
        }

    def export_trace_jsonl(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            meta = {
                "_meta": True,
                "source": "functional",
                "backend": self.backend_name,
                "PPA_SIZE": self.PPA_size,
                "PATCH_SIZE": self.N,
                "PE_SIZE": self.TOTAL_H,
                "ALU_count": self.N * self.N,
            }
            fh.write(json.dumps(meta) + "\n")
            for row in self.trace:
                fh.write(json.dumps(row) + "\n")

    def _trace_event(self, instr: Instruction, pc: Optional[int], extra: Optional[Dict[str, Any]] = None) -> None:
        if not self.trace_enabled:
            return
        event = {
            "source": "functional",
            "backend": self.backend_name,
            "pc": pc,
            "cycle_estimate": self.cycle_estimate,
            "instruction": instr.to_dict(),
            "pred_pop": int(np.sum(self.pred)),
            "last_reduction": self.last_reduction_details,
            "last_news": self.last_news_details,
            "last_type2": self.last_type2_details,
        }
        if extra:
            event.update(extra)
        self.trace.append(event)

    # ------------------------------------------------------------------
    # Cycle-cost helpers for the global I/O macros (LDG / STG / STG_ASYNC)
    # ------------------------------------------------------------------
    # Issue/stream estimates, NOT cycle-accurate scheduling. Production-profile
    # cocotb measurements: LDG 10, STG issue 9, REDUCE stream 12+8b. Geometry
    # scaling below is an estimate for other grids. Capture conflicts, terminal
    # fencing, scalar-result visibility, NEWS drain and launch/fetch overhead
    # are not modeled here; use test_kernel_timing.py for complete-kernel costs.
    def _io_rounds(self) -> int:
        pixels_per_word = 32 // 8
        words_per_row = max(1, self.TOTAL_W // pixels_per_word)
        return (words_per_row + 2) // 3  # ceil-div by 3

    def _ldg_cycles_per_op(self) -> int:
        return max(1, self.PPA_size + 2)

    def _stg_cycles_per_op(self) -> int:
        return self._stg_async_cycles_per_op()

    def _stg_async_cycles_per_op(self) -> int:
        return max(1, self.PPA_size + 1)

    def _reduction_stream_cycles(self, bits: int) -> int:
        return self.PPA_size + 4 + self.PPA_size * bits

    # Back-compat shim: a few callers (and possibly downstream code) still
    # reference _estimate_io_cycles. Return the LDG estimate as the default;
    # but call-sites that need the STG variant must use _stg_cycles_per_op
    # directly.
    def _estimate_io_cycles(self) -> int:
        return self._ldg_cycles_per_op()

    def _execute_instruction(self, instr: Instruction, pc: Optional[int] = None) -> Any:
        # An instruction removed from the modelled RTL build (iob60) is rejected, never silently run.
        from .build_features import check_instruction
        check_instruction(instr)
        before_cycles = self.cycle_estimate
        result = None
        extra: Dict[str, Any] = {}

        # XOP prefix (io-boost): applies to this macro only, whatever it is.
        xop, self._xop = getattr(self, "_xop", None), None
        if instr.kind == InstructionKind.XOP:
            self._xop = (int(instr.rd or 0), int(instr.imm or 0))
            self.cycle_estimate += 1
        elif instr.kind in (InstructionKind.TYPE1, InstructionKind.TYPE1_IMM) and xop is not None:
            self._execute_type1_xop(instr, *xop)
        elif instr.kind == InstructionKind.TYPE1:
            op, src1_all_ones = self._decode_type1_op(instr.op)
            self.execute_S_type(instr.rd, instr.rd if instr.rs2 is None else instr.rs1,
                                instr.rs1 if instr.rs2 is None else instr.rs2,
                                instr.bits, src1_all_ones, op)
        elif instr.kind == InstructionKind.TYPE1_IMM:
            op, src1_all_ones = self._decode_type1_op(instr.op)
            self.execute_SI_type(instr.rd, instr.rd if instr.rs1 is None else instr.rs1,
                                 instr.imm or 0, instr.bits, src1_all_ones, op)
        elif instr.kind == InstructionKind.NEWS:
            self.execute_the_NEWS(instr.rd, instr.rs1, instr.op, instr.bits)
            extra["news"] = self.last_news_details
        elif instr.kind == InstructionKind.PREDICATE_STATE:
            self._execute_predicate_state(instr)
        elif instr.kind == InstructionKind.PREDICATE_IO:
            self._execute_predicate_io(instr)
        elif instr.kind == InstructionKind.PREDICATE_UPDATE:
            self._execute_predicate_update(instr)
        elif instr.kind == InstructionKind.PREDICATE_EVAL:
            self._execute_predicate_eval(instr)
        elif instr.kind == InstructionKind.PREDICATE_IMM:
            imm1_word = int(instr.rd if instr.rd is not None else instr.metadata.get("imm1_word", 0))
            imm2_word = int(instr.rs1 if instr.rs1 is not None else instr.metadata.get("imm2_word", 0))
            imm1 = [(imm1_word >> i) & 1 for i in range(self.N)]
            imm2 = [(imm2_word >> i) & 1 for i in range(self.N)]
            self.SETPRED_IMM(imm1, imm2, instr.op)
        elif instr.kind == InstructionKind.REDUCTION:
            result = self._execute_reduction_instr(instr)
            extra["reduction"] = self.last_reduction_details
        elif instr.kind == InstructionKind.LDG:
            # The physical selector is target_bit_index_in[2:0]. REPEAT still
            # strides the complete raw source field, then the I/O path consumes
            # only its low three bits.
            bit_index = int(instr.imm if instr.imm is not None else 0) & 0x7
            self.LDG_PE(instr.rd, bit_index=bit_index)
        elif instr.kind == InstructionKind.LDG_TILE:
            self.LDG_TILE_PE(
                instr.rd,
                selector=int(instr.imm or 0),
                bits=instr.bits,
            )
        elif instr.kind == InstructionKind.STG:
            bit_index = int(instr.imm if instr.imm is not None else 0) & 0x7
            self.STG_PE(instr.rs1, bit_index=bit_index)
        elif instr.kind == InstructionKind.STG_ASYNC:
            # Memory effect is identical to STG; timing differs (returns to
            # PC after PPA_SIZE+1 cycles vs ~26 for sync — see STG_ASYNC_PE).
            bit_index = int(instr.imm if instr.imm is not None else 0) & 0x7
            self.STG_ASYNC_PE(instr.rs1, bit_index=bit_index)
        elif instr.kind == InstructionKind.ABS:
            # ABS.PE: Rd <- |Rs1| over `bits` bit-planes. Per PE, the bit pattern
            # is the two-complement absolute value of the signed `bits`-bit
            # integer formed by mem[rs1+0..rs1+bits-1]. RTL captures the sign
            # then runs a bit-serial conditional negate; the numpy ref produces
            # the same final memory state by interpreting each PE's `bits`-bit
            # word as signed, taking abs(), and writing the result low-bit-first.
            self.ABS_PE(instr.rd, instr.rs1, instr.bits)
        elif instr.kind == InstructionKind.SEXT:
            self.SEXT_PE(instr.rd, instr.rs1, instr.bits)
        elif instr.kind == InstructionKind.BROADCAST:
            self.BROADCAST_PE(instr.rd, instr.imm or 0, instr.bits)
        elif instr.kind == InstructionKind.BROADCAST_PATCH:
            self.BROADCAST_PATCH_PE(instr.rd, instr.rs1, instr.bits, instr.op)
        elif instr.kind == InstructionKind.BROADCAST_SELECT:
            self.BROADCAST_SELECT_PE(int(instr.imm or 0))
        elif instr.kind == InstructionKind.BROADCAST_LOCAL:
            self.BROADCAST_LOCAL_PE(instr.rd, instr.rs1, instr.bits)
        elif instr.kind == InstructionKind.PATCH_HOPS:
            self.PATCH_HOPS(int(instr.imm or 0))
        elif instr.kind == InstructionKind.PATCH_MOVE:
            self.PATCH_MOVE_EAST(instr.rd, instr.rs1, instr.bits)
        elif instr.kind == InstructionKind.TYPE2:
            result = self.execute_type2(instr)
            extra["type2"] = self.last_type2_details
        elif instr.kind == InstructionKind.NOP:
            self.NOP()
        else:
            raise NotImplementedError(f"unsupported instruction kind {instr.kind}")

        extra["cycles_delta"] = self.cycle_estimate - before_cycles
        self._trace_event(instr, pc, extra)
        return result

    def _decode_type1_op(self, op: Any) -> tuple[ALUOps, bool]:
        if op == ALU_MOV:
            return ALUOps.AND, True
        if op == ALU_NOT:
            return ALUOps.XOR, True
        if isinstance(op, ALUOps):
            return op, False
        return ALUOps(int(op)), False

    def set_register_content_single_reg(self, address: int, depth: int, alu_index: int, param: int):
        self._check_addr(address, depth)
        if alu_index < 0 or alu_index >= self.ALU_count:
            raise ValueError("alu_index out of range")
        y, x = divmod(alu_index, self.TOTAL_W)
        value = int(param)
        for i in range(depth):
            self.mem[address + i, y, x] = (value >> i) & 1

    def set_register_content_ints(self, address: int, depth: int, values: List[int]):
        flat = np.asarray(values, dtype=np.int64)
        if flat.size != self.ALU_count:
            raise ValueError(f"values must contain {self.ALU_count} elements")
        self._write_int_plane_to_bits(address, depth, flat.reshape(self.TOTAL_H, self.TOTAL_W))

    def set_register_content_ints_grid(self, address: int, depth: int, values: List[List[int]]):
        arr = np.asarray(values, dtype=np.int64)
        if arr.shape != (self.TOTAL_H, self.TOTAL_W):
            raise ValueError(f"grid values must have shape {(self.TOTAL_H, self.TOTAL_W)}")
        self._write_int_plane_to_bits(address, depth, arr)

    def fetch_word(self, address: int):
        self._check_addr(address)
        return self.mem[address].reshape(-1).astype(int).tolist()

    def set_word(self, address: int, new_word):
        self._check_addr(address)
        if isinstance(new_word, int):
            bits = [((new_word >> i) & 1) for i in range(self.ALU_count)]
        else:
            bits = [int(v) & 1 for v in new_word]
        if len(bits) != self.ALU_count:
            raise ValueError(f"word must have {self.ALU_count} bits")
        self.mem[address] = np.asarray(bits, dtype=np.uint8).reshape(self.TOTAL_H, self.TOTAL_W)

    def get_predicate_register(self) -> List[int]:
        return self.pred.reshape(-1).astype(int).tolist()

    def set_predicate_register(self, new_predicate) -> None:
        if isinstance(new_predicate, int):
            bits = [((new_predicate >> i) & 1) for i in range(self.ALU_count)]
        else:
            bits = [int(v) & 1 for v in new_predicate]
        if len(bits) != self.ALU_count:
            raise ValueError(f"predicate must have {self.ALU_count} bits")
        self.pred = np.asarray(bits, dtype=np.uint8).reshape(self.TOTAL_H, self.TOTAL_W)

    def get_memory_state(self, address: int, depth: int):
        return self._bits_to_int_plane(address, depth, signed=False)

    def get_memory_state_signed(self, address: int, depth: int):
        return self._bits_to_int_plane(address, depth, signed=True)

    def load_image(self, path, address, depth):
        img = np.load(path)
        if img.shape != (self.TOTAL_H, self.TOTAL_W):
            raise ValueError(f"image must have shape {(self.TOTAL_H, self.TOTAL_W)}")
        self._write_int_plane_to_bits(address, depth, img)

    def memory_state_to_image(self, address, depth, path, clip: int = -1):
        data = self.get_memory_state(address=address, depth=depth)
        if clip != -1:
            data = np.clip(data, 0, clip)
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as exc:
            raise RuntimeError("matplotlib is required only for memory_state_to_image") from exc
        plt.imshow(data, cmap="gray")
        plt.savefig(path)
        plt.close()

    def get_recorded_program(self) -> str:
        return "\n".join(f"{i} : {instr}" for i, instr in enumerate(self.executed_program))

    # ------------------------------------------------------------------
    # Type-1 ALU
    # ------------------------------------------------------------------
    def _run_alu_nonpred(self, s1_plane, s2_plane, op_type: ALUOps, first_bit: bool):
        if op_type == ALUOps.ADD:
            cin = 0 if first_bit else self.carry
            total = np.asarray(s1_plane, dtype=np.uint8) + np.asarray(s2_plane, dtype=np.uint8) + cin
            self.carry = ((total >> 1) & 1).astype(np.uint8)
            return (total & 1).astype(np.uint8)

        if op_type == ALUOps.SUB:
            cin = 1 if first_bit else self.carry
            inv_s = 1 - np.asarray(s2_plane, dtype=np.uint8)
            total = np.asarray(s1_plane, dtype=np.uint8) + inv_s + cin
            self.carry = ((total >> 1) & 1).astype(np.uint8)
            return (total & 1).astype(np.uint8)

        if op_type == ALUOps.NEG:
            # NEG: Rd <- -Rs1. Computes (~s2_plane) + 1 bit-serially.
            # The RTL maps mem[Rs1] to alu_in_a (= s2_plane in numpy's
            # parameter order for the S-type call; see execute_S_type's
            # caller in _execute_instruction). cin starts at 1 on the
            # first bit and propagates the carry afterwards. s1_plane
            # (mem[Rd] before the write) is ignored — NEG is a 1-operand op.
            cin = 1 if first_bit else self.carry
            inv_s = 1 - np.asarray(s2_plane, dtype=np.uint8)
            total = inv_s + cin
            self.carry = ((total >> 1) & 1).astype(np.uint8)
            return (total & 1).astype(np.uint8)

        if op_type == ALUOps.OR:
            return (np.asarray(s1_plane, dtype=np.uint8) | np.asarray(s2_plane, dtype=np.uint8)).astype(np.uint8)
        if op_type == ALUOps.AND:
            return (np.asarray(s1_plane, dtype=np.uint8) & np.asarray(s2_plane, dtype=np.uint8)).astype(np.uint8)
        if op_type == ALUOps.XOR:
            return (np.asarray(s1_plane, dtype=np.uint8) ^ np.asarray(s2_plane, dtype=np.uint8)).astype(np.uint8)
        raise NotImplementedError(f"ALU op {op_type} is not implemented")

    def _run_alu_op(self, destination, s1_plane, s2_plane, op_type, first_bit):
        res = self._run_alu_nonpred(s1_plane, s2_plane, op_type, first_bit)
        return np.where(self.pred == 1, res, destination).astype(np.uint8)

    def execute_S_type(self, dest_addr, src1_addr, src2_addr, bits_to_process, src1_all_ones, op):
        self._check_addr(dest_addr, bits_to_process)
        self._check_addr(src2_addr, bits_to_process)
        if not src1_all_ones:
            self._check_addr(src1_addr, bits_to_process)
        if op == ALUOps.DIVSTEP:
            # Sign of the window before the step selects add (negative) or
            # subtract; the carry starts at ~sign, the source is XORed with ~sign.
            sign = np.asarray(self.mem[dest_addr + bits_to_process - 1], dtype=np.uint8).copy()
            inv = (1 - sign).astype(np.uint8)
            carry = inv.copy()
            for i in range(bits_to_process):
                d = np.asarray(self.mem[src1_addr + i], dtype=np.uint8)
                s = np.asarray(self.mem[src2_addr + i], dtype=np.uint8) ^ inv
                total = d + s + carry
                carry = ((total >> 1) & 1).astype(np.uint8)
                self.mem[dest_addr + i] = np.where(self.pred == 1, total & 1, self.mem[dest_addr + i]).astype(np.uint8)
            self.carry = carry
            self.cycle_estimate += bits_to_process + 1
            return
        for i in range(bits_to_process):
            s1_plane = 1 if src1_all_ones else self.mem[src1_addr + i]
            self.mem[dest_addr + i] = self._run_alu_op(
                destination=self.mem[dest_addr + i],
                s1_plane=s1_plane,
                s2_plane=self.mem[src2_addr + i],
                op_type=op,
                first_bit=(i == 0),
            )
        self.cycle_estimate += bits_to_process

    def _execute_type1_xop(self, instr: Instruction, c: int, fields: int) -> None:
        """A Type-1 macro under an XOP prefix: plane i of the source reads 0
        (or plane n-1 with sign extension) for i >= n, and the result goes to
        C + i in three-address mode; predicated-off PEs then copy Rd + i."""
        op, src1_all_ones = self._decode_type1_op(instr.op)
        if op == ALUOps.DIVSTEP or instr.rs2 is not None:
            raise ValueError("XOP applies to two-address Type-1 macros other than DIVSTEP")
        n, sx, three = fields & 0x1F, bool(fields & 0x20), bool(fields & 0x40)
        rd, bits = int(instr.rd), int(instr.bits)
        wd = c if three else rd
        self._check_addr(rd, bits)
        self._check_addr(wd, bits)
        imm_form = instr.kind == InstructionKind.TYPE1_IMM
        if imm_form:
            self._check_imm(int(instr.imm or 0))
        for i in range(bits):
            if imm_form:
                s2_plane = (int(instr.imm or 0) >> i) & 1
            elif n and i >= n:
                s2_plane = self.mem[instr.rs1 + n - 1] if sx else 0
            else:
                s2_plane = self.mem[instr.rs1 + i]
            s1_plane = 1 if src1_all_ones else self.mem[rd + i]
            self.mem[wd + i] = self._run_alu_op(
                destination=self.mem[rd + i],
                s1_plane=s1_plane,
                s2_plane=s2_plane,
                op_type=op,
                first_bit=(i == 0),
            )
        self.cycle_estimate += bits

    def execute_SI_type(self, dest_addr, src1_addr, immediate, bits_to_process, src1_all_ones, op):
        self._check_addr(dest_addr, bits_to_process)
        if not src1_all_ones:
            self._check_addr(src1_addr, bits_to_process)
        self._check_imm(int(immediate))
        for i in range(bits_to_process):
            imm_bit = (int(immediate) >> i) & 1
            s1_plane = 1 if src1_all_ones else self.mem[src1_addr + i]
            self.mem[dest_addr + i] = self._run_alu_op(
                destination=self.mem[dest_addr + i],
                s1_plane=s1_plane,
                s2_plane=imm_bit,
                op_type=op,
                first_bit=(i == 0),
            )
        self.cycle_estimate += bits_to_process

    def MOV_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"MOV_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, dest_addr, src1_addr, bits_to_process, True, ALUOps.AND)

    def MOV_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"MOV_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, dest_addr, Imm, bits_to_process, True, ALUOps.AND)

    def ADD_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"ADD_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, dest_addr, src1_addr, bits_to_process, False, ALUOps.ADD)

    def ADD_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"ADD_Rd_Rs1_Rs2 dest={dest_addr} src1={src1_addr} src2={src2_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, src1_addr, src2_addr, bits_to_process, False, ALUOps.ADD)

    def SUB_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"SUB_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, dest_addr, src1_addr, bits_to_process, False, ALUOps.SUB)

    def SUB_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"SUB_Rd_Rs1_Rs2 dest={dest_addr} src1={src1_addr} src2={src2_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, src1_addr, src2_addr, bits_to_process, False, ALUOps.SUB)

    def ADD_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"ADD_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, dest_addr, Imm, bits_to_process, False, ALUOps.ADD)

    def ADD_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"ADD_Rd_Rs1_Imm dest={dest_addr} src1={src1_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, src1_addr, Imm, bits_to_process, False, ALUOps.ADD)

    def SUB_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"SUB_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, dest_addr, Imm, bits_to_process, False, ALUOps.SUB)

    def SUB_Rd_Rs1_Imm(self, dest_addr: int, src2_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"SUB_Rd_Rs1_Imm dest={dest_addr} src1={src2_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, src2_addr, Imm, bits_to_process, False, ALUOps.SUB)

    def OR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"OR_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, dest_addr, src1_addr, bits_to_process, False, ALUOps.OR)

    def OR_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"OR_Rd_Rs1_Rs2 dest={dest_addr} src1={src1_addr} src2={src2_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, src1_addr, src2_addr, bits_to_process, False, ALUOps.OR)

    def AND_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"AND_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, dest_addr, src1_addr, bits_to_process, False, ALUOps.AND)

    def AND_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"AND_Rd_Rs1_Rs2 dest={dest_addr} src1={src1_addr} src2={src2_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, src1_addr, src2_addr, bits_to_process, False, ALUOps.AND)

    def XOR_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"XOR_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, dest_addr, src1_addr, bits_to_process, False, ALUOps.XOR)

    def XOR_Rd_Rs1_Rs2(self, dest_addr: int, src1_addr: int, src2_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"XOR_Rd_Rs1_Rs2 dest={dest_addr} src1={src1_addr} src2={src2_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, src1_addr, src2_addr, bits_to_process, False, ALUOps.XOR)

    def NOT_Rd_Rs1(self, dest_addr: int, src1_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"NOT_Rd_Rs1 dest={dest_addr} src1={src1_addr} bits={bits_to_process}")
        self.execute_S_type(dest_addr, dest_addr, src1_addr, bits_to_process, True, ALUOps.XOR)

    def OR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"OR_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, dest_addr, Imm, bits_to_process, False, ALUOps.OR)

    def OR_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"OR_Rd_Rs1_Imm dest={dest_addr} src1={src1_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, src1_addr, Imm, bits_to_process, False, ALUOps.OR)

    def AND_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"AND_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, dest_addr, Imm, bits_to_process, False, ALUOps.AND)

    def AND_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"AND_Rd_Rs1_Imm dest={dest_addr} src1={src1_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, src1_addr, Imm, bits_to_process, False, ALUOps.AND)

    def XOR_Rd_Imm(self, dest_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"XOR_Rd_Imm dest={dest_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, dest_addr, Imm, bits_to_process, False, ALUOps.XOR)

    def XOR_Rd_Rs1_Imm(self, dest_addr: int, src1_addr: int, Imm: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"XOR_Rd_Rs1_Imm dest={dest_addr} src1={src1_addr} Imm={Imm} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, src1_addr, Imm, bits_to_process, False, ALUOps.XOR)

    def INV_Rd(self, dest_addr: int, bits_to_process: int, wait_until_finish: bool = True):
        self._record(f"INV_Rd dest={dest_addr} bits={bits_to_process}")
        self.execute_SI_type(dest_addr, dest_addr, (1 << bits_to_process) - 1, bits_to_process, False, ALUOps.XOR)

    # ------------------------------------------------------------------
    # Predicate operations
    # ------------------------------------------------------------------
    def SET_PRED_ALL(self):
        self._record("SETPRED")
        self.pred = np.ones_like(self.pred, dtype=np.uint8)
        self.cycle_estimate += 1

    def CLEAR_PRED_ALL(self):
        self._record("CLEARPRED")
        self.pred = np.zeros_like(self.pred, dtype=np.uint8)
        self.cycle_estimate += 1

    def INV_PRED(self):
        self._record("INVPRED")
        self.pred = (1 - self.pred).astype(np.uint8)
        self.cycle_estimate += 1

    def SET_PRED_FROM_ADDR(self, address: int):
        self._record(f"SET_PRED addr={address}")
        self._check_addr(address)
        self.pred = (self.mem[address] & 1).astype(np.uint8)
        self.cycle_estimate += 1

    def SET_ADDR_FROM_PRED(self, dest_addr: int):
        self._record(f"SET_ADDR_FROM_PRED dest={dest_addr}")
        self._check_addr(dest_addr)
        self.mem[dest_addr] = np.where(self.pred == 1, self.pred, self.mem[dest_addr]).astype(np.uint8)
        self.cycle_estimate += 1

    def AND_PRED_Rs1(self, src1_addr: int):
        self._record(f"AND pred src1_addr={src1_addr}")
        self._check_addr(src1_addr)
        self.pred = (self.pred & self.mem[src1_addr]).astype(np.uint8)
        self.cycle_estimate += 1

    def OR_PRED_Rs1(self, src1_addr: int):
        self._record(f"OR pred src1_addr={src1_addr}")
        self._check_addr(src1_addr)
        self.pred = (self.pred | self.mem[src1_addr]).astype(np.uint8)
        self.cycle_estimate += 1

    def XOR_PRED_Rs1(self, src1_addr: int):
        self._record(f"XOR pred src1_addr={src1_addr}")
        self._check_addr(src1_addr)
        self.pred = (self.pred ^ self.mem[src1_addr]).astype(np.uint8)
        self.cycle_estimate += 1

    def EVALP_OP(self, Rs1: int, Rs2: int, operation: ALUOps):
        self._record(f"EVALP_OP Rs1={Rs1} Rs2={Rs2} op={operation.name}")
        self._check_addr(Rs1)
        self._check_addr(Rs2)
        if operation == ALUOps.AND:
            self.pred = (self.mem[Rs1] & self.mem[Rs2]).astype(np.uint8)
        elif operation == ALUOps.OR:
            self.pred = (self.mem[Rs1] | self.mem[Rs2]).astype(np.uint8)
        elif operation == ALUOps.XOR:
            self.pred = (self.mem[Rs1] ^ self.mem[Rs2]).astype(np.uint8)
        else:
            raise NotImplementedError(f"EVALP only supports AND/OR/XOR, not {operation}")
        self.cycle_estimate += 1

    def SETPRED_IMM(self, imm1: List[int], imm2: List[int], operation: ALUOps):
        if imm1 is None or imm2 is None:
            raise ValueError("imm1 and imm2 are required")
        if len(imm1) != self.N or len(imm2) != self.N:
            raise ValueError("predicate immediates must have length N")
        col = np.asarray(imm1, dtype=np.uint8)[:, None] & 1
        row = np.asarray(imm2, dtype=np.uint8)[None, :] & 1
        if operation == ALUOps.OR:
            patch_pred = col | row
        elif operation == ALUOps.AND:
            patch_pred = col & row
        elif operation == ALUOps.XOR:
            patch_pred = col ^ row
        else:
            raise NotImplementedError(f"operation {operation} was not implemented")
        self.pred = np.tile(patch_pred, (self.PPA_size, self.PPA_size)).astype(np.uint8)
        self.cycle_estimate += 1

    def MOVPI_AND(self, imm1: int, imm2: int):
        self.SETPRED_IMM([(imm1 >> i) & 1 for i in range(self.N)], [(imm2 >> i) & 1 for i in range(self.N)], ALUOps.AND)

    def MOVPI_OR(self, imm1: int, imm2: int):
        self.SETPRED_IMM([(imm1 >> i) & 1 for i in range(self.N)], [(imm2 >> i) & 1 for i in range(self.N)], ALUOps.OR)

    def MOVPI_XOR(self, imm1: int, imm2: int):
        self.SETPRED_IMM([(imm1 >> i) & 1 for i in range(self.N)], [(imm2 >> i) & 1 for i in range(self.N)], ALUOps.XOR)

    # ------------------------------------------------------------------
    # Predicate-instruction dispatchers (one per InstructionKind)
    # ------------------------------------------------------------------
    def _execute_predicate_state(self, instr: Instruction) -> None:
        """SETP / CLRP / INVP — pure predicate-register state changes."""
        op = instr.op if isinstance(instr.op, PredicateStateOp) else PredicateStateOp(instr.op)
        if op == PredicateStateOp.SET:
            self.SET_PRED_ALL()
        elif op == PredicateStateOp.CLEAR:
            self.CLEAR_PRED_ALL()
        elif op == PredicateStateOp.INV:
            self.INV_PRED()
        else:
            raise NotImplementedError(op)

    def _execute_predicate_io(self, instr: Instruction) -> None:
        """MOVP (pred <- mem[rs1]) / STP (mem[rd] <- pred)."""
        op = instr.op if isinstance(instr.op, PredicateIOOp) else PredicateIOOp(instr.op)
        if op == PredicateIOOp.LOAD:
            self.SET_PRED_FROM_ADDR(instr.rs1)
        elif op == PredicateIOOp.STORE:
            self.SET_ADDR_FROM_PRED(instr.rd)
        else:
            raise NotImplementedError(op)

    def _execute_predicate_update(self, instr: Instruction) -> None:
        """ANDP / ORP / XORP — pred <- pred OP mem[rs1]."""
        op = instr.op if isinstance(instr.op, ALUOps) else ALUOps(int(instr.op))
        if op == ALUOps.AND:
            self.AND_PRED_Rs1(instr.rs1)
        elif op == ALUOps.OR:
            self.OR_PRED_Rs1(instr.rs1)
        elif op == ALUOps.XOR:
            self.XOR_PRED_Rs1(instr.rs1)
        else:
            raise NotImplementedError(f"predicate-update op {op} (only AND/OR/XOR supported)")

    def _execute_predicate_eval(self, instr: Instruction) -> None:
        """EVALP — pred <- mem[rs1] OP mem[rs2]."""
        op = instr.op if isinstance(instr.op, ALUOps) else ALUOps(int(instr.op))
        self.EVALP_OP(instr.rs1, instr.rs2, op)

    # ------------------------------------------------------------------
    # NEWS
    # ------------------------------------------------------------------
    def _execute_news_step(self, Rd, Rs, direction):
        src = self.mem[Rs]
        shifted = np.zeros_like(src)
        if direction == NEWS_DIR.NORTH:
            shifted[:-1, :] = src[1:, :]
        elif direction == NEWS_DIR.SOUTH:
            shifted[1:, :] = src[:-1, :]
        elif direction == NEWS_DIR.EAST:
            shifted[:, 1:] = src[:, :-1]
        elif direction == NEWS_DIR.WEST:
            shifted[:, :-1] = src[:, 1:]
        else:
            raise NotImplementedError(f"direction {direction} was not implemented")
        self.mem[Rd] = np.where(self.pred == 1, shifted, self.mem[Rd]).astype(np.uint8)

    def execute_the_NEWS(self, Rd: int, Rs: int, direction: NEWS_DIR, bits: int):
        self._record(f"NEWS dest={Rd} source={Rs} bits={bits} direction={direction.name}")
        self._check_addr(Rd, bits)
        self._check_addr(Rs, bits)
        for i in range(bits):
            self._execute_news_step(Rd + i, Rs + i, direction)
        self.last_news_details = {"rd": Rd, "rs": Rs, "bits": bits, "direction": direction.name}
        self.cycle_estimate += bits * (2 if direction == NEWS_DIR.WEST else 1)

    # ------------------------------------------------------------------
    # Global data transfer
    # ------------------------------------------------------------------
    def LDG_DATA(self, binary_map):
        """Seed the 1-bit-plane data_register / load_buffer view.

        Used by `load_input` to set up the bit-0 plane for legacy
        single-bit-plane LDG flows (and by direct callers that already
        have a 1-bit map). Does NOT touch host_input_buffer — that's
        the host's full-width byte stage, which `LDG_PE(bit_index)`
        slices into to honour the ISA's bit_index field.
        """
        binary_map = np.asarray(binary_map, dtype=np.uint8)
        if binary_map.shape != (self.TOTAL_H, self.TOTAL_W):
            raise ValueError(f"binary map must have shape {(self.TOTAL_H, self.TOTAL_W)}")
        self.load_buffer = binary_map & 1
        self.data_register = self._patch_view(self.load_buffer).copy()

    def STG_DATA(self):
        self.host_output_buffer = self.load_buffer.astype(np.uint64)
        return self.load_buffer.copy()

    def LDG_PE(self, Rd: int, bit_index: int = 0):
        """LDG.PE Rd, bit_index — copy the global data_register into mem[Rd].

        Two paths model the RTL's input_column_memory:

        * **input loaded** (`load_input` was called → `_input_loaded=True`):
          refresh data_register from bit `bit_index` of host_input_buffer
          *before* the patch write. Mirrors the AXI input pump's
          target_bit_index_in extraction.
        * **input empty** (no AXI input received): data_register keeps
          whatever the last STG / LDG left it at — the RTL's
          input_column_memory just doesn't pulse propagate_data_global when
          its buffer is empty, so the patches' data_register survives.

        The predicate mask applies to the write into mem[Rd]: inactive
        PEs keep their previous mem[Rd] value.
        """
        self._record(f"LDG_PE dest={Rd} bit_index={bit_index}")
        self._check_addr(Rd)
        if bit_index < 0 or bit_index >= 64:
            raise ValueError(f"bit_index {bit_index} out of range [0, 64)")

        if self._input_loaded:
            plane = ((self.host_input_buffer >> np.uint64(bit_index))
                     & np.uint64(1)).astype(np.uint8)
            # Keep data_register in sync so a later STG-without-LDG path
            # picks up the latest extracted plane.
            self.data_register = self._patch_view(plane).copy()
            self.load_buffer = plane
        else:
            plane = self._unpatch_view(self.data_register)

        self.mem[Rd] = np.where(self.pred == 1, plane, self.mem[Rd]).astype(np.uint8)
        # Mirrors input_column_memory.sv's 4-state FSM duration (see comment
        # block above _io_rounds for the derivation).
        self.cycle_estimate += self._ldg_cycles_per_op()

    def LDG_TILE_PE(self, Rd: int, selector: int, bits: int = 1):
        """Load one selected input column-band into every patch column.

        ``selector`` is the effective raw source field after REPEAT striding:
        bits 2:0 select the first byte bit, bits 5:3 the six-column band, and
        bit 6 denotes tile mode.  The optimized burst marker in bit 7 allows
        several byte-contained planes to be loaded by one macro instruction.
        Bit 8 is band bit 3 on arrays with more than 8 patch columns (cereals-v1,
        60 x 60: bands 8 and 9); smaller arrays ignore it, as the RTL does.
        """
        self._record(f"LDG_TILE_PE dest={Rd} selector={selector} bits={bits}")
        self._check_addr(Rd, bits)
        if not self._input_loaded:
            raise RuntimeError("LDG.TILE requires a staged full or tile input frame")
        first_bit = selector & 0x7
        tile = (selector >> 3) & 0x7
        if self.PPA_size > 8:
            tile |= ((selector >> 8) & 1) << 3
        if first_bit + bits > 8:
            raise ValueError("LDG.TILE burst crosses the input-byte boundary")
        c0 = tile * self.N
        if c0 + self.N > self.TOTAL_W:
            raise ValueError(f"LDG.TILE selector {tile} is outside the input width")
        selected_bytes = np.tile(
            self.host_input_buffer[:, c0:c0 + self.N], (1, self.PPA_size)
        )
        for offset in range(bits):
            plane = ((selected_bytes >> np.uint64(first_bit + offset))
                     & np.uint64(1)).astype(np.uint8)
            self.mem[Rd + offset] = np.where(
                self.pred == 1, plane, self.mem[Rd + offset]
            ).astype(np.uint8)
            self.data_register = self._patch_view(plane).copy()
            self.load_buffer = plane
        # One setup request, one issue per plane, and one retirement edge.  A
        # legacy non-burst call has bits=1 and therefore the same 3-cycle cost.
        self.cycle_estimate += bits + 2

    def STG_PE(self, Rs: int, bit_index: int = 0):
        """STG.PE (sync): place one PE plane in an output-frame bit slot.

        Mirrors sequencer.sv's S_OP/4'b0001 phasing. Multiple STG instructions
        with different ``bit_index`` values assemble the same uint8 output
        frame, exactly like the RTL output packer.
        """
        self._record(f"STG_PE src={Rs} bit_index={bit_index}")
        self._check_addr(Rs)
        if bit_index < 0 or bit_index >= 64:
            raise ValueError(f"bit_index {bit_index} out of range [0, 64)")
        current = self._unpatch_view(self.data_register)
        updated = np.where(self.pred == 1, self.mem[Rs], current).astype(np.uint8)
        self.data_register = self._patch_view(updated).copy()
        self.load_buffer = updated
        bit = np.uint64(1) << np.uint64(bit_index)
        self.host_output_buffer = ((self.host_output_buffer & ~bit)
                                   | (updated.astype(np.uint64) << np.uint64(bit_index)))
        self.cycle_estimate += self._stg_cycles_per_op()

    def STG_ASYNC_PE(self, Rs: int, bit_index: int = 0):
        """STG_ASYNC.PE: non-blocking variant — PC advances after the
        systolic phase; capture FSM keeps draining in the background.

        Memory effect is identical to STG_PE (the numpy reference doesn't
        model the in-flight capture window). The cycle cost differs:
        sequencer.sv's S_OP/4'b0010 advances `increment_the_instruction_addr`
        on the same cycle it asserts `start_capture` (counter==PPA_SIZE),
        so the instruction itself only consumes ~PPA_SIZE+1 cycles. A
        subsequent LDG/STG/STG_ASYNC stalls at its own counter=0 until the
        in-flight capture finishes — that stall is a pipeline hazard cost,
        not part of this instruction's nominal cost.
        """
        self._record(f"STG_ASYNC_PE src={Rs} bit_index={bit_index}")
        self._check_addr(Rs)
        if bit_index < 0 or bit_index >= 64:
            raise ValueError(f"bit_index {bit_index} out of range [0, 64)")
        current = self._unpatch_view(self.data_register)
        updated = np.where(self.pred == 1, self.mem[Rs], current).astype(np.uint8)
        self.data_register = self._patch_view(updated).copy()
        self.load_buffer = updated
        bit = np.uint64(1) << np.uint64(bit_index)
        self.host_output_buffer = ((self.host_output_buffer & ~bit)
                                   | (updated.astype(np.uint64) << np.uint64(bit_index)))
        self.cycle_estimate += self._stg_async_cycles_per_op()

    def NEG_PE(self, Rd: int, Rs: int, bits: int):
        """NEG.PE: per-PE Rd <- -Rs (two's complement) over `bits` bit-planes.

        Predicate-masked: PEs with pred=0 keep mem[Rd+k] unchanged. Mirrors
        the RTL's single-instruction NEG (ALU opcode 4'b1100); replaces the
        legacy NOT + ADD #1 pair (2*bits cycles → bits cycles).
        """
        self._record(f"NEG_PE dest={Rd} src={Rs} bits={bits}")
        self.execute_S_type(Rd, Rd, Rs, bits, False, ALUOps.NEG)

    def ABS_PE(self, Rd: int, Rs: int, bits: int):
        """ABS.PE: per-PE, write |signed(mem[Rs:Rs+bits])| to mem[Rd:Rd+bits].

        Predicate-masked: PEs with pred=0 keep mem[Rd+k] unchanged. Mirrors
        the RTL's S_OP/4'b0100 sign-capture + S_OP/4'b0111 bit-op sequence,
        which computes two-complement when the source's sign bit is 1 and a
        pass-through copy otherwise. Modular semantics: abs(INT_MIN) wraps
        back to INT_MIN (e.g. abs(-128 as int8) = -128, same as the RTL).
        """
        self._record(f"ABS_PE dest={Rd} src={Rs} bits={bits}")
        self._check_addr(Rd, bits)
        self._check_addr(Rs, bits)
        unsigned = self.get_memory_state(Rs, bits).astype(np.int64)
        mask = (1 << bits) - 1
        sign = ((unsigned >> (bits - 1)) & 1).astype(np.int64)
        negated = ((~unsigned) + 1) & mask
        absed = np.where(sign == 1, negated, unsigned).astype(np.int64)
        for k in range(bits):
            new_bit = ((absed >> k) & 1).astype(np.uint8)
            self.mem[Rd + k] = np.where(self.pred == 1, new_bit, self.mem[Rd + k]).astype(np.uint8)
        # bits ALU cycles + 1 sign-capture cycle (matches RTL macro-instruction length).
        self.cycle_estimate += bits + 1

    def BROADCAST_PATCH_PE(self, Rd: int, Rs: int, bits: int,
                            corner: PatchCorner | str = PatchCorner.NW):
        """BCAST.PATCH.{corner}: per-patch corner-PE broadcast.

        For each of `bits` bit-planes, copy the chosen corner-PE's bit at
        mem[Rs+k] across every PE in the same patch and write it to
        mem[Rd+k]. Predicate masking applies to the write, not the source.
        Mirrors the RTL's S_OP/4'b1001..1100 dispatch.
        """
        self._check_addr(Rd, bits)
        self._check_addr(Rs, bits)
        if isinstance(corner, str):
            corner = PatchCorner(corner)
        # Corner-PE offset within an N×N patch.
        if corner == PatchCorner.NW:
            dy, dx = 0, 0
        elif corner == PatchCorner.NE:
            dy, dx = 0, self.N - 1
        elif corner == PatchCorner.SW:
            dy, dx = self.N - 1, 0
        elif corner == PatchCorner.SE:
            dy, dx = self.N - 1, self.N - 1
        else:
            raise NotImplementedError(corner)

        self._record(f"BROADCAST_PATCH_PE dest={Rd} src={Rs} bits={bits} corner={corner.value}")
        for k in range(bits):
            plane = self.mem[Rs + k]                       # (TOTAL_H, TOTAL_W)
            broadcast_plane = np.zeros_like(plane)
            for py in range(self.PPA_size):
                for px in range(self.PPA_size):
                    r0, c0 = py * self.N, px * self.N
                    corner_bit = plane[r0 + dy, c0 + dx]   # this patch's corner PE
                    broadcast_plane[r0:r0 + self.N, c0:c0 + self.N] = corner_bit
            self.mem[Rd + k] = np.where(self.pred == 1,
                                        broadcast_plane,
                                        self.mem[Rd + k]).astype(np.uint8)
        self.cycle_estimate += bits

    def BROADCAST_SELECT_PE(self, pe_index: int):
        """Select one row-major local PE for S_OP 14 indexed broadcasts."""
        if not 0 <= pe_index < self.N * self.N:
            raise ValueError(f"indexed-broadcast PE {pe_index} is outside an {self.N}x{self.N} patch")
        self._record(f"BROADCAST_SELECT_PE pe={pe_index}")
        self.broadcast_pe_index = int(pe_index)
        self.cycle_estimate += 1

    def PATCH_HOPS(self, hops: int):
        """S_OP 15: set PATCH.E's hop count from the low four bits (0 acts as 1)."""
        self.patch_hops = (int(hops) & 0xF) or 1
        self._record(f"PATCH_HOPS k={self.patch_hops}")
        self.cycle_estimate += 1

    def PATCH_MOVE_EAST(self, Rd: int, Rs: int, bits: int):
        """S_OP 3: move each plane mem[Rs+p] patch_hops whole patches east into mem[Rd+p].

        Plane by plane, as the RTL retires them in every patch column: latch, shift, then a
        predicated write, so overlapping ranges read planes written by earlier planes.
        """
        k = self.patch_hops
        self._record(f"PATCH_MOVE_EAST dest={Rd} src={Rs} bits={bits} k={k}")
        self._check_addr(Rd, bits)
        self._check_addr(Rs, bits)
        pes = k * self.N
        for p in range(bits):
            plane = self.mem[Rs + p]
            moved = np.zeros_like(plane)
            if pes < plane.shape[1]:
                moved[:, pes:] = plane[:, :plane.shape[1] - pes]
            self.mem[Rd + p] = np.where(self.pred == 1, moved, self.mem[Rd + p]).astype(np.uint8)
        self.cycle_estimate += bits * (k + 1)

    def BROADCAST_LOCAL_PE(self, Rd: int, Rs: int, bits: int):
        """Broadcast the selected local PE's source throughout every patch."""
        self._record(
            f"BROADCAST_LOCAL_PE dest={Rd} src={Rs} bits={bits} pe={self.broadcast_pe_index}"
        )
        self._check_addr(Rd, bits)
        self._check_addr(Rs, bits)
        dy, dx = divmod(self.broadcast_pe_index, self.N)
        for k in range(bits):
            patches = self._patch_view(self.mem[Rs + k])
            values = patches[:, :, dy, dx]
            broadcast = np.broadcast_to(
                values[:, :, None, None], patches.shape
            ).copy()
            plane = self._unpatch_view(broadcast)
            self.mem[Rd + k] = np.where(
                self.pred == 1, plane, self.mem[Rd + k]
            ).astype(np.uint8)
        self.cycle_estimate += bits

    def BROADCAST_PE(self, Rd: int, mem_src: int, bits: int):
        """BROADCAST.PE: write `bits` LSBs of data_buffer[mem_src] into
        mem[Rd..Rd+bits] of every PE (predicate-masked).

        Mirrors the RTL's S_OP/4'b1000 sequencer dispatch, which rewrites the
        outgoing instruction_type to SI_INSTR_TYPE and drives operand[0] from
        data_word[k] each cycle.

        Cycle cost: `bits + 1`. The +1 is the 1-cycle stall the sequencer
        introduces while data_buffer's BRAM sync-read populates `data_word`
        for the current macro-instruction. See rtl/sequencer.sv's
        `broadcast_stall_done` register.
        """
        self._record(f"BROADCAST_PE dest={Rd} mem_src={mem_src} bits={bits}")
        self._check_addr(Rd, bits)
        if mem_src < 0 or mem_src >= self.DATA_BUFFER_DEPTH:
            raise ValueError(f"data_buffer index {mem_src} out of range")
        word = int(self.data_buffer[mem_src])
        for k in range(bits):
            bit = (word >> k) & 1
            plane = np.full((self.TOTAL_H, self.TOTAL_W), bit, dtype=np.uint8)
            self.mem[Rd + k] = np.where(self.pred == 1, plane, self.mem[Rd + k]).astype(np.uint8)
        self.cycle_estimate += bits + 1

    def SEXT_PE(self, Rd: int, Rs: int, bits: int):
        """SEXT.PE: frozen-operand broadcast of mem[Rs] into mem[Rd..Rd+bits].

        Mirrors the RTL's S_OP/4'b0101 sub-op: each cycle reads mem[Rs] (a
        single bit per PE) and writes it to mem[Rd+k]. Predicate-masked PEs
        keep their old destination bits.
        """
        self._record(f"SEXT_PE dest={Rd} src={Rs} bits={bits}")
        self._check_addr(Rd, bits)
        self._check_addr(Rs)
        sign_plane = self.mem[Rs].astype(np.uint8)
        for k in range(bits):
            self.mem[Rd + k] = np.where(self.pred == 1, sign_plane, self.mem[Rd + k]).astype(np.uint8)
        self.cycle_estimate += bits

    # ------------------------------------------------------------------
    # Hardware REPEAT (loop) instructions
    # ------------------------------------------------------------------
    def REPEAT_L0(self, iter_count: int, body_len: int,
                  dest_stride: int, src_stride: int,
                  dest_enable_mask: int = 0xFFFFFFFF,
                  src_enable_mask: int = 0xFFFFFFFF) -> None:
        """Record a REPEAT.L0 (inner hardware loop) instruction.

        The next ``body_len`` simulator calls form the loop body. They
        are recorded into ``executed_program`` only once (the first
        iteration). The caller must still execute ALL iterations
        functionally — use :meth:`suppress_recording` for iterations
        2..N so they run but don't inflate the stored instruction count.

        The strides and enable masks are metadata for the ISA encoder
        and RTL; the simulator itself doesn't apply them (the caller
        passes the right addresses each iteration).
        """
        self._record(
            f"REPEAT_L0 iter={iter_count} body={body_len} "
            f"ds={dest_stride} ss={src_stride} "
            f"de=0x{dest_enable_mask:x} se=0x{src_enable_mask:x}"
        )

    def REPEAT_L1(self, iter_count: int, body_len: int,
                  dest_stride: int, src_stride: int,
                  dest_enable_mask: int = 0xFFFFFFFF,
                  src_enable_mask: int = 0xFFFFFFFF) -> None:
        """Record a REPEAT.L1 (outer hardware loop) instruction.

        Same semantics as :meth:`REPEAT_L0` but targets the outer
        nesting level. An L1 body may contain an L0 REPEAT.
        """
        self._record(
            f"REPEAT_L1 iter={iter_count} body={body_len} "
            f"ds={dest_stride} ss={src_stride} "
            f"de=0x{dest_enable_mask:x} se=0x{src_enable_mask:x}"
        )

    @contextmanager
    def suppress_recording(self):
        """Temporarily disable instruction recording.

        Use this around iterations 2..N of a REPEAT body so the
        simulator still executes functionally but doesn't record
        duplicate instructions into ``executed_program``::

            sim.REPEAT_L0(iter_count=8, body_len=2, ds=1, ss=1)
            sim.SET_PRED_FROM_ADDR(address=base)      # recorded (iter 0)
            sim.ADD_Rd_Rs1(dest_addr=prod, ...)        # recorded (iter 0)
            with sim.suppress_recording():
                for k in range(1, 8):                  # NOT recorded
                    sim.SET_PRED_FROM_ADDR(address=base + k)
                    sim.ADD_Rd_Rs1(dest_addr=prod + k, ...)
        """
        old = self.record_program
        self.record_program = False
        try:
            yield
        finally:
            self.record_program = old

    # ------------------------------------------------------------------
    # Reductions
    # ------------------------------------------------------------------
    def _active_values(self, Rs: int, bits: int) -> np.ndarray:
        values = self.get_memory_state(Rs, bits).astype(np.uint64)
        return values[self.pred == 1]

    def RED_SUM(self, Rs: int, bits: int):
        active = self._active_values(Rs, bits)
        result = int(np.sum(active, dtype=np.uint64))
        self.last_reduction_result = result
        self.last_reduction_details = {"op": "SUM", "rs": Rs, "bits": bits, "active": int(active.size), "result": result}
        self.cycle_estimate += self._reduction_stream_cycles(bits)
        return result

    def RED_AND(self, Rs: int, bits: int):
        values = self.get_memory_state(Rs, bits).astype(np.uint64)
        identity = (np.uint64(1) << np.uint64(bits)) - np.uint64(1) if bits else np.uint64(0)
        masked = np.where(self.pred == 1, values, identity).astype(np.uint64)
        result = int(np.bitwise_and.reduce(masked.reshape(-1), initial=identity))
        self.last_reduction_result = result
        self.last_reduction_details = {"op": "AND", "rs": Rs, "bits": bits, "active": int(np.sum(self.pred)), "result": result}
        self.cycle_estimate += self._reduction_stream_cycles(bits)
        return result

    def RED_OR(self, Rs: int, bits: int):
        values = self.get_memory_state(Rs, bits).astype(np.uint64)
        masked = np.where(self.pred == 1, values, np.uint64(0)).astype(np.uint64)
        result = int(np.bitwise_or.reduce(masked.reshape(-1), initial=np.uint64(0)))
        self.last_reduction_result = result
        self.last_reduction_details = {"op": "OR", "rs": Rs, "bits": bits, "active": int(np.sum(self.pred)), "result": result}
        self.cycle_estimate += self._reduction_stream_cycles(bits)
        return result

    def RED_XOR(self, Rs: int, bits: int):
        values = self.get_memory_state(Rs, bits).astype(np.uint64)
        masked = np.where(self.pred == 1, values, np.uint64(0)).astype(np.uint64)
        result = int(np.bitwise_xor.reduce(masked.reshape(-1), initial=np.uint64(0)))
        self.last_reduction_result = result
        self.last_reduction_details = {"op": "XOR", "rs": Rs, "bits": bits, "active": int(np.sum(self.pred)), "result": result}
        self.cycle_estimate += self._reduction_stream_cycles(bits)
        return result

    def _execute_reduction_instr(self, instr: Instruction):
        op = instr.op if isinstance(instr.op, ReductionOp) else ReductionOp(instr.op)
        slot = instr.rd if instr.rd is not None else 0

        if op in (ReductionOp.SUM_ROW, ReductionOp.AND_ROW,
                  ReductionOp.OR_ROW, ReductionOp.XOR_ROW):
            row_results = self._reduce_per_row(instr.rs1, instr.bits, op)
            # Park one scalar per PPA-row at data_buffer[slot..slot+PPA-1].
            for row_idx, value in enumerate(row_results):
                # sequencer.sv truncates reduction_slot_addr + pulse_index to
                # DATA_AW=10 before the scalar RAM write.
                addr = (slot + row_idx) & (self.DATA_BUFFER_DEPTH - 1)
                self.data_buffer[addr] = np.uint32(int(value) & 0xFFFFFFFF)
            # `last_reduction_result` only captures one scalar for the global
            # variants. For row variants the tests read data_buffer directly.
            return row_results

        if op == ReductionOp.SUM:
            result = self.RED_SUM(instr.rs1, instr.bits)
        elif op == ReductionOp.AND:
            result = self.RED_AND(instr.rs1, instr.bits)
        elif op == ReductionOp.OR:
            result = self.RED_OR(instr.rs1, instr.bits)
        elif op == ReductionOp.XOR:
            result = self.RED_XOR(instr.rs1, instr.bits)
        else:
            raise NotImplementedError(op)

        # Phase 3 result-buffer path: park the scalar at data_buffer[slot] so
        # a later BROADCAST.PE can consume it. The encoder packs the slot into
        # `rd`; legacy programs that don't set a slot land at data_buffer[0],
        # which is harmless because they don't read it back via BROADCAST.
        if 0 <= slot < self.DATA_BUFFER_DEPTH:
            self.data_buffer[slot] = np.uint32(int(result) & 0xFFFFFFFF)
        return result

    def _reduce_per_row(self, Rs: int, bits: int, op: ReductionOp):
        """Per-PPA-row reduction; returns a list of PPA_size scalars.

        Each PPA-row owns N x (PPA_size*N) PEs. For SUM the result is the
        ordinary sum of all active PEs in the row (each treated as a
        `bits`-wide unsigned integer). For AND/OR/XOR the result is the
        bit-wise reduction across all active PEs in the row, giving a
        `bits`-wide integer.
        """
        self._check_addr(Rs, bits)
        values = self.get_memory_state(Rs, bits).astype(np.uint64)
        pred_mask = (self.pred == 1)
        out: List[int] = []
        for row_idx in range(self.PPA_size):
            r0 = row_idx * self.N
            r1 = (row_idx + 1) * self.N
            row_vals = values[r0:r1]
            row_active = pred_mask[r0:r1]
            active_vals = row_vals[row_active]
            if op == ReductionOp.SUM_ROW:
                scalar = int(np.sum(active_vals, dtype=np.uint64))
            elif op == ReductionOp.AND_ROW:
                identity = (np.uint64(1) << np.uint64(bits)) - np.uint64(1) if bits else np.uint64(0)
                scalar = int(np.bitwise_and.reduce(
                    active_vals, initial=identity)) if active_vals.size else int(identity)
            elif op == ReductionOp.OR_ROW:
                scalar = int(np.bitwise_or.reduce(
                    active_vals, initial=np.uint64(0))) if active_vals.size else 0
            elif op == ReductionOp.XOR_ROW:
                scalar = int(np.bitwise_xor.reduce(
                    active_vals, initial=np.uint64(0))) if active_vals.size else 0
            else:
                raise NotImplementedError(op)
            out.append(scalar)
        # Bookkeeping for trace consumers (most test code reads data_buffer
        # directly for row variants).
        self.last_reduction_details = {
            "op": op.value, "rs": Rs, "bits": bits,
            "row_results": out,
        }
        self.cycle_estimate += self._reduction_stream_cycles(bits)
        return out

    # ------------------------------------------------------------------
    # Raw patch words and the RTL systolic Type-2 overlay
    # ------------------------------------------------------------------
    def read_patch_word(self, patch_row: int, patch_col: int, address: int) -> int:
        """Return one physical patch-memory word as a little-endian integer.

        Bit ``i`` is local PE ``i`` in row-major order, matching the BRAM word
        and the low-lane packing used by the RTL Type-2 sidecar.  This is a
        low-level debug/staging API; normal algorithms should use named
        registers through :class:`cereals.FabricSimulator`.
        """
        self._check_addr(address)
        if not (0 <= patch_row < self.PPA_size and 0 <= patch_col < self.PPA_size):
            raise ValueError("patch coordinates out of range")
        bits = self._patch_view(self.mem[address])[patch_row, patch_col].reshape(-1)
        word = 0
        for bit_index, bit in enumerate(bits):
            word |= (int(bit) & 1) << bit_index
        return word

    def write_patch_word(self, patch_row: int, patch_col: int, address: int, word: int) -> None:
        """Write one physical patch-memory word to the functional scratchpad."""
        self._check_addr(address)
        if not (0 <= patch_row < self.PPA_size and 0 <= patch_col < self.PPA_size):
            raise ValueError("patch coordinates out of range")
        width = self.N * self.N
        if word < 0 or word >= (1 << width):
            raise ValueError(f"patch word must fit in {width} bits")
        row0, col0 = patch_row * self.N, patch_col * self.N
        for bit_index in range(width):
            local_row, local_col = divmod(bit_index, self.N)
            self.mem[address, row0 + local_row, col0 + local_col] = (
                (int(word) >> bit_index) & 1
            )

    @staticmethod
    def _unpack_s8_pair(word: int) -> np.ndarray:
        pair = np.empty(2, dtype=np.int64)
        for lane in range(2):
            value = (int(word) >> (8 * lane)) & 0xFF
            pair[lane] = value - 0x100 if value & 0x80 else value
        return pair

    def _check_systolic_geometry(self) -> None:
        # The built 2x2-per-patch overlay consumes four int8 lanes and writes a
        # 32-bit packed result.  Smaller patch words cannot represent it.
        if self.N * self.N < 32 or self.dsp_per_patch < 4:
            raise ValueError(
                "SYS.* requires a patch word of at least 32 bits and four "
                "Type-2 lanes per patch"
            )

    def _systolic_edge_pairs(self, rs1: int, rs2: int) -> tuple[np.ndarray, np.ndarray]:
        self._check_addr(rs1)
        self._check_addr(rs2)
        a_edge = np.empty((self.PPA_size, 2), dtype=np.int64)
        b_edge = np.empty((self.PPA_size, 2), dtype=np.int64)
        for patch in range(self.PPA_size):
            # RTL edge taps: patch(row,0).read_data_src1[15:0] and
            # patch(0,col).read_data_src2[15:0].  The two BRAMs are mirrors in
            # the architecture, so the functional model has one memory image.
            a_edge[patch] = self._unpack_s8_pair(
                self.read_patch_word(patch, 0, rs1)
            )
            b_edge[patch] = self._unpack_s8_pair(
                self.read_patch_word(0, patch, rs2)
            )
        return a_edge, b_edge

    def _advance_systolic_operands(self, rs1: int, rs2: int) -> None:
        a_edge, b_edge = self._systolic_edge_pairs(rs1, rs2)

        # The physical instruction bus is delayed by one register per patch
        # column.  A moves east at exactly that rate, so at the architectural
        # tile-instruction boundary the newly tapped A pair is visible to every
        # column.  B moves through rows that execute in phase and therefore
        # advances one row per issued SYS instruction.
        self._systolic_a[:] = a_edge[:, None, :]
        next_b = self._systolic_b.copy()
        next_b[0, :, :] = b_edge
        next_b[1:, :, :] = self._systolic_b[:-1, :, :]
        self._systolic_b = next_b

    def _execute_systolic(self, instr: Instruction, op: Type2Op) -> None:
        self._check_systolic_geometry()
        if instr.rs1 is None or instr.rs2 is None:
            raise ValueError(f"{op.value} requires A and B staging addresses")
        patch_mask = self._patch_mask_array(instr.patch_mask)
        if not np.all(patch_mask):
            raise ValueError("SYS.* is a grid-wide RTL operation and cannot use a patch mask")

        if op == Type2Op.SYS_INIT:
            # T2_SHIFT is fixed at six in the deployed patch, hence a seed of
            # 2^(6-1). START and operand-register advance happen on the same
            # clock edge; no MAC is performed by INIT.
            self._systolic_acc.fill(1 << 5)
            self._systolic_active = True
        elif not self._systolic_active:
            raise RuntimeError("SYS.STEP requires a preceding SYS.INIT")
        else:
            product = (
                self._systolic_a[:, :, :, None]
                * self._systolic_b[:, :, None, :]
            )
            self._systolic_acc = self._wrap_type2_acc(self._systolic_acc + product)

        self._advance_systolic_operands(instr.rs1, instr.rs2)

    def _drain_systolic(self, instr: Instruction) -> None:
        if instr.rd is None:
            raise ValueError("SYS.DRAIN/SCALE_CLIP requires a destination address")
        # The RTL drain is fixed to arithmetic >> 6 and signed-int8 saturation.
        # Its accumulator already contains SYS.INIT's rounding bias, so adding
        # another bias here would round twice.
        values = np.clip(self._systolic_acc >> 6, -128, 127).astype(np.int64)
        for patch_row in range(self.PPA_size):
            for patch_col in range(self.PPA_size):
                word = 0
                lanes = values[patch_row, patch_col].reshape(-1)
                for lane, value in enumerate(lanes):
                    word |= (int(value) & 0xFF) << (8 * lane)
                self.write_patch_word(patch_row, patch_col, instr.rd, word)
        self._systolic_active = False

    # ------------------------------------------------------------------
    # Type-2 regular per-patch subsystem
    # ------------------------------------------------------------------
    def register_type2_kernel(self, name: str, kernel: Callable[..., np.ndarray], latency: int = 4) -> None:
        self.type2_kernels[name] = kernel
        self.type2_latency[name] = latency

    def _wrap_type2_acc(self, x):
        """Wrap to a signed TYPE2_ACC_BITS-wide value (the DSP48E2 P register).
        Matches the RTL's modular overflow exactly. Won't trigger for the
        encoder's ~21-bit accumulators, but makes the bit-identical anchor rigorous."""
        bits = self.TYPE2_ACC_BITS
        half = 1 << (bits - 1)
        full = 1 << bits
        return ((x + half) % full) - half

    def _type2_cycles(self, op_value: str) -> int:
        """Cycle cost of a Type-2 op under the configured DSP_PER_PATCH (bake-off
        rungs {1,4,8}). Elementwise ops feed the DSPs ceil(N*N / dsp) cycles;
        transpose (IMPORT/EXPORT) and the host-side / reduction ops keep the
        fixed `type2_latency` estimate. The DSP feed is BRAM-bandwidth-matched
        in Model A: 4 DSP = 2 fetches (port A of each BRAM), 8 DSP = 4 fetches
        (all 4 ports — A-operands in one BRAM, B in the other)."""
        elementwise = {
            Type2Op.ADD.value, Type2Op.SUB.value, Type2Op.MUL.value,
            Type2Op.MAC.value, Type2Op.SCALE_CLIP.value, Type2Op.COPY.value,
        }
        if op_value in elementwise:
            lanes = self.N * self.N
            return -(-lanes // max(1, self.dsp_per_patch))  # ceil(lanes/dsp)
        return self.type2_latency.get(op_value, 4)

    def execute_type2(self, instr: Instruction):
        op = instr.op if isinstance(instr.op, Type2Op) else Type2Op(instr.op) if instr.op in Type2Op._value2member_map_ else instr.op
        op_value = op.value if isinstance(op, Type2Op) else str(op)
        patch_mask = self._patch_mask_array(instr.patch_mask)
        results = []

        if op in (Type2Op.SYS_INIT, Type2Op.SYS_STEP):
            self._execute_systolic(instr, op)
            self.cycle_estimate += self._type2_cycles(op_value)
            self.last_type2_details = {
                "op": op_value,
                "rd": instr.rd,
                "rs1": instr.rs1,
                "rs2": instr.rs2,
                "mode": "systolic",
                "accumulator_min": int(self._systolic_acc.min()),
                "accumulator_max": int(self._systolic_acc.max()),
                "patch_mask": patch_mask.astype(int).tolist(),
                "results": results,
            }
            return results

        # In RTL, SCALE_CLIP is also SYS.DRAIN.  A live SYS tile selects the
        # packed four-lane accumulator state and writes one raw BRAM word per
        # patch.  Outside a SYS tile we retain the documented unpacked Type-2
        # exploration behavior below.
        if op == Type2Op.SCALE_CLIP and self._systolic_active:
            self._drain_systolic(instr)
            self.cycle_estimate += 1
            self.last_type2_details = {
                "op": op_value,
                "rd": instr.rd,
                "rs1": instr.rs1,
                "rs2": instr.rs2,
                "mode": "systolic-drain",
                "patch_mask": patch_mask.astype(int).tolist(),
                "results": results,
            }
            return results

        if op == Type2Op.IMPORT_REPL_SEL:
            # Every PE's value is the BCAST.SELECT PE's byte of its patch (the RTL stamps one word whose four
            # lanes all hold it); then the select advances by one PE, wrapping at the patch size.
            n = self.N * self.N
            view = self._patch_view(self.get_memory_state(instr.rs1, instr.bits))
            idx = int(self.broadcast_pe_index)
            dy, dx = divmod(idx, self.N)
            for py in range(self.PPA_size):
                for px in range(self.PPA_size):
                    if patch_mask[py, px]:
                        value = view[py, px, dy, dx] if idx < n else 0
                        self.type2_mem[py, px, instr.rd] = np.full((self.N, self.N), value, dtype=view.dtype)
            self.broadcast_pe_index = 0 if idx >= n - 1 else idx + 1
            self.cycle_estimate += self._type2_cycles(op_value)
            self.last_type2_details = {"op": op_value, "rd": instr.rd, "rs1": instr.rs1, "rs2": instr.rs2,
                                       "patch_mask": patch_mask.astype(int).tolist(), "results": results}
            return results

        if op == Type2Op.EXPORT_T1:
            full = self.get_memory_state(instr.rd, instr.bits).astype(np.int64)
            full_view = self._patch_view(full)
            for py in range(self.PPA_size):
                for px in range(self.PPA_size):
                    if patch_mask[py, px]:
                        full_view[py, px] = self.type2_mem[py, px, instr.rs1]
            self._write_int_plane_to_bits(instr.rd, instr.bits, self._unpatch_view(full_view), predicated=True)
            self.cycle_estimate += self._type2_cycles(op_value)
            self.last_type2_details = {
                "op": op_value,
                "rd": instr.rd,
                "rs1": instr.rs1,
                "rs2": instr.rs2,
                "patch_mask": patch_mask.astype(int).tolist(),
                "results": results,
            }
            return results

        for py in range(self.PPA_size):
            for px in range(self.PPA_size):
                if not patch_mask[py, px]:
                    continue
                # IMPORT_REPL differs from IMPORT_T1 only in HOW the packed words are built
                # (one word stamped NWORDS times vs NWORDS built separately). This model holds one
                # value per PE and does not represent packing at all, so the two are the same op
                # here. The packing-level difference is verified against an inline RTL reference in
                # tests/rtl/type2_grid_test.py, per the repo's precedent for the corner-turn.
                if op in (Type2Op.IMPORT_T1, Type2Op.IMPORT_REPL):
                    self.type2_mem[py, px, instr.rd] = self._patch_view(self.get_memory_state(instr.rs1, instr.bits))[py, px]
                elif op == Type2Op.START:
                    # RTL-sidecar-only op: seeds the DSP P-reg accumulator with the
                    # round bias (round-in-DSP). This high-level model has no P-reg —
                    # it folds the round into SCALE_CLIP instead — so START is a no-op
                    # here. See research/archive/development_notes/type2_m2_rtl_spec.md (AS-BUILT) on the model fork.
                    pass
                elif op == Type2Op.COPY:
                    self.type2_mem[py, px, instr.rd] = self.type2_mem[py, px, instr.rs1]
                elif op == Type2Op.ADD:
                    self.type2_mem[py, px, instr.rd] = self._wrap_type2_acc(
                        self.type2_mem[py, px, instr.rs1] + self.type2_mem[py, px, instr.rs2])
                elif op == Type2Op.SUB:
                    self.type2_mem[py, px, instr.rd] = self._wrap_type2_acc(
                        self.type2_mem[py, px, instr.rs1] - self.type2_mem[py, px, instr.rs2])
                elif op == Type2Op.MUL:
                    self.type2_mem[py, px, instr.rd] = self._wrap_type2_acc(
                        self.type2_mem[py, px, instr.rs1] * self.type2_mem[py, px, instr.rs2])
                elif op == Type2Op.MAC:
                    # Fused multiply-accumulate into rd (TYPE2_ACC_BITS-wide accumulator).
                    prod = self.type2_mem[py, px, instr.rs1] * self.type2_mem[py, px, instr.rs2]
                    self.type2_mem[py, px, instr.rd] = self._wrap_type2_acc(
                        self.type2_mem[py, px, instr.rd] + prod)
                elif op == Type2Op.SCALE_CLIP:
                    # Signed round-shift then clip to `width` — the ONLY numeric the
                    # RTL must match bit-for-bit. shift/width from metadata (demo s=6, int8).
                    s = int(instr.metadata.get("shift", 6))
                    w = int(instr.metadata.get("width", 8))
                    x = self.type2_mem[py, px, instr.rs1]
                    # round-half-up via +2^(s-1) bias, then arithmetic (sign-preserving) >> s
                    temp = (x + (1 << (s - 1))) >> s if s > 0 else x
                    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
                    self.type2_mem[py, px, instr.rd] = np.clip(temp, lo, hi)
                elif op == Type2Op.DIV:
                    denom = self.type2_mem[py, px, instr.rs2]
                    self.type2_mem[py, px, instr.rd] = np.where(denom == 0, 0, self.type2_mem[py, px, instr.rs1] // denom)
                elif op == Type2Op.PATCH_SUM:
                    value = int(np.sum(self.type2_mem[py, px, instr.rs1]))
                    self.type2_mem[py, px, instr.rd].fill(value)
                    results.append(value)
                elif op == Type2Op.PATCH_MAX:
                    value = int(np.max(self.type2_mem[py, px, instr.rs1]))
                    self.type2_mem[py, px, instr.rd].fill(value)
                    results.append(value)
                elif op == Type2Op.PATCH_MIN:
                    value = int(np.min(self.type2_mem[py, px, instr.rs1]))
                    self.type2_mem[py, px, instr.rd].fill(value)
                    results.append(value)
                elif op == Type2Op.LUT:
                    lut = instr.metadata.get("lut")
                    if lut is None:
                        raise ValueError("LUT type2 instruction requires metadata['lut']")
                    lut_arr = np.asarray(lut)
                    self.type2_mem[py, px, instr.rd] = lut_arr[self.type2_mem[py, px, instr.rs1]]
                elif op == Type2Op.APPLY or op_value in self.type2_kernels:
                    kernel_name = instr.metadata.get("kernel", op_value)
                    kernel = self.type2_kernels[kernel_name]
                    self.type2_mem[py, px, instr.rd] = kernel(
                        self.type2_mem[py, px, instr.rs1],
                        None if instr.rs2 is None else self.type2_mem[py, px, instr.rs2],
                        **{k: v for k, v in instr.metadata.items() if k != "kernel"},
                    )
                else:
                    raise NotImplementedError(f"Type-2 op {op} is not implemented")

        self.cycle_estimate += self._type2_cycles(op_value)
        self.last_type2_details = {
            "op": op_value,
            "rd": instr.rd,
            "rs1": instr.rs1,
            "rs2": instr.rs2,
            "patch_mask": patch_mask.astype(int).tolist(),
            "results": results,
        }
        return results

    # ------------------------------------------------------------------
    # Control and experimental helpers
    # ------------------------------------------------------------------
    def NOP(self):
        self._record("NOP")
        self.cycle_estimate += 1

    def systolic_rotate(self, dest_addr: int, src_addr: int, bits_to_process: int):
        self._record(f"experimental_sysrotate dest={dest_addr} src_addr={src_addr} bits={bits_to_process}")
        for i in range(bits_to_process):
            rotated = np.roll(self.mem[src_addr + i], shift=1, axis=0)
            self.mem[dest_addr + i] = np.where(self.pred == 1, rotated, self.mem[dest_addr + i])
        self.cycle_estimate += bits_to_process

    def patch_rotate(self, dest_addr: int, src_addr, direction: NEWS_DIR, bits_to_process: int):
        self._record(f"experimental_patchrotate dest={dest_addr} src_addr={src_addr} direction={direction.name} bits={bits_to_process}")
        for j in range(bits_to_process):
            patches = self._patch_view(self.mem[src_addr + j]).copy()
            result = np.zeros_like(patches)
            for py in range(self.PPA_size):
                for px in range(self.PPA_size):
                    if direction == NEWS_DIR.NORTH:
                        result[py, px, :-1, :] = patches[py, px, 1:, :]
                    elif direction == NEWS_DIR.SOUTH:
                        result[py, px, 1:, :] = patches[py, px, :-1, :]
                    elif direction == NEWS_DIR.EAST:
                        result[py, px, :, 1:] = patches[py, px, :, :-1]
                    elif direction == NEWS_DIR.WEST:
                        result[py, px, :, :-1] = patches[py, px, :, 1:]
            flat = self._unpatch_view(result)
            self.mem[dest_addr + j] = np.where(self.pred == 1, flat, self.mem[dest_addr + j])
        self.cycle_estimate += bits_to_process
