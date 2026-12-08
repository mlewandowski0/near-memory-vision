from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from .simulator_ir import Instruction, Program
from sim.rtl_hierarchy import mem_array, scratchpad_mem


CMD_EXECUTE = 1


class SystemVerilogHardwareAcceleratorWrapper:
    """Cocotb driver for the top-level hardware_accelerator.

    The public surface mirrors :class:`FunctionalCPUSimulatorGridNumpy` so the
    same Program / input image can be run on both backends and a thin
    DifferentialRunner can diff their state. Methods that interact with the DUT
    are async (cocotb); pure read-back methods are sync.
    """

    backend_name = "rtl-verilator"

    def __init__(self, dut, clock_period_ns: int = 10, timeout_cycles: int = 5000):
        self.dut = dut
        self.clock_period_ns = clock_period_ns
        self.timeout_cycles = timeout_cycles
        self._clock_started = False

        self.PPA_size = int(dut.PPA_SIZE.value)
        self.N = int(dut.PATCH_SIZE.value)
        self.MEM_DEPTH = int(dut.MEM_DEPTH.value)
        self.AXI_WIDTH = int(dut.AXI_WIDTH.value)
        self.INSTR_MEM_DEPTH = int(dut.INSTR_MEM_DEPTH.value)
        self.REDUCTION_WIDTH = int(dut.REDUCTION_WIDTH.value)

        self.TOTAL_H = self.PPA_size * self.N
        self.TOTAL_W = self.PPA_size * self.N
        self.PIXELS_PER_WORD = max(1, self.AXI_WIDTH // 8)
        self.WORDS_PER_ROW = max(1, self.TOTAL_W // self.PIXELS_PER_WORD)

        # State mirrored from the numpy backend's surface
        self.cycle_estimate: int = 0
        self.last_reduction_result: Optional[int] = None
        self.last_reduction_details: Optional[Dict[str, Any]] = None

        self._program: Optional[Program] = None
        self._program_end: int = 0

    # ------------------------------------------------------------------
    # Bring-up
    # ------------------------------------------------------------------
    async def initialize(self, reset_cycles: int = 2, clear_memory: bool = True) -> None:
        self._start_clock()
        self._drive_idle()
        await self.reset(reset_cycles)
        if clear_memory:
            self.clear_memory()

    def _start_clock(self) -> None:
        if self._clock_started:
            return
        cocotb.start_soon(Clock(self.dut.clk, self.clock_period_ns, unit="ns").start())
        if hasattr(self.dut, "clk2x"):   # single-BRAM exploration fork: patch BRAMs on a 2x clock
            cocotb.start_soon(Clock(self.dut.clk2x, self.clock_period_ns / 2, unit="ns").start())
        self._clock_started = True

    def _drive_idle(self) -> None:
        self.dut.rst_n.value = 1
        self.dut.instr_we.value = 0
        self.dut.instr_waddr.value = 0
        self.dut.instr_wdata.value = 0
        self.dut.data_we.value = 0
        self.dut.data_waddr.value = 0
        self.dut.data_wdata.value = 0
        self.dut.valid_cmd.value = 0
        self.dut.cmd.value = 0
        self.dut.instruction_start.value = 0
        self.dut.instruction_end.value = 0
        self.dut.valid_input_in.value = 0
        self.dut.data_input_in.value = 0
        self.dut.start_unload.value = 0
        self.dut.ready_out.value = 0

    async def reset(self, cycles: int = 2) -> None:
        await RisingEdge(self.dut.clk)
        self.dut.rst_n.value = 0
        for _ in range(cycles):
            await RisingEdge(self.dut.clk)
        self.dut.rst_n.value = 1
        await RisingEdge(self.dut.clk)
        self.cycle_estimate = 0

    def clear_memory(self) -> None:
        """Force both scratchpad BRAMs to all zeros across every patch.

        mem_block2 has no reset path and no initialiser, so memory contents
        survive ``rst_n`` and persist across cocotb tests in the same
        simulation run. Without this, the n-th test sees leftover state from
        the previous (n-1) tests, which is exactly the kind of cross-test
        coupling the numpy backend doesn't suffer from (it ``np.zeros``-inits).

        We poke the values directly through the cocotb handle tree; no clock
        edges required.
        """
        for patch_y in range(self.PPA_size):
            for patch_x in range(self.PPA_size):
                patch = self._patch(patch_y, patch_x)
                for ram_name in ("scratchpad", "scratchpad2"):
                    ram = scratchpad_mem(patch, 1 if ram_name == "scratchpad" else 2)
                    for addr in range(self.MEM_DEPTH):
                        ram[addr].value = 0

    # ------------------------------------------------------------------
    # Program upload / execute (mirrors numpy backend protocol)
    # ------------------------------------------------------------------
    def encode_program(self, program: Program | Sequence[Instruction | int]) -> List[int]:
        if isinstance(program, Program):
            instructions: Iterable[Instruction | int] = program
        else:
            instructions = program

        words: List[int] = []
        for pc, instr in enumerate(instructions):
            if isinstance(instr, int):
                word = instr
            else:
                word = instr.encode_rtl()
                if word is None:
                    name = f" ({instr.name})" if instr.name else ""
                    raise ValueError(f"instruction at pc={pc}{name} has no RTL encoding: {instr.to_dict()}")
            words.append(int(word) & 0xFFFFFFFF)
        return words

    async def load_data_buffer(self, values: Sequence[int], start_addr: int = 0) -> None:
        """Upload 32-bit constants into the sequencer's data buffer.

        Symmetric to :meth:`load_program` but writes the data memory the
        BROADCAST.PE instruction reads from. Each entry is a 32-bit word; the
        BROADCAST instruction indexes its bits low-to-high to drive `bits`
        cycles of broadcasted values into the PE scratchpads.
        """
        if start_addr < 0 or start_addr + len(values) > self.INSTR_MEM_DEPTH:
            raise ValueError("data buffer overflow")

        for offset, value in enumerate(values):
            await FallingEdge(self.dut.clk)
            self.dut.data_we.value = 1
            self.dut.data_waddr.value = start_addr + offset
            self.dut.data_wdata.value = int(value) & 0xFFFFFFFF

        await FallingEdge(self.dut.clk)
        self.dut.data_we.value = 0
        self.dut.data_waddr.value = 0
        self.dut.data_wdata.value = 0

    async def load_program(self, program: Program | Sequence[Instruction | int], start_addr: int = 0) -> List[int]:
        """Upload encoded instruction words into the on-chip instruction memory.

        Symmetric to :meth:`FunctionalCPUSimulatorGridNumpy.load_program`, but
        async because it drives signals over multiple clock cycles.
        """
        words = self.encode_program(program)
        if start_addr < 0 or start_addr + len(words) > self.INSTR_MEM_DEPTH:
            raise ValueError("program does not fit in instruction memory")

        for offset, word in enumerate(words):
            await FallingEdge(self.dut.clk)
            self.dut.instr_we.value = 1
            self.dut.instr_waddr.value = start_addr + offset
            self.dut.instr_wdata.value = word

        await FallingEdge(self.dut.clk)
        self.dut.instr_we.value = 0
        self.dut.instr_waddr.value = 0
        self.dut.instr_wdata.value = 0

        self._program = program if isinstance(program, Program) else None
        self._program_end = start_addr + len(words)
        return words

    async def execute(
        self,
        start: int = 0,
        end: Optional[int] = None,
        timeout_cycles: Optional[int] = None,
    ) -> List[int]:
        """Issue an EXECUTE command for [start, end) and return any reductions emitted."""
        if end is None:
            end = self._program_end
        if end <= start:
            raise ValueError(f"execute range [{start}, {end}) is empty")

        timeout = self.timeout_cycles if timeout_cycles is None else timeout_cycles
        reductions: List[int] = []

        await FallingEdge(self.dut.clk)
        self.dut.valid_cmd.value = 1
        self.dut.cmd.value = CMD_EXECUTE
        self.dut.instruction_start.value = start
        self.dut.instruction_end.value = end

        await FallingEdge(self.dut.clk)
        self.dut.valid_cmd.value = 0
        self.dut.cmd.value = 0

        cycles_used = 0
        for _ in range(timeout):
            await RisingEdge(self.dut.clk)
            cycles_used += 1
            await ReadOnly()
            if int(self.dut.reduction_valid.value) == 1:
                reductions.append(int(self.dut.reduction_result.value))
            if int(self.dut.ready_cmd.value) == 1:
                break
        else:
            raise TimeoutError(f"hardware accelerator did not become ready within {timeout} cycles")

        # ready_cmd is generated by the sequencer; the reduction tree may
        # keep flushing afterwards. Drain a bounded number of extra cycles
        # so tests do not need to know the reduction latency.
        post_ready_cycles = max(64, self.PPA_size + self.REDUCTION_WIDTH + 8)
        for _ in range(post_ready_cycles):
            await RisingEdge(self.dut.clk)
            cycles_used += 1
            await ReadOnly()
            if int(self.dut.reduction_valid.value) == 1:
                reductions.append(int(self.dut.reduction_result.value))

        self.cycle_estimate += cycles_used
        if reductions:
            self.last_reduction_result = reductions[-1]
            self.last_reduction_details = {"op": "RTL", "result": reductions[-1], "history": list(reductions)}
        return reductions

    async def run_program(
        self,
        program: Program | Sequence[Instruction | int],
        start_addr: int = 0,
        timeout_cycles: Optional[int] = None,
    ) -> List[int]:
        """Convenience: load_program + execute."""
        await self.load_program(program, start_addr=start_addr)
        return await self.execute(
            start=start_addr,
            end=self._program_end,
            timeout_cycles=timeout_cycles,
        )

    # ------------------------------------------------------------------
    # Input / output I/O (mirrors numpy backend names)
    # ------------------------------------------------------------------
    async def load_input(self, buffer: np.ndarray) -> None:
        """Stream an input image over the AXI-style input port."""
        image = np.asarray(buffer, dtype=np.uint64)
        if image.shape != (self.TOTAL_H, self.TOTAL_W):
            raise ValueError(f"input image must have shape {(self.TOTAL_H, self.TOTAL_W)}")

        max_byte = 1 << 8
        if np.any(image >= max_byte):
            raise ValueError("AXI input loader currently packs 8-bit pixels")

        # The frame is a raster byte stream cut into AXI_WIDTH-bit beats. (A row need not be a whole number of
        # beats: 60-pixel rows with the io-boost 128-bit stream; at 48 x 48 this is the old row/word order.)
        data = np.ascontiguousarray(image, dtype=np.uint8).tobytes()
        for i in range(0, len(data), self.PIXELS_PER_WORD):
            word = int.from_bytes(data[i:i + self.PIXELS_PER_WORD], "little")
            await FallingEdge(self.dut.clk)
            self.dut.valid_input_in.value = 1
            self.dut.data_input_in.value = word
            # Honour TREADY: the 128-bit stream enters the frame FIFO through a
            # gearbox that accepts a beat every second (io-boost 48 x 48) or
            # fourth (rtl1b_iob, 32-bit frame-FIFO words) cycle.
            for _ in range(self.timeout_cycles):
                await ReadOnly()
                if not hasattr(self.dut, "input_tready") or int(self.dut.input_tready.value):
                    break
                await FallingEdge(self.dut.clk)
            else:
                raise TimeoutError("input_tready never rose")

        await FallingEdge(self.dut.clk)
        self.dut.valid_input_in.value = 0
        self.dut.data_input_in.value = 0

    async def read_output(self) -> np.ndarray:
        """Drain the output AXI-style port; returns an (H, W) uint8 image."""
        stream = bytearray()          # raster bytes, AXI_WIDTH/8 per beat (the packer zero-pads a final beat)

        await FallingEdge(self.dut.clk)
        self.dut.ready_out.value = 1
        self.dut.start_unload.value = 1

        # No second FallingEdge here: the loop's first `await RisingEdge`
        # lands at the edge where capture_memory samples start_unload=1
        # AND drives `data_out = row_banks[0][0]`. The previous version
        # waited an extra falling edge to deassert start_unload, which
        # made the first wrapper read happen one cycle late (at
        # axi_c=1) and shifted the whole AXI image by one word — see
        # research/archive/development_notes/stg_axi_output_chain_handover.md. capture_memory's start
        # branch is now gated by `!unloading`, so leaving start_unload
        # high through the unload is harmless.

        # Writes to DUT signals are not allowed inside the ReadOnly phase, so
        # we only sample inside the loop and break out before driving
        # ready_out / raising the timeout.
        timed_out = True
        for _ in range(self.timeout_cycles):
            await RisingEdge(self.dut.clk)
            await ReadOnly()
            if int(self.dut.valid_out.value) == 1:
                word = int(self.dut.data_out.value)
                stream += word.to_bytes(self.PIXELS_PER_WORD, "little")
            if int(self.dut.unload_done.value) == 1:
                timed_out = False
                break

        await FallingEdge(self.dut.clk)
        self.dut.ready_out.value = 0
        self.dut.start_unload.value = 0
        if timed_out:
            raise TimeoutError("output unload did not finish")
        n = self.TOTAL_H * self.TOTAL_W
        if len(stream) < n:
            raise RuntimeError(f"output unload delivered {len(stream)} of {n} bytes")
        return np.frombuffer(bytes(stream[:n]), dtype=np.uint8).reshape(self.TOTAL_H, self.TOTAL_W).copy()

    # ------------------------------------------------------------------
    # State read-back (sync; mirrors numpy backend names)
    # ------------------------------------------------------------------
    def read_memory(self, address: int, depth: int, signed: bool = False, memory: str = "scratchpad") -> np.ndarray:
        if address < 0 or address + depth > self.MEM_DEPTH:
            raise ValueError("read exceeds scratchpad memory depth")

        result = np.zeros((self.TOTAL_H, self.TOTAL_W), dtype=np.uint64)
        for bit in range(depth):
            plane = self.read_bitplane(address + bit, memory=memory).astype(np.uint64)
            result |= plane << np.uint64(bit)

        if signed and depth > 0:
            sign_bit = np.uint64(1) << np.uint64(depth - 1)
            modulus = np.uint64(1) << np.uint64(depth)
            signed_out = result.astype(np.int64)
            mask = (result & sign_bit) != 0
            signed_out[mask] = (result[mask] - modulus).astype(np.int64)
            return signed_out
        return result

    def read_bitplane(self, address: int, memory: str = "scratchpad") -> np.ndarray:
        plane = np.zeros((self.TOTAL_H, self.TOTAL_W), dtype=np.uint8)
        for patch_y in range(self.PPA_size):
            for patch_x in range(self.PPA_size):
                word = self.read_patch_word(patch_y, patch_x, address, memory=memory)
                y0 = patch_y * self.N
                x0 = patch_x * self.N
                plane[y0:y0 + self.N, x0:x0 + self.N] = self._word_to_patch_plane(word)
        return plane

    def read_predicate(self) -> np.ndarray:
        pred = np.zeros((self.TOTAL_H, self.TOTAL_W), dtype=np.uint8)
        for patch_y in range(self.PPA_size):
            for patch_x in range(self.PPA_size):
                patch = self._patch(patch_y, patch_x)
                word = int(patch.predicate_reg.value)
                y0 = patch_y * self.N
                x0 = patch_x * self.N
                pred[y0:y0 + self.N, x0:x0 + self.N] = self._word_to_patch_plane(word)
        return pred

    def read_patch_word(self, patch_y: int, patch_x: int, address: int, memory: str = "scratchpad") -> int:
        patch = self._patch(patch_y, patch_x)
        ram = (scratchpad_mem(patch, 1 if memory == "scratchpad" else 2)
               if memory in ("scratchpad", "scratchpad2") else mem_array(getattr(patch, memory)))
        return int(ram[address].value)

    def snapshot(self, watch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Return a dict comparable to ``FunctionalCPUSimulatorGridNumpy.snapshot``."""
        watch = watch or {}
        bitplanes = {}
        for addr in watch.get("bitplanes", []):
            bitplanes[str(addr)] = self.read_bitplane(addr).astype(int).tolist()

        registers = {}
        for spec in watch.get("registers", []):
            addr, depth = spec["address"], spec["depth"]
            registers[f"{addr}:{depth}"] = self.read_memory(addr, depth).astype(int).tolist()

        return {
            "backend": self.backend_name,
            "cycle_estimate": self.cycle_estimate,
            "pred": self.read_predicate().astype(int).tolist(),
            "bitplanes": bitplanes,
            "registers": registers,
            "last_reduction": self.last_reduction_details,
        }

    def export_memory_snapshot(self, path: str | Path, watches: Sequence[tuple[int, int]]) -> None:
        snapshot = {f"{addr}:{depth}": self.read_memory(addr, depth).astype(int).tolist()
                    for addr, depth in watches}
        Path(path).write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _patch(self, patch_y: int, patch_x: int):
        if not (0 <= patch_y < self.PPA_size and 0 <= patch_x < self.PPA_size):
            raise ValueError("patch coordinate out of range")
        return self.dut.grid_unit.ROW[patch_y].COL[patch_x].genblk1.u_unit

    def _word_to_patch_plane(self, word: int) -> np.ndarray:
        patch = np.zeros((self.N, self.N), dtype=np.uint8)
        for y in range(self.N):
            for x in range(self.N):
                patch[y, x] = (word >> (y * self.N + x)) & 1
        return patch
