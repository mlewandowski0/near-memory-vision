"""Functional CEREALS fabric facade with named-register I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy

from .config import FabricConfig
from .program import Kernel, Register

if TYPE_CHECKING:
    from .debug import Debugger
    from .timing import TimingReport


@dataclass(frozen=True)
class FabricRun:
    kernel: str
    start_pc: int
    end_pc: int
    cycles: int
    seconds: float
    service_cycles: int
    timing: "TimingReport | None"
    trace: tuple[dict[str, Any], ...]


class FabricSimulator:
    """Run a :class:`Kernel` without invoking RTL.

    State is persistent across calls, matching the deployed accelerator. Call
    :meth:`reset` explicitly between independent experiments.
    """

    def __init__(self, config: FabricConfig | None = None, *, trace: bool = True) -> None:
        self.config = config or FabricConfig.deployed_kv260()
        self.trace_enabled = trace
        self.kernel: Kernel | None = None
        self.backend = self._new_backend()

    def _new_backend(self) -> FunctionalCPUSimulatorGridNumpy:
        backend = FunctionalCPUSimulatorGridNumpy(
            PPA_size=self.config.patches_per_side,
            N_number_in_grid=self.config.patch_size,
            K_bits_at_clk_cycle=1,
            L=self.config.scratch_bits,
            RREG=1,
            WORD_SIZE_ISA=10,
            IMM_WIDTH=self.config.immediate_bits,
            INIT_ZERO=True,
            record_program=False,
            trace_enabled=self.trace_enabled,
        )
        backend.dsp_per_patch = self.config.type2_lanes_per_patch
        backend.DATA_BUFFER_DEPTH = self.config.data_words
        backend.data_buffer = np.zeros(self.config.data_words, dtype=np.uint32)
        return backend

    @property
    def shape(self) -> tuple[int, int]:
        return self.config.shape

    @property
    def cycles(self) -> int:
        return self.backend.cycle_estimate

    def reset(self, *, reload_kernel: bool = True) -> None:
        kernel = self.kernel if reload_kernel else None
        self.backend = self._new_backend()
        self.kernel = None
        if kernel is not None:
            self.load(kernel)

    def load(self, kernel: Kernel) -> None:
        kernel.validate(self.config)
        self.backend.load_program(kernel.program)
        if kernel.constants:
            self.backend.load_data_buffer(kernel.constants)
        self.kernel = kernel

    def _register(self, value: str | Register) -> Register:
        if self.kernel is None:
            raise RuntimeError("load a kernel before using named registers")
        return self.kernel.register(value)

    def write(self, register: str | Register, values) -> None:
        """Initialize a PE-local register directly for functional exploration.

        This is a debug/setup operation, not an SoC transfer. Use
        :meth:`load_input` plus ISA ``LDG`` operations when modeling the real
        host-array boundary.
        """
        reg = self._register(register)
        array = np.asarray(values, dtype=np.int64)
        if array.shape == ():
            array = np.full(self.shape, int(array), dtype=np.int64)
        if array.shape != self.shape:
            raise ValueError(f"values must have shape {self.shape}, got {array.shape}")
        self.backend.set_register_content_ints_grid(reg.address, reg.bits, array.tolist())

    def read(self, register: str | Register, *, signed: bool | None = None) -> np.ndarray:
        reg = self._register(register)
        use_signed = reg.signed if signed is None else signed
        return self.backend.read_memory(reg.address, reg.bits, signed=use_signed).copy()

    def load_input(self, frame) -> None:
        """Stage a normal frame or a patch-row tile frame for LDG instructions."""
        array = np.asarray(frame)
        tile_shape = (self.config.patch_size, self.config.grid_side)
        if array.shape not in (self.shape, tile_shape):
            raise ValueError(
                f"input must have full-frame shape {self.shape} or tile-frame "
                f"shape {tile_shape}, got {array.shape}"
            )
        if np.any(array < 0) or np.any(array > 255):
            raise ValueError("the deployed stream input is uint8")
        self.backend.load_input(array.astype(np.uint8, copy=False))

    def read_output(self) -> np.ndarray:
        return self.backend.read_output().copy()

    def run(self, *, start: int = 0, end: int | None = None) -> FabricRun:
        if self.kernel is None:
            raise RuntimeError("load a kernel before run()")
        stop = len(self.kernel.program) if end is None else end
        if not (0 <= start <= stop <= len(self.kernel.program)):
            raise ValueError("execution range is outside the loaded program")
        before_cycles = self.backend.cycle_estimate
        before_trace = len(self.backend.trace)
        self.backend.execute(start=start, end=stop)
        service_cycles = self.backend.cycle_estimate - before_cycles
        timing = None
        command_cycles = service_cycles
        if start == 0 and stop == len(self.kernel.program):
            timing = self.kernel.timing(self.config)
            command_cycles = timing.command_cycles
        return FabricRun(
            kernel=self.kernel.name,
            start_pc=start,
            end_pc=stop,
            cycles=command_cycles,
            seconds=command_cycles / self.config.clock_hz,
            service_cycles=service_cycles,
            timing=timing,
            trace=tuple(self.backend.trace[before_trace:]),
        )

    def debugger(self) -> "Debugger":
        from .debug import Debugger

        if self.kernel is None:
            raise RuntimeError("load a kernel before creating a debugger")
        return Debugger(self)

    def snapshot(self, *registers: str | Register) -> dict[str, Any]:
        specs = []
        for value in registers:
            reg = self._register(value)
            specs.append({"address": reg.address, "depth": reg.bits})
        return self.backend.snapshot({"registers": specs})

    def export_trace(self, path: str | Path) -> None:
        self.backend.export_trace_jsonl(path)
