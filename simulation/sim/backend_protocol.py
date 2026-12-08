"""Common protocol for ISA-level simulator backends.

Two backends implement this surface:

* :class:`FunctionalCPUSimulatorGridNumpy` — synchronous, pure-numpy reference.
* :class:`SystemVerilogHardwareAcceleratorWrapper` — async (cocotb) RTL driver.

The signatures are intentionally aligned so a `DifferentialRunner` can run the
same `Program` on both and diff state. Methods that interact with a DUT on the
RTL side are async; on the numpy side they are sync. Callers that want to be
polymorphic should `await` both (Python lets you ``await`` a non-coroutine via
``inspect.isawaitable`` checks, or just keep two branches).

Both backends expose:

    backend_name             : str        — identifier for logs / snapshots
    cycle_estimate           : int        — cycles consumed so far
    last_reduction_result    : Optional[int]

    load_program(program)                 — register a Program (RTL: upload to mem)
    load_input(buffer)                    — push an (H, W) image
    execute(start=0, end=None)            — run [start, end); returns reductions
    read_memory(addr, depth, signed=False) -> np.ndarray
    read_predicate()                       -> np.ndarray
    read_output()                          -> np.ndarray (RTL: drains output port)
    snapshot(watch=None)                   -> dict
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from .simulator_ir import Instruction, Program


class SimulatorBackend(Protocol):
    backend_name: str
    cycle_estimate: int
    last_reduction_result: Optional[int]

    # Program / I/O — sync on numpy, async on RTL
    def load_program(self, program: Program) -> None: ...
    def write_instruction(self, addr: int, instr: Instruction) -> None: ...
    def load_input(self, buffer: np.ndarray) -> None: ...
    def execute(self, start: int = 0, end: Optional[int] = None) -> List[int]: ...

    # State read-back — sync on both
    def read_memory(self, address: int, depth: int, signed: bool = False) -> np.ndarray: ...
    def read_predicate(self) -> np.ndarray: ...
    def read_output(self) -> np.ndarray: ...
    def snapshot(self, watch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]: ...
