"""Interactive stepping and watchpoints for the functional fabric."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .program import Register
from sim.simulator_ir import InstructionKind

if TYPE_CHECKING:
    from .fabric import FabricSimulator


@dataclass(frozen=True)
class WatchChange:
    register: str
    changed_pes: int
    minimum: int
    maximum: int


@dataclass(frozen=True)
class StepResult:
    pc: int
    label: str | None
    kind: str
    cycles: int
    issue_cycles: int
    functional_service_cycles: int
    scheduled_start_cycle: int | None
    scheduled_end_cycle: int | None
    wait_cycles: int
    prefetch_wait_cycles: int
    resource_wait_cycles: int
    predicate_enabled: int
    changes: tuple[WatchChange, ...]
    trace: dict[str, Any] | None


class Debugger:
    """Step a loaded kernel and inspect named PE-local registers."""

    def __init__(self, fabric: "FabricSimulator") -> None:
        self.fabric = fabric
        self._watched: dict[str, Register] = {}
        self._breakpoints: set[int] = set()
        self._timing = fabric.kernel.timing(fabric.config)
        self._timing_by_source: dict[int, list] = {}
        for step in self._timing.steps:
            if step.source_pc is not None:
                self._timing_by_source.setdefault(step.source_pc, []).append(step)
        self._timing_occurrence: dict[int, int] = {}

    def _scheduled_steps(self, pc: int, *, advance: bool) -> tuple:
        occurrence = self._timing_occurrence.get(pc, 0)
        candidates = self._timing_by_source.get(pc, ())
        selected = () if occurrence >= len(candidates) else (candidates[occurrence],)
        kernel = self.fabric.kernel
        if (
            selected and kernel is not None
            and kernel.program[pc].kind == InstructionKind.REPEAT
        ):
            strides = self._timing_by_source.get(pc + 1, ())
            if occurrence < len(strides):
                selected += (strides[occurrence],)
        if advance:
            self._timing_occurrence[pc] = occurrence + 1
        return selected

    @property
    def pc(self) -> int:
        return self.fabric.backend.pc

    @property
    def finished(self) -> bool:
        kernel = self.fabric.kernel
        return kernel is None or self.pc >= len(kernel.program)

    def watch(self, *registers: str | Register) -> "Debugger":
        for value in registers:
            reg = self.fabric._register(value)
            self._watched[reg.name] = reg
        return self

    def break_at(self, *locations: int | str) -> "Debugger":
        kernel = self.fabric.kernel
        assert kernel is not None
        for location in locations:
            if isinstance(location, int):
                if not 0 <= location < len(kernel.program):
                    raise ValueError(f"breakpoint pc {location} is outside the program")
                self._breakpoints.add(location)
                continue
            matches = [pc for pc, instruction in enumerate(kernel.program) if instruction.name == location]
            if not matches:
                raise KeyError(f"no instruction label {location!r}")
            self._breakpoints.update(matches)
        return self

    def inspect(self, register: str | Register, *, signed: bool | None = None) -> np.ndarray:
        return self.fabric.read(register, signed=signed)

    def format(self, register: str | Register, *, signed: bool | None = None) -> str:
        reg = self.fabric._register(register)
        values = self.inspect(reg, signed=signed)
        return f"{reg.name} [{reg.address}:{reg.stop}]\n" + np.array2string(values)

    def step(self) -> StepResult:
        kernel = self.fabric.kernel
        if kernel is None or self.finished:
            raise StopIteration("program has finished")
        pc = self.pc
        instruction = kernel.program[pc]
        before_cycles = self.fabric.cycles
        before = {name: self.fabric.read(reg) for name, reg in self._watched.items()}
        trace = self.fabric.backend.step()
        changes = []
        for name, reg in self._watched.items():
            after = self.fabric.read(reg)
            changes.append(
                WatchChange(
                    register=name,
                    changed_pes=int(np.count_nonzero(before[name] != after)),
                    minimum=int(after.min()),
                    maximum=int(after.max()),
                )
            )
        functional_cycles = self.fabric.cycles - before_cycles
        scheduled = self._scheduled_steps(pc, advance=True)
        return StepResult(
            pc=pc,
            label=instruction.name,
            kind=instruction.kind.value,
            cycles=(
                scheduled[-1].end_cycle - scheduled[0].start_cycle
                if scheduled else functional_cycles
            ),
            issue_cycles=sum(step.issue_cycles for step in scheduled) if scheduled else functional_cycles,
            functional_service_cycles=functional_cycles,
            scheduled_start_cycle=scheduled[0].start_cycle if scheduled else None,
            scheduled_end_cycle=scheduled[-1].end_cycle if scheduled else None,
            wait_cycles=sum(step.wait_cycles for step in scheduled),
            prefetch_wait_cycles=sum(step.prefetch_wait_cycles for step in scheduled),
            resource_wait_cycles=sum(step.resource_wait_cycles for step in scheduled),
            predicate_enabled=int(np.count_nonzero(self.fabric.backend.pred)),
            changes=tuple(changes),
            trace=trace,
        )

    def run(self, *, stop_before_breakpoint: bool = True) -> list[StepResult]:
        results = []
        first = True
        while not self.finished:
            if self.pc in self._breakpoints and (stop_before_breakpoint or not first):
                break
            results.append(self.step())
            first = False
        return results

    def assert_equal(self, register: str | Register, expected, *, signed: bool | None = None) -> None:
        actual = self.inspect(register, signed=signed)
        np.testing.assert_array_equal(actual, expected)

    def timing_report(self):
        """Return the complete command-cycle schedule used by deployment."""
        return self._timing

    def timing_table(self) -> str:
        """Show launch, inserted instructions, resource waits and fences."""
        return self._timing.format() + "\n" + self._timing.table()

    def memory_table(self) -> str:
        """Show LDG/STG buffer interactions without mislabelling them as DMA."""
        return self._timing.memory_table()

    def export_timing(self, path: str | Path) -> None:
        """Export the calibrated schedule as ``.json`` or instruction ``.csv``."""
        destination = Path(path)
        if destination.suffix.lower() == ".csv":
            self._timing.write_csv(destination)
        elif destination.suffix.lower() == ".json":
            self._timing.write_json(destination)
        else:
            raise ValueError("timing export path must end in .json or .csv")

    def trace_table(self, *, last: int | None = None) -> str:
        trace = self.fabric.backend.trace[-last:] if last is not None else self.fabric.backend.trace
        rows = ["pc  functional  elapsed  issue  fetch  resource  start    end  pred  instruction"]
        occurrences: dict[int, int] = {}
        for event in trace:
            instruction = event["instruction"]
            op = instruction.get("op")
            pc = event.get("pc")
            index = occurrences.get(pc, 0)
            candidates = self._timing_by_source.get(pc, ())
            scheduled = candidates[index] if index < len(candidates) else None
            occurrences[pc] = index + 1
            issue = "-" if scheduled is None else str(scheduled.issue_cycles)
            elapsed = "-" if scheduled is None else str(scheduled.end_cycle - scheduled.start_cycle)
            fetch = "-" if scheduled is None else str(scheduled.prefetch_wait_cycles)
            resource = "-" if scheduled is None else str(scheduled.resource_wait_cycles)
            start = "-" if scheduled is None else str(scheduled.start_cycle)
            end = "-" if scheduled is None else str(scheduled.end_cycle)
            rows.append(
                f"{str(pc):>2}  {event.get('cycles_delta', 0):>10}  {elapsed:>7}  "
                f"{issue:>5}  {fetch:>5}  {resource:>8}  {start:>5}  {end:>5}  "
                f"{event['pred_pop']:>4}  {instruction['kind']}:{op}"
            )
        return "\n".join(rows)

    def export_trace(self, path: str | Path) -> None:
        self.fabric.export_trace(path)
