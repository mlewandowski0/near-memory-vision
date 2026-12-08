"""Sequential CPU, transfer, and fabric phase model for algorithm exploration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, TypeVar

import numpy as np

from .config import SocConfig
from .fabric import FabricRun, FabricSimulator
from .memory import model_dma_transfer
from .program import Kernel

T = TypeVar("T")


@dataclass(frozen=True)
class TimelineEvent:
    kind: str
    name: str
    start_s: float
    duration_s: float | None
    timing_basis: str
    cycles: int | None = None
    bytes: int | None = None
    calls: int = 1
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def end_s(self) -> float | None:
        return None if self.duration_s is None else self.start_s + self.duration_s


@dataclass(frozen=True)
class SocReport:
    config: SocConfig
    events: tuple[TimelineEvent, ...]

    @property
    def timed_seconds(self) -> float:
        return sum(event.duration_s or 0.0 for event in self.events)

    @property
    def complete_timing(self) -> bool:
        return all(event.duration_s is not None for event in self.events)

    @property
    def untimed_events(self) -> tuple[str, ...]:
        return tuple(event.name for event in self.events if event.duration_s is None)

    @property
    def transfer_bytes(self) -> int:
        return sum(event.bytes or 0 for event in self.events if event.kind.startswith("transfer"))

    @property
    def fabric_cycles(self) -> int:
        return sum(event.cycles or 0 for event in self.events if event.kind == "fabric")

    @property
    def axi_memory_handshakes(self) -> int:
        return sum(
            int(event.details.get("dma", {}).get("axi_memory_handshakes", 0))
            for event in self.events
        )

    @property
    def axi_lite_writes(self) -> int:
        total = 0
        for event in self.events:
            total += int(event.details.get("axi_lite_writes", 0))
            total += int(event.details.get("axi_lite_command_writes", 0))
            dma = event.details.get("dma", {})
            total += int(dma.get("dma_register_writes", 0))
            total += int(dma.get("accelerator_register_writes", 0))
            total += int(dma.get("completion_status_writes", 0))
        return total

    @property
    def axi_lite_reads_minimum(self) -> int:
        total = 0
        for event in self.events:
            total += int(event.details.get("axi_lite_reads", 0))
            total += int(event.details.get("axi_lite_status_reads_minimum", 0))
            dma = event.details.get("dma", {})
            total += int(dma.get("accelerator_register_reads_minimum", 0))
            total += int(dma.get("completion_status_reads_minimum", 0))
        return total

    def by_kind(self) -> dict[str, float | None]:
        result: dict[str, float | None] = {}
        for kind in dict.fromkeys(event.kind for event in self.events):
            selected = [event for event in self.events if event.kind == kind]
            result[kind] = (
                sum(event.duration_s or 0.0 for event in selected)
                if all(event.duration_s is not None for event in selected)
                else None
            )
        return result

    def format(self) -> str:
        fabric = self.config.fabric
        rows = [
            f"fabric: {fabric.grid_side}x{fabric.grid_side} PEs, "
            f"{fabric.patches} patches at {fabric.clock_hz / 1e6:.3f} MHz; "
            f"host: {self.config.cpu.cores}x {self.config.cpu.name}",
            "kind              duration       cycles       bytes  name",
        ]
        for event in self.events:
            duration = "untimed" if event.duration_s is None else f"{event.duration_s * 1e3:9.4f} ms"
            cycles = "-" if event.cycles is None else f"{event.cycles:,}"
            byte_count = "-" if event.bytes is None else f"{event.bytes:,}"
            rows.append(
                f"{event.kind:17} {duration:>13} {cycles:>12} {byte_count:>11}  {event.name}"
            )
        qualifier = "complete" if self.complete_timing else "partial; untimed phases are excluded"
        rows.append(f"timed total: {self.timed_seconds * 1e3:.4f} ms ({qualifier})")
        return "\n".join(rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "fabric": self.config.fabric.to_dict(),
                "cpu": asdict(self.config.cpu),
                "link": asdict(self.config.link),
                "dma": asdict(self.config.dma),
            },
            "events": [asdict(event) for event in self.events],
            "timed_seconds": self.timed_seconds,
            "complete_timing": self.complete_timing,
            "untimed_events": self.untimed_events,
            "transfer_bytes": self.transfer_bytes,
            "fabric_cycles": self.fabric_cycles,
            "axi_memory_handshakes": self.axi_memory_handshakes,
            "axi_lite_writes": self.axi_lite_writes,
            "axi_lite_reads_minimum": self.axi_lite_reads_minimum,
            "by_kind_seconds": self.by_kind(),
        }

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    def memory_table(self) -> str:
        """Show external DMA transaction counts and their timing evidence."""
        reports = [
            event.details["dma"]
            for event in self.events
            if "dma" in event.details
        ]
        if not reports:
            return "no DMA transfers recorded"
        rows = [
            "direction        bytes  beats  bursts  AXI handshakes  floor cyc  API median  elapsed eq cyc"
        ]
        for report in reports:
            median = report["board_api_median_s"]
            median_text = "unmeasured" if median is None else f"{median * 1e6:.3f} us"
            equivalent = report["board_api_median_clock_equivalent_cycles"]
            equivalent_text = "-" if equivalent is None else f"{equivalent:,}"
            rows.append(
                f"{report['direction']:<16} {report['payload_bytes']:>6,}  "
                f"{report['stream_beats']:>5,}  {report['memory_bursts']:>6,}  "
                f"{report['axi_memory_handshakes']:>14,}  "
                f"{report['payload_cycle_floor']:>9,}  {median_text:>10}  "
                f"{equivalent_text:>14}"
            )
        return "\n".join(rows)

    def write_memory_csv(self, path: str | Path) -> None:
        """Export one flattened row per external transfer for analysis."""
        rows = []
        for index, event in enumerate(self.events):
            if "dma" not in event.details:
                continue
            report = dict(event.details["dma"])
            report.pop("bursts", None)
            report.pop("warnings", None)
            rows.append({"event": index, "name": event.name, **report})
        if not rows:
            raise ValueError("no DMA transfers recorded")
        with Path(path).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


class SocSimulator:
    """Execute host callbacks and ISA kernels along one explicit timeline.

    This is a phase model, not an A53 instruction-set simulator. Host phases
    receive a duration or elapsed cycle count from the user, or can be timed on
    the local development machine and labelled accordingly.
    """

    def __init__(self, config: SocConfig | None = None, *, trace: bool = True) -> None:
        self.config = config or SocConfig()
        self.fabric = FabricSimulator(self.config.fabric, trace=trace)
        self._events: list[TimelineEvent] = []
        self._cursor_s = 0.0
        self._installed: Kernel | None = None

    def _record(
        self,
        kind: str,
        name: str,
        *,
        duration_s: float | None,
        timing_basis: str,
        cycles: int | None = None,
        byte_count: int | None = None,
        calls: int = 1,
        details: dict[str, Any] | None = None,
    ) -> None:
        if duration_s is not None and duration_s < 0:
            raise ValueError("event duration must be non-negative")
        event = TimelineEvent(
            kind=kind,
            name=name,
            start_s=self._cursor_s,
            duration_s=duration_s,
            timing_basis=timing_basis,
            cycles=cycles,
            bytes=byte_count,
            calls=calls,
            details=details or {},
        )
        self._events.append(event)
        if duration_s is not None:
            self._cursor_s += duration_s

    def cpu(
        self,
        name: str,
        function: Callable[..., T],
        *args,
        cycles: int | None = None,
        seconds: float | None = None,
        measure_local: bool = False,
        **kwargs,
    ) -> T:
        """Run host code for correctness and record its declared timing basis."""
        selected = sum(value is not None for value in (cycles, seconds)) + int(measure_local)
        if selected > 1:
            raise ValueError("choose only one of cycles, seconds, or measure_local")
        start = perf_counter()
        result = function(*args, **kwargs)
        elapsed = perf_counter() - start
        if cycles is not None:
            if cycles < 0:
                raise ValueError("CPU cycles must be non-negative")
            duration = cycles / self.config.cpu.clock_hz
            basis = f"{self.config.cpu.name} elapsed cycles"
        elif seconds is not None:
            duration = seconds
            basis = "user-supplied host duration"
        elif measure_local:
            duration = elapsed
            basis = "local Python wall time; not an A53 estimate"
        else:
            duration = None
            basis = "functional host callback; no timing supplied"
        self._record("cpu", name, duration_s=duration, timing_basis=basis, cycles=cycles)
        return result

    def send(self, frame, *, name: str = "host to fabric frame") -> None:
        array = np.asarray(frame, dtype=np.uint8)
        self.fabric.load_input(array)
        byte_count = int(array.size)
        dma = model_dma_transfer(
            byte_count,
            "host_to_fabric",
            self.config.dma,
            clock_hz=self.config.fabric.clock_hz,
        )
        configured = self.config.link.stream_seconds(byte_count)
        duration = configured if configured is not None else dma.board_api_median_s
        self._record(
            "transfer_in",
            name,
            duration_s=duration,
            timing_basis=(
                "user-configured stream model"
                if configured is not None
                else dma.timing_basis
            ),
            byte_count=byte_count,
            details={"dma": dma.to_dict()},
        )

    def install(self, kernel: Kernel, *, name: str | None = None) -> None:
        words = kernel.rtl_words(self.config.fabric)
        timing = kernel.timing(self.config.fabric)
        self.fabric.load(kernel)
        # Production upload writes transformed words, a tail guard, START, END,
        # plus each constant into the data-buffer AXI-Lite window.
        word_count = timing.deployment_words + 3 + len(kernel.constants)
        byte_count = word_count * 4
        duration = self.config.link.control_seconds(byte_count, word_count)
        self._record(
            "control",
            name or f"install {kernel.name}",
            duration_s=duration,
            timing_basis=("configured control model" if duration is not None else "words only"),
            byte_count=byte_count,
            calls=word_count,
            details={
                "source_instructions": len(words),
                "deployed_instructions": timing.deployment_words,
                "tail_guard_writes": 1,
                "range_register_writes": 2,
                "constants": len(kernel.constants),
                "axi_lite_writes": word_count,
                "axi_lite_reads": 0,
            },
        )
        self._installed = kernel

    def run(
        self,
        kernel: Kernel | None = None,
        *,
        start: int = 0,
        end: int | None = None,
        name: str | None = None,
    ) -> FabricRun:
        if kernel is not None and kernel is not self._installed:
            self.install(kernel)
        if self._installed is None:
            raise RuntimeError("install a kernel or pass one to run()")
        result = self.fabric.run(start=start, end=end)
        self._record(
            "fabric",
            name or self._installed.name,
            duration_s=result.seconds,
            timing_basis="RTL-calibrated command cycles / configured fabric clock",
            cycles=result.cycles,
            details={
                "start_pc": result.start_pc,
                "end_pc": result.end_pc,
                "functional_service_cycles": result.service_cycles,
                "timing_model": (
                    result.timing.target if result.timing is not None else "partial range"
                ),
                "axi_lite_command_writes": 1,
                "axi_lite_status_reads_minimum": 1,
                "axi_lite_status_reads_runtime_dependent": True,
                "array_buffers": (
                    result.timing.memory.to_dict() if result.timing is not None else None
                ),
            },
        )
        return result

    def receive(self, *, name: str = "fabric to host frame") -> np.ndarray:
        output = self.fabric.read_output().astype(np.uint8)
        byte_count = int(output.size)
        dma = model_dma_transfer(
            byte_count,
            "fabric_to_host",
            self.config.dma,
            clock_hz=self.config.fabric.clock_hz,
        )
        configured = self.config.link.stream_seconds(byte_count)
        duration = configured if configured is not None else dma.board_api_median_s
        self._record(
            "transfer_out",
            name,
            duration_s=duration,
            timing_basis=(
                "user-configured stream model"
                if configured is not None
                else dma.timing_basis
            ),
            byte_count=byte_count,
            details={"dma": dma.to_dict()},
        )
        return output

    def report(self) -> SocReport:
        return SocReport(self.config, tuple(self._events))

    def reset(self, *, state: bool = True, timeline: bool = True) -> None:
        if state:
            self.fabric.reset(reload_kernel=self._installed is not None)
        if timeline:
            self._events.clear()
            self._cursor_s = 0.0
