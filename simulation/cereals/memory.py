"""Reviewable memory-interaction and AXI-DMA transaction models.

LDG/STG are array-buffer operations. They never directly access host DRAM:
MM2S first fills the input frame buffer, LDG reads that buffer, STG updates the
capture buffer, and a later S2MM transfer drains it. This module preserves
those boundaries while connecting their counts in one report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable, Literal

from .config import DmaCalibrationPoint, DmaConfig, FabricConfig

DmaDirection = Literal["host_to_fabric", "fabric_to_host"]


@dataclass(frozen=True)
class AxiBurst:
    index: int
    address_offset: int
    beats: int
    payload_bytes: int


@dataclass(frozen=True)
class DmaTransferReport:
    """Transaction counts plus an optional matching board API measurement."""

    target: str
    direction: DmaDirection
    channel: str
    payload_bytes: int
    buffer_offset_bytes: int
    memory_data_width_bits: int
    stream_data_width_bits: int
    max_burst_beats: int
    stream_beats: int
    memory_bursts: int
    read_address_transactions: int
    read_data_beats: int
    write_address_transactions: int
    write_data_beats: int
    write_response_transactions: int
    stream_packets: int
    input_buffer_word_writes: int
    capture_buffer_word_reads: int
    dma_register_writes: int
    accelerator_register_writes: int
    accelerator_register_reads_minimum: int
    completion_status_reads_minimum: int
    completion_status_writes: int
    host_copy_calls: int
    host_bytes_read: int
    host_bytes_written: int
    payload_cycle_floor: int
    payload_time_floor_s: float
    board_api_median_s: float | None
    board_api_p95_s: float | None
    board_api_minimum_s: float | None
    board_api_maximum_s: float | None
    board_api_samples: int | None
    board_api_median_clock_equivalent_cycles: int | None
    board_api_p95_clock_equivalent_cycles: int | None
    timing_basis: str
    bursts: tuple[AxiBurst, ...]
    warnings: tuple[str, ...] = ()

    @property
    def axi_memory_handshakes(self) -> int:
        return (
            self.read_address_transactions
            + self.read_data_beats
            + self.write_address_transactions
            + self.write_data_beats
            + self.write_response_transactions
        )

    @property
    def host_bytes_touched(self) -> int:
        return self.host_bytes_read + self.host_bytes_written

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {
            "axi_memory_handshakes": self.axi_memory_handshakes,
            "host_bytes_touched": self.host_bytes_touched,
        }

    def format(self) -> str:
        measured = (
            "unavailable for this payload"
            if self.board_api_median_s is None
            else (
                f"{self.board_api_median_s * 1e6:.3f} us median, "
                f"{self.board_api_p95_s * 1e6:.3f} us p95 "
                f"({self.board_api_samples:,} samples)"
            )
        )
        rows = [
            f"{self.direction}: {self.payload_bytes:,} bytes over {self.channel}",
            (
                f"stream: {self.stream_beats:,} x {self.stream_data_width_bits}-bit beats, "
                f"{self.stream_packets} TLAST packet; payload floor "
                f"{self.payload_cycle_floor:,} cycles / {self.payload_time_floor_s * 1e6:.3f} us"
            ),
            (
                f"memory AXI: {self.memory_bursts:,} bursts (max {self.max_burst_beats} beats), "
                f"AR/R={self.read_address_transactions:,}/{self.read_data_beats:,}, "
                f"AW/W/B={self.write_address_transactions:,}/{self.write_data_beats:,}/"
                f"{self.write_response_transactions:,}"
            ),
            (
                f"fabric buffer: input writes={self.input_buffer_word_writes:,}, "
                f"capture reads={self.capture_buffer_word_reads:,}"
            ),
            (
                f"host path: {self.host_copy_calls} copy/fill calls, "
                f"{self.host_bytes_touched:,} bytes touched; DMA MMIO writes "
                f"{self.dma_register_writes} + accelerator writes "
                f"{self.accelerator_register_writes}; completion poll count is runtime-dependent"
            ),
            (
                f"board blocking API: {measured}; elapsed equivalent="
                f"{self.board_api_median_clock_equivalent_cycles or 'unavailable'} "
                f"interface-clock periods; {self.timing_basis}"
            ),
        ]
        rows.extend(f"warning: {warning}" for warning in self.warnings)
        return "\n".join(rows)


@dataclass(frozen=True)
class ArrayBufferProfile:
    """LDG/STG interactions inside one command, separate from external DMA."""

    ldg_instructions: int
    ldg_plane_passes: int
    ldg_input_buffer_requests: int
    ldg_pe_bit_writes: int
    stg_instructions: int
    stg_plane_passes: int
    stg_pe_bit_captures: int
    capture_buffer_word_updates: int
    input_frames_referenced: int
    output_capture_buffers_updated: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    def format(self) -> str:
        return "\n".join(
            [
                "operation  instructions  planes  buffer operations       PE-bit operations",
                (
                    f"LDG        {self.ldg_instructions:>8,}  {self.ldg_plane_passes:>6,}  "
                    f"{self.ldg_input_buffer_requests:>17,}  {self.ldg_pe_bit_writes:>22,}"
                ),
                (
                    f"STG        {self.stg_instructions:>8,}  {self.stg_plane_passes:>6,}  "
                    f"{self.capture_buffer_word_updates:>17,}  {self.stg_pe_bit_captures:>22,}"
                ),
                (
                    f"frames: input referenced={self.input_frames_referenced}; "
                    f"capture buffer updated={self.output_capture_buffers_updated}"
                ),
            ]
        )


def _matching_calibration(
    config: DmaConfig, direction: DmaDirection, payload_bytes: int, clock_hz: float
) -> DmaCalibrationPoint | None:
    return next(
        (
            point
            for point in config.calibration
            if point.direction == direction
            and point.payload_bytes == payload_bytes
            and point.memory_data_width_bits == config.memory_data_width_bits
            and point.stream_data_width_bits == config.stream_data_width_bits
            and point.max_burst_beats == config.max_burst_beats
            and math.isclose(point.fabric_clock_hz, clock_hz, rel_tol=0.0, abs_tol=1.0)
        ),
        None,
    )


def _bursts(
    payload_bytes: int, start: int, beat_bytes: int, config: DmaConfig
) -> tuple[AxiBurst, ...]:
    remaining = payload_bytes // beat_bytes
    address = start
    output: list[AxiBurst] = []
    while remaining:
        boundary_remaining = config.boundary_bytes - (address % config.boundary_bytes)
        boundary_beats = boundary_remaining // beat_bytes
        beats = min(remaining, config.max_burst_beats, boundary_beats)
        if beats <= 0:
            raise ValueError("DMA beat crosses an AXI 4 KiB boundary")
        output.append(AxiBurst(len(output), address, beats, beats * beat_bytes))
        address += beats * beat_bytes
        remaining -= beats
    return tuple(output)


def model_dma_transfer(
    payload_bytes: int,
    direction: DmaDirection,
    config: DmaConfig,
    *,
    clock_hz: float,
    buffer_offset_bytes: int | None = None,
) -> DmaTransferReport:
    """Count deterministic DMA/AXI work and attach only exact board matches."""
    if payload_bytes <= 0:
        raise ValueError("DMA payload must be positive")
    if buffer_offset_bytes is not None and buffer_offset_bytes < 0:
        raise ValueError("DMA buffer offset must be non-negative")
    if payload_bytes > (1 << config.length_width_bits) - 1:
        raise ValueError(
            f"payload exceeds the {config.length_width_bits}-bit simple-transfer length field"
        )
    memory_bytes = config.memory_data_width_bits // 8
    stream_bytes = config.stream_data_width_bits // 8
    if not config.data_realignment and payload_bytes % memory_bytes:
        raise ValueError(
            f"{payload_bytes} bytes is not aligned to the {memory_bytes}-byte DMA width; "
            "the deployed DMA has no DRE"
        )
    offset = (
        config.tx_offset_bytes
        if direction == "host_to_fabric"
        else config.rx_offset_bytes
    ) if buffer_offset_bytes is None else buffer_offset_bytes
    if not config.data_realignment and offset % memory_bytes:
        raise ValueError("DMA buffer address is not aligned and the target has no DRE")
    burst_rows = _bursts(payload_bytes, offset, memory_bytes, config)
    stream_beats = math.ceil(payload_bytes / stream_bytes)
    memory_beats = payload_bytes // memory_bytes
    read = direction == "host_to_fabric"
    point = _matching_calibration(config, direction, payload_bytes, clock_hz)
    warnings: list[str] = []
    if offset + payload_bytes > config.coherent_buffer_bytes:
        warnings.append(
            f"buffer range [{offset}, {offset + payload_bytes}) exceeds the current "
            f"{config.coherent_buffer_bytes}-byte coherent allocation"
        )
    if payload_bytes > config.linux_api_max_payload_bytes:
        warnings.append(
            f"payload exceeds the maintained Linux API limit of "
            f"{config.linux_api_max_payload_bytes} bytes; transaction counts describe a "
            "scaled interface, not the current native wrapper"
        )
    if point is None:
        warnings.append(
            "no exact board API calibration exists for this direction/payload; "
            "the payload-cycle value is a no-stall lower bound"
        )
    # start() clears status and writes low address, high address and length.
    # busy() performs at least one status read and clears IOC once at completion.
    dma_register_writes = 4
    completion_status_writes = 1
    accelerator_register_writes = 0 if read else 1  # output start_transfer
    # Linux TX copies app -> coherent. RX first fills coherent memory, then
    # copies coherent -> app after IOC.
    host_copy_calls = 1 if read else 2
    host_bytes_read = payload_bytes
    host_bytes_written = payload_bytes if read else 2 * payload_bytes
    return DmaTransferReport(
        target=config.name,
        direction=direction,
        channel="MM2S / DRAM read" if read else "S2MM / DRAM write",
        payload_bytes=payload_bytes,
        buffer_offset_bytes=offset,
        memory_data_width_bits=config.memory_data_width_bits,
        stream_data_width_bits=config.stream_data_width_bits,
        max_burst_beats=config.max_burst_beats,
        stream_beats=stream_beats,
        memory_bursts=len(burst_rows),
        read_address_transactions=len(burst_rows) if read else 0,
        read_data_beats=memory_beats if read else 0,
        write_address_transactions=0 if read else len(burst_rows),
        write_data_beats=0 if read else memory_beats,
        write_response_transactions=0 if read else len(burst_rows),
        stream_packets=1,
        input_buffer_word_writes=stream_beats if read else 0,
        capture_buffer_word_reads=0 if read else stream_beats,
        dma_register_writes=dma_register_writes,
        accelerator_register_writes=accelerator_register_writes,
        accelerator_register_reads_minimum=0 if read else 1,
        completion_status_reads_minimum=1,
        completion_status_writes=completion_status_writes,
        host_copy_calls=host_copy_calls,
        host_bytes_read=host_bytes_read,
        host_bytes_written=host_bytes_written,
        payload_cycle_floor=max(stream_beats, memory_beats),
        payload_time_floor_s=max(stream_beats, memory_beats) / clock_hz,
        board_api_median_s=None if point is None else point.median_s,
        board_api_p95_s=None if point is None else point.p95_s,
        board_api_minimum_s=None if point is None else point.minimum_s,
        board_api_maximum_s=None if point is None else point.maximum_s,
        board_api_samples=None if point is None else point.samples,
        board_api_median_clock_equivalent_cycles=(
            None if point is None else round(point.median_s * clock_hz)
        ),
        board_api_p95_clock_equivalent_cycles=(
            None if point is None else round(point.p95_s * clock_hz)
        ),
        timing_basis=(
            "exact payload match from serialized production-queue KV260 characterization"
            if point is not None
            else "deterministic interface counts only"
        ),
        bursts=burst_rows,
        warnings=tuple(warnings),
    )


def profile_array_buffers(words: Iterable[Any], config: FabricConfig) -> ArrayBufferProfile:
    """Profile decoded deployed words without treating LDG/STG as DMA calls."""
    ldg_instructions = ldg_planes = ldg_requests = 0
    stg_instructions = stg_planes = 0
    words_per_frame = math.ceil(config.pe_count / 4)
    for item in words:
        decoded = item.decoded
        if decoded.nop or decoded.family != 6:
            continue
        if decoded.op == 0:
            ldg_instructions += 1
            ldg_planes += decoded.bits
            tile = bool(decoded.source & 0x40)
            ldg_requests += decoded.bits * (1 if tile else config.patches_per_side)
        elif decoded.op in (1, 2):
            stg_instructions += 1
            stg_planes += decoded.bits
    return ArrayBufferProfile(
        ldg_instructions=ldg_instructions,
        ldg_plane_passes=ldg_planes,
        ldg_input_buffer_requests=ldg_requests,
        ldg_pe_bit_writes=ldg_planes * config.pe_count,
        stg_instructions=stg_instructions,
        stg_plane_passes=stg_planes,
        stg_pe_bit_captures=stg_planes * config.pe_count,
        capture_buffer_word_updates=stg_planes * words_per_frame,
        input_frames_referenced=int(ldg_instructions > 0),
        output_capture_buffers_updated=int(stg_instructions > 0),
    )
