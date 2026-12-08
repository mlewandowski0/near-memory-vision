"""Configuration objects for functional fabric and SoC exploration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class FabricConfig:
    """Architectural parameters understood by the functional simulator.

    ``patches_per_side`` may be increased to explore a larger square device.
    Such configurations are functional and analytical models. Two describe
    measured KV260 images:

    * :meth:`cereals_v1` (= :meth:`deployed_kv260`), the deployed image of
      25 October 2026: 10 x 10 patches (60 x 60 PEs) at 200 MHz, issue register,
      no driver MOV gaps, SYS.STEP and PATCH.E removed;
    * :meth:`release_20260930`, the 48 x 48 image of the 30 September 2026
      release, which is also what the field defaults below describe.
    """

    patch_size: int = 6
    patches_per_side: int = 8
    scratch_bits: int = 1024
    type2_lanes_per_patch: int = 4
    clock_hz: float = 166_666_665.0
    instruction_words: int = 8192
    data_words: int = 1024
    immediate_bits: int = 10
    # Feature set of the current optimized/activity-monitor KV260 image.
    pipelined_west: bool = True
    ldg_tile_burst: bool = True
    bcast_indexed: bool = True
    # Optional register stage between the sequencer and array. It delays only
    # capture/reduction completion fences; the deployed board image omits it.
    issue_register: bool = False
    # The generated native runner uses the maintained production uploader,
    # which inserts one real instruction for the measured MOV-to-reader hazard.
    driver_mov_gaps: bool = True

    def __post_init__(self) -> None:
        positive = {
            "patch_size": self.patch_size,
            "patches_per_side": self.patches_per_side,
            "scratch_bits": self.scratch_bits,
            "type2_lanes_per_patch": self.type2_lanes_per_patch,
            "clock_hz": self.clock_hz,
            "instruction_words": self.instruction_words,
            "data_words": self.data_words,
            "immediate_bits": self.immediate_bits,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.scratch_bits > (1 << 10):
            raise ValueError("the fixed ISA has 10-bit scratch addresses (maximum 1024 planes)")
        if self.instruction_words > (1 << 13):
            raise ValueError("the current sequencer address space holds at most 8192 words")

    @classmethod
    def release_20260930(cls) -> "FabricConfig":
        """The 48 x 48 image of the 30 September 2026 release (the field defaults).

        Programs, hashes and studies tied to that image (``research/paper`` evidence before
        cereals-v1) pin this configuration. Its board numbers came from a sequencer with a
        two-slot instruction prefetch; :mod:`cereals.timing` now models cereals-v1's
        credit-based fetch queue, so cycle schedules for this configuration are labelled as
        extrapolations.
        """
        return cls()

    @classmethod
    def cereals_v1(cls, patches_per_side: int = 10) -> "FabricConfig":
        """The cereals-v1 image (``hardware/rtl``): 200 MHz, issue register, no driver MOV gaps.

        ``patches_per_side`` defaults to the deployed 10 (60 x 60); 8 gives the same RTL at the
        ``PPA_SIZE`` default, the geometry of the 8 x 8 RTL regression. The cereals host software
        (``software/*/cereals``) builds its cycle models with the same switches.
        """
        return cls(
            patches_per_side=patches_per_side,
            clock_hz=200_000_000.0,
            issue_register=True,
            driver_mov_gaps=False,
        )

    @classmethod
    def deployed_kv260(cls) -> "FabricConfig":
        """Return the configuration of the deployed KV260 image (cereals-v1, 60 x 60)."""
        return cls.cereals_v1()

    @property
    def patches(self) -> int:
        return self.patches_per_side**2

    @property
    def grid_side(self) -> int:
        return self.patch_size * self.patches_per_side

    @property
    def pe_count(self) -> int:
        return self.grid_side**2

    @property
    def shape(self) -> tuple[int, int]:
        return (self.grid_side, self.grid_side)

    @property
    def is_deployed_kv260(self) -> bool:
        return self == type(self).deployed_kv260()

    @property
    def is_release_20260930(self) -> bool:
        return self == type(self).release_20260930()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            patches=self.patches,
            grid_side=self.grid_side,
            pe_count=self.pe_count,
            is_deployed_kv260=self.is_deployed_kv260,
            is_release_20260930=self.is_release_20260930,
        )
        return result


@dataclass(frozen=True)
class CpuConfig:
    """Phase-level host model.

    CPU callbacks execute as Python for correctness. Their modeled duration is
    supplied as elapsed CPU cycles or seconds; it is deliberately not inferred
    from Python execution time unless the caller requests local wall timing.
    """

    name: str = "Cortex-A53"
    cores: int = 4
    clock_hz: float = 1_333_333_000.0

    def __post_init__(self) -> None:
        if self.cores <= 0 or self.clock_hz <= 0:
            raise ValueError("CPU cores and clock_hz must be positive")


@dataclass(frozen=True)
class LinkConfig:
    """Optional transfer-time assumptions for the phase-level SoC model.

    Leave bandwidths as ``None`` to use exact-matching DMA calibration points.
    Payloads without a matching point stay untimed rather than receiving an
    invented bandwidth. Explicit values override calibration for sensitivity
    studies.
    """

    stream_bytes_per_second: float | None = None
    stream_call_latency_s: float = 0.0
    control_bytes_per_second: float | None = None
    control_word_latency_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("stream_bytes_per_second", "control_bytes_per_second"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive or None")
        if self.stream_call_latency_s < 0 or self.control_word_latency_s < 0:
            raise ValueError("link latencies must be non-negative")

    def stream_seconds(self, byte_count: int, calls: int = 1) -> float | None:
        if self.stream_bytes_per_second is None:
            return None
        return byte_count / self.stream_bytes_per_second + calls * self.stream_call_latency_s

    def control_seconds(self, byte_count: int, words: int) -> float | None:
        if self.control_bytes_per_second is None:
            return None
        return byte_count / self.control_bytes_per_second + words * self.control_word_latency_s


@dataclass(frozen=True)
class DmaCalibrationPoint:
    """One observed blocking Linux DMA API distribution on the KV260.

    These are host-visible API intervals, rather than AXI wire occupancy. A
    point is only applied to the same direction and payload size.
    """

    direction: Literal["host_to_fabric", "fabric_to_host"]
    payload_bytes: int
    samples: int
    median_s: float
    p95_s: float
    minimum_s: float
    maximum_s: float
    memory_data_width_bits: int = 32
    stream_data_width_bits: int = 32
    max_burst_beats: int = 16
    fabric_clock_hz: float = 166_666_665.0


@dataclass(frozen=True)
class DmaConfig:
    """AXI DMA and coherent-buffer contract of a modeled SoC target."""

    name: str = "KV260 AXI DMA via S_AXI_HPC0_FPD"
    memory_data_width_bits: int = 32
    stream_data_width_bits: int = 32
    max_burst_beats: int = 16
    address_width_bits: int = 32
    length_width_bits: int = 14
    boundary_bytes: int = 4096
    store_and_forward: bool = True
    data_realignment: bool = False
    scatter_gather: bool = False
    coherent_buffer_bytes: int = 16_384
    tx_offset_bytes: int = 0
    rx_offset_bytes: int = 8192
    # The maintained Linux compatibility layer deliberately accepts only one
    # 48x48 uint8 frame per call (30 Sep 2026 release), despite the wider DMA length field.
    linux_api_max_payload_bytes: int = 2304
    calibration: tuple[DmaCalibrationPoint, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in (
            "memory_data_width_bits",
            "stream_data_width_bits",
            "max_burst_beats",
            "address_width_bits",
            "length_width_bits",
            "boundary_bytes",
            "coherent_buffer_bytes",
            "linux_api_max_payload_bytes",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.memory_data_width_bits % 8 or self.stream_data_width_bits % 8:
            raise ValueError("DMA widths must be whole bytes")
        if self.boundary_bytes & (self.boundary_bytes - 1):
            raise ValueError("AXI boundary_bytes must be a power of two")
        if min(self.tx_offset_bytes, self.rx_offset_bytes) < 0:
            raise ValueError("DMA buffer offsets must be non-negative")

    @classmethod
    def deployed_kv260(cls) -> "DmaConfig":
        """The DMA of the deployed image (cereals-v1); see :meth:`cereals_v1`."""
        return cls.cereals_v1()

    @classmethod
    def cereals_v1(cls) -> "DmaConfig":
        """The cereals-v1 block design: 128-bit AXI DMA (memory and stream), 16-beat bursts,
        26-bit length, one 3,600-byte 60 x 60 LDG/STG frame per legacy Linux API call.

        No board API interval has been calibrated in this model's terms for this image, so
        transfers are counted (beats, bursts, handshakes) but stay untimed. The io-boost
        command-list path (FETCH.CHIP, LOAD.DRAM, UNLOAD.DRAM, SPILL.CHIP) is not modelled here.
        """
        return cls(
            name="KV260 AXI DMA via S_AXI_HPC0_FPD (cereals-v1, 128-bit)",
            memory_data_width_bits=128,
            stream_data_width_bits=128,
            length_width_bits=26,
            linux_api_max_payload_bytes=3600,
        )

    @classmethod
    def release_20260930(cls) -> "DmaConfig":
        """The 30 September 2026 release: frozen interface and accepted 8 September campaign points."""
        return cls(
            calibration=(
                DmaCalibrationPoint(
                    "host_to_fabric", 288, 5000,
                    2.670e-6, 2.710e-6, 2.640e-6, 22.620e-6,
                ),
                DmaCalibrationPoint(
                    "host_to_fabric", 2304, 5000,
                    6.110e-6, 6.370e-6, 6.060e-6, 13.860e-6,
                ),
                DmaCalibrationPoint(
                    "fabric_to_host", 2304, 10_000,
                    22.411e-6, 22.550e-6, 22.210e-6, 75.941e-6,
                ),
            )
        )


@dataclass(frozen=True)
class SocConfig:
    fabric: FabricConfig = field(default_factory=FabricConfig.deployed_kv260)
    cpu: CpuConfig = field(default_factory=CpuConfig)
    link: LinkConfig = field(default_factory=LinkConfig)
    dma: DmaConfig = field(default_factory=DmaConfig.deployed_kv260)

    @classmethod
    def release_20260930(cls, **kwargs) -> "SocConfig":
        """The 48 x 48 image of the 30 September 2026 release with its calibrated DMA."""
        return cls(fabric=FabricConfig.release_20260930(), dma=DmaConfig.release_20260930(), **kwargs)
