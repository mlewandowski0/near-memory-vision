"""Readable kernel construction on top of the canonical CEREALS IR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from sim.golden_module import ALUOps, NEWS_DIR
from sim.simulator_ir import (
    Instruction,
    InstructionKind,
    PatchCorner,
    Program,
    ReductionOp,
    RepeatLevel,
    Type2Op,
)

from .config import FabricConfig


@dataclass(frozen=True, order=True)
class Register:
    """A named consecutive range of PE-local bit planes."""

    address: int
    bits: int
    name: str
    signed: bool = False

    @property
    def stop(self) -> int:
        return self.address + self.bits

    def bit(self, index: int) -> int:
        if not 0 <= index < self.bits:
            raise IndexError(f"{self.name} has {self.bits} bits, got bit {index}")
        return self.address + index

    def view(self, offset: int, bits: int, *, name: str | None = None) -> "Register":
        """Return a named sub-range suitable for a REPEAT body."""
        if offset < 0 or bits <= 0 or offset + bits > self.bits:
            raise ValueError(f"view {offset}:{offset + bits} exceeds {self.name}[0:{self.bits}]")
        return Register(
            address=self.address + offset,
            bits=bits,
            name=name or f"{self.name}[{offset}:{offset + bits}]",
            signed=self.signed,
        )


@dataclass(frozen=True)
class Kernel:
    """A program plus its named scratch layout and data-buffer constants."""

    name: str
    program: Program
    registers: Mapping[str, Register]
    constants: tuple[int, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "registers", MappingProxyType(dict(self.registers)))
        object.__setattr__(self, "constants", tuple(int(x) & 0xFFFFFFFF for x in self.constants))

    def register(self, value: str | Register) -> Register:
        if isinstance(value, Register):
            return value
        try:
            return self.registers[value]
        except KeyError as exc:
            known = ", ".join(self.registers)
            raise KeyError(f"unknown register {value!r}; known registers: {known}") from exc

    def validate(self, config: FabricConfig) -> None:
        self.program.validate(memory_size=config.scratch_bits, imm_width=config.immediate_bits)
        if len(self.program) > config.instruction_words:
            raise ValueError(
                f"kernel has {len(self.program)} instructions but the target holds "
                f"{config.instruction_words}"
            )
        if len(self.constants) > config.data_words:
            raise ValueError("kernel constants exceed the target data buffer")
        for reg in self.registers.values():
            if reg.address < 0 or reg.stop > config.scratch_bits:
                raise ValueError(f"register {reg.name} exceeds target scratch capacity")
        for pc, instruction in enumerate(self.program):
            if instruction.kind == InstructionKind.LDG_TILE:
                if instruction.metadata.get("burst") and not config.ldg_tile_burst:
                    raise ValueError(f"pc {pc}: LDG.TILE burst is disabled by the target profile")
                tile = int(instruction.metadata.get("tile", 0))
                if tile >= 8 and tile >= config.patches_per_side:   # band bit 3 (src[8]) needs > 8 columns
                    raise ValueError(f"pc {pc}: LDG.TILE band {tile} is outside the target's "
                                     f"{config.patches_per_side} patch columns")
            if instruction.kind in (InstructionKind.BROADCAST_SELECT, InstructionKind.BROADCAST_LOCAL):
                if not config.bcast_indexed:
                    raise ValueError(f"pc {pc}: indexed broadcast is disabled by the target profile")
            if instruction.kind == InstructionKind.BROADCAST_SELECT:
                if not 0 <= int(instruction.imm or 0) < config.patch_size ** 2:
                    raise ValueError(f"pc {pc}: indexed-broadcast PE is outside the patch")

    def compatibility_errors(self, config: FabricConfig | None = None) -> list[str]:
        config = config or FabricConfig.deployed_kv260()
        errors: list[str] = []
        try:
            self.validate(config)
        except ValueError as exc:
            errors.append(str(exc))
        for pc, instruction in enumerate(self.program):
            try:
                word = instruction.encode_rtl()
            except (TypeError, ValueError, KeyError) as exc:
                errors.append(f"pc {pc}: {exc}")
                continue
            if word is None:
                errors.append(
                    f"pc {pc}: {instruction.kind.value}/{getattr(instruction.op, 'value', instruction.op)} "
                    "has no RTL encoding"
                )
        return errors

    def rtl_words(self, config: FabricConfig | None = None) -> list[int]:
        errors = self.compatibility_errors(config)
        if errors:
            raise ValueError("kernel is not RTL-compatible:\n  " + "\n  ".join(errors))
        return [int(instruction.encode_rtl()) & 0xFFFFFFFF for instruction in self.program]

    def listing(self) -> str:
        rows = []
        for pc, instruction in enumerate(self.program):
            try:
                encoded = instruction.encode_rtl()
                word = "--------" if encoded is None else f"{encoded & 0xFFFFFFFF:08x}"
            except ValueError:
                word = "ERROR---"
            op = getattr(instruction.op, "value", instruction.op)
            fields = []
            for key in ("rd", "rs1", "rs2", "imm"):
                value = getattr(instruction, key)
                if value is not None:
                    fields.append(f"{key}={value}")
            if instruction.bits != 1:
                fields.append(f"bits={instruction.bits}")
            label = f" ; {instruction.name}" if instruction.name else ""
            rows.append(
                f"{pc:04d}  {word}  {instruction.kind.value:18} "
                f"{str(op):12} {' '.join(fields)}{label}".rstrip()
            )
        return "\n".join(rows)

    def timing(
        self,
        config: FabricConfig | None = None,
        *,
        transform_driver: bool = True,
    ):
        """Return the calibrated command-cycle schedule for this kernel.

        ``transform_driver`` mirrors the native uploader's instruction insertion
        and should stay enabled when comparing with the generated board runner.
        """
        from .timing import model_kernel

        return model_kernel(
            self,
            config or FabricConfig.deployed_kv260(),
            transform_driver=transform_driver,
        )

    def export(
        self,
        directory: str | Path,
        *,
        config: FabricConfig | None = None,
        input_frame=None,
    ):
        """Write a native KV260 bundle; see :func:`cereals.deploy.export_kernel`."""
        from .deploy import export_kernel

        return export_kernel(self, directory, config=config, input_frame=input_frame)


class _RepeatContext:
    def __init__(self, builder, iterations, destination_stride, source_stride, level, label):
        self.builder = builder
        self.iterations = int(iterations)
        self.destination_stride = int(destination_stride)
        self.source_stride = int(source_stride)
        if isinstance(level, str):
            level = RepeatLevel[level.upper()]
        self.level = RepeatLevel(level)
        self.label = label
        self.start = -1

    def __enter__(self):
        stack = self.builder._repeat_stack
        if stack and not (stack[-1][1] == RepeatLevel.L1 and self.level == RepeatLevel.L0):
            raise ValueError("only an L0 loop may be nested directly inside an L1 loop")
        self.start = len(self.builder.program.instructions)
        self.builder.program.instructions.extend((
            Instruction(InstructionKind.REPEAT, op=self.level, bits=0),
            Instruction(InstructionKind.REPEAT_STRIDE, bits=0),
        ))
        stack.append((self.start, self.level))
        return self.builder

    def __exit__(self, exc_type, exc, tb):
        start, level = self.builder._repeat_stack.pop()
        assert start == self.start and level == self.level
        if exc_type is not None:
            del self.builder.program.instructions[self.start:]
            return False
        body_length = len(self.builder.program.instructions) - self.start - 2
        header = Instruction(
            InstructionKind.REPEAT, op=self.level, bits=0, name=self.label,
            metadata={"iterations": self.iterations, "body_length": body_length},
        )
        stride = Instruction(
            InstructionKind.REPEAT_STRIDE, bits=0,
            metadata={
                "destination_stride": self.destination_stride,
                "source_stride": self.source_stride,
            },
        )
        self.builder.program.instructions[self.start:self.start + 2] = [header, stride]
        return False


class KernelBuilder:
    """Allocate named registers and emit only the canonical CEREALS ISA.

    Arithmetic follows the hardware's two-address form: ``add(a, b)`` means
    ``a = a + b``. Widths come from the destination register, eliminating the
    repeated numeric ``bits`` argument used by the low-level API.
    """

    def __init__(
        self,
        name: str,
        *,
        scratch_bits: int = 1024,
        reserved_planes: Iterable[int] = (999,),
        description: str = "",
    ) -> None:
        if not name:
            raise ValueError("kernel name must not be empty")
        if scratch_bits <= 0 or scratch_bits > 1024:
            raise ValueError("scratch_bits must be in 1..1024")
        self.name = name
        self.description = description
        self.scratch_bits = scratch_bits
        self.program = Program()
        self._registers: dict[str, Register] = {}
        self._used = [False] * scratch_bits
        for plane in reserved_planes:
            if 0 <= plane < scratch_bits:
                self._used[plane] = True
        self._cursor = 0
        self._constants: list[int] = []
        self._repeat_stack: list[tuple[int, RepeatLevel]] = []

    @property
    def registers(self) -> Mapping[str, Register]:
        return MappingProxyType(self._registers)

    def reg(
        self,
        name: str,
        bits: int,
        stop: int | None = None,
        *,
        signed: bool = False,
        address: int | None = None,
    ) -> Register:
        """Name a range of each pixel's memory.

        ``reg(name, start, stop)`` names the bit planes ``start`` to ``stop - 1`` (a half-open
        range, as in Python slices), so the program states its own memory map.
        ``reg(name, bits)`` takes the next free ``bits`` planes instead.
        """
        if stop is not None:
            if address is not None:
                raise ValueError("give either a range (start, stop) or address=, not both")
            address, bits = bits, stop - bits
        if not name or name in self._registers:
            raise ValueError(f"register name is empty or already used: {name!r}")
        if bits <= 0 or bits > self.scratch_bits:
            raise ValueError("register width is outside scratch capacity")
        if address is None:
            address = self._find_space(bits)
        if address < 0 or address + bits > self.scratch_bits:
            raise ValueError(f"register {name} exceeds scratch capacity")
        overlap = [i for i in range(address, address + bits) if self._used[i]]
        if overlap:
            raise ValueError(f"register {name} overlaps allocated/reserved planes at {overlap[0]}")
        for i in range(address, address + bits):
            self._used[i] = True
        self._cursor = max(self._cursor, address + bits)
        register = Register(address=address, bits=bits, name=name, signed=signed)
        self._registers[name] = register
        return register

    def _find_space(self, bits: int) -> int:
        for start in range(self._cursor, self.scratch_bits - bits + 1):
            if not any(self._used[start : start + bits]):
                return start
        for start in range(0, self._cursor):
            if start + bits <= self.scratch_bits and not any(self._used[start : start + bits]):
                return start
        raise ValueError(f"cannot allocate {bits} consecutive scratch planes")

    def _reg(self, value: str | Register) -> Register:
        if isinstance(value, Register):
            exact = self._registers.get(value.name) == value
            contained = any(
                owner.address <= value.address and value.stop <= owner.stop
                for owner in self._registers.values()
            )
            if not exact and not contained:
                raise ValueError(f"register {value.name} belongs to another builder")
            return value
        try:
            return self._registers[value]
        except KeyError as exc:
            raise KeyError(f"unknown register {value!r}") from exc

    def _pair(self, dst: str | Register, src: str | Register) -> tuple[Register, Register]:
        a, b = self._reg(dst), self._reg(src)
        if a.bits != b.bits:
            raise ValueError(f"width mismatch: {a.name}={a.bits}, {b.name}={b.bits}")
        return a, b

    @staticmethod
    def _immediate(value: int, bits: int) -> int:
        if value < 0:
            if bits > 10 or value < -(1 << (bits - 1)):
                raise ValueError("negative immediates are only representable for widths <= 10")
            value &= (1 << bits) - 1
        if value >= (1 << 10):
            raise ValueError("the RTL immediate field is 10 bits")
        return value

    def emit(self, instruction: Instruction) -> "KernelBuilder":
        self.program.append(instruction)
        return self

    def setp(self, *, label: str | None = None) -> "KernelBuilder":
        self.program.setp(name=label)
        return self

    def clrp(self, *, label: str | None = None) -> "KernelBuilder":
        self.program.clrp(name=label)
        return self

    def invp(self, *, label: str | None = None) -> "KernelBuilder":
        self.program.invp(name=label)
        return self

    def predicate_from(
        self, source: str | Register, bit: int = 0, *, label: str | None = None
    ) -> "KernelBuilder":
        src = self._reg(source)
        self.program.movp(src.bit(bit), name=label)
        return self

    def store_predicate(
        self, destination: str | Register, bit: int = 0, *, label: str | None = None
    ) -> "KernelBuilder":
        dst = self._reg(destination)
        self.program.stp(dst.bit(bit), name=label)
        return self

    def and_predicate(
        self, source: str | Register, bit: int = 0, *, label: str | None = None
    ) -> "KernelBuilder":
        src = self._reg(source)
        self.program.andp(src.bit(bit), name=label)
        return self

    def or_predicate(
        self, source: str | Register, bit: int = 0, *, label: str | None = None
    ) -> "KernelBuilder":
        src = self._reg(source)
        self.program.orp(src.bit(bit), name=label)
        return self

    def xor_predicate(
        self, source: str | Register, bit: int = 0, *, label: str | None = None
    ) -> "KernelBuilder":
        src = self._reg(source)
        self.program.xorp(src.bit(bit), name=label)
        return self

    def predicate_immediate(
        self,
        op: ALUOps,
        row_mask: int,
        column_mask: int,
        *,
        patch_size: int = 6,
        label: str | None = None,
    ) -> "KernelBuilder":
        """Set the per-patch predicate from row/column immediate masks."""
        if op not in (ALUOps.AND, ALUOps.OR, ALUOps.XOR):
            raise ValueError("predicate-immediate op must be AND, OR, or XOR")
        limit = 1 << patch_size
        if not 0 <= row_mask < limit or not 0 <= column_mask < limit:
            raise ValueError("predicate-immediate masks exceed patch_size")
        self.program.predicate_imm(op, row_mask, column_mask, n=patch_size, name=label)
        return self

    def evaluate_predicate(
        self,
        op: ALUOps,
        left: str | Register,
        right: str | Register,
        *,
        left_bit: int = 0,
        right_bit: int = 0,
        label: str | None = None,
    ) -> "KernelBuilder":
        a, b = self._reg(left), self._reg(right)
        self.program.evalp(op, a.bit(left_bit), b.bit(right_bit), name=label)
        return self

    def mov(self, dst: str | Register, src: str | Register, *, label: str | None = None) -> "KernelBuilder":
        a, b = self._pair(dst, src)
        self.program.mov(a.address, b.address, a.bits, name=label)
        return self

    def movi(self, dst: str | Register, value: int, *, label: str | None = None) -> "KernelBuilder":
        a = self._reg(dst)
        self.program.movi(a.address, self._immediate(value, a.bits), a.bits, name=label)
        return self

    def _binary(self, op: ALUOps, dst, src, label=None) -> "KernelBuilder":
        a, b = self._pair(dst, src)
        self.program.type1(op, a.address, b.address, a.bits, name=label)
        return self

    def _binary_imm(self, op: ALUOps, dst, value: int, label=None) -> "KernelBuilder":
        a = self._reg(dst)
        self.program.type1_imm(op, a.address, self._immediate(value, a.bits), a.bits, name=label)
        return self

    def add(self, dst, src, *, label=None) -> "KernelBuilder":
        return self._binary(ALUOps.ADD, dst, src, label)

    def sub(self, dst, src, *, label=None) -> "KernelBuilder":
        return self._binary(ALUOps.SUB, dst, src, label)

    def divstep(self, dst, src, *, label=None) -> "KernelBuilder":
        """One non-restoring division step (io-boost DIVSTEP): dst += src if dst < 0 else dst -= src."""
        return self._binary(ALUOps.DIVSTEP, dst, src, label)

    def xop(self, *, into=None, width: int = 0, sign_extend: bool = False,
            label=None) -> "KernelBuilder":
        """io-boost XOP prefix for the NEXT Type-1 operation (one cycle).

        width: source planes >= width read as 0 (or as plane width-1 with
        sign_extend); 0 keeps the full width. into: three-address target
        register, written instead of dst (into = pred ? dst op src : dst).
        """
        c = None
        if into is not None:
            c = self._reg(into).address
        self.program.xop(c=c, n=width, sign_extend=sign_extend, name=label)
        return self

    def op_ext(self, op: ALUOps, dst, src, *, signed: bool = False, into=None,
               label=None) -> "KernelBuilder":
        """dst (or into) = dst op extend(src) for a narrower src, via XOP."""
        a, b = self._reg(dst), self._reg(src)
        if b.bits > a.bits:
            raise ValueError(f"source {b.name} is wider than {a.name}")
        if into is not None and self._reg(into).bits != a.bits:
            raise ValueError("the three-address target must match the destination width")
        width = 0 if b.bits == a.bits else b.bits
        if width or into is not None:
            self.xop(into=into, width=width, sign_extend=signed)
        self.program.type1(op, a.address, b.address, a.bits, name=label)
        return self

    def and_(self, dst, src, *, label=None) -> "KernelBuilder":
        return self._binary(ALUOps.AND, dst, src, label)

    def or_(self, dst, src, *, label=None) -> "KernelBuilder":
        return self._binary(ALUOps.OR, dst, src, label)

    def xor(self, dst, src, *, label=None) -> "KernelBuilder":
        return self._binary(ALUOps.XOR, dst, src, label)

    def addi(self, dst, value, *, label=None) -> "KernelBuilder":
        return self._binary_imm(ALUOps.ADD, dst, value, label)

    def subi(self, dst, value, *, label=None) -> "KernelBuilder":
        return self._binary_imm(ALUOps.SUB, dst, value, label)

    def andi(self, dst, value, *, label=None) -> "KernelBuilder":
        return self._binary_imm(ALUOps.AND, dst, value, label)

    def ori(self, dst, value, *, label=None) -> "KernelBuilder":
        return self._binary_imm(ALUOps.OR, dst, value, label)

    def xori(self, dst, value, *, label=None) -> "KernelBuilder":
        return self._binary_imm(ALUOps.XOR, dst, value, label)

    def not_(self, dst, src, *, label=None) -> "KernelBuilder":
        a, b = self._pair(dst, src)
        self.program.not_(a.address, b.address, a.bits, name=label)
        return self

    def neg(self, dst, src, *, label=None) -> "KernelBuilder":
        a, b = self._pair(dst, src)
        self.program.neg_(a.address, b.address, a.bits, name=label)
        return self

    def abs(self, dst, src, *, label=None) -> "KernelBuilder":
        a, b = self._pair(dst, src)
        self.program.abs_(a.address, b.address, a.bits, name=label)
        return self

    def sext(
        self,
        destination: str | Register,
        sign_source: str | Register,
        *,
        source_bit: int | None = None,
        label: str | None = None,
    ) -> "KernelBuilder":
        dst, src = self._reg(destination), self._reg(sign_source)
        bit = src.bits - 1 if source_bit is None else source_bit
        self.program.sext(dst.address, src.bit(bit), dst.bits, name=label)
        return self

    def news(self, dst, src, direction: NEWS_DIR, *, label=None) -> "KernelBuilder":
        a, b = self._pair(dst, src)
        self.program.news(a.address, b.address, direction, a.bits, name=label)
        return self

    def broadcast_patch(
        self,
        destination: str | Register,
        source: str | Register,
        *,
        corner: PatchCorner = PatchCorner.NW,
        label: str | None = None,
    ) -> "KernelBuilder":
        dst, src = self._pair(destination, source)
        self.program.broadcast_patch(
            dst.address, src.address, dst.bits, corner=corner, name=label
        )
        return self

    def select_broadcast_pe(self, pe_index: int, *, label: str | None = None) -> "KernelBuilder":
        self.program.broadcast_select(pe_index, name=label)
        return self

    def patch_hops(self, hops: int, *, label: str | None = None) -> "KernelBuilder":
        """PATCH.HOPS: set how many whole patches the following PATCH.E moves (1..15)."""
        self.program.patch_hops(hops, name=label)
        return self

    def patch_move_east(
        self, destination: str | Register, source: str | Register,
        *, label: str | None = None,
    ) -> "KernelBuilder":
        """PATCH.E: destination <- source moved k patches east (k from patch_hops; zeros at the west edge)."""
        dst, src = self._pair(destination, source)
        self.program.patch_move(dst.address, src.address, dst.bits, name=label)
        return self

    def broadcast_local(
        self, destination: str | Register, source: str | Register,
        *, label: str | None = None,
    ) -> "KernelBuilder":
        dst, src = self._pair(destination, source)
        self.program.broadcast_local(dst.address, src.address, dst.bits, name=label)
        return self

    def load_u8(self, dst, *, label: str | None = None) -> "KernelBuilder":
        reg = self._reg(dst)
        if reg.bits > 8:
            raise ValueError("the current AXI input frame supplies at most 8 bits per pixel")
        for bit in range(reg.bits):
            self.program.ldg(reg.bit(bit), bit_index=bit, name=label if bit == 0 else None)
        return self

    def load_tile(
        self,
        destination: str | Register,
        tile: int,
        *,
        first_bit: int = 0,
        burst: bool = True,
        label: str | None = None,
    ) -> "KernelBuilder":
        """Load a patch-sized tile band from a tile-typed input frame."""
        reg = self._reg(destination)
        if reg.bits > 8 or first_bit + reg.bits > 8:
            raise ValueError("LDG.TILE planes must fit inside one input byte")
        if burst:
            self.program.ldg_tile(
                reg.address, first_bit, tile, bits=reg.bits, burst=True, name=label
            )
        else:
            for bit in range(reg.bits):
                self.program.ldg_tile(
                    reg.bit(bit), first_bit + bit, tile, bits=1, burst=False,
                    name=label if bit == 0 else None,
                )
        return self

    def store_u8(self, src, *, asynchronous: bool = False, label: str | None = None) -> "KernelBuilder":
        reg = self._reg(src)
        if reg.bits > 8:
            raise ValueError("the current AXI output frame carries at most 8 bits per pixel")
        for bit in range(reg.bits):
            method = self.program.stg_async if asynchronous else self.program.stg
            method(reg.bit(bit), bit_index=bit, name=label if bit == 0 else None)
        return self

    def reduce(
        self,
        op: ReductionOp,
        source,
        *,
        slot: int = 0,
        label: str | None = None,
    ) -> "KernelBuilder":
        reg = self._reg(source)
        self.program.reduction(op, reg.address, reg.bits, slot=slot, name=label)
        return self

    def constant(self, value: int) -> int:
        if not 0 <= value <= 0xFFFFFFFF:
            raise ValueError("data-buffer constants are uint32")
        self._constants.append(value)
        return len(self._constants) - 1

    def broadcast(self, dst, value: int, *, label: str | None = None) -> "KernelBuilder":
        reg = self._reg(dst)
        slot = self.constant(value)
        self.program.broadcast(reg.address, slot, reg.bits, name=label)
        return self

    def type2(
        self,
        op: Type2Op,
        *,
        rd: str | Register | None = None,
        rs1: str | Register | None = None,
        rs2: str | Register | None = None,
        bits: int = 1,
        patch_mask: Sequence[Sequence[int]] | None = None,
        label: str | None = None,
        **metadata,
    ) -> "KernelBuilder":
        def address(value):
            return None if value is None else self._reg(value).address

        self.program.type2(
            op,
            rd=address(rd),
            rs1=address(rs1),
            rs2=address(rs2),
            bits=bits,
            patch_mask=patch_mask,
            name=label,
            **metadata,
        )
        return self

    def repeat(
        self,
        iterations: int,
        *,
        destination_stride: int = 0,
        source_stride: int = 0,
        level: RepeatLevel | int | str = RepeatLevel.L0,
        label: str | None = None,
    ) -> "_RepeatContext":
        """Create a structured hardware loop around instructions in a ``with`` block."""
        return _RepeatContext(
            self, iterations, destination_stride, source_stride, level, label
        )

    def nop(self, *, label: str | None = None) -> "KernelBuilder":
        self.program.nop(name=label)
        return self

    def build(self) -> Kernel:
        return Kernel(
            name=self.name,
            program=Program(self.program.instructions),
            registers=dict(self._registers),
            constants=tuple(self._constants),
            description=self.description,
        )
