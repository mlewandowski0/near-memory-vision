"""How one operation is applied to all 16 pixels of a PE, and how an image is shifted by one pixel.

Read ``layout.py`` first: every PE holds a 4 x 4 block of pixels, one per *region* of 63 bit planes.

All regions at once
-------------------
An operation on a whole 240 x 240 image (``NF = NOT F``) is an operation on each of the 16 regions. The kernels write
it once, for region 0, inside a hardware loop (REPEAT) of 16 iterations whose destination and source addresses advance
by 63 planes per iteration (``RegionKernel.all_regions``). A REPEAT costs two words in instruction memory, however
long the loop is.

Shifting an image
-----------------
``shift(dst, src, dy, dx)`` means ``dst(p) = src(p + (dy, dx))`` on the 240 x 240 frame, with zeros outside the frame
(the reference's rule). For a horizontal shift by ``dx`` (``|dx| <= 4``), the pixel at block column ``bx`` reads block
column ``bx + dx``:

* if that column is inside the same block, the value is in the *same PE*, in another region: a ``MOV`` (a copy
  between two sub-images);
* otherwise it is in the neighbouring PE, in region column ``(bx + dx) mod 4``: one ``NEWS`` hop, which every PE does
  at once. NEWS zero-fills at the edge of the array, which is exactly the zero padding at the edge of the frame.

So a shift is 4 words, one per block column, inside a REPEAT that walks the 4 block rows (address stride 4 x 63). A
vertical shift is the transpose. ``make_report.region_figure`` draws it.

Predication per region
----------------------
The predicate (the per-PE "write enable") is one bit per PE, not per region. A conditional operation on all regions
therefore reloads the predicate from the condition's plane of the region it works on (``MOVP``) inside the loop body,
then performs the operation; ``SETP`` sets the predicate back to "all PEs write" (``RegionKernel.where``).

Words the identity forces us to keep
------------------------------------
The deployed generator closes some loop bodies with a ``SETP`` that changes nothing functionally:

* after a carry operation (ADD, SUB, NEG, ADDI, SUBI) as the last word of a body: a compatibility rule of older
  drivers; the v1 RTL accepts a body ending in a carry operation (``docs/ISA.md``, table of hazards);
* at the end of every shift body (4 data words + SETP).

They are kept here so that the words are identical, and labelled (``FILLER_*``) so that the report can count their
cycles.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

from cereals import Kernel, KernelBuilder, Register
from sim.golden_module import NEWS_DIR

from layout import R, RS, V, address
from layout import field as layout_field

#: Labels of the SETP words, so that the report can tell their roles apart (labels never change a word).
SETP_START = "SETP: start of kernel"
SETP_RESTORE = "SETP: restore after a conditional"
FILLER_CARRY = "SETP filler: body must not end in a carry op"
FILLER_SHIFT = "SETP filler: end of a shift body"


def news_direction(dy: int, dx: int) -> NEWS_DIR:
    """The NEWS hop that brings every PE the value of its neighbour at (dy, dx) PEs away (|dy| + |dx| = 1).

    NEWS is named by the direction the data travels: to read the neighbour below (dy = +1), the data moves north.
    """
    return {(1, 0): NEWS_DIR.NORTH, (-1, 0): NEWS_DIR.SOUTH, (0, -1): NEWS_DIR.EAST, (0, 1): NEWS_DIR.WEST}[(dy, dx)]


@dataclass
class RegionKernel:
    """A ``KernelBuilder`` that knows the 16-region layout.

    The 16 regions are allocated as 16 named registers of 63 planes (``region0`` .. ``region15``); every field of the
    layout is a *view* of one of them, so a kernel names its operands (``k.f("MAP")``) and never a plane number.
    Every kernel starts with ``SETP`` (all PEs write).
    """

    name: str
    builder: KernelBuilder = field(init=False)

    def __post_init__(self) -> None:
        # The deployed program uses the planes 0..1007; the builder must not reserve the driver's default hazard-gap
        # plane 999, which the build moves to 1023 (-DCEREALS_GAP_PLANE=1023).
        self.builder = KernelBuilder(self.name, reserved_planes=())
        self._regions = [self.builder.reg(f"region{r}", RS, address=r * RS) for r in range(V)]
        self.builder.setp(label=SETP_START)

    # ── operands ────────────────────────────────────────────────────────────────────────────────────────────────
    def f(self, name: str, region: int = 0, *, first: int = 0, bits: int | None = None) -> Register:
        """Field ``name`` of ``region`` (planes ``first .. first + bits - 1`` of it; default: to its end)."""
        fld = layout_field(name)
        bits = fld.bits - first if bits is None else bits
        if first < 0 or bits <= 0 or first + bits > fld.bits:
            raise ValueError(f"{name}[{first}:{first + bits}] is outside the field's {fld.bits} planes")
        start = address(name, region, first) - region * RS
        return self._regions[region].view(start, bits, name=f"{name}[{first}:{first + bits}]@r{region}")

    def bit(self, name: str, index: int = 0, region: int = 0) -> Register:
        """One plane of a field (a 1-bit operand)."""
        return self.f(name, region, first=index, bits=1)

    # ── structure ───────────────────────────────────────────────────────────────────────────────────────────────
    @property
    def pc(self) -> int:
        return len(self.builder.program.instructions)

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        """Name the words emitted inside the block, for the report's per-section cycles (``sections_by_pc``).

        The name is kept in each instruction's metadata, which never changes a word; an inner section wins.
        """
        start = self.pc
        yield
        for ins in self.builder.program.instructions[start:]:
            ins.metadata.setdefault("section", name)

    @contextmanager
    def all_regions(self, *, immediate: bool = False, ends_in_carry: bool = False) -> Iterator[KernelBuilder]:
        """Run the enclosed words once per region: REPEAT x16, addresses + 63 planes per iteration.

        ``immediate``: the body holds an immediate operation, whose source field is the immediate itself, so the
        source address must not advance (source stride 0; ``docs/ISA.md`` section 4.7).
        ``ends_in_carry``: the body ends in a carry operation, so the deployed generator appends a SETP filler.
        """
        b = self.builder
        with b.repeat(V, destination_stride=RS, source_stride=0 if immediate else RS):
            yield b
            if ends_in_carry:
                b.setp(label=FILLER_CARRY)

    @contextmanager
    def where(self, condition: str, index: int = 0, *, invert: bool = False,
              ends_in_carry: bool = False) -> Iterator[KernelBuilder]:
        """Run the enclosed words once per region, only in the pixels where bit ``index`` of ``condition`` is 1
        (0 with ``invert``): per region MOVP (+ INVP), the words, then one SETP after the loop."""
        b = self.builder
        with b.repeat(V, destination_stride=RS, source_stride=RS):
            b.predicate_from(self.bit(condition, index))
            if invert:
                b.invp()
            yield b
            if ends_in_carry:
                b.setp(label=FILLER_CARRY)
        b.setp(label=SETP_RESTORE)

    # ── shifts ──────────────────────────────────────────────────────────────────────────────────────────────────
    def _shift_words(self, dst: str, src: str, dy: int, dx: int, bits: int, condition: str | None) -> None:
        if (dy == 0) == (dx == 0) or max(abs(dy), abs(dx)) > R:
            raise ValueError("a single-axis shift by 1..4 pixels")
        b = self.builder
        horizontal = dy == 0
        # The loop walks the 4 block rows (horizontal shift: + 4 regions) or block columns (vertical: + 1 region).
        stride = R * RS if horizontal else RS
        with b.repeat(R, destination_stride=stride, source_stride=stride):
            for k in range(R):                          # k: block column (horizontal) or block row (vertical)
                target = k + (dx if horizontal else dy)
                hop = 1 if target >= R else (-1 if target < 0 else 0)   # leaves the block: from a neighbour PE
                inner = target % R
                if horizontal:
                    dst_region, src_region, step = k, inner, (0, hop)
                else:
                    dst_region, src_region, step = k * R, inner * R, (hop, 0)
                d = self.f(dst, dst_region, bits=bits)
                s = self.f(src, src_region, bits=bits)
                if condition:
                    b.predicate_from(self.bit(condition, region=dst_region))
                if hop == 0:
                    b.mov(d, s, label="copy between sub-images")
                else:
                    b.news(d, s, news_direction(*step), label="NEWS hop")
            b.setp(label=SETP_RESTORE if condition else FILLER_SHIFT)

    def shift(self, dst: str, src: str, dy: int, dx: int, bits: int) -> None:
        """``dst = shift(src, dy, dx)`` on the first ``bits`` planes, zero outside the frame."""
        self._shift_words(dst, src, dy, dx, bits, None)

    def shift_where(self, condition: str, dst: str, src: str, dy: int, dx: int, bits: int) -> None:
        """``dst = shift(src, dy, dx)`` only where ``condition`` (plane 0) is 1; elsewhere ``dst`` is kept.

        Each data word is preceded by the MOVP of its own destination region, and the SETP at the end of the body
        restores the predicate.
        """
        self._shift_words(dst, src, dy, dx, bits, condition)

    # ── helpers on whole images ─────────────────────────────────────────────────────────────────────────────────
    def not1(self, dst: str, src: str, dst_bit: int = 0, src_bit: int = 0) -> None:
        with self.all_regions() as b:
            b.not_(self.bit(dst, dst_bit), self.bit(src, src_bit))

    def and1(self, dst: str, src: str, dst_bit: int = 0, src_bit: int = 0) -> None:
        with self.all_regions() as b:
            b.and_(self.bit(dst, dst_bit), self.bit(src, src_bit))

    def or1(self, dst: str, src: str, dst_bit: int = 0, src_bit: int = 0) -> None:
        with self.all_regions() as b:
            b.or_(self.bit(dst, dst_bit), self.bit(src, src_bit))

    def mov1(self, dst: str, src: str, dst_bit: int = 0, src_bit: int = 0) -> None:
        with self.all_regions() as b:
            b.mov(self.bit(dst, dst_bit), self.bit(src, src_bit))

    def max_into(self, dst: str, scratch: str, bits: int = 13) -> None:
        """``dst = max(dst, scratch)``; ``scratch`` is destroyed.

        Without a spare full-width temporary: ``scratch -= dst``; then ``dst += scratch`` where ``scratch >= 0`` (its
        sign plane is 0). Exact when the difference fits ``bits`` planes: the operands here lie in [-2048, 2040] (the
        map, its -2048 border sentinel, or 0 from the zero fill), so 13 planes suffice.
        """
        with self.all_regions(ends_in_carry=True) as b:
            b.sub(self.f(scratch, bits=bits), self.f(dst, bits=bits))
        with self.where(scratch, bits - 1, invert=True, ends_in_carry=True) as b:
            b.add(self.f(dst, bits=bits), self.f(scratch, bits=bits))

    def max_shifted(self, dst: str, src: str, dy: int, dx: int, scratch: str) -> None:
        """``dst = max(dst, shift(src, dy, dx))`` through the 13-plane shift scratch."""
        self.shift(scratch, src, dy, dx, 13)
        self.max_into(dst, scratch)

    def build(self) -> Kernel:
        return self.builder.build()


def labels_by_pc(kernel: Kernel) -> list[str | None]:
    """The label of every instruction word (``None`` for unlabelled words)."""
    return [ins.name for ins in kernel.program.instructions]


def sections_by_pc(kernel: Kernel) -> list[str]:
    """The section of every instruction word (``RegionKernel.section``; "(outside the named sections)" outside them)."""
    return [ins.metadata.get("section", "(outside the named sections)") for ins in kernel.program.instructions]
