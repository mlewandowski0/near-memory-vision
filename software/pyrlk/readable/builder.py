"""A thin layer over ``cereals.KernelBuilder``: named fields from ``layout.py`` and a few small idioms.

Every kernel of the program is built with one ``PyrKernel``. It *is* a ``KernelBuilder`` (``add``, ``sub``, ``mov``,
``news``, ``repeat``, ``xop``, ``op_ext``, ``divstep``, ... are the public API), with:

``k.f(field, region=None, offset=0, bits=None)``
    the register of a layout field (registered on first use under its layout name), or a view of part of it:
    ``k.f(GRADIENTS, offset=10, bits=10)`` is iy. Per-pixel fields take the region.

``k.news_from(dst, src, dy, dx)``
    one NEWS hop, named by its effect: ``dst(p) = src(p + (dy, dx))``, zero beyond the array edge. The ISA names a
    hop by the direction the data travels (``NEWS.N`` moves data north, so a PE receives its southern neighbour's
    value: ``news_from(dst, src, +1, 0)``).

``with k.where(flag):``
    the predicate: the instructions inside write only PEs where the 1-plane ``flag`` is 1 (``MOVP flag`` ... ``SETP``).
    ``where(flag, inverted=True)`` writes where it is 0 (``MOVP flag; INVP`` ... ``SETP``).

``with k.each_region():``
    one REPEAT over the nine regions (stride 111 on both operands); the body is written for region 0.

``k.place(dst, src, at)``
    ``dst = src << at``, zero-extended to dst's width: the low ``at`` planes and the planes above ``src`` are cleared.

``k.chain(dst, src, tmp, dy, dx)``, ``k.pixel_from(dst, field, region, dy, dx)``, ``k.equals(flag, code, value)``,
``k.movi_wide(dst, value)``
    a move over several PEs, the value of a neighbouring *pixel* (another region, or a NEWS hop), an equality flag,
    a constant wider than the 10-bit immediate (each documented below).

A kernel always starts with ``SETP`` (all PEs active), as the C++ generator emits it. ``words()`` returns the RTL
instruction words that ``test_identity.py`` compares with the deployed program.
"""

from __future__ import annotations

import contextlib
from typing import Iterator

from cereals import FabricConfig, KernelBuilder
from cereals.program import Register
from sim.golden_module import NEWS_DIR

from layout import REGION_PLANES, REGIONS, Field

#: The deployed image (60 x 60 PEs, 1,024 planes): the target the words are validated for.
V1 = FabricConfig.cereals_v1()

#: NEWS direction whose result at PE p is the source at PE p + (dy, dx) (``vp::news_dir`` in the C++).
_DIRECTION = {(+1, 0): NEWS_DIR.NORTH, (-1, 0): NEWS_DIR.SOUTH, (0, -1): NEWS_DIR.EAST, (0, +1): NEWS_DIR.WEST}


def direction(dy: int, dx: int) -> NEWS_DIR:
    """The NEWS direction that gives every PE the value of its neighbour at (dy, dx), one of them +-1."""
    return _DIRECTION[(dy, dx)]


class PyrKernel(KernelBuilder):
    """A KernelBuilder whose registers are the fields of ``layout.py``."""

    def __init__(self, name: str, description: str = "") -> None:
        super().__init__(name, reserved_planes=(), description=description)
        self.pixel_fields_used: set[str] = set()
        self.reuses: list[tuple[str, str]] = []          # (field, the field whose planes it reuses)
        self._aliases: dict[str, Register] = {}
        self.setp()

    # ── fields ──────────────────────────────────────────────────────────────────────────────────────────────────
    def f(self, field: Field, region: int | None = None, offset: int = 0, bits: int | None = None) -> Register:
        """The register of ``field`` (in ``region`` for a per-pixel field), or ``bits`` planes of it from ``offset``."""
        name = f"{field.name}@{region}" if field.per_pixel else field.name
        register = self.registers.get(name) or self._aliases.get(name)
        if register is None:
            register = self._register(name, field, region)
            if field.per_pixel:
                self.pixel_fields_used.add(field.name)
        if offset == 0 and (bits is None or bits == field.bits):
            return register
        return register.view(offset, field.bits - offset if bits is None else bits)

    def _register(self, name: str, field: Field, region: int | None) -> Register:
        """Register a field; a field inside planes another field of this kernel already holds becomes a named view.

        That happens where one kernel reuses scratch planes for a later step (the coarse warp's gather chain lives in
        planes of ``tmp2``, which an earlier step of the same kernel used). ``reuses`` lists such pairs; the word
        identity with the deployed program, which the board ran bit-exactly, is what shows the lifetimes are apart.
        """
        start = field.plane(region)
        stop = start + field.bits
        for host in self.registers.values():
            if host.address < stop and start < host.stop:
                if host.address <= start and stop <= host.stop:
                    view = host.view(start - host.address, field.bits, name=name)
                    self._aliases[name] = view
                    self.reuses.append((name, host.name))
                    return view
                raise ValueError(f"{self.name}: field {name} partly overlaps {host.name}; register the wider one "
                                 "first or keep their planes apart")
        return self.reg(name, field.bits, signed=field.signed, address=start)

    def plane(self, field: Field, index: int, region: int | None = None) -> Register:
        """One plane of a field (a 1-bit register: a flag, a sign bit)."""
        return self.f(field, region, index, 1)

    # ── idioms ──────────────────────────────────────────────────────────────────────────────────────────────────
    def news_from(self, dst: Register, src: Register, dy: int, dx: int) -> "PyrKernel":
        """dst(p) = src(p + (dy, dx)) for a one-PE hop, zero-filled at the array edge."""
        self.news(dst, src, direction(dy, dx))
        return self

    @contextlib.contextmanager
    def where(self, flag: Register, *, inverted: bool = False) -> Iterator[None]:
        """Predicate the enclosed instructions on ``flag`` (or on its complement)."""
        self.predicate_from(flag)
        if inverted:
            self.invp()
        yield
        self.setp()

    def each_region(self):
        """One REPEAT over the nine regions: operands advance by 111 planes per iteration."""
        return self.repeat(REGIONS, destination_stride=REGION_PLANES, source_stride=REGION_PLANES)

    def place(self, dst: Register, src: Register, at: int = 0) -> "PyrKernel":
        """dst = src << at, zero-extended: MOVI of the low planes, MOV of src, MOVI of the planes above."""
        if at:
            self.movi(dst.view(0, at), 0)
        self.mov(dst.view(at, src.bits), src)
        top = at + src.bits
        if top < dst.bits:
            self.movi(dst.view(top, dst.bits - top), 0)
        return self

    def chain(self, dst: Register, src: Register, tmp: Register, dy: int, dx: int) -> "PyrKernel":
        """dst(p) = src(p + (dy, dx)) for a move of n = |dy| + |dx| PEs along one axis: n NEWS hops.

        A NEWS must not write its own source, so the hops alternate between ``dst`` and ``tmp``, chosen so that the
        last hop lands in ``dst`` (``pe_chain`` in the C++). n = 0 is a plain copy.
        """
        n = abs(dy) + abs(dx)
        assert dy == 0 or dx == 0, "one axis at a time"
        if n == 0:
            return self.mov(dst, src)
        step = (dy // n, dx // n)
        current = src
        for hop in range(n):
            target = tmp if (n - 1 - hop) % 2 else dst
            self.news_from(target, current, *step)
            current = target
        return self

    def pixel_from(self, dst: Register, field: Field, region: int, dy: int, dx: int) -> "PyrKernel":
        """dst = the value of ``field`` at the pixel (dy, dx) away from region ``region``'s pixel, |d| <= 3, one axis.

        Region r is pixel (r // 3, r % 3) of the PE's block. The pixel (dy, dx) away is in the same PE (a MOV from
        another region) or in the neighbouring PE (one NEWS hop), in region ((r // 3 + dy) mod 3, (r % 3 + dx) mod 3).
        Beyond the array edge NEWS reads zero: the frame's zero padding. (``vp::vshift_one`` in the C++.)
        """
        assert dy == 0 or dx == 0, "one axis at a time"
        by, bx = divmod(region, 3)
        ty, tx = by + dy, bx + dx
        hop = (1 if ty >= 3 else -1 if ty < 0 else 0, 1 if tx >= 3 else -1 if tx < 0 else 0)
        source = self.f(field, (ty % 3) * 3 + tx % 3)
        if hop == (0, 0):
            return self.mov(dst, source)
        return self.news_from(dst, source, *hop)

    def equals(self, flag: Register, code: Register, value: int) -> "PyrKernel":
        """flag[0] = (code == value) for a code of <= 4 bits; flag needs as many planes as code (scratch above 0).

        XOR with the value leaves all-zero planes exactly where they are equal; OR the planes together and invert.
        """
        self.mov(flag, code).xori(flag, value)
        for bit in range(1, code.bits):
            self.or_(flag.view(0, 1), flag.view(bit, 1))
        return self.xori(flag.view(0, 1), 1)

    def movi_wide(self, dst: Register, value: int) -> "PyrKernel":
        """dst = value for a constant wider than the 10-bit immediate: two MOVIs (planes 0..9, then the rest)."""
        low = min(dst.bits, 10)
        self.movi(dst.view(0, low), value & 1023)
        if dst.bits > 10:
            self.movi(dst.view(10, dst.bits - 10), value >> 10)
        return self

    def words(self) -> list[int]:
        """The kernel's RTL instruction words, as the deployed C++ encoder writes them.

        One field differs between the two encoders and nothing reads it: the C++ ``enc_xop`` writes the bits field
        of an XOP word as 1, like every other predicate-family word (SETP, MOVP), while ``sim.simulator_ir`` leaves it
        0. The RTL decodes XOP from the family and the ALU field only (``hardware/rtl/sequencer.sv``, ``is_xop``),
        so both words do the same; the field is set here so that the words are the deployed ones exactly.
        """
        return [w | XOP_BITS_FIELD if _is_xop(w) else w for w in self.build().rtl_words(V1)]


#: Bit 27: the bits field (value 1) of a predicate-family word.
XOP_BITS_FIELD = 1 << 27


def _is_xop(word: int) -> bool:
    return (word >> 24) & 7 == 4 and (word >> 20) & 0xF == 0b0011
