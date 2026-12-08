"""What the two readable CNN programs share: memory fields, kernel drafting, image shifts, narrow adds, requantising,
running on the Python functional simulator, and the measured program they are checked against.

Both networks run on the 60 x 60 Cereals v1 array with one instruction stream for all 3,600 PEs. A value of ``b``
bits lives in ``b`` consecutive bit planes of every PE's memory (least-significant bit first); an instruction such as
``add(acc, x)`` adds the ``b``-bit numbers of all PEs at once, one bit plane per cycle. Every PE has a one-bit
*predicate*: an instruction writes only where it is 1, which is how the program says "only in this region" or "only
where this pixel is set".

The vocabulary of this module, used by ``mnist/`` and ``retine/``:

``Field``          one named value in PE memory (first plane, number of planes, kind); the networks' ``layout.py``
                   files hold every field, and only they hold plane numbers.
``KernelDraft``    a ``cereals.KernelBuilder`` for one launch, plus named *parts* (``with draft.part("pool"):``), so
                   the report can say how many cycles each layer takes inside a launch.
``shift_image``    move an image by (dy, dx) PEs with nearest-neighbour (NEWS) moves, zero filled at the array edge.
``add_narrow``     ``dst (+|-)= src`` where ``src`` has fewer planes than ``dst``, using the XOP prefix.
``requantise``     ``dst = clip(acc >> n, 0, 2^bits - 1)``: ReLU and rescaling in one, from predicates.
``Launch``         one kernel launch of an output (CMD_EXECUTE to READY) and the host step around it.
``run``            execute launches on the hardware repository's Python functional simulator.
``deployed_run``   the measured program, launch by launch, as a ``readable.trace.DeployedRun``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence

import cereals
import cereals.timing as timing
import numpy as np
from cereals import FabricConfig, Kernel, KernelBuilder
from cereals.program import Register
from readable import cost, trace
from sim.golden_module import NEWS_DIR, ALUOps

#: The deployed image: 60 x 60 PEs in 10 x 10 patches of 6 x 6, 1,024 planes per PE.
V1: FabricConfig = FabricConfig.cereals_v1()
SIDE: int = V1.grid_side                 # 60
PATCH: int = V1.patch_size               # 6

#: Where the measured programs' words are frozen (see ``deployed/export_deployed.py``).
DEPLOYED_DIR = Path(__file__).resolve().parent / "deployed"

#: The repository root, and the benchmarks checkout that holds the measured programs, their weights, the integer
#: reference (``chip_head_to_head/nets.py``) and the board results. Override with ``CEREALS_BENCHMARKS``.
REPO = Path(__file__).resolve().parents[3]
BENCHMARKS = Path(os.environ.get("CEREALS_BENCHMARKS", REPO / "preprint" / "cereals-benchmarks"))
EXPERIMENTS = BENCHMARKS / "experiments"


#: The part of a launch's cycles that belongs to no layer: its first SETP, the launch edge and the completion fence.
LAUNCH_PART = "launch: SETP, start, fence"


# ── memory fields ──────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Field:
    """One named value in every PE's memory: planes ``start .. start + bits - 1``.

    ``kind`` is one of ``readable.figures.FIELD_KINDS``: ``constant`` (weights, masks and zero planes written once
    before the first digit), ``input`` (written by LDG from the input frame), ``output`` (read out by STG) or
    ``transient`` (scratch inside one output). ``row`` groups fields on one line of the plane-map figure.
    """

    name: str
    start: int
    bits: int
    kind: str
    meaning: str
    signed: bool = False
    row: str | None = None

    @property
    def stop(self) -> int:
        return self.start + self.bits


def pack(specs: Sequence[tuple[str, int, str, str]], start: int = 0, *, row: str | None = None) -> list[Field]:
    """Place fields one after another from plane ``start``: ``specs`` = [(name, bits, kind, meaning), ...]."""
    fields, at = [], start
    for name, bits, kind, meaning in specs:
        fields.append(Field(name, at, bits, kind, meaning, row=row))
        at += bits
    return fields


def check_disjoint(fields: Sequence[Field], what: str) -> None:
    """Fail if two of ``fields`` share a plane (used for every set of fields that are alive together)."""
    owner: dict[int, str] = {}
    for f in fields:
        for p in range(f.start, f.stop):
            if p in owner:
                raise ValueError(f"{what}: {f.name} and {owner[p]} both use plane {p}")
            owner[p] = f.name
    if owner and max(owner) >= V1.scratch_bits:
        raise ValueError(f"{what}: plane {max(owner)} is beyond the {V1.scratch_bits} planes of a PE")


# ── drafting one kernel ────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class KernelDraft:
    """A ``KernelBuilder`` for one launch, its named registers, and the parts (layers) of its instruction stream.

    ``reg("name")`` returns the register of a layout field (allocated at the field's planes the first time it is
    used); ``part("pool")`` tags the instructions emitted inside the ``with`` block, for the cycle tables.
    Every launch begins with SETP (predicate all ones), so no predicate state crosses a launch boundary.
    """

    name: str
    fields: Mapping[str, Field]
    builder: KernelBuilder = field(init=False)
    spans: list[tuple[int, int, str]] = field(default_factory=list)
    _regs: dict[str, Register] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Plane 999 is the production uploader's hazard-gap plane: reserved, never used (the KernelBuilder default).
        self.builder = KernelBuilder(self.name)
        with self.part(LAUNCH_PART):
            self.builder.setp()

    def reg(self, name: str) -> Register:
        if name not in self._regs:
            f = self.fields[name]
            self._regs[name] = self.builder.reg(name, f.bits, signed=f.signed, address=f.start)
        return self._regs[name]

    @contextlib.contextmanager
    def part(self, name: str) -> Iterator[None]:
        start = len(self.builder.program)
        yield
        self.spans.append((start, len(self.builder.program), name))

    def part_of_pc(self) -> list[str]:
        tags = ["?"] * len(self.builder.program)
        for start, stop, name in self.spans:
            for pc in range(start, stop):
                tags[pc] = name
        return tags


@dataclass(frozen=True)
class Launch:
    """One launch of one output, and what the host does around it.

    ``frame``: the host fetches an input frame into the array's input buffer before this launch (its LDGs read it).
    ``unload``: after this launch the host unloads the output window that its STGs captured.
    """

    stage: str
    name: str
    kernel: Kernel
    parts: tuple[str, ...]            # the part (layer) of every instruction, by pc
    frame: bool = False
    unload: bool = False

    @property
    def words(self) -> list[int]:
        return self.kernel.rtl_words(V1)


def finish(draft: KernelDraft, stage: str, *, frame: bool = False, unload: bool = False) -> Launch:
    kernel = draft.builder.build()
    kernel.validate(V1)
    return Launch(stage, draft.name, kernel, tuple(draft.part_of_pc()), frame, unload)


# ── instructions the two networks use everywhere ───────────────────────────────────────────────────────────────────
def view(reg: Register, offset: int, bits: int) -> Register:
    """Planes ``offset .. offset + bits - 1`` of a register (``acc[n:n+bits]``)."""
    return reg.view(offset, bits)


def add_narrow(b: KernelBuilder, dst: Register, src: Register, *, into: Register | None = None,
               subtract: bool = False, signed: bool = False) -> None:
    """``target = dst (+|-) extend(src)`` at the width of ``dst``; ``target`` is ``into`` if given, else ``dst``.

    ``src`` may have fewer planes than ``dst``: the one-cycle XOP prefix tells the next instruction to read the
    source's planes beyond ``src.bits`` as zero (or, with ``signed``, as copies of its sign plane), and, with
    ``into``, to write the result to a third register (three-address form). The two words are XOP then ADD/SUB.

    The helper always emits the prefix, as the measured programs' ``xadd`` does (``KernelBuilder.op_ext`` would omit
    it for a source as wide as ``dst``; in these two programs every prefix narrows a source or names ``into``, so
    the two agree here). The ADD/SUB word is built with
    ``builder.program.type1`` because its source field names only the first plane of a source narrower than the
    destination, which ``KernelBuilder.add`` (equal widths) cannot express.
    """
    b.xop(into=into, width=src.bits, sign_extend=signed)
    b.program.type1(ALUOps.SUB if subtract else ALUOps.ADD, dst.address, src.address, dst.bits)


def mov_narrow(b: KernelBuilder, dst: Register, src: Register) -> None:
    """``dst = extend(src)``: a copy whose source has fewer planes than ``dst`` (XOP prefix, then MOV)."""
    b.xop(width=src.bits)
    b.program.mov(dst.address, src.address, dst.bits)


def broadcast_slot(b: KernelBuilder, dst: Register, slot: int) -> None:
    """``dst = data_buffer[slot]`` in every PE where the predicate is set (BCAST.PE, ``dst.bits + 1`` cycles).

    Written with ``builder.program.broadcast`` because ``KernelBuilder.broadcast`` puts a new constant into the data
    buffer, whereas here the slot already holds a value that an earlier REDUCE.SUM wrote.
    """
    b.program.broadcast(dst.address, slot, dst.bits)


def select_pe(b: KernelBuilder, index: int) -> None:
    """Predicate = 1 only in PE ``index`` = 6 r + c of every patch, i.e. PE (r, c) of the array for r, c < 6.

    PI.AND with a row mask and a column mask (one bit each) selects one PE per patch; the programs use it to send
    logit ``index`` (from the data buffer) to PE (index // 6, index % 6), where the host reads it.
    """
    b.predicate_immediate(ALUOps.AND, 1 << (index // PATCH), 1 << (index % PATCH))


def shift_image(b: KernelBuilder, dst: Register, src: Register, tmp: Register, dy: int, dx: int) -> None:
    """``dst = shift(src, dy, dx)``: ``dst[r, c] = src[r - dy, c - dx]`` (dy > 0 moves the image down, dx > 0 right),
    zero where the source is outside the array. ``src`` is unchanged unless it is ``dst`` or ``tmp``.

    One NEWS instruction moves an image by one PE (``b`` cycles; ``b + 2`` to the west). A NEWS cannot write its own
    source, so a move of several PEs alternates between ``dst`` and ``tmp``; the first hop is put in whichever of the
    two makes the last hop land in ``dst`` (a final MOV only if that is impossible). Rows move first, then columns.
    """
    steps = [NEWS_DIR.SOUTH if dy > 0 else NEWS_DIR.NORTH] * abs(dy)
    steps += [NEWS_DIR.EAST if dx > 0 else NEWS_DIR.WEST] * abs(dx)
    if not steps:
        if dst.address != src.address:
            b.mov(dst, src)
        return
    buffers = [dst, tmp] if len(steps) % 2 == 1 else [tmp, dst]
    current = src
    for i, direction in enumerate(steps):
        target = buffers[i % 2]
        if target.address == current.address:
            target = buffers[(i + 1) % 2]
        b.news(target, current, direction)
        current = target
    if current.address != dst.address:
        b.mov(dst, current)


def requantise(b: KernelBuilder, dst: Register, acc: Register, shift: int) -> None:
    """``dst = clip(acc >> shift, 0, 2^dst.bits - 1)``: rescale, ReLU and saturate a signed accumulator.

    1. copy planes ``shift .. shift + bits - 1`` of ``acc`` (a right shift costs nothing: it is a plane offset);
    2. where any plane between those and the sign plane is set, the value is too large: write the maximum;
    3. where the sign plane is set, the value is negative: write 0 (this overrides step 2).
    """
    bits, top = dst.bits, acc.bits - 1
    assert acc.bits >= shift + bits + 1, "requantise needs shift + bits planes and a sign"
    b.setp()
    b.mov(dst, view(acc, shift, bits))
    overflow = list(range(shift + bits, top))
    if overflow:
        b.predicate_from(acc, overflow[0])
        for plane in overflow[1:]:
            b.or_predicate(acc, plane)
        b.movi(dst, (1 << bits) - 1)
    b.predicate_from(acc, top)
    b.movi(dst, 0)
    b.setp()


# ── host side: frames, resident planes, the functional simulator ───────────────────────────────────────────────────
def value_planes(values: np.ndarray, bits: int) -> np.ndarray:
    """(bits, 60, 60) planes of a (60, 60) integer map, two's complement, least-significant plane first."""
    v = np.asarray(values, dtype=np.int64)
    return np.stack([((v >> k) & 1).astype(np.uint8) for k in range(bits)])


def new_fabric(resident: Mapping[int, np.ndarray]) -> "cereals.FabricSimulator":
    """A fresh simulated array (all planes zero) with the resident planes written in, as the host does at start-up."""
    fabric = cereals.FabricSimulator(V1, trace=False)
    for plane, values in resident.items():
        fabric.backend.mem[plane] = np.asarray(values, dtype=np.uint8)
    return fabric


def run(launches: Sequence[Launch], fabric: "cereals.FabricSimulator", frame: np.ndarray,
        after: Callable[[Launch], None] | None = None) -> None:
    """Execute one output's launches in order; ``frame`` is fetched into the input buffer before the launch that
    reads it (the FETCH.CHIP of the board's command list). ``after(launch)`` is called after each launch, to read
    values that a later launch overwrites. Nothing is reset between outputs, as on the board."""
    backend = fabric.backend
    for launch in launches:
        if launch.frame:
            backend.load_input(frame)
        backend.load_program(launch.kernel.program)
        backend.execute(0, len(launch.kernel.program))
        if after is not None:
            after(launch)


def read(fabric: "cereals.FabricSimulator", reg: Field | Register, *, signed: bool = False) -> np.ndarray:
    """The (60, 60) integers held in a field's planes."""
    start = reg.start if isinstance(reg, Field) else reg.address
    mem = fabric.backend.mem
    v = np.zeros((SIDE, SIDE), dtype=np.int64)
    for k in range(reg.bits):
        v |= mem[start + k].astype(np.int64) << k
    if signed:
        v = np.where(v >= 1 << (reg.bits - 1), v - (1 << reg.bits), v)
    return v


def logits_at_pe(values: np.ndarray, count: int = 10) -> np.ndarray:
    """Logit k sits at PE (k // 6, k % 6) (see ``select_pe``)."""
    return values[0:PATCH, 0:PATCH].reshape(PATCH * PATCH)[:count]


@dataclass
class FunctionalCheck:
    """The result of running digits through a readable program and comparing with the integer reference."""

    net: str
    digits: int
    values_checked: Counter = field(default_factory=Counter)      # per probe
    mismatched_digits: Counter = field(default_factory=Counter)   # per probe
    correct: int = 0                                              # argmax of the logits equals the label

    @property
    def ok(self) -> bool:
        return self.digits > 0 and not sum(self.mismatched_digits.values())


def functional_check(program, net: str, digits: int, first: int = 0) -> FunctionalCheck:
    """Run MNIST test digits ``first .. first + digits - 1`` one after another on one simulated array (as the board
    does: no reset between digits) and compare every probe of ``program.probes()`` with chip_head_to_head's
    independent NumPy integer reference (``nets.py``), bit for bit."""
    nets, data = benchmarks_module("nets"), benchmarks_module("data")
    images, labels = data.load("test")
    x = nets.preprocess(net, images[first:first + digits])
    reference = nets.FORWARD[net](x, weights(net))
    probes = program.probes()
    result = FunctionalCheck(net, len(x))
    fabric = new_fabric(program.resident)
    for n in range(len(x)):
        got: dict[str, np.ndarray] = {}

        def after(launch: Launch) -> None:
            for name, reader in probes.get(launch.name, []):
                got[name] = reader(fabric)

        run(program.launches, fabric, program.input_frame(x[n]), after)
        for name, value in got.items():
            result.values_checked[name] += value.size
            if not np.array_equal(value, reference[name][n]):
                result.mismatched_digits[name] += 1
        result.correct += int(np.argmax(got["logits"]) == labels[first + n])
    return result


# ── cycles of each part of a launch ────────────────────────────────────────────────────────────────────────────────
def part_cycles(launch: Launch) -> Counter[str]:
    """Modelled command cycles of one launch, split by part (layer); the launch's start and completion fence are the
    part ``launch``. Each instruction is charged its issue cycles and the waits before it, as ``readable.cost``
    does, so the parts add up to the command cycles."""
    words = launch.words
    with cost.v1_corner_turn():
        report = timing.model_words(words, V1, transform_driver=False)
    out: Counter[str] = Counter()
    for step in report.steps:
        tag = launch.parts[step.source_pc] if step.source_pc is not None else LAUNCH_PART
        out[tag] += step.issue_cycles + step.wait_cycles
    out[LAUNCH_PART] += report.command_cycles - sum(out.values())
    assert report.command_cycles == cost.kernel_cost(words).command_cycles
    return out


# ── the benchmarks checkout (read only) ───────────────────────────────────────────────────────────────────────────
def weights(net: str) -> dict[str, np.ndarray]:
    """The integer weights the measured program was built from: ``chip_head_to_head/weights/<net>.npz``."""
    with np.load(EXPERIMENTS / "chip_head_to_head" / "weights" / f"{net}.npz") as z:
        return {k: z[k] for k in z.files}


def benchmarks_module(name: str):
    """Import ``chip_head_to_head.<name>`` (``nets``: the integer reference; ``data``: MNIST and preprocessing)
    from the benchmarks checkout, without writing byte code into it. MNIST is read from ``CHH_MNIST_DIR``, by
    default this repository's ``build/data/MNIST/raw`` when it exists."""
    import importlib

    sys.dont_write_bytecode = True
    os.environ.setdefault("CEREALS_HW", str(REPO))
    local_mnist = REPO / "build" / "data" / "MNIST" / "raw"
    if local_mnist.exists():
        os.environ.setdefault("CHH_MNIST_DIR", str(local_mnist))
    if str(EXPERIMENTS) not in sys.path:
        sys.path.append(str(EXPERIMENTS))
    return importlib.import_module(f"chip_head_to_head.{name}")


def resident_bin_sha256(resident: Mapping[int, np.ndarray]) -> str:
    """SHA-256 of the resident planes as the board bundle's ``resident.bin`` packs them: runs of up to 8
    consecutive planes in one 60 x 60 byte frame, bit k of byte (r, c) = plane ``base + k`` at PE (r, c)."""
    planes = sorted(resident)
    frames, i = [], 0
    while i < len(planes):
        base, n = planes[i], 1
        while n < 8 and i + n < len(planes) and planes[i + n] == base + n:
            n += 1
        frame = np.zeros((SIDE, SIDE), dtype=np.uint8)
        for k in range(n):
            frame |= (np.asarray(resident[base + k], dtype=np.uint8) & 1) << k
        frames.append(frame)
        i += n
    return hashlib.sha256(np.stack(frames).tobytes()).hexdigest()


# ── the measured program ───────────────────────────────────────────────────────────────────────────────────────────
def words_sha256(words: Sequence[int]) -> str:
    """SHA-256 of words as little-endian uint32 (how ``program.bin`` and ``rtl_launches.csv`` hash them)."""
    return hashlib.sha256(b"".join(int(w).to_bytes(4, "little") for w in words)).hexdigest()


def load_deployed(net: str) -> dict:
    """The frozen record of the measured program (``deployed/<net>.json``)."""
    return json.loads((DEPLOYED_DIR / f"{net}.json").read_text())


def deployed_run(net: str) -> trace.DeployedRun:
    """The measured program as a ``DeployedRun``: one program per launch (keyed by its SHA-256), in launch order."""
    record = load_deployed(net)
    programs, launches = {}, []
    for i, launch in enumerate(record["launches"]):
        words = tuple(int(w, 16) for w in launch["words"])
        programs[launch["sha256"]] = words
        launches.append(trace.Launch(i, i, launch["sha256"]))
    header = f"{record['source']} | program.bin SHA-256 {record['program_sha256']}"
    return trace.DeployedRun(net, header, programs, launches)
