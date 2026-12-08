"""Run the readable command list in the Python functional simulator and compare it with the archive's test vectors.

This is the second, independent kind of evidence (the first is word identity with the deployed program). The
command list of ``program.one_output`` is executed as the I/O subsystem would execute it, with the functional
simulator (``cereals.FabricSimulator``) standing in for the array:

* the store is a byte array holding the resident image (``program.resident_image``) and the crop's three colour
  planes, as the host leaves them;
* FETCH.CHIP gathers a frame from the store, out[r][k] = store[base + r * row_stride + k * step], and queues it in
  the input frame slots (a fetch runs up to three frames ahead); a kernel that loads (LDG / LDG.TILE) consumes the
  oldest queued frame, as the hardware does at the end of the launch;
* LAUNCH loads the kernel's instructions and runs them on the persistent PE state;
* SPILL.CHIP writes the capture memory (60 x 60 bytes) back to the store; UNLOAD.DRAM returns it to the host.

Watermarks, the order in which spills drain and every other timing effect are absent here: the functional
simulator checks *values*. After chosen launches the PE memory is read (``observe``) and compared with the archive's
intermediates (``tv.x0``, ``tv.passK.*``), token by token, and at the end the latent with ``tv.latent_pP``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from cereals import FabricConfig, FabricSimulator
from cereals.program import Kernel
from sim.simulator_ir import InstructionKind, Type2Op

import program as prog
import tokeniser
from layout import FIELD, PATCH, PATCHES, SIDE
from model import TOKENS

#: An observation: read field ``name`` (slots) after the launch at command index i, compare with ``tv.<key>``.
Observer = Callable[[int, prog.Launch, "Runner"], None]


class LaneModel:
    """The MAC lanes with the RTL's semantics (``hardware/rtl/patch_2b.sv``, as the C++ host simulator models it).

    The functional simulator's own Type-2 model is an exploration model (one value per PE, no packed words), so the
    deployed Type-2 words are executed by this small model instead, on the simulator's PE memory:
    a packed word at plane a = bits of PEs 8 l .. 8 l + 7 of each patch for lane l (PEs 32..35 are cleared when a
    word is written); IMPORT: word m, lane l = the int8 of PE 4 m + l of the slot; EXPORT the reverse (whole planes,
    predicate ignored); IMPORT.REPL.SEL: all 9 words, all lanes = the selected PE's int8, then the selection
    advances; START: acc = 32; MAC: acc = wrap24(acc + a b); SCALE_CLIP: word = clip8(acc >> 6).
    """

    def __init__(self, backend) -> None:
        self.backend = backend
        self.acc = np.zeros((PATCHES * PATCHES, 4), np.int64)

    # PE memory views: plane (60 x 60) <-> per patch (100 x 36), PE p = 6 r + c of the patch
    @staticmethod
    def _patches(plane: np.ndarray) -> np.ndarray:
        return plane.reshape(PATCHES, PATCH, PATCHES, PATCH).transpose(0, 2, 1, 3).reshape(PATCHES * PATCHES, 36)

    @staticmethod
    def _plane(per_patch: np.ndarray) -> np.ndarray:
        return per_patch.reshape(PATCHES, PATCHES, PATCH, PATCH).transpose(0, 2, 1, 3).reshape(SIDE, SIDE)

    def read_word(self, address: int) -> np.ndarray:
        bits = self._patches(self.backend.mem[address & 1023])[:, :32].reshape(-1, 4, 8).astype(np.int64)
        v = (bits << np.arange(8)).sum(-1)
        return np.where(v >= 128, v - 256, v)

    def write_word(self, address: int, lanes: np.ndarray) -> None:
        bits = ((lanes.astype(np.int64)[..., None] & 0xFF) >> np.arange(8)) & 1
        per_patch = np.zeros((PATCHES * PATCHES, 36), np.uint8)
        per_patch[:, :32] = bits.reshape(-1, 32)
        self.backend.mem[address & 1023] = self._plane(per_patch)

    def read_slot(self, address: int) -> np.ndarray:
        v = sum(self._patches(self.backend.mem[(address + b) & 1023]).astype(np.int64) << b for b in range(8))
        return np.where(v >= 128, v - 256, v)

    def execute(self, ins) -> list:
        op = ins.op
        if op == Type2Op.START:
            self.acc[:] = 32
        elif op == Type2Op.MAC:
            total = self.acc + self.read_word(ins.rs1) * self.read_word(ins.rs2)
            self.acc = ((total + (1 << 23)) % (1 << 24)) - (1 << 23)
        elif op == Type2Op.SCALE_CLIP:
            self.write_word(ins.rd, np.clip(self.acc >> 6, -128, 127))
        elif op == Type2Op.IMPORT_T1:
            slot_values = self.read_slot(ins.rs1)
            for m in range(9):
                self.write_word(ins.rd + m, slot_values[:, 4 * m:4 * m + 4])
        elif op == Type2Op.IMPORT_REPL_SEL:
            selected = self.backend.broadcast_pe_index
            value = self.read_slot(ins.rs1)[:, selected]
            for m in range(9):
                self.write_word(ins.rd + m, np.repeat(value[:, None], 4, axis=1))
            self.backend.broadcast_pe_index = 0 if selected >= 35 else selected + 1
        elif op == Type2Op.EXPORT_T1:
            channels = np.concatenate([self.read_word(ins.rs1 + m) for m in range(9)], axis=1)   # PE 4 m + l
            for b in range(8):
                self.backend.mem[(ins.rd + b) & 1023] = self._plane(((channels & 0xFF) >> b & 1).astype(np.uint8))
        else:
            raise NotImplementedError(f"Type-2 {op} is not used by fViT")
        return []


@dataclass
class Runner:
    """Executes a command list on the functional simulator."""

    store: bytearray
    patch_of: list[int]
    fabric: FabricSimulator = field(default_factory=lambda: FabricSimulator(FabricConfig.cereals_v1(),
                                                                            trace=False))
    frames: deque = field(default_factory=deque)
    received: list[np.ndarray] = field(default_factory=list)
    lanes: LaneModel | None = None

    def __post_init__(self) -> None:
        self.lanes = LaneModel(self.fabric.backend)
        self.fabric.backend.execute_type2 = self.lanes.execute      # the RTL semantics, not the exploration model

    def fetch(self, c: prog.Fetch) -> None:
        rows = c.rows or SIDE
        r = np.arange(rows)[:, None]
        k = np.arange(SIDE)[None, :]
        flat = np.frombuffer(bytes(self.store), np.uint8)
        self.frames.append(flat[c.base + r * c.row_stride + k * c.step].copy())

    def launch(self, c: prog.Launch) -> None:
        kernel = c.source
        self.fabric.load(kernel)
        if any(ins.kind in (InstructionKind.LDG, InstructionKind.LDG_TILE) for ins in kernel.program.instructions):
            self.fabric.load_input(self.frames.popleft())
        self.fabric.backend.execute(start=0, end=len(kernel.program))

    def capture(self) -> np.ndarray:
        return self.fabric.read_output().astype(np.uint8)

    def read_slots(self, name: str, n_slots: int, first_slot: int = 0) -> np.ndarray:
        """The int8 channels of ``n_slots`` slots of a field, per token: shape (100, 36 * n_slots)."""
        f = FIELD[name]
        out = np.zeros((TOKENS, 36 * n_slots), np.int8)
        for s in range(n_slots):
            plane = self.fabric.backend.read_memory(f.start + 8 * (first_slot + s), 8, signed=True)
            for t in range(TOKENS):
                py, px = divmod(self.patch_of[t], PATCHES)
                out[t, 36 * s:36 * s + 36] = plane[py * PATCH:(py + 1) * PATCH, px * PATCH:(px + 1) * PATCH].ravel()
        return out

    def run(self, commands: list, observe: Observer | None = None) -> None:
        for i, c in enumerate(commands):
            if isinstance(c, prog.Fetch):
                self.fetch(c)
            elif isinstance(c, prog.Launch):
                self.launch(c)
                if observe:
                    observe(i, c, self)
            elif isinstance(c, prog.Spill):
                data = self.capture().tobytes()
                self.store[c.address:c.address + len(data)] = data
            elif isinstance(c, prog.Unload):
                self.received.append(self.capture())


def store_with_crop(archive: dict, n_passes: int, crop: np.ndarray) -> tuple[bytearray, prog.StoreMap]:
    """The store after the set-up and the host's per-output step: resident image, then the 3 colour planes."""
    constants = prog.model_constants(archive, n_passes)
    store_map = prog.store_map(constants, prog.layers(), n_passes)
    store = bytearray(prog.STORE_BYTES)
    image = prog.resident_image(archive, n_passes)
    store[:len(image)] = image
    for c in range(3):
        at = store_map.crop + c * prog.CROP_PLANE
        store[at:at + prog.CROP_PLANE] = np.ascontiguousarray(crop[:, :, c]).tobytes()
    return store, store_map


def setup_commands(store_map: prog.StoreMap) -> list:
    """The set-up list (untimed, once, not in the trace): the per-token constant, c64 and the duplication masks,
    the tokeniser's masks (``setup_constants`` of the deployed program)."""
    import frames
    commands: list = []
    for s, address in enumerate(store_map.frames["extra"]):
        commands += [prog.Fetch(address), _launch(frames.load_frame("extra", s))]
    commands += [prog.Fetch(store_map.frames["c64+masks"][0], rows=6), _launch(_c64_kernel())]
    for k, address in enumerate(store_map.frames["tokeniser masks"]):
        commands += [prog.Fetch(address), _launch(_mask_kernel(k))]
    return commands


def setup_constants(runner: Runner, store_map: prog.StoreMap) -> None:
    runner.run(setup_commands(store_map))


def _launch(kernel: Kernel) -> prog.Launch:
    return prog.Launch("setup", 0, kernel.name, tuple(kernel.rtl_words(FabricConfig.cereals_v1())), kernel)


def _c64_kernel() -> Kernel:
    """c64 (word 0 of the tile) and the 4 duplication masks (words 1..4), as the deployed set-up kernel."""
    import isa
    from layout import bind, builder
    b = builder("c64_ldg")
    b.setp()
    isa.load_tile_run(b, bind(b, "c64"), band=0, first_bit=0)
    isa.load_tile_run(b, bind(b, "dup_masks"), band=0, first_bit=1)
    return b.build()


def _mask_kernel(k: int) -> Kernel:
    """The tokeniser's mask frame k (planes 980, 992, 1000, 1008 + 0..7)."""
    from layout import builder
    first = sorted({a - (a - (992 if a >= 992 else 980)) % 8 for a in _mask_planes()})[k]
    b = builder(f"masks_ldg[{k}]")
    b.setp()
    b.load_u8(b.reg("masks", 8, address=first))
    return b.build()


def _mask_planes() -> list[int]:
    kernel, masks = tokeniser.build_tokeniser()
    return [kernel.registers[n].address for n in masks]



# ── the comparison with the archive's test vectors ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Check:
    stage: str
    pass_no: int
    reference: str           # the archive tensor, tv.<reference>
    values: int
    mismatches: int


def _qkv_positions(which: str) -> list[tuple[int, int]]:
    """(position in the exported slots, archive channel) of q, k or v after post (the permuted qkv rows)."""
    import attention
    rows = attention.qkv_rows()
    first = {"q": attention.Q_FIRST, "k": attention.K_FIRST, "v": attention.V_FIRST}[which]
    offset = {"q": 0, "k": 72, "v": 144}[which]
    return [(pos, rows[4 * (first + pos // 4) + pos % 4] - offset) for pos in range(4 * attention.GROUPS_EACH)]


def check_output(archive: dict, n_passes: int, crop_index: int) -> tuple[list[Check], np.ndarray]:
    """Run one output of crop ``crop_index`` and compare every stage with the archive; returns the checks and the
    latent (100 x 16 int8) read back from the UNLOAD.DRAM frame."""
    import attention
    commands, _ = prog.one_output(archive, n_passes)
    store, store_map = store_with_crop(archive, n_passes, archive["tv.input_u8"][crop_index])
    patch_of = tokeniser.patch_of_token(tokeniser.layout_a())
    runner = Runner(store, patch_of)
    setup_constants(runner, store_map)
    checks: list[Check] = []

    def compare(stage: str, p: int, key: str, got: np.ndarray, want: np.ndarray) -> None:
        checks.append(Check(stage, p, key, int(want.size), int((got != want).sum())))

    def tv(key: str) -> np.ndarray:
        return archive["tv." + key][crop_index]

    def observe(_: int, c: prog.Launch, r: Runner) -> None:
        pn = f"pass{c.pass_no}."
        if c.kernel == "tokenise":
            compare("tokenise", 0, "pictures", r.read_slots("pictures", 3)[:, :108], tv("pictures"))
        elif c.kernel == "embed_post":
            compare("embed", 0, "x0", r.read_slots("x0", 2), tv("x0"))
        elif c.kernel == "inject" or (c.stage == "norm1" and c.kernel.startswith("load_norm") and c.pass_no == 1):
            compare("inject", c.pass_no, pn + "stream_in", r.read_slots("x", 2), tv(pn + "stream_in"))
        elif c.kernel.startswith("norm["):
            which = "norm1" if c.stage == "norm1" else "norm2"
            compare(which, c.pass_no, pn + which, r.read_slots("t1", 2), tv(pn + which))
        elif c.kernel.startswith("post_qv"):
            for which, start in (("q", 0), ("k", 3), ("v", 6)):
                got = r.read_slots("qkv_slots", 2, first_slot=start)
                pairs = _qkv_positions(which)
                compare("qkv_post", c.pass_no, pn + which, got[:, [p for p, _ in pairs]],
                        tv(pn + which)[:, [ch for _, ch in pairs]])
        elif c.kernel.startswith("scores[row 9") or c.kernel.startswith("relu["):
            key = "scores" if c.kernel.startswith("scores") else "attn"
            token_in = np.argsort(patch_of)                     # token held by patch p
            ref = tv(pn + key)                                     # (head, query token, key token)
            got, want = [], []
            for quad in range(2):
                for j in range(TOKENS):                            # the key in patch j
                    lanes = r.lanes.read_word(FIELD["p_words"].start + 100 * quad + j)    # (patch, lane)
                    for lane in range(4 if quad == 0 else 2):      # lanes 2, 3 of quad 1 are copies of 0, 1
                        got.append(lanes[:, lane])
                        want.append(ref[attention.head_of(quad, lane), token_in, token_in[j]])
            compare("attn." + key, c.pass_no, pn + key, np.concatenate(got), np.concatenate(want))
        elif c.kernel == "apply":
            order = attention.apply_order()
            compare("apply", c.pass_no, pn + "apply", r.read_slots("t1", 2), tv(pn + "apply")[:, list(order)])
        elif c.kernel.startswith("residual"):
            layer, stream = ("attn_out", "stream_mid") if c.stage == "proj" else ("mlp_out", "stream_out")
            compare(c.stage, c.pass_no, pn + layer, r.read_slots("t1", 2), tv(pn + layer))
            compare(c.stage, c.pass_no, pn + stream, r.read_slots("x", 2), tv(pn + stream))
        elif c.kernel.startswith("ff1_post"):
            compare("ff1", c.pass_no, pn + "hidden", r.read_slots("hidden", 4), tv(pn + "hidden"))

    runner.run(commands, observe)
    frame = runner.received[-1].astype(np.uint8).view(np.int8)
    latent = np.zeros((TOKENS, 16), np.int8)
    for t in range(TOKENS):
        py, px = divmod(patch_of[t], PATCHES)
        latent[t] = frame[py * PATCH:(py + 1) * PATCH, px * PATCH:(px + 1) * PATCH].ravel()[:16]
    compare("latent", 0, f"latent_p{n_passes}", latent, tv(f"latent_p{n_passes}"))
    return checks, latent
