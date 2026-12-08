"""One output of fViT (a 120 x 120 crop -> the 100 x 16 latent): the command list, launch by launch.

The array never talks to the host inside an output. The host (an Arm A53 of the KV260) only

1. splits the crop into three colour planes and copies each into the on-chip store (three LOAD.DRAM transfers;
   the list starts after the first, and each fetch of a colour waits for its plane by a watermark);
2. starts one recorded *command list* that already sits in the store, and
3. waits for the latent (one UNLOAD.DRAM of 3,600 bytes, of which 1,600 are the latent) and unpacks it.

Everything else is the command list, executed by the I/O subsystem's sequencer: FETCH.CHIP (store -> an input frame
slot), LAUNCH (run a kernel already in instruction memory), SPILL.CHIP (the capture memory -> the store) and
UNLOAD.DRAM (the capture memory -> host memory), then END. Its order is that of the deployed program's ``encode()``
(``fvit_iob.cpp``, record mode, x2 with the FVIT_TOK=2 tokeniser):

  tokenise   15 frames (4 phases + the fovea, per colour) and the tokeniser kernel
  embed      3 packers, the embedding layer (108 -> 72), x0 = embedding + extra
  pass 1..P  [inject] norm1, qkv (+ K parked), q / v, scores, ReLU, P.V, apply, proj, residual, norm2, ff1, ff2,
             residual
  latent     the latent layer (72 -> 16) and its read-back

``one_output(archive, n_passes)`` returns that list as plain data (``Fetch``, ``Launch``, ``Spill``, ``Unload``,
``End``). The store addresses come from the resident image the host builds once (``StoreMap``), in the deployed
program's order. A list *builder* (``ListBuilder``) adds the deployed program's only ordering rule that is not
plain sequence: a SPILL.CHIP may be deferred until n FETCH.CHIPs later, so that the fetches dispatched before it
keep the array busy while it drains (a fetch after a spill waits for it); it is flushed before the next kernel that
itself captures (STG) and at the end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import Callable

import numpy as np

from cereals.program import Kernel
from readable import cost, paths

import attention
import bitserial
import dense
import frames as io_frames
import tokeniser
from dense import D72, D144, EMBED_STREAM, DenseLayer
from layout import FRAME_BYTES, PATCH, PATCHES, SIDE, TILE_BYTES, WORDS_PER_TILE
from model import D, HIDDEN, LATENT, TOKENS, ModelConstants, PassConstants, model_constants

STORE_BYTES = 512 * 1024
CROP_PLANE = 120 * 120              # one colour plane of the crop in the store


# ── commands (plain data) ─────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Fetch:
    """FETCH.CHIP: out[r][k] = store[base + r * row_stride + k * step] into the next free input frame slot.

    ``rows`` 6 is a tile frame (6 x 60 bytes, for LDG.TILE), 0 a full 60 x 60 frame; ``need``: wait until the
    LOAD.DRAM has written the store up to this address (0: resident data, no wait)."""

    base: int
    row_stride: int = 60
    step: int = 1
    rows: int = 0
    need: int = 0
    what: str = ""


@dataclass(frozen=True)
class Launch:
    stage: str
    pass_no: int                 # 0 outside the passes
    kernel: str
    words: tuple[int, ...]
    source: Kernel | None = field(default=None, compare=False, repr=False)   # the KernelBuilder kernel


@dataclass(frozen=True)
class Spill:
    """SPILL.CHIP: the whole capture memory (60 x 60 bytes) into the store at ``address``."""

    address: int
    what: str = ""


@dataclass(frozen=True)
class Unload:
    """UNLOAD.DRAM: the capture memory to the output stream (``last`` marks the end of the output)."""

    last: bool = False


@dataclass(frozen=True)
class End:
    pass


Command = Fetch | Launch | Spill | Unload | End


# ── the store: what the host writes once, and where ───────────────────────────────────────────────────────────────
def _round32(n: int) -> int:
    return (n + 31) & ~31


@dataclass
class StoreMap:
    """Byte addresses in the 512 KB on-chip store, allocated as the deployed ``prepare()`` does: the resident image
    (every weight, bias, norm and constant frame, each rounded up to 32 bytes), then the crop, then two spill areas of
    6 frames (K and V of one pass; consecutive passes alternate)."""

    frames: dict[str, list[int]] = field(default_factory=dict)
    resident_bytes: int = 0
    crop: int = 0
    spill_areas: tuple[int, int] = (0, 0)

    def add(self, key: str, nbytes: int, count: int = 1) -> None:
        for _ in range(count):
            self.frames.setdefault(key, []).append(self.resident_bytes)
            self.resident_bytes = _round32(self.resident_bytes + nbytes)


@dataclass(frozen=True)
class Layers:
    embed: DenseLayer
    latent: DenseLayer
    blocks: dict[str, dict[str, DenseLayer]]       # "A" / "B" -> qkv, proj, ff1, ff2


def layers() -> Layers:
    """The dense layers of the model (archive names), with the attention's row / column permutations."""
    blocks = {}
    for block in ("A", "B"):
        blocks[block] = {
            "qkv": DenseLayer(f"{block}.qkv", D72, 3 * D, rows=attention.qkv_rows()),
            "proj": DenseLayer(f"{block}.proj", D72, D, cols=attention.apply_order()),
            "ff1": DenseLayer(f"{block}.ff1", D72, HIDDEN),
            "ff2": DenseLayer(f"{block}.ff2", D144, D),
        }
    return Layers(DenseLayer("embed", EMBED_STREAM, D), DenseLayer("latent", D72, LATENT), blocks)


def store_map(constants: ModelConstants, model: Layers, n_passes: int) -> StoreMap:
    store = StoreMap()
    store.add("extra", FRAME_BYTES, 2)                     # the per-token constant, 2 full frames
    store.add("c64+masks", TILE_BYTES)                     # {64,64,64,64} and the 4 duplication masks
    for key, layer in (("embed", model.embed), ("latent", model.latent)):
        store.add(key, TILE_BYTES, layer.frames)
        store.add(key + ".bias", TILE_BYTES, layer.bias_frames)
    for p in constants.passes[:n_passes]:
        store.add(f"pass{p.number}.norm1", TILE_BYTES)
        store.add(f"pass{p.number}.norm2", TILE_BYTES)
        for name, layer in model.blocks[p.block].items():
            key = f"{p.block}.{name}"
            if key not in store.frames:
                store.add(key, TILE_BYTES, layer.frames)
                store.add(key + ".bias", TILE_BYTES, layer.bias_frames)
    store.add("tokeniser masks", FRAME_BYTES, 4)            # 32 mask planes as 4 LDG frames
    store.crop = _round32(store.resident_bytes)
    first_spill = store.crop + _round32(12 * FRAME_BYTES)  # the crop area: 3 planes of 14,400 B (= 12 frames)
    store.spill_areas = (first_spill, first_spill + 6 * FRAME_BYTES)
    if store.spill_areas[1] + 6 * FRAME_BYTES > STORE_BYTES:
        raise ValueError("the store is too small")
    return store


def resident_image(archive: dict, n_passes: int) -> bytes:
    """The bytes the host writes into the store once, before any output (untimed set-up), at ``StoreMap`` order.

    The per-token constant (2 full frames: channel 36 s + p of token t in PE p of t's patch), the c64 / duplication
    mask tile, every dense layer's weight and bias tile frames, the norms, and the tokeniser's 32 mask planes as 4
    full frames (8 planes each, a bit per plane)."""
    constants = model_constants(archive, n_passes)
    model = layers()
    store = store_map(constants, model, n_passes)
    image = bytearray(store.resident_bytes)
    put = _putter(image)
    patch_of = tokeniser.patch_of_token(list(constants.boxes))
    extra = archive["extra"]
    for s, address in enumerate(store.frames["extra"]):
        frame = np.zeros((SIDE, SIDE), np.uint8)
        for t in range(TOKENS):
            py, px = divmod(patch_of[t], PATCHES)
            frame[py * PATCH:(py + 1) * PATCH, px * PATCH:(px + 1) * PATCH] = \
                extra[t, 36 * s:36 * s + 36].view(np.uint8).reshape(PATCH, PATCH)
        put(address, frame)
    c64 = int.from_bytes(bytes([64] * 4), "little")
    masks = [attention.duplication_mask(k) for k in range(4)]
    put(store.frames["c64+masks"][0], dense.uniform_tile_frame([c64] + masks))
    for key, layer in (("embed", model.embed), ("latent", model.latent),
                       *((f"{b}.{n}", layer) for b, blk in model.blocks.items() for n, layer in blk.items())):
        if key not in store.frames:
            continue
        words, biases = layer.weight_words(archive), layer.bias_words(archive)
        for f, address in enumerate(store.frames[key]):
            put(address, dense.tile_frame(words[WORDS_PER_TILE * f:WORDS_PER_TILE * (f + 1)]))
        for f, address in enumerate(store.frames[key + ".bias"]):
            put(address, dense.tile_frame(biases[WORDS_PER_TILE * f:WORDS_PER_TILE * (f + 1)]))
    for p in constants.passes:
        for norm in ("norm1", "norm2"):
            put(store.frames[f"pass{p.number}.{norm}"][0], dense.norm_tile_frame(archive, f"pass{p.number}.{norm}"))
    kernel, masks = tokeniser.build_tokeniser()
    planes = {kernel.registers[name].address: plane for name, plane in masks.items()}
    for k, first in enumerate(sorted({a - (a - (992 if a >= 992 else 980)) % 8 for a in planes})):
        frame = np.zeros((SIDE, SIDE), np.uint8)
        for bit in range(8):
            if first + bit in planes:
                frame |= (planes[first + bit].astype(np.uint8) & 1) << bit
        put(store.frames["tokeniser masks"][k], frame)
    return bytes(image)


def _putter(image: bytearray) -> Callable[[int, np.ndarray], None]:
    def put(address: int, frame: np.ndarray) -> None:
        data = frame.astype(np.uint8).tobytes()
        image[address:address + len(data)] = data
    return put


# ── the list builder ──────────────────────────────────────────────────────────────────────────────────────────────
class ListBuilder:
    """Appends commands in order; holds deferred spills (see the module docstring)."""

    def __init__(self) -> None:
        self.commands: list[Command] = []
        self.stage, self.pass_no = "", 0
        self._deferred: list[list] = []          # [address, fetches left, what]

    def fetch(self, command: Fetch) -> None:
        self.commands.append(command)
        for d in self._deferred:
            d[1] -= 1
        while self._deferred and self._deferred[0][1] <= 0:
            address, _, what = self._deferred.pop(0)
            self.commands.append(Spill(address, what))

    def fetch_tile(self, address: int, what: str) -> None:
        self.fetch(Fetch(address, rows=6, what=what))

    def fetch_frame(self, address: int, what: str) -> None:
        self.fetch(Fetch(address, what=what))

    def launch(self, kernel: Kernel) -> None:
        words = _words(kernel)
        if self._deferred and any(_is_stg(w) for w in words):
            self.flush()
        self.commands.append(Launch(self.stage, self.pass_no, kernel.name, words, kernel))

    def spill_after(self, address: int, fetches: int, what: str) -> None:
        if fetches <= 0:
            self.commands.append(Spill(address, what))
        else:
            self._deferred.append([address, fetches, what])

    def flush(self) -> None:
        for address, _, what in self._deferred:
            self.commands.append(Spill(address, what))
        self._deferred.clear()

    def end(self) -> None:
        self.flush()
        for i in range(len(self.commands) - 1, -1, -1):        # the output's last unload carries TLAST
            if isinstance(self.commands[i], Unload):
                self.commands[i] = Unload(last=True)
                break
        self.commands.append(End())


_WORDS: dict[str, tuple[int, ...]] = {}


def _words(kernel: Kernel) -> tuple[int, ...]:
    key = kernel.name + "|" + str(id(kernel))
    if key not in _WORDS:
        _WORDS[key] = tuple(kernel.rtl_words(cost.V1))
    return _WORDS[key]


def _is_stg(word: int) -> bool:
    return (word >> 24) & 7 == 6 and (word >> 20) & 15 in (1, 2)


# ── the program ───────────────────────────────────────────────────────────────────────────────────────────────────
def run_dense(lst: ListBuilder, layer: DenseLayer, frames: list[int], bias_frames: list[int], *,
              before_fetch: Callable[[int], None] | None = None,
              body_stores: dict[int, tuple[tuple, int, str]] | None = None) -> None:
    """One dense layer: biases, then every weight frame (fetch, body), period kernels between periods, a last body.

    ``before_fetch(f)`` runs before frame f's fetch; ``body_stores[f]`` = (STGs, spill address, what) folds STGs
    into frame f's body kernel and defers its SPILL.CHIP by two fetches (the K frames parked under the qkv layer).
    """
    stream, body_stores = layer.stream, body_stores or {}
    for b, address in enumerate(bias_frames):
        lst.fetch_tile(address, f"{layer.name} biases {b}")
        lst.launch(dense.load_biases(min(WORDS_PER_TILE, layer.groups - WORDS_PER_TILE * b), b))
    lst.launch(dense.period_kernel(stream, layer.groups, 0))
    for f in range(layer.frames):
        if before_fetch:
            before_fetch(f)
        lst.fetch_tile(frames[f], f"{layer.name} weights {f}")
        if f in body_stores:
            stores, spill_address, what = body_stores[f]
            lst.launch(dense.body(stream, f % stream.period, True, stores))
            lst.spill_after(spill_address, 2, what)
        else:
            lst.launch(dense.body(stream, f % stream.period, True))
        if f >= 1 and f % stream.period == 0:
            lst.launch(dense.period_kernel(stream, layer.groups, f // stream.period))
    lst.launch(dense.body(stream, layer.frames % stream.period, False))      # the last frame's MACs
    lst.launch(dense.period_kernel(stream, layer.groups, ceil(layer.frames / stream.period)))


def qkv_park_frame(layer: DenseLayer) -> int:
    """The weight frame before whose fetch the K words are made (``fk`` of the deployed program).

    It is one frame after the period kernel that files groups up to 23: the deployed formula counts 24 k groups
    (the ablation without on-array duplication), so it waits one period longer than the 18 groups need."""
    gpc, period = layer.stream.groups_per_period, layer.stream.period
    return ((attention.K_FIRST + attention.K_PARK_COUNT - 1) // gpc + 1) * period + 1


def qkv_with_k_parked(lst: ListBuilder, layer: DenseLayer, store: StoreMap, c: PassConstants, spill: int) -> None:
    """The qkv layer; meanwhile the K words are made (post_k) and parked: frame 0's STGs in post_k's moves, frames
    1 and 2 in the body kernels three and six frames later, each SPILL.CHIP a few fetches later, under the layer."""
    fk = qkv_park_frame(layer)
    if fk + 9 >= layer.frames:
        raise ValueError("the qkv stream is too short to park K inside it")

    def before_fetch(f: int) -> None:
        if f == fk:
            lst.stage = "qkv_post"
            lst.launch(attention.post_k(c))
            lst.stage = "qkv"
            lst.spill_after(spill, 3, f"pass {c.number} K frame 0")

    body_stores = {fk + 3 * k: (_k_stores(k), spill + k * FRAME_BYTES, f"pass {c.number} K frame {k}")
                   for k in (1, 2)}
    run_dense(lst, layer, store.frames[layer.name], store.frames[layer.name + ".bias"],
              before_fetch=before_fetch, body_stores=body_stores)


def _k_stores(frame: int) -> tuple[tuple[str, int, int], ...]:
    return tuple(("k_words", 8 * frame + bit, bit) for bit in range(8))


def attention_block(lst: ListBuilder, c: PassConstants, spill: int) -> None:
    """Scores (keys row by row, V frames parked during rows 1..3), ReLU, P.V, apply."""
    lst.stage = "attn.scores"
    for row in range(10):
        for f in range(3):
            lst.fetch_tile(spill + f * FRAME_BYTES + row * TILE_BYTES, f"K frame {f}, key row {row}")
        for f in range(3):
            lst.launch(attention.load_keys(f))
        park = row - 1 if 1 <= row <= 3 else None
        lst.launch(attention.scores(row, park))
        if park is not None:
            lst.spill_after(spill + (3 + park) * FRAME_BYTES, 3, f"pass {c.number} V frame {park}")
    lst.stage = "attn.relu"
    lst.launch(attention.relu(c.relu_shift))
    lst.stage = "attn.pv"
    for g in range(3):
        for row in range(10):
            lst.fetch_tile(spill + (3 + g) * FRAME_BYTES + row * TILE_BYTES, f"V frame {g}, key row {row}")
            lst.launch(attention.load_values(row))
        lst.launch(attention.pv(g))
    lst.stage = "apply"
    lst.launch(attention.apply())


def one_output(archive: dict, n_passes: int) -> tuple[list[Command], StoreMap]:
    """The command list of one output and the store map it refers to."""
    constants = model_constants(archive, n_passes)
    model = layers()
    store = store_map(constants, model, n_passes)
    lst = ListBuilder()

    # tokenise: per colour, 4 phase frames and the fovea frame; fetches run 3 frames ahead (3 frame slots)
    lst.stage = "tokenise"
    frames = []
    for c in range(3):
        plane_at = store.crop + c * CROP_PLANE
        need = plane_at + CROP_PLANE
        for q in range(4):
            a, b = divmod(q, 2)
            frames.append((Fetch(plane_at + 120 * a + b, 240, 2, 0, need, f"colour {c} phase {q}"),
                           io_frames.load_frame("tok_phases", 3 * q + c)))
        frames.append((Fetch(plane_at + 120 * 30 + 30, 120, 1, 0, need, f"colour {c} fovea"),
                       io_frames.load_frame("pictures", c)))
    for i in range(3):
        lst.fetch(frames[i][0])
    for i, (_, load) in enumerate(frames):
        lst.launch(load)
        if i + 3 < len(frames):
            lst.fetch(frames[i + 3][0])
    lst.launch(tokeniser.tokenise())

    # embed: x0 = embedding(pictures) + extra; x = x0
    lst.stage = "embed"
    for c in range(3):
        lst.launch(dense.pack("pictures", 36, first_slot=c, first_word=36 * c))
    run_dense(lst, model.embed, store.frames["embed"], store.frames["embed.bias"])
    lst.launch(bitserial.embed_post(constants.e_embed_out, constants.e_extra, constants.e_stream))

    for i, c in enumerate(constants.passes):
        block = model.blocks[c.block]
        lst.pass_no = c.number
        # The deployed program alternates the two spill areas with a counter that also counted the passes of its
        # stage-by-stage check run before the production list: pass i uses area (n_passes + i) mod 2.
        spill = store.spill_areas[(n_passes + i) % 2]
        if i > 0:
            lst.stage = "inject"
            lst.launch(bitserial.inject(constants.e_stream))
        lst.stage = "norm1"
        lst.fetch_tile(store.frames[f"pass{c.number}.norm1"][0], f"pass {c.number} norm1")
        lst.launch(dense.load_norm())
        lst.launch(bitserial.norm(c.norm1_shift))
        lst.launch(dense.pack("t1", D))
        lst.stage = "qkv"
        qkv_with_k_parked(lst, block["qkv"], store, c, spill)
        lst.stage = "qkv_post"
        lst.launch(attention.post_qv(c))
        attention_block(lst, c, spill)
        lst.launch(dense.pack("t1", D))
        lst.stage = "proj"
        run_dense(lst, block["proj"], store.frames[f"{c.block}.proj"], store.frames[f"{c.block}.proj.bias"])
        lst.launch(bitserial.residual(constants.e_stream, c.e_attn_out))
        lst.stage = "norm2"
        lst.fetch_tile(store.frames[f"pass{c.number}.norm2"][0], f"pass {c.number} norm2")
        lst.launch(dense.load_norm())
        lst.launch(bitserial.norm(c.norm2_shift))
        lst.launch(dense.pack("t1", D))
        lst.stage = "ff1"
        run_dense(lst, block["ff1"], store.frames[f"{c.block}.ff1"], store.frames[f"{c.block}.ff1.bias"])
        lst.launch(bitserial.ff1_post(c.hidden_shift))
        lst.launch(dense.pack("hidden", HIDDEN))
        lst.stage = "ff2"
        run_dense(lst, block["ff2"], store.frames[f"{c.block}.ff2"], store.frames[f"{c.block}.ff2.bias"])
        lst.launch(bitserial.residual(constants.e_stream, c.e_mlp_out))

    lst.stage, lst.pass_no = "latent", 0
    lst.launch(bitserial.stream_to_t1())
    lst.launch(dense.pack("t1", D))
    run_dense(lst, model.latent, store.frames["latent"], store.frames["latent.bias"])
    lst.launch(bitserial.latent_post())
    lst.launch(io_frames.store_frame("t1", 0))
    lst.commands.append(Unload())
    lst.end()
    return lst.commands, store


def launches(commands: list[Command]) -> list[tuple[str, str, tuple[int, ...]]]:
    """``[(stage, kernel name, words)]`` in launch order: the form ``readable.identity`` checks."""
    return [(c.stage, c.kernel, c.words) for c in commands if isinstance(c, Launch)]


# ── the deployed list's bytes (for the check against the C++ list builder) ────────────────────────────────────────
def decode_list(data: bytes, kernel_at: dict[tuple[int, int], tuple[int, ...]]) -> list[Command]:
    """Decode a command list's 16-byte commands (``io_boost.hpp``); ``kernel_at[(start, end)]`` = the words of the
    kernel the deployed program placed at instruction-memory addresses start .. end - 1 (its kernel cache).

    Field layout: FETCH.CHIP [27:4] base [47:28] row stride [50:48] step [56:51] rows [113:90] need; LAUNCH
    [16:4] start [30:17] end; UNLOAD.DRAM [4] sparse [5] last; SPILL.CHIP [55:36] store address; END 15."""
    out: list[Command] = []
    for i in range(0, len(data), 16):
        lo = int.from_bytes(data[i:i + 8], "little")
        hi = int.from_bytes(data[i + 8:i + 16], "little")
        op = lo & 0xF
        if op == 1:
            out.append(Fetch((lo >> 4) & 0xFFFFFF, (lo >> 28) & 0xFFFFF, (lo >> 48) & 7, (lo >> 51) & 63,
                             (hi >> 2) & 0xFFFFFF))
        elif op == 2:
            start, end = (lo >> 4) & 0x1FFF, (lo >> 17) & 0x3FFF
            out.append(Launch("", 0, f"imem {start}..{end}", kernel_at[(start, end)]))
        elif op == 3:
            fields = (lo >> 4) & 0xFFFFFFF
            if fields & ~2:
                raise ValueError(f"command {i // 16}: an UNLOAD.DRAM window this program does not use")
            out.append(Unload(last=bool(fields & 2)))
        elif op == 6:
            if (lo >> 4) & 0xFFFFFFF:
                raise ValueError(f"command {i // 16}: a SPILL.CHIP window this program does not use")
            out.append(Spill((lo >> 32) & 0xFFFFF0))
        elif op == 15:
            out.append(End())
            break
        else:
            raise ValueError(f"command {i // 16}: opcode {op} is not used by this program")
    return out


def comparable(command: Command) -> tuple:
    """A command without the readable names (what the hardware sees)."""
    if isinstance(command, Fetch):
        return ("FETCH.CHIP", command.base, command.row_stride, command.step, command.rows, command.need)
    if isinstance(command, Launch):
        return ("LAUNCH", command.words)
    if isinstance(command, Spill):
        return ("SPILL.CHIP", command.address)
    if isinstance(command, Unload):
        return ("UNLOAD.DRAM", command.last)
    return ("END",)


#: The 26 October 2026 host-simulator session of the deployed build (x2tokf), whose kernels are byte-identical to the
#: trace's (cereals-benchmarks ``experiments/cycle_model_accuracy/model/README.md``): ``programs.txt`` (every kernel
#: in kernel-cache order), ``lists.txt`` (the recorded command list's bytes), ``resident.bin`` (the store image).
DEPLOYED_SESSION = (paths.REPO / "preprint/cereals-benchmarks/cereals/results"
                    / "2026-10-26_fvit_tokeniser_onarray/sim_runs")
KERNEL_CACHE_BASE = 64              # CEREALS_KC_BASE: cached kernels are packed into instruction memory from here


@dataclass(frozen=True)
class DeployedRun:
    commands: list[Command]
    resident: bytes | None
    list_address: int


def deployed_run(n_passes: int, folder: Path | None = None) -> DeployedRun | None:
    """The deployed session's command list (decoded) and store image, or None if the files are not there."""
    folder = folder or DEPLOYED_SESSION / f"x2tokf_p{n_passes}"
    if not (folder / "lists.txt").exists() or not (folder / "programs.txt").exists():
        return None
    kernel_at, address = {}, KERNEL_CACHE_BASE
    for line in (folder / "programs.txt").read_text().splitlines():
        words = tuple(int(w, 16) for w in line.split()[2:])
        kernel_at[(address, address + len(words))] = words
        address += len(words)
    lines = (folder / "lists.txt").read_text().split("\n")
    header = lines[0].split()                              # "list <store address> rx <bytes> bytes <n>"
    data = bytes.fromhex("".join(lines[1:]))[:int(header[5])]
    resident = (folder / "resident.bin").read_bytes() if (folder / "resident.bin").exists() else None
    return DeployedRun(decode_list(data, kernel_at), resident, int(header[1]))
