"""The memory map of every PE: which bit planes hold which value (the only place plane numbers appear).

Each of the 3,600 PEs has 1,024 one-bit planes. A value of ``b`` bits occupies ``b`` consecutive planes, least
significant first, and every PE holds its own copy of each field at the same plane addresses (SIMD). Two layouts of
data share this memory, and the program converts between them:

* **Bit-plane slots** (the bit-serial PEs' layout). Token ``t`` lives in one patch (6 x 6 PEs); a *slot* of 8 planes
  holds 36 int8 channels of that token, one channel per PE ("channels across"). D = 72 channels are 2 slots, the
  MLP's 144 channels 4 slots.
* **Packed words** (the MAC lanes' layout). One plane, read across the PEs 0..31 of a patch, is one 32-bit word of
  four int8 lanes (PE 8 l + i holds bit i of lane l). A slot of 36 channels becomes 9 words (EXPORT reads 9 words and
  writes a slot; IMPORT the reverse). An *activation word* is lane-replicated: input k in all four lanes.

Fields are grouped by when they live. The dense-layer fields and the attention fields overlay each other (the
attention runs between two dense layers whose buffers are dead then); the persistent fields keep their value from one
stage to the next, and the tokeniser's 32 masks stay resident in planes nothing else uses. Plane 1023 is the host
driver's hazard-gap plane (``CEREALS_GAP_PLANE``) and stays free.

The addresses equal those of the deployed C++ program (``fvit_iob.cpp`` "plane map", x2 with the FVIT_TOK=2
tokeniser), and its derivation is kept in the comments; the word-identity test checks every one of them through the
instruction words.
"""

from __future__ import annotations

from dataclasses import dataclass

from cereals import KernelBuilder
from cereals.program import Register

# ── geometry ──────────────────────────────────────────────────────────────────────────────────────────────────────
PATCH = 6                         # PEs per patch side
PATCHES = 10                      # patches per array side (10 x 10 = 100 patches, one token each)
SIDE = PATCH * PATCHES            # 60 PEs per array side
LANES = 4                         # int8 MAC lanes per patch
WORDS_PER_SLOT = 9                # 36 channels / 4 lanes
BANDS = 10                        # LDG.TILE bands of a tile frame (the 10-band LDG.TILE of Cereals v1)
WORDS_PER_TILE = 8 * BANDS        # packed words in one 6-row tile frame: band j // 8, bit j % 8 (80)
FRAME_BYTES = SIDE * SIDE         # a full input frame, one byte per PE (3,600)
TILE_BYTES = PATCH * SIDE         # a tile frame: 6 rows of 60 bytes (360)
GAP_PLANE = 1023                  # reserved by the host driver
PLANES = 1024


@dataclass(frozen=True)
class Field:
    """A named range of planes in every PE."""

    name: str
    start: int
    bits: int
    kind: str            # figures.FIELD_KINDS: persistent, input, output, constant, transient
    row: str             # line of the plane-map figure (fields that share a line overlay each other in time)
    meaning: str

    @property
    def stop(self) -> int:
        return self.start + self.bits


# The derivation, as in fvit_iob.cpp (WPF = 80 words a tile frame):
#   WSTG 0, OUTC = WSTG + 3 WPF, BIASC = OUTC + 16, ACT = BIASC + 16, OUT = ACT + 180, BIAS = OUT + 72,
#   T1 = BIAS + 72, HIDB = T1 + 16, SC_G = HIDB + 32, SC_B = SC_G + 16, QKV = SC_B + 48 (DENSE_END = QKV + 64);
#   attention: PW 0, QA = PW + 207, VW = QA + 27, KST = VW + 18, KW = ACT + 80, DUPT = KW + 27, VST = PW + 207,
#   PVR = VST + 600, TMP = PVR + 18; persistent from C64 = max(DENSE_END, TMP + 8).
FIELDS: tuple[Field, ...] = (
    # dense layers (and the norms between them)
    Field("weight_staging", 0, 240, "transient", "dense layers",
          "3 staging buffers of 80 streamed weight words (one tile frame each)"),
    Field("period_results", 240, 16, "transient", "dense layers", "result words of the current stream period"),
    Field("period_bias", 256, 16, "transient", "dense layers", "bias words of the current stream period"),
    Field("act", 272, 180, "transient", "dense layers",
          "lane-replicated activation words: word k = input k in all 4 lanes (72, 128 or 144 used)"),
    Field("out", 452, 72, "transient", "dense layers", "result words of the layer: word g = output rows 4g..4g+3"),
    Field("bias", 524, 72, "transient", "dense layers", "bias words of the layer (from a resident tile frame)"),
    Field("t1", 596, 16, "transient", "dense layers", "2 slots: the 72-channel input of the next layer"),
    Field("hidden", 612, 32, "transient", "dense layers",
          "4 slots: the 144-channel MLP hidden layer; also the tokeniser's 3 picture slots"),
    Field("norm_gain", 644, 16, "constant", "dense layers", "folded norm: per-channel int8 gain, 2 slots (tile frame)"),
    Field("norm_offset", 660, 48, "constant", "dense layers", "folded norm: per-channel 24-bit offset, 2 x 24 planes"),
    Field("qkv_slots", 708, 64, "transient", "dense layers", "q, k, v exported to slots (3 groups of 24 planes)"),
    # attention (overlays the dense fields)
    Field("p_words", 0, 207, "transient", "attention",
          "200 score / weight words: quad Q, key j at 100 Q + j (+7: the last 9-word IMPORT overhangs)"),
    Field("q_words", 207, 27, "transient", "attention", "24 q words of the patch's token (+3 overhang)"),
    Field("v_words", 234, 18, "transient", "attention", "18 V words of the patch's token, parked in the store"),
    Field("k_staging", 252, 240, "transient", "attention", "K words of one patch row of 10 keys (24 each)"),
    Field("k_words", 352, 27, "transient", "K words (under qkv)",
          "24 K words, parked; = act + 80 (free in a 72-input layer)"),
    Field("dup_scratch", 379, 24, "transient", "K words (under qkv)", "the duplicated quad-1 words being built"),
    Field("v_staging", 207, 600, "transient", "attention (P.V)", "V words of all 100 keys, 6 per key"),
    Field("pv_results", 807, 18, "transient", "attention (P.V)", "18 P.V result words"),
    Field("p_chunk", 825, 8, "transient", "attention (P.V)", "one exported chunk of 9 P words"),
    # persistent
    Field("c64", 833, 1, "constant", "persistent", "the word {64, 64, 64, 64}: A operand of the bias MAC"),
    Field("x", 834, 16, "persistent", "persistent", "the residual stream, 2 slots"),
    Field("x0", 850, 16, "persistent", "persistent", "the stream's first value, added back before passes 2-6"),
    Field("extra", 866, 16, "constant", "persistent", "the per-token constant (position and size), 2 slots"),
    Field("acc", 882, 24, "transient", "persistent", "24-bit accumulator of the bit-serial kernels"),
    Field("xs", 906, 24, "transient", "persistent", "24-bit sign-extended operand"),
    Field("clip_t", 930, 24, "transient", "persistent", "clip scratch: the bits above bit 7"),
    Field("clip_s", 954, 24, "transient", "persistent", "clip scratch: bit 7 repeated"),
    Field("clip_flag", 978, 1, "transient", "persistent", "clip scratch: 1 where the value overflows int8"),
    Field("dup_masks", 988, 4, "constant", "persistent", "4 patch-uniform masks of the on-array q / k duplication"),
    # tokeniser (allocated by the KernelBuilder cursor in the deployed generator, gen_tok_fetch.py; the 32 masks
    # in planes the encoder never uses: 992..1015, then 980..987)
    Field("tok_phases", 0, 96, "input", "tokeniser", "the crop: 4 phases (2 x 2 pixels a PE) x 3 colours x 8 bits"),
    Field("tok_box2", 96, 10, "transient", "tokeniser", "2 x 2 box sum inside a PE"),
    Field("tok_box4", 106, 12, "transient", "tokeniser", "4 x 4 box sum"),
    Field("tok_tmp", 118, 12, "transient", "tokeniser", "box-filter scratch"),
    Field("tok_ring", 130, 24, "transient", "tokeniser", "box-filtered value of every PE, 3 colours"),
    Field("tok_cols", 154, 24, "transient", "tokeniser", "outer pictures packed along columns"),
    Field("tok_packed", 178, 24, "transient", "tokeniser", "the 36 peripheral pictures, packed"),
    Field("tok_hold", 202, 48, "transient", "tokeniser", "2 holding registers of the move to the border"),
    Field("tok_flight", 250, 96, "transient", "tokeniser", "translating copies of the routed values"),
    Field("pictures", 612, 24, "input", "tokeniser",
          "the token pictures, 3 colour slots (the fovea fetched straight here); = hidden[0:24]"),
    Field("tok_masks", 992, 24, "constant", "tokeniser masks", "commit masks 0..23 of the tokeniser (resident)"),
    Field("tok_masks_hi", 980, 8, "constant", "tokeniser masks", "commit masks 24..31 of the tokeniser (resident)"),
)

FIELD = {f.name: f for f in FIELDS}

#: The tokeniser's 32 one-plane masks, in the order the router first uses them (mask_mid, mask_out, m0 .. m29).
TOKENISER_MASK_PLANES: tuple[int, ...] = tuple(range(992, 1016)) + tuple(range(980, 988))

#: First plane of every value kept across the passes; the transient fields must stay below it.
PERSISTENT_FROM = FIELD["c64"].start


def builder(name: str, description: str = "") -> KernelBuilder:
    """A KernelBuilder for one kernel, with the driver's gap plane reserved (and nothing else)."""
    return KernelBuilder(name, reserved_planes=(GAP_PLANE,), description=description)


def bind(b: KernelBuilder, name: str, bits: int | None = None, *, offset: int = 0) -> Register:
    """Register field ``name`` (or its planes ``offset .. offset + bits``) in kernel builder ``b``.

    Each kernel registers only the fields it touches, so that fields which overlay each other in time never meet in
    one builder (``KernelBuilder.reg`` rejects overlaps). Calling it again returns the same register.
    """
    key = name if offset == 0 and bits is None else f"{name}[{offset}:{offset + (bits or 0)}]"
    if key in b.registers:
        return b.registers[key]
    f = FIELD[name]
    width = f.bits - offset if bits is None else bits
    if offset < 0 or offset + width > f.bits:
        raise ValueError(f"{name}: planes {offset}..{offset + width} outside its {f.bits}")
    return b.reg(key, width, address=f.start + offset)


def plane(register: Register, index: int) -> Register:
    """One plane of a register (a packed word, or one bit) as a 1-plane view."""
    return register.view(index, 1)


def slot(register: Register, index: int) -> Register:
    """Slot ``index`` (8 planes: 36 int8 channels across the patch) of a multi-slot register."""
    return register.view(8 * index, 8)


def check_layout() -> None:
    """Fields of one row-group never overlap, the transient ones stay below the persistent ones, and every field
    avoids the gap plane. (Overlays between groups are intended: they are live at different times.)"""
    groups: dict[str, list[Field]] = {}
    for f in FIELDS:
        groups.setdefault(f.row, []).append(f)
        if f.stop > GAP_PLANE:
            raise AssertionError(f"{f.name} reaches the gap plane")
    for row, fields in groups.items():
        fields = sorted(fields, key=lambda f: f.start)
        for a, b in zip(fields, fields[1:]):
            if a.stop > b.start:
                raise AssertionError(f"{row}: {a.name} overlaps {b.name}")
    for f in FIELDS:
        transient_rows = ("dense layers", "K words (under qkv)", "attention", "attention (P.V)")
        if f.row in transient_rows and f.stop > PERSISTENT_FROM:
            raise AssertionError(f"{f.name} runs into the persistent planes")
