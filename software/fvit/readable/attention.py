"""Attention with the heads in the lanes, and K and V parked in the on-chip store ("heads in lanes").

What it computes, per pass, for every token i, head h (12 dims each), key j (all 100 tokens):
``s[h, i, j] = clip8((32 + sum_d q[i, 12h + d] k[j, 12h + d]) >> 6)`` (scores),
``p = max(s, 0)``, rounded down by ``relu_shift`` (2 in pass 1, 0 later): ReLU in place of softmax,
``o[i, 12h + e] = clip8((32 + sum_j p[h, i, j] v[j, 12h + e]) >> 6)`` (apply), the input of proj.

How it maps onto the lanes. A score is a 12-term dot product, i.e. 12 MACs; the four lanes compute four heads at
once if lane l of the q word and of the k word belong to the same head. So the qkv layer's output rows are
*permuted* (``qkv_rows``) to produce exactly such words, and their results need no rearranging:

* quad 0 = heads 0, 1, 2, 3 (lane l = head l); quad 1 = heads 4, 5, 4, 5 (the two-head quad duplicated, so that its
  P words can be the A operand of P.V with two value dims per word);
* a q (or k) *operand word* (Q, d) holds dim d of the quad's heads: 24 words a token (12 dims x 2 quads);
* a v word holds four value dims of the same head pair: quad 0 words are (head l, dim w), the 6 quad-1 words are
  (4, e), (5, e), (4, e + 6), (5, e + 6) ("two-dim" layout, ``twodim_channel``). 18 words a token.

The qkv layer makes 18 groups each of q, k and v, all in the two-dim layout; the 12 duplicated quad-1 q and k words
(lanes 2, 3 = heads 4, 5 again) are built on the array from slot 1 by masked NEWS moves (``post``), which is cheaper
than 12 more output groups.

Keys and values for every query. Each patch holds only its own token's K and V words, but every patch needs all 100
keys. The K words (24 planes) and V words (18) of all patches are STG'd into the capture memory and SPILL.CHIP'd into
the store as whole frames ("parked", 3 K frames of 8 words, 3 V frames of 6), while other work runs. For the scores,
one patch row of keys at a time is fetched back as a 6-row strip (FETCH.CHIP); LDG.TILE band t, bits 0..7 then
hands key (row, t)'s 8 words to *every* patch (``load_keys``): with 10 bands one strip carries a whole row of 10 keys.

Per pass: post_k (under the qkv layer) -> post_qv -> 10 x (3 key strips, ``scores``) -> ``relu`` -> 3 x (10 value
strips, ``pv``) -> ``apply``.
"""

from __future__ import annotations

from functools import lru_cache

from cereals import KernelBuilder, NEWS_DIR
from cereals.program import Kernel, Register
from sim.simulator_ir import Instruction

import isa
from bitserial import export_slots, requant_shift
from layout import PATCHES, bind, builder, plane, slot
from model import D, HEAD_DIM, TOKENS, PassConstants

Q_WORDS, K_WORDS, V_WORDS = 24, 24, 18       # operand words a token
GROUPS_EACH = 18                             # qkv output groups per tensor (two-dim layout)
K_FIRST, Q_FIRST, V_FIRST = 0, 18, 36        # first group of k, q, v in the qkv stream (k first: ready mid-layer)
K_PARK_COUNT = 24                            # groups the generator waits for before parking K (see qkv_park_frame)
V_PER_GROUP = 6                              # V words staged per P.V group (3 groups of 6 output words)


# ── the head layout ───────────────────────────────────────────────────────────────────────────────────────────────
def head_of(quad: int, lane: int) -> int:
    """Head of lane ``lane`` of a quad-``quad`` word: quad 0 heads 0..3, quad 1 heads 4, 5, 4, 5."""
    return lane if quad == 0 else 4 + (lane & 1)


def twodim_channel(word: int, lane: int) -> int:
    """Channel (12 h + dim) of lane ``lane`` of word ``word`` in the two-dim layout."""
    if word < HEAD_DIM:
        return HEAD_DIM * lane + word
    return HEAD_DIM * (4 + (lane & 1)) + (word - HEAD_DIM) + 6 * (lane >> 1)


def qkv_rows() -> tuple[int, ...]:
    """Output row 4 g + l of the permuted qkv layer -> archive row (q 0..71, k 72..143, v 144..215)."""
    rows = []
    for g in range(3 * GROUPS_EACH):
        for lane in range(4):
            if g >= V_FIRST:
                rows.append(2 * D + twodim_channel(g - V_FIRST, lane))
            elif g >= Q_FIRST:
                rows.append(twodim_channel(g - Q_FIRST, lane))
            else:
                rows.append(D + twodim_channel(g - K_FIRST, lane))
    return tuple(rows)


def apply_order() -> tuple[int, ...]:
    """Position 4 w + l of the two exported P.V slots -> archive channel (the proj layer's columns are permuted the
    same way, so the attention output never has to be put back in channel order)."""
    return tuple(twodim_channel(w, lane) for w in range(V_WORDS) for lane in range(4))


def duplication_mask(k: int) -> int:
    """The 36-bit patch-uniform mask of move ``k`` of the q / k duplication (PE p = 6 r + c of a patch).

    Words 3..8 of slot 1 (PEs 12..35) are two-dim words (a, b, a', b'). The quad-1 copy (a, b, a, b) takes PEs with
    p % 4 in {2, 3} from p - 2 (k = 0: east 2 within the row; k = 1: south 1 + west 4 across it); (a', b', a', b')
    takes PEs with p % 4 in {0, 1} from p + 2 (k = 2: west 2; k = 3: north 1 + east 4).
    """
    mask = 0
    for p in range(12, 36):
        high = p % 4 >= 2
        source = p - 2 if high else p + 2
        same_row = source // 6 == p // 6
        if high and k == (0 if same_row else 1):
            mask |= 1 << p
        if not high and k == (2 if same_row else 3):
            mask |= 1 << p
    return mask


# ── building blocks ───────────────────────────────────────────────────────────────────────────────────────────────
def masked_move(b: KernelBuilder, dst: Register, src: Register, mask: Register,
                steps: list[NEWS_DIR]) -> None:
    """dst <- src moved one PE per step along ``steps`` (8 planes), written only where ``mask`` is set.

    The intermediate steps go through two scratch slots; only the last step is predicated, so ``dst`` changes in the
    masked PEs only.
    """
    scratch = bind(b, "dup_scratch")
    tm1, tm2 = slot(scratch, 1), slot(scratch, 2)
    current, other = src, tm1
    b.setp()
    for direction in steps[:-1]:
        b.news(other, current, direction)
        current, other = other, (tm2 if other == tm1 else tm1)
    b.predicate_from(mask)
    b.news(dst, current, steps[-1])
    b.setp()


def post(b: KernelBuilder, which: str, c: PassConstants, stores: list[Instruction] | None = None) -> None:
    """q, k or v: EXPORT the layer's 18 result words of that tensor into slots (``qkv_slots``), requantise them from
    e_qkv to e_q / e_k / e_v (``requant_shift``), and IMPORT them back as operand words.

    For q and k, slot 0 gives words 0..8 (quad 0, dims 0..8) and slot 1 (words 9..17) holds quad-0 dims 9..11 then
    six two-dim words; the duplicated quad-1 words 12..23 are made from slot 1 by four masked moves and two IMPORTs.
    Word 15..17 of the first of those IMPORTs are overwritten by the second (IMPORT always writes 9 words).
    ``stores``: STGs to place once the first IMPORT has made words 0..8 final (K frame 0 under the qkv layer).
    """
    first = {"q": Q_FIRST, "k": K_FIRST, "v": V_FIRST}[which]
    e_out = {"q": c.e_q, "k": c.e_k, "v": c.e_v}[which]
    words = bind(b, {"q": "q_words", "k": "k_words", "v": "v_words"}[which])
    slots = bind(b, "qkv_slots").view(24 * "qkv".index(which), 16)
    b.setp()
    export_slots(b, bind(b, "out").view(first, 18), 18, slots)
    requant_shift(b, slots, 2, e_out - c.e_qkv)
    b.setp()
    if which == "v":
        for s in range(2):
            isa.import_words(b, plane(words, 9 * s), slot(slots, s))
        return
    s1, built, masks = slot(slots, 1), slot(bind(b, "dup_scratch"), 0), bind(b, "dup_masks")
    isa.import_words(b, plane(words, 0), slot(slots, 0))          # quad 0, dims 0..8
    words_final = len(b.program.instructions)
    b.mov(built, s1)                                              # (a', b', a', b'): dims 6..11 -> words 3..8
    masked_move(b, built, s1, plane(masks, 2), [NEWS_DIR.WEST, NEWS_DIR.WEST])
    masked_move(b, built, s1, plane(masks, 3), [NEWS_DIR.NORTH] + [NEWS_DIR.EAST] * 4)
    isa.import_words(b, plane(words, 15), built)
    b.mov(built, s1)                                              # (a, b, a, b): dims 0..5 -> words 3..8
    masked_move(b, built, s1, plane(masks, 0), [NEWS_DIR.EAST, NEWS_DIR.EAST])
    masked_move(b, built, s1, plane(masks, 1), [NEWS_DIR.SOUTH] + [NEWS_DIR.WEST] * 4)
    isa.import_words(b, plane(words, 9), built)                   # quad-0 dims 9..11, duplicated dims 0..5
    if stores:
        isa.place_stores(b, words_final, stores)


def k_frame_stores(b: KernelBuilder, frame: int) -> list[Instruction]:
    """The 8 STGs that capture K words 8 f .. 8 f + 7 into capture bits 0..7 (one parked frame)."""
    k_words = bind(b, "k_words")
    return [isa.capture(plane(k_words, 8 * frame + bit), bit) for bit in range(8)]


# ── kernels ───────────────────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def post_k(c: PassConstants) -> Kernel:
    """K operand words (requantised, duplicated), with K frame 0's 8 STGs placed in the duplication moves."""
    b = builder(f"post_k[pass {c.number}]")
    post(b, "k", c, k_frame_stores(b, 0))
    return b.build()


@lru_cache(maxsize=None)
def post_qv(c: PassConstants) -> Kernel:
    """q and v operand words, after the qkv layer."""
    b = builder(f"post_qv[pass {c.number}]")
    post(b, "q", c)
    post(b, "v", c)
    return b.build()


@lru_cache(maxsize=None)
def load_keys(frame: int) -> Kernel:
    """K words 8 f .. 8 f + 7 of the 10 keys of a fetched strip: band t -> ``k_staging + 24 t + 8 f``."""
    b = builder(f"load_keys[frame {frame}]")
    staging = bind(b, "k_staging")
    b.setp()
    for t in range(PATCHES):
        isa.load_tile_run(b, staging.view(24 * t + 8 * frame, 8), band=t, first_bit=0)
    return b.build()


@lru_cache(maxsize=None)
def scores(row: int, park_v_frame: int | None) -> Kernel:
    """The 20 score words of keys j = 10 row + t (t = 0..9), quads 0 and 1:
    ``p_words + 100 Q + j``, lane l = clip8((32 + sum_d q[Q, d] k_j[Q, d]) >> 6). 12 MACs each, unrolled.

    ``park_v_frame``: V frame (0..2) whose 6 STGs are placed among the MACs (rows 1..3 of the scores).
    """
    b = builder(f"scores[row {row}{'' if park_v_frame is None else f', park V frame {park_v_frame}'}]")
    q_words, staging, p_words = bind(b, "q_words"), bind(b, "k_staging"), bind(b, "p_words")
    b.setp()
    for t in range(PATCHES):
        for quad in range(2):
            isa.start(b)
            for d in range(HEAD_DIM):
                isa.mac(b, plane(q_words, HEAD_DIM * quad + d), plane(staging, 24 * t + HEAD_DIM * quad + d))
            isa.scale_clip(b, plane(p_words, 100 * quad + PATCHES * row + t))
    if park_v_frame is not None:
        v_words = bind(b, "v_words")
        isa.place_stores(b, 1, [isa.capture(plane(v_words, V_PER_GROUP * park_v_frame + bit), bit)
                                for bit in range(V_PER_GROUP)])
    return b.build()


@lru_cache(maxsize=None)
def relu(relu_shift: int) -> Kernel:
    """P = max(s, 0) (relu_shift 0) or (max(s, 0) + 2^(sh-1)) >> sh, on the 200 score words in place.

    The words are bit-serial work, so 23 chunks of 9 words are EXPORTed into one slot, processed, and IMPORTed back.
    The ReLU is a predicated clear of the negative values; the shift is an *unsigned* 8-bit add of the rounding bit
    and a move down by sh planes: after the ReLU the value is 0..127, so the add cannot overflow 8 bits.
    """
    b = builder(f"relu[shift={relu_shift}]")
    p_words, chunk = bind(b, "p_words"), bind(b, "p_chunk")
    for ch in range(23):
        b.setp()
        isa.export_words(b, chunk, plane(p_words, 9 * ch))
        b.predicate_from(chunk, 7)
        b.movi(chunk, 0)
        b.setp()
        if relu_shift:
            b.addi(chunk, 1 << (relu_shift - 1))
            b.mov(chunk.view(0, 8 - relu_shift), chunk.view(relu_shift, 8 - relu_shift))
            b.movi(chunk.view(8 - relu_shift, relu_shift), 0)
        isa.import_words(b, plane(p_words, 9 * ch), chunk)
    return b.build()


@lru_cache(maxsize=None)
def load_values(row: int) -> Kernel:
    """The 6 V words of the 10 keys of a fetched strip: band t -> ``v_staging + 6 (10 row + t)``."""
    b = builder(f"load_values[row {row}]")
    staging = bind(b, "v_staging")
    b.setp()
    for t in range(PATCHES):
        isa.load_tile_run(b, staging.view(V_PER_GROUP * (PATCHES * row + t), V_PER_GROUP), band=t, first_bit=0)
    return b.build()


@lru_cache(maxsize=None)
def pv(group: int) -> Kernel:
    """Output words 6 g .. 6 g + 5 of P.V: START, 100 MACs (A = P word of key j, B = V word of key j), SCALE_CLIP
    -> ``pv_results + word``; lane l = clip8((32 + sum_j P[h, j] v_j[h, e]) >> 6).

    A REPEAT of one MAC whose A operand advances by 1 (the next key's P word) and B by 6 (the next key's V words).
    """
    b = builder(f"pv[group {group}]")
    p_words, staging, results = bind(b, "p_words"), bind(b, "v_staging"), bind(b, "pv_results")
    b.setp()
    for w in range(V_PER_GROUP):
        word = V_PER_GROUP * group + w
        quad = 0 if word < HEAD_DIM else 1
        isa.start(b)
        with b.repeat(TOKENS, destination_stride=V_PER_GROUP, source_stride=1):
            isa.mac(b, plane(p_words, 100 * quad), plane(staging, w))
        isa.scale_clip(b, plane(results, word))
    return b.build()


@lru_cache(maxsize=None)
def apply() -> Kernel:
    """The 18 P.V words EXPORTed to the 2 slots of t1 (channel order ``apply_order``), the proj layer's input."""
    b = builder("apply")
    b.setp()
    export_slots(b, bind(b, "pv_results"), 18, bind(b, "t1"))
    return b.build()
