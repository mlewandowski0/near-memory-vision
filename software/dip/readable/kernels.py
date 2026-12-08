"""The kernels of one DIP S10 frame, one function per kernel, in the order the frame runs them.

What one frame computes (``software/dip/reference/reference.py``, ``Tracker.step``; all images 240 x 240)::

    s       = the frame's search code (an 8-bit descriptor; the official +1 counter)
    DESC_L  = DESC where F, s elsewhere, then every feature's DESC spread over its 11 x 11 patch     # layout
    I       = blur(image): [1,4,6,4,1]/16 per axis as four floored two-tap averages                  # response
    MAP     = sum over the 8 rays i of  (DESC_L bit i ? +1 : -1) * (I - shift(I, ray_i))
    ISO     = MAP - max of MAP over the 16-point radius-3 ring                                         # isolation
    tracked = F moved by 2 rounds of W, E, N, S strict hill climbing on 4 ISO - 4096 outside the border,
              kept where BM and ISO >= -10                                                             # tracking
    born    = isolated 5 x 5 maxima of MAP (ISO >= 31) inside the border, >= 9 px from every feature  # detection
    F       = tracked | born;  DESC = DESC_L                                                           # end

Every kernel below states its formula on whole images first, then how the array does it. Read ``layout.py`` (the
memory map) and ``regions.py`` (how an operation covers the 16 pixels of a PE, and how a shift works) first.

The kernels are written so that they produce, word for word, the program the KV260 ran
(``software/dip/cereals/kernels_rs63.hpp``); ``test_identity.py`` proves it. Where that forces an unusual sequence,
the comment says why.
"""

from __future__ import annotations

from cereals import Kernel

from layout import R, V
from regions import SETP_RESTORE, RegionKernel

# ── constants of the algorithm (setting S10; reference.py Config / kernels.hpp SETTINGS) ────────────────────────
#: The 8 descriptor rays (dy, dx): bit i of a descriptor compares the pixel with the pixel at ray i.
RAYS = ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (-2, 2), (2, -2), (2, 2))
LAYOUT_R = 5            #: a feature's descriptor is laid out over its 11 x 11 patch (radius 5)
EXCL_R = 3              #: births must clear the layout patches by 3 more pixels (>= 9 px from a feature)
PATCH_R = 2             #: 5 x 5 window of the birth maximum
BLUR_PASSES = 4         #: two-tap passes per axis: [1,4,6,4,1]/16
LMT_ROUNDS = 2          #: rounds of W, E, N, S hill climbing
#: The hill-climbing moves W, E, N, S as *source* offsets: a feature entering p comes from p + src.
LMT_SOURCES = ((0, 1), (0, -1), (1, 0), (-1, 0))
THR_ISO = 31            #: birth needs ISO >= 31
HYST = 0                #: stay bonus of a feature at its own cell (S10: none)
KTHR = -10              #: a tracked feature survives where ISO >= -10

#: The four one-pixel steps of a dilation (and of a window maximum), by direction index as in the deployed
#: generator: 0 W (take from the west neighbour: shift(.., 0, -1)), 1 E, 2 N, 3 S.
STEP = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}


def step_order(radius: int) -> list[int]:
    """Directions of a radius-``radius`` dilation or window maximum: W, E repeated ``radius`` times, then N, S."""
    return [0, 1] * radius + [2, 3] * radius


# ══ layout: the descriptor every pixel's response is read with ═══════════════════════════════════════════════════
def k_start() -> Kernel:
    """``M = F;  NF = NOT F;  I[plane 8] = 0``

    Frame start. M is the layout mask the dilation grows; NF selects the cells that take the search code. The image
    gets a zero ninth plane because the blur and the response work on 9-plane values (sums of two 8-bit pixels) and
    the 16 input loads write only planes 0..7.
    """
    k = RegionKernel("k_start")
    k.not1("NF", "F")
    k.mov1("M", "F")
    with k.all_regions(immediate=True) as b:
        b.movi(k.bit("I", 8), 0)
    return k.build()


def k_sdesc(search_code: int) -> Kernel:
    """``DESC = DESC where F, search_code elsewhere``

    Bit by bit: where bit i of the code is 1, ``DESC_i |= NF`` sets it in the feature-free cells; where it is 0,
    ``DESC_i &= F`` clears it there. Either way the features keep their bit.

    The code is an immediate of the program, so this kernel is rebuilt by the host for every frame and uploaded into
    a fixed slot of the instruction memory (25 words).
    """
    if not 0 <= search_code <= 0xFF:
        raise ValueError("the search code is 8 bits")
    k = RegionKernel("k_sdesc")
    for i in range(8):
        if (search_code >> i) & 1:
            k.or1("DESC", "NF", dst_bit=i)
        else:
            k.and1("DESC", "F", dst_bit=i)
    return k.build()


def dilation_step(direction: int, *, carry_descriptor: bool) -> Kernel:
    """One step of a dilation from one direction (0 W, 1 E, 2 N, 3 S), as its own kernel::

        take = shift(mask, step) AND NOT mask
        DESC = shift(DESC, step) where take          (layout dilation only)
        mask = mask OR take

    The layout runs it 20 times on (M, DESC): every cell within Chebyshev distance 5 of a feature takes that
    feature's descriptor; a cell already in the mask keeps its own. The birth exclusion then runs it 12 more times on
    X1 alone (the patches grown by 3 more pixels).

    Each step is a separate kernel so that the command list can interleave the steps with the 16 input loads (the
    layout does not touch the image planes): the fetch engine fills the next input slot while the array dilates.

    The descriptor is shifted *in place* (source = destination). That is safe: a cell is written only if it was
    outside the old mask and its source inside it, so no cell written by this step is read as a source by it.
    """
    mask = "M" if carry_descriptor else "X1"
    name = ("k_layout_" if carry_descriptor else "k_excl_") + "WENS"[direction]
    dy, dx = STEP[direction]
    k = RegionKernel(name)
    with k.section("take = shift(mask) AND NOT mask"):
        k.shift("T0", mask, dy, dx, 1)
        k.not1("T1", mask)
        k.and1("T0", "T1")
    if carry_descriptor:
        with k.section("DESC = shift(DESC) where take"):
            k.shift_where("T0", "DESC", "DESC", dy, dx, 8)
    with k.section("mask = mask OR take"):
        k.or1(mask, "T0")
    return k.build()


def k_m2_init() -> Kernel:
    """``X1 = M``: the birth exclusion starts from the laid-out patches (then dilated by 3)."""
    k = RegionKernel("k_m2_init")
    k.mov1("X1", "M")
    return k.build()


# ══ input ════════════════════════════════════════════════════════════════════════════════════════════════════════
def k_ldg(region: int) -> Kernel:
    """``I[region] = the frame slot`` (planes 0..7 of the image field of one region).

    The host's fetch engine has copied the sub-image ``frame[ry::4, rx::4]`` of this region into an input frame slot
    (FETCH.CHIP); one LDG per bit plane moves bit b of every PE's byte into plane b.
    """
    k = RegionKernel(f"k_ldg_{region}")
    k.builder.load_u8(k.f("I", region, bits=8))
    return k.build()


def k_ldg_border(region: int) -> Kernel:
    """``BM[region] = the frame slot`` (1 plane): the border mask, loaded once per tracker start (not per frame)."""
    k = RegionKernel(f"k_ldg_bm_{region}")
    k.builder.load_u8(k.f("BM", region))
    return k.build()


def k_init() -> Kernel:
    """Every plane of every region := 0 (once per tracker start, before the border-mask loads)."""
    k = RegionKernel("k_init")
    with k.all_regions(immediate=True) as b:
        b.movi(k.f("REGION", bits=32), 0)     # planes 0..31 (one instruction sweeps at most 32 planes)
    with k.all_regions(immediate=True) as b:
        b.movi(k.f("REGION", first=32), 0)    # planes 32..62
    return k.build()


# ══ response ═════════════════════════════════════════════════════════════════════════════════════════════════════
def k_blur() -> Kernel:
    """``I = blur(I)``: along x then y, four passes ``I = floor((I + shift(I, d)) / 2)``, d = +1, -1, +1, -1.

    Four floored two-tap averages per axis give the [1,4,6,4,1]/16 binomial, floored as the reference does. Per pass:
    ``P = shift(I)`` over 9 planes (I's ninth plane is 0, so P's is too), ``P += I`` (at most 510: 9 planes exact),
    and ``I = P >> 1`` is a copy of P's planes 1..8 into I's planes 0..7.
    """
    k = RegionKernel("k_blur")
    for axis, name in ((1, "x"), (0, "y")):
        for p in range(BLUR_PASSES):
            d = 1 if p % 2 == 0 else -1
            with k.section(f"blur {name} pass {p + 1}"):
                k.shift("P", "I", d if axis == 0 else 0, d if axis == 1 else 0, 9)
                with k.all_regions(ends_in_carry=True) as b:
                    b.add(k.f("P", bits=9), k.f("I", bits=9))
                with k.all_regions() as b:
                    b.mov(k.f("I", bits=8), k.f("P", first=1, bits=8))
    return k.build()


def _response_term(k: RegionKernel, ray: int) -> None:
    """``MAP += (DESC bit ray ? +1 : -1) * (I - shifted)``, with the shifted image already in P.

    Formed in place in P: ``P = P - I = -(I - shifted)`` over 9 planes (|.| <= 255: exact), sign-extended to 12;
    ``MAP += P`` adds the term with the minus sign; where the descriptor bit is set, ``MAP -= 2 P`` flips it to plus.
    ``2 P`` has a zero least-significant bit, so it is applied as ``MAP[planes 1..11] -= P[planes 0..10]``: no
    shifted copy of P is needed.
    """
    with k.all_regions(ends_in_carry=True) as b:
        b.sub(k.f("P", bits=9), k.f("I", bits=9))
    with k.all_regions() as b:
        b.sext(k.f("P", first=9, bits=3), k.f("P"), source_bit=8)
    with k.all_regions(ends_in_carry=True) as b:
        b.add(k.f("MAP", bits=12), k.f("P", bits=12))
    with k.where("DESC", ray, ends_in_carry=True) as b:
        b.sub(k.f("MAP", first=1, bits=11), k.f("P", bits=11))


def k_response() -> Kernel:
    """``MAP = sum_i (DESC bit i ? +1 : -1) * (I - shift(I, ray_i))`` over the 8 rays; plane 12 = the sign.

    ``|MAP| <= 8 x 255 = 2040 < 2048``, so 12 planes are exact; plane 12 is a copy of the sign for the 13-plane
    comparisons of isolation and detection. The four axial rays shift I straight into P (a shift by 3 pixels is one
    single-axis shift, since 3 <= R = 4). The four diagonal rays shift I by dy = -2 / +2 into Q once, then Q by
    dx = -2 / +2 into P: a two-axis shift as two single-axis ones, sharing the vertical one.
    """
    k = RegionKernel("k_response")
    with k.all_regions(immediate=True) as b:
        b.movi(k.f("MAP", bits=12), 0)
    for i in range(4):
        dy, dx = RAYS[i]
        with k.section(f"ray {i} ({dy:+d},{dx:+d})"):
            k.shift("P", "I", dy, dx, 9)
            _response_term(k, i)
    for row in (-2, 2):
        with k.section(f"diagonal rays: Q = shift(I, {row:+d}, 0)"):
            k.shift("Q", "I", row, 0, 9)
        for i in range(4, 8):
            dy, dx = RAYS[i]
            if dy != row:
                continue
            with k.section(f"ray {i} ({dy:+d},{dx:+d})"):
                k.shift("P", "Q", 0, dx, 9)
                _response_term(k, i)
    with k.all_regions() as b:
        b.sext(k.bit("MAP", 12), k.f("MAP", bits=12), source_bit=11)
    return k.build()


# ══ isolation ════════════════════════════════════════════════════════════════════════════════════════════════════
def k_isomax() -> Kernel:
    """``ANN = max of MAP over the 16-point ring {(+-3, -1..1), (-1..1, +-3), (+-2, +-2)}``

    Built from three pieces, each a maximum of shifted copies (``RegionKernel.max_into``):

    * rows: ``MXI = max of MAP over dx = -1..1``, shifted by dy = +3 and -3 (6 points);
    * columns: ``MXI = max of MAP over dy = -1..1``, shifted by dx = +3 and -3 (6 points);
    * diagonals: ``MXI = shift(MAP, +-2, 0)``, shifted by dx = +-2 (4 points).

    The isolation reads the map before the border sentinel is applied (k_mask_map comes later). This kernel is the
    peak of the layout: 63 live planes (MAP, ANN, MXI, SCI, X1, DESC, F, BM).
    """
    k = RegionKernel("k_isomax")
    with k.section("row maximum, dx -1..1"):
        with k.all_regions() as b:
            b.mov(k.f("MXI"), k.f("MAP"))
        for d in (-1, 1):
            k.max_shifted("MXI", "MXI", 0, d, "SCI")
    with k.section("ring points (+-3, -1..1)"):
        k.shift("ANN", "MXI", 3, 0, 13)
        k.max_shifted("ANN", "MXI", -3, 0, "SCI")
    with k.section("column maximum, dy -1..1"):
        with k.all_regions() as b:
            b.mov(k.f("MXI"), k.f("MAP"))
        for d in (-1, 1):
            k.max_shifted("MXI", "MXI", d, 0, "SCI")
    with k.section("ring points (-1..1, +-3)"):
        k.max_shifted("ANN", "MXI", 0, 3, "SCI")
        k.max_shifted("ANN", "MXI", 0, -3, "SCI")
    for dy in (-2, 2):
        with k.section(f"ring points ({dy:+d}, +-2)"):
            k.shift("MXI", "MAP", dy, 0, 13)
            for dx in (-2, 2):
                k.max_shifted("ANN", "MXI", 0, dx, "SCI")
    return k.build()


def k_gate(thr_iso: int = THR_ISO) -> Kernel:
    """``ISO = MAP - ANN`` (in place in ANN);  ``CGATE = ISO >= thr_iso``

    ``ANN = -ANN; ANN += MAP`` forms ISO without a temporary (|ISO| <= 4080: 13 planes exact). The comparison is the
    sign of ``GT = ISO - thr_iso`` over 14 planes (ISO sign-extended by one plane first, so the subtraction cannot
    overflow).
    """
    k = RegionKernel("k_gate")
    with k.section("ISO = MAP - ANN"):
        with k.all_regions(ends_in_carry=True) as b:
            b.neg(k.f("ANN"), k.f("ANN"))
        with k.all_regions(ends_in_carry=True) as b:
            b.add(k.f("ANN"), k.f("MAP"))
    with k.section("CGATE = ISO >= thr_iso"):
        with k.all_regions() as b:
            b.mov(k.f("GT", bits=13), k.f("ANN"))
        with k.all_regions() as b:
            b.sext(k.bit("GT", 13), k.f("GT", bits=13))
        with k.all_regions(immediate=True, ends_in_carry=True) as b:
            b.subi(k.f("GT"), thr_iso)
        k.not1("CGATE", "GT", src_bit=13)
    return k.build()


# ══ tracking ═════════════════════════════════════════════════════════════════════════════════════════════════════
def _predicated_immediate(k: RegionKernel, condition: str, dst: str, first: int, bits: int, value: int, *,
                          op: str, invert: bool) -> None:
    """``dst[first .. first + bits - 1] op= value`` where ``condition`` (NOT condition with ``invert``), region by
    region, without a loop.

    A REPEAT could not do it: an immediate operation needs source stride 0 (its source field is the immediate), but
    the MOVP in the same body needs source stride 63 to read each region's condition. So the 16 regions are written
    out: MOVP, (INVP), the operation; then one SETP.
    """
    b = k.builder
    for r in range(V):
        b.predicate_from(k.bit(condition, region=r))
        if invert:
            b.invp()
        target = k.f(dst, r, first=first, bits=bits)
        {"sub": b.subi, "add": b.addi}[op](target, value)
    b.setp(label=SETP_RESTORE)


def k_trk(hyst: int = HYST, kthr: int = KTHR) -> Kernel:
    """``PARK = BM AND ISO >= kthr``;  ``TRK = 2 (ISO + (hyst >> 2) F - 1024 NOT BM) + [hyst & 3 != 0] F``

    PARK is the survival test, computed now while ISO is intact and applied after the move (k_track).

    TRK is the hill-climbing objective. The reference climbs on ``4 ISO + hyst F - 4096 NOT BM``; this program keeps an
    order-equivalent value in 16 planes instead of 17 (``tracking_objective``): with ``X = ISO + (hyst >> 2) F - 1024
    NOT BM``, the reference objective is ``4 X + (hyst & 3) F`` and this one ``2 X + [hyst & 3 != 0] F``. Two cells
    with different X compare the same way under both (the bonus is smaller than the step of X), and two cells with
    equal X compare by F under both. The climb uses only strict comparisons, so every move is the same.

    Planes: TRK[1..13] = ISO, sign-extended to plane 15; TRK[0] = F (or 0); then -1 on planes 11..15 (= -2048) where
    NOT BM; then + (hyst >> 2) on planes 1..15 where F (S10 has hyst = 0, so neither bonus is emitted).
    A negative kthr is emitted as an ADDI of |kthr|: the immediate field is 10 bits, zero-extended.
    """
    k = RegionKernel("k_trk")
    with k.section("PARK = BM AND ISO >= kthr"):
        with k.all_regions() as b:
            b.mov(k.f("GT", bits=13), k.f("ANN"))
        with k.all_regions() as b:
            b.sext(k.bit("GT", 13), k.f("GT", bits=13))
        with k.all_regions(immediate=True, ends_in_carry=True) as b:
            if kthr < 0:
                b.addi(k.f("GT"), -kthr)
            else:
                b.subi(k.f("GT"), kthr)
        k.not1("PARK", "GT", src_bit=13)
        k.and1("PARK", "BM")
    with k.section("TRK = 2 ISO (+ bonus) - 2048 outside the border"):
        with k.all_regions() as b:
            b.mov(k.f("TRK", first=1, bits=13), k.f("ANN"))
        with k.all_regions() as b:
            b.sext(k.f("TRK", first=14, bits=2), k.f("TRK", first=1, bits=13))
        if hyst & 3:
            k.mov1("TRK", "F")
        else:
            with k.all_regions(immediate=True) as b:
                b.movi(k.bit("TRK", 0), 0)
        _predicated_immediate(k, "BM", "TRK", 11, 5, 1, op="sub", invert=True)
        if hyst >> 2:
            _predicated_immediate(k, "F", "TRK", 1, 15, hyst >> 2, op="add", invert=False)
    return k.build()


def tracking_objective(iso: int, feature: bool, inside: bool, hyst: int = HYST) -> int:
    """TRK of one cell as the program stores it (for the order-equivalence argument of ``k_trk``)."""
    x = iso + (hyst >> 2) * feature - 1024 * (not inside)
    return 2 * x + (1 if (hyst & 3) and feature else 0)


def k_lmt_flags() -> Kernel:
    """``G_d = BM AND TRK > shift(TRK, src_d)`` for the moves d = W, E, N, S (strict: a tie never moves).

    The comparison is the sign of ``SC16 = shift(TRK, src_d) - TRK`` over 16 planes (|.| <= 18,879: exact).
    Computed once, before the climb: the objective does not change while the features move.
    """
    k = RegionKernel("k_lmt_flags")
    for d, (dy, dx) in enumerate(LMT_SOURCES):
        with k.section(f"G_{'WENS'[d]}"):
            k.shift("SC16", "TRK", dy, dx, 16)
            with k.all_regions(ends_in_carry=True) as b:
                b.sub(k.f("SC16"), k.f("TRK"))
            k.mov1("G", "SC16", dst_bit=d, src_bit=15)
            k.and1("G", "BM", dst_bit=d)
    return k.build()


def k_lmt(rounds: int = LMT_ROUNDS) -> Kernel:
    """``CTRK = F``, then ``rounds`` rounds of the moves d = W, E, N, S::

        TIN  = shift(CTRK, src_d) AND G_d       features that move into p
        TOUT = shift(TIN, -src_d)               the cells they left
        CTRK = (CTRK AND NOT TOUT) OR TIN       a cell that keeps its feature and receives another absorbs it
    """
    k = RegionKernel("k_lmt")
    k.mov1("CTRK", "F")
    for it in range(rounds):
        for d, (dy, dx) in enumerate(LMT_SOURCES):
            with k.section(f"round {it + 1} move {'WENS'[d]}"):
                k.shift("TIN", "CTRK", dy, dx, 1)
                k.and1("TIN", "G", src_bit=d)
                k.shift("TOUT", "TIN", -dy, -dx, 1)
                k.not1("TNOT", "TOUT")
                k.and1("CTRK", "TNOT")
                k.or1("CTRK", "TIN")
    return k.build()


def k_track() -> Kernel:
    """``CTRK = CTRK AND PARK``: a moved feature survives where BM and ISO >= kthr at its new cell."""
    k = RegionKernel("k_track")
    k.and1("CTRK", "PARK")
    return k.build()


# ══ detection ════════════════════════════════════════════════════════════════════════════════════════════════════
def k_mask_map() -> Kernel:
    """``MAP = -2048 where NOT BM``

    After isolation and tracking, which read the unmasked map. In the 13-plane signed field, -2048 is planes 0..10 = 0
    and planes 11, 12 = 1. Every in-border value is >= -2040, so the sentinel never wins a maximum or an equality
    test inside the border. Written region by region for the reason given in ``_predicated_immediate``.
    """
    k = RegionKernel("k_mask_map")
    b = k.builder
    for r in range(V):
        b.predicate_from(k.bit("BM", region=r))
        b.invp()
        b.movi(k.f("MAP", r, bits=11), 0)
        b.movi(k.f("MAP", r, first=11, bits=2), 0b11)
    b.setp(label=SETP_RESTORE)
    return k.build()


def k_max() -> Kernel:
    """``MX = 5 x 5 maximum of MAP``: ``MX = MAP``, then ``MX = max(MX, shift(MX, step))`` for the steps
    W, E, W, E, N, S, N, S (two one-pixel dilations per direction give the radius-2 window)."""
    k = RegionKernel("k_max")
    with k.all_regions() as b:
        b.mov(k.f("MX"), k.f("MAP"))
    for direction in step_order(PATCH_R):
        dy, dx = STEP[direction]
        with k.section(f"step {'WENS'[direction]}"):
            k.max_shifted("MX", "MX", dy, dx, "SC")
    return k.build()


def k_detect() -> Kernel:
    """``NEWP = (MAP == MX) AND BM AND NOT X1 AND CGATE``

    A birth is a 5 x 5 maximum inside the border, outside the exclusion (>= 9 px from every feature of the frame
    start) and isolated (ISO >= thr_iso). ``MAP == MX`` is ``MX ^= MAP`` followed by the OR of its 13 planes into
    plane 0 (12 one-plane ORs), whose complement is the equality.
    """
    k = RegionKernel("k_detect")
    with k.section("MAP == MX"):
        with k.all_regions() as b:
            b.xor(k.f("MX"), k.f("MAP"))
        for plane in range(1, 13):
            k.or1("MX", "MX", src_bit=plane)
        k.not1("NEWP", "MX")
    with k.section("AND BM AND NOT X1 AND CGATE"):
        k.and1("NEWP", "BM")
        k.not1("MX", "X1", dst_bit=1)          # plane 1 of MX is free again: NOT X1
        k.and1("NEWP", "MX", src_bit=1)
        k.and1("NEWP", "CGATE")
    return k.build()


def k_end() -> Kernel:
    """``F = CTRK OR NEWP``. DESC needs no update: a newborn lies outside X1, which contains the layout patches, so
    its DESC is already this frame's search code, which S10 keeps as the newborn's descriptor."""
    k = RegionKernel("k_end")
    k.mov1("F", "CTRK")
    k.or1("F", "NEWP")
    return k.build()


# ══ readback ═════════════════════════════════════════════════════════════════════════════════════════════════════
def k_stg_features(first_region: int) -> Kernel:
    """Output byte of every PE: bit b = F of region ``first_region + b`` (8 regions per read-back frame).

    The 8 planes are in 8 different regions, not consecutive, so ``store_u8`` (which stores a consecutive field)
    cannot express it: each STG is emitted with the builder's ``program.stg``.
    """
    k = RegionKernel(f"k_stg_f_{first_region // 8}")
    for b in range(8):
        k.builder.program.stg(k.f("F", first_region + b).address, bit_index=b)
    return k.build()


def k_stg_descriptor(region: int) -> Kernel:
    """Output byte of every PE = DESC of one region (checking only: not part of the timed output)."""
    k = RegionKernel(f"k_stg_desc_{region}")
    k.builder.store_u8(k.f("DESC", region))
    return k.build()


def all_cached_kernels() -> dict[str, Kernel]:
    """Every kernel the host caches in instruction memory (k_sdesc is per frame and not among them)."""
    out: dict[str, Kernel] = {}
    for kern in (k_init(), k_start(), k_blur(), k_response(), k_isomax(), k_gate(), k_trk(), k_lmt_flags(), k_lmt(),
                 k_track(), k_mask_map(), k_max(), k_m2_init(), k_detect(), k_end()):
        out[kern.name] = kern
    for d in range(4):
        for carry in (True, False):
            kern = dilation_step(d, carry_descriptor=carry)
            out[kern.name] = kern
    for r in range(V):
        for kern in (k_ldg(r), k_ldg_border(r), k_stg_descriptor(r)):
            out[kern.name] = kern
    for i in range((V + 7) // 8):
        kern = k_stg_features(8 * i)
        out[kern.name] = kern
    assert R == 4
    return out
