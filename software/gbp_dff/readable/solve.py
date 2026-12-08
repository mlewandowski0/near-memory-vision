"""Stage 2, the solve: integer Gaussian belief propagation on a three-level pyramid, coarse to fine.

The model (the contract ``tools/belief_propagation/gbp_fixed.py``)
------------------------------------------------------------------
Every node holds a Gaussian belief over its depth, kept as integers: a *precision* (inverse variance) and an
*information* (precision x mean); means are depth labels x 16. A node has a unary term from its measurement
(``LU``, ``EU``) and receives one message from each of its four neighbours (precision ``LM_d``, mean ``MM_d``).
One synchronous iteration on a whole level is::

    LB = LU + sum_d LM_d          EB = EU + sum_d HM_d,  HM_d = LM_d * MM_d          MU = floor(EB / LB)
    for each direction d, with the sender = the neighbour in direction d and o = the opposite direction:
        CL = value_from(LB - LM_o, d)                 the sender's belief without what the receiver told it
        CE = value_from(EB - HM_o, d)                 (its "cavity")
        MJ = value_from(MU, d)
        A  = 256 >> k,  k = #{t in 16, 32, 64, 128, 256 : |MU - MJ| > t}     robust (Huber-like) smoothness
        LM_d' = floor(A * CL / (A + CL))              smoothness factor and cavity in series
        MM_d' = floor((CE + CL / 2) / CL)             the cavity mean, rounded

Unary terms: one prior unit at label 15.5 (LU = 1, EU = 248) plus, per observed pixel below the node,
LU += 21,333 and EU += 21,333 x 16 x label. The levels are 10 x 10, 60 x 60 and 120 x 120 (20, 40 and 5
iterations); a coarse node's unary is the sum over its pixels, and each finer level starts from the coarser
level's messages and means (a warm start), so information crosses the image in few fine iterations.

Mapping
-------
=============  ====  ========================================================================================
level          V     how a node gets its neighbour's values
=============  ====  ========================================================================================
10 x 10        1/36  one node per 6 x 6 patch, replicated in its 36 PEs; the four *corner* PEs of a patch compute
                     the four incoming messages at once (each corner's outside neighbour is the right corner of the
                     adjacent patch), and BCAST.PATCH copies each result from its corner to the whole patch
60 x 60        1     one node per PE; one NEWS move
120 x 120      4     four nodes per PE (lanes); a neighbour is another lane of the PE (no move) or one NEWS move
=============  ====  ========================================================================================

Each level has one kernel per iteration: the belief section, then the messages. The belief section alone is also a
kernel (the read-out: it leaves MU in place for the transfer to the next level or for the output).

Messages are updated in two passes, (N, S) then (W, E). A message from direction d reads the old message of the
opposite direction only (through the sender's cavity), and every HM it needs was kept by the belief section, so
in each pass the first direction's new LM is buffered until the second direction has read the old one, and
everything else is written in place. The update stays exactly synchronous.
"""

from __future__ import annotations

from cereals import ALUOps, Kernel, KernelBuilder, PatchCorner, Register

from . import arith
from . import layout as L
from .neighbours import OPPOSITE, lane_neighbour, value_from

# ── constants of the contract (gbp_fixed.py) ─────────────────────────────────────────────────────────────────────
#: Precision of one observed pixel: round(256 / (0.4 * 0.03)); the smoothness factor is 256 (LF_UNITS).
OBS_LU = 21_333
#: Every node's prior: one precision unit at label 15.5 (mean 248 in labels x 16).
PRIOR_LU, PRIOR_EU = 1, 248
#: Quotient bits: LM = floor(A CL / (A + CL)) < A <= 256 has 8; MM and MU (<= 511) have 9.
LM_QUOTIENT_BITS, MEAN_BITS = 8, 9
#: Message passes: in each, the first direction's new LM is buffered.
PASSES = (("N", "S"), ("W", "E"))
#: |MU - MJ| + 1023 in 11 planes: plane 10 is [|d| >= 1] and planes 0..9 hold |d| - 1.
DISTANCE_OFFSET = 1023


# ── restriction: 120 x 120 measurements -> 60 x 60 -> 10 x 10 ──────────────────────────────────────────────────
def _pixel_unary_restrict(b: KernelBuilder, lane: int) -> None:
    """``LU = observed ? 21,334 : 1`` and ``EU = observed ? 21,333 x 16 x label + 248 : 248`` for one lane.

    The extra SETP before the multiplication is redundant (the predicate is already all ones); it is the label
    marker of the deployed ``Ops.umul`` macro and is kept for word identity.
    """
    s = L.RESTRICT
    b.setp()
    arith.zero(b, s.lu)
    b.predicate_from(L.OBSERVED[lane]).mov(s.lu, s.obs_lu)
    b.setp().addi(s.lu, PRIOR_LU)
    b.setp(label="measurement information 21333 * z: shift-add multiply (XOP)")
    arith.multiply(b, s.measurement, s.obs_lu, L.LABEL[lane])
    arith.zero(b, s.eu)
    b.predicate_from(L.OBSERVED[lane]).mov(s.eu.view(4, 20), s.measurement)   # x 16: four planes up
    b.setp().addi(s.eu, PRIOR_EU)


def _patch_sum(b: KernelBuilder, dst: Register, src: Register, prior: int) -> None:
    """``dst = prior + sum over each 6 x 6 patch of (src - prior)``, the result in all 36 PEs of the patch.

    Row sums first: five times ``next = value + (column != 0 ? running from the west : 0)``, so the patch's east
    column holds each row's sum (the mask stops the sum at the patch edge). Then the same five times towards row 0
    with the row sums, so the NE corner holds the patch total, and BCAST.PATCH copies it to the patch.
    """
    s, w = L.RESTRICT, dst.bits
    running, shifted, nxt, rows, value = (r.view(0, w) for r in (s.running, s.shifted, s.next_sum, s.row_sums,
                                                                  s.value))
    b.setp(label=f"patch sum into {dst.name}")
    arith.zero(b, value.view(src.bits, w - src.bits))               # value = src, zero-extended
    b.mov(value.view(0, src.bits), src)
    b.subi(value, prior)
    b.mov(running, value)
    for _ in range(5):
        b.setp()
        value_from(b, shifted, running, "W")
        b.mov(nxt, value).predicate_from(L.NOT_COLUMN0).add(nxt, shifted)
        b.setp().mov(running, nxt)
    b.setp().mov(rows, running).mov(nxt, running)
    for _ in range(5):
        b.setp()
        value_from(b, shifted, nxt, "S")
        b.mov(running, rows).predicate_from(L.NOT_ROW5).add(running, shifted)
        b.setp().mov(nxt, running)
    b.setp().broadcast_patch(dst, nxt, corner=PatchCorner.NE)
    b.addi(dst, prior)


def restrict() -> Kernel:
    """The coarse levels' unary terms, and their messages set to zero::

        LU60 = sum of the 4 lanes' LU - 3 priors     (one 60 x 60 node = the 2 x 2 pixels of its PE)
        LU10 = patch_sum(LU60)                       (one 10 x 10 node = the 6 x 6 PEs of its patch)

    and the same for EU. The 120 x 120 unary terms are computed from (observed, label) and not kept.
    """
    s, b = L.RESTRICT, L.new_kernel("restrict")
    p10, p60 = L.PATCH_LEVEL, L.NODE_LEVEL
    b.setp(label="60x60 measurements: sum of the 4 pixels in each PE")
    arith.constant(b, s.obs_lu, OBS_LU)
    arith.zero(b, p60.lu)
    arith.zero(b, p60.eu)
    for lane in range(4):
        _pixel_unary_restrict(b, lane)
        b.op_ext(ALUOps.ADD, p60.lu, s.lu)                          # XOP: LU read zero-extended to 17 planes
        b.op_ext(ALUOps.ADD, p60.eu, s.eu)
    b.subi(p60.lu, 3 * PRIOR_LU).subi(p60.eu, 3 * PRIOR_EU)          # four lane priors -> one
    _patch_sum(b, p10.lu, p60.lu, PRIOR_LU)
    _patch_sum(b, p10.eu, p60.eu, PRIOR_EU)
    b.setp(label="patch-grid messages start at zero")
    for d in L.DIRECTIONS:
        b.movi(p10.lm[d], 0)
        b.movi(p10.mm[d], 0)
    return b.build()


# ── one level: the belief section ────────────────────────────────────────────────────────────────────────────────
class Level:
    """The fields one pyramid level reads and writes, whatever its mapping.

    ``mapping`` is "patch", "node" or "pixel"; ``lm[lane][d]`` / ``mm[lane][d]`` are the messages (one lane on the
    coarse levels); ``state`` holds LU / EU on the coarse levels; ``pixels`` the 120 x 120 extras.
    """

    def __init__(self, name: str, mapping: str, lm: list[dict[str, Register]], mm: list[dict[str, Register]],
                 scratch: L.MessageScratch, state: L.LevelState | None = None, pixels: L.PixelScratch | None = None):
        self.name, self.mapping, self.lm, self.mm, self.s = name, mapping, lm, mm, scratch
        self.state, self.pixels = state, pixels
        self.lanes = len(lm)

    def lb(self, lane: int) -> Register:
        return self.s.lb_padded[lane].view(0, self.s.lb_bits, name=f"LB{lane}")

    def mu_wide(self, lane: int) -> Register:
        """The mean read 10 planes wide (a zero plane on top), as MJ - MU needs it."""
        return self.s.mu_padded[lane] if self.s.mu_padded else self.s.mu[lane]


def patch_level() -> Level:
    """10 x 10, one node per patch (V = 1/36)."""
    state = L.PATCH_LEVEL
    return Level("patch_grid", "patch", [state.lm], [state.mm], L.PATCH_SCRATCH, state=state)


def node_level() -> Level:
    """60 x 60, one node per PE (V = 1)."""
    state = L.NODE_LEVEL
    return Level("nodes", "node", [state.lm], [state.mm], L.NODE_SCRATCH, state=state)


def pixel_level() -> Level:
    """120 x 120, four nodes per PE (V = 4); its unary terms are recomputed, so it has no ``state``."""
    return Level("pixels", "pixel", list(L.PIXEL_LM), list(L.PIXEL_MM), L.PIXEL_SCRATCH.common,
                 pixels=L.PIXEL_SCRATCH)


def _pixel_unary(b: KernelBuilder, level: Level, lane: int) -> None:
    """The 120 x 120 unary terms, recomputed in every belief update (they are not stored)::

        LB = observed ? PRIOR_LU + OBS_LU : PRIOR_LU
        EB = observed ? (PRIOR_EU >> 4) + OBS_LU * label : (PRIOR_EU >> 4),  then x 16 + (PRIOR_EU & 15)

    Each select is one three-address ADD (XOP): PEs where the predicate is off write the constant unchanged.
    The duplicated SETP at the start comes from two nested deployed macros (word identity).
    """
    p, eb = level.pixels, level.s.eb[lane]
    b.setp(label="measurement information 21333 * z: shift-add multiply (XOP)")
    arith.multiply(b, p.measurement, p.obs_lu, L.LABEL[lane])
    b.predicate_from(L.OBSERVED[lane])
    b.op_ext(ALUOps.ADD, p.prior_lu, p.obs_lu, into=level.lb(lane))
    b.op_ext(ALUOps.ADD, p.prior_eu_high, p.measurement, into=eb.view(4, eb.bits - 4))
    b.setp()
    b.movi(eb.view(0, 4), PRIOR_EU & 15)


def _belief(b: KernelBuilder, level: Level) -> None:
    """Per node: ``LB = LU + sum LM``, ``HM_d = LM_d * MM_d`` (kept), ``EB = EU + sum HM``, ``MU = EB / LB``."""
    s = level.s
    b.setp(label=f"{level.name}: zero padding planes")
    for pad in s.zero_planes():
        arith.zero(b, pad)
    if level.pixels is not None:
        p = level.pixels
        arith.constant(b, p.obs_lu, OBS_LU)
        b.movi(p.prior_lu, PRIOR_LU)
        b.movi(p.prior_eu_high, PRIOR_EU >> 4)
    for lane in range(level.lanes):
        lb, eb = level.lb(lane), s.eb[lane]
        b.setp(label=f"{level.name} lane {lane}: belief")
        if level.pixels is not None:
            _pixel_unary(b, level, lane)
        for i, d in enumerate(L.DIRECTIONS):
            hm, lm = s.hm[(lane, d)], level.lm[lane][d]
            # LM and HM are read zero-extended by XOP. On a coarse level the first term is three-address
            # (LB = LU + LM_N), so LU is never copied.
            if level.state is not None and i == 0:
                b.op_ext(ALUOps.ADD, level.state.lu, lm, into=lb)
            else:
                b.op_ext(ALUOps.ADD, lb, lm)
            arith.message_information(b, hm, lm, level.mm[lane][d])
            if level.state is not None and i == 0:
                b.op_ext(ALUOps.ADD, level.state.eu, hm, into=eb)
            else:
                b.op_ext(ALUOps.ADD, eb, hm)
        b.mov(s.mm_dividend.view(0, s.eb_bits), eb)                  # MU = EB / LB, 9 quotient bits
        arith.zero(b, s.mm_dividend.view(s.eb_bits, s.mm_dividend.bits - s.eb_bits))
        arith.divide(b, s.mu[lane], s.mm_dividend, s.lb_padded[lane], MEAN_BITS)


# ── one level: the new message, once the sender's cavity has arrived ────────────────────────────────────────────
def _huber_and_divide(b: KernelBuilder, s: L.MessageScratch, mu: Register, mj: Register, new_lm: Register,
                      new_mm: Register) -> None:
    """With CL in ``s.cl`` (zero planes above) and CE in ``s.mm_dividend``: the Huber weight, then LM and MM.

    1. ``|MJ - MU|`` and the five Huber flags ``|d| > 16, 32, 64, 128, 256`` as a thermometer code ``U``
       (``U[m]`` = flag ``5 - m``, ``U[5] = 1``): with ``t = |d| + 1023`` in 11 planes, plane 10 is ``|d| >= 1``
       and ``|d| > 16 x 2^(j-1)`` is "``|d| - 1`` has a 1 in plane ``3 + j`` or above" (``|d| <= 496``), a running
       OR of single planes.
    2. ``H = U ^ (U << 1)`` is one-hot: ``H[m] = [k == 5 - m]`` where ``k`` = the number of flags set.
       So ``A = 256 >> k = H << 3``, and ``D = CL + A`` is one ADD of ``H`` at plane 3.
    3. ``A * CL = CL << (8 - k)`` by three predicated three-address moves, by 1, 2 and 4 planes, selected by the
       bits of ``k``: each reads the previous frame either in place or shifted (``C = pred ? src : dst`` with ``src``
       and ``dst`` two views of one frame), so every plane written is fresh and no PE needs a variable shift.
    4. ``LM = floor(A CL / D)`` (8 quotient bits) and ``MM = floor((CE + CL / 2) / CL)`` (9).
    """
    lb = s.lb_bits
    t, u, h = s.distance, s.thermometer, s.one_hot
    b.setp()
    b.op_ext(ALUOps.SUB, mj, mu, into=s.difference)              # MJ - MU (10 planes; MU read zero-extended)
    b.abs(t.view(0, 10), s.difference)
    b.movi(t.view(10, 1), 0)
    b.addi(t, DISTANCE_OFFSET)
    b.movi(u, 0)
    b.predicate_from(t, bit=10)                                  # flags only where |d| >= 1
    b.mov(u.view(0, 1), t.view(8, 1))
    for j in range(4, 0, -1):                                    # U[5 - j] = U[4 - j] or t[3 + j]
        b.mov(u.view(5 - j, 1), u.view(4 - j, 1))
        b.or_(u.view(5 - j, 1), t.view(3 + j, 1))
    b.setp()
    b.movi(u.view(5, 1), 1)
    # H[0] = U[0]; H[1:6] = U[0:5] ^ U[1:6] (three-address XOR). The destination field is the lower window, so
    # a model that runs the operation in place and then copies it (the C++ host simulator) reads no plane it
    # has already overwritten.
    b.mov(h.view(0, 1), u.view(0, 1))
    b.xop(into=h.view(1, 5))
    b.xor(u.view(0, 5), u.view(1, 5))
    # A * CL = CL << (8 - k), k = b0 + 2 b1 + 4 b2: three shifts between frames.
    b.evaluate_predicate(ALUOps.OR, h, h, left_bit=4, right_bit=2)
    b.or_predicate(h, bit=0)                                     # b0 = [k in {1, 3, 5}]
    b.xop(into=s.shift_a.view(2, lb + 1))                        # = b0 ? CL : CL << 1
    b.mov(s.cl_frame.view(0, lb + 1), s.cl_frame.view(1, lb + 1))
    b.evaluate_predicate(ALUOps.OR, h, h, left_bit=3, right_bit=2)   # b1 = [k in {2, 3}]
    b.xop(into=s.shift_b.view(5, lb + 3))                        # = b1 ? previous : previous << 2
    b.mov(s.shift_a.view(0, lb + 3), s.shift_a.view(2, lb + 3))
    b.predicate_from(u, bit=1)                                   # b2 = [k >= 4]
    b.xop(into=s.lm_dividend)                                    # = b2 ? previous << 1 : previous << 5
    b.mov(s.shift_b.view(0, lb + 10), s.shift_b.view(4, lb + 10))
    b.setp()
    d = s.lm_divisor
    b.mov(d.view(0, 3), s.cl.view(0, 3))                         # D = CL + A, A = H << 3
    b.op_ext(ALUOps.ADD, s.cl.view(3, lb), h, into=d.view(3, lb))
    arith.divide(b, new_lm, s.lm_dividend, d, LM_QUOTIENT_BITS)
    b.movi(new_lm.view(8, 1), 0)                                 # LM has 8 quotient bits; its plane 8 is zero
    rest = s.mm_dividend.bits - s.eb_bits
    arith.zero(b, s.mm_dividend.view(s.eb_bits, rest))
    b.add(s.mm_dividend.view(0, lb + 9), s.cl.view(1, lb + 9))   # CE + (CL >> 1): CL read one plane up
    arith.divide(b, new_mm, s.mm_dividend, s.cl.view(0, lb + 2), MEAN_BITS)


def _message(b: KernelBuilder, level: Level, lane: int, d: str, new_lm: Register, new_mm: Register) -> None:
    """The message ``lane`` receives from direction ``d`` (60 x 60 and 120 x 120 levels).

    The sender's cavity ``CL = LB - LM_o``, ``CE = EB - HM_o`` is computed where the sender lives (three-address
    SUBs, HM kept from the belief), then moved one PE if the sender is in the adjacent PE, with its mean MJ.
    """
    s = level.s
    o = OPPOSITE[d]
    sender, outside = lane_neighbour(lane, d) if level.mapping == "pixel" else (0, True)
    cl_at = s.cavity_lb if outside else s.cl.view(0, s.lb_bits)
    ce_at = s.cavity_eb if outside else s.mm_dividend.view(0, s.eb_bits)
    b.setp(label=f"{level.name} lane {lane} from {d}: sender cavity ({'external' if outside else 'same PE'})")
    b.op_ext(ALUOps.SUB, level.lb(sender), level.lm[sender][o], into=cl_at)
    b.op_ext(ALUOps.SUB, s.eb[sender], s.hm[(sender, o)], into=ce_at)
    if outside:
        value_from(b, s.cl.view(0, s.lb_bits), s.cavity_lb, d)
        value_from(b, s.mm_dividend.view(0, s.eb_bits), s.cavity_eb, d)
        if level.mapping == "pixel":
            value_from(b, s.mj, level.mu_wide(sender), d)       # 10 planes: the zero plane comes along
        else:
            value_from(b, s.mj.view(0, 9), s.mu[sender], d)     # plane 9 of MJ was zeroed by the belief
        mj = s.mj
    else:
        mj = level.mu_wide(sender)
    _huber_and_divide(b, s, s.mu[lane], mj, new_lm, new_mm)


def _messages_direct(b: KernelBuilder, level: Level) -> None:
    """All four messages of every node of the 60 x 60 or 120 x 120 level, in two passes."""
    s = level.s
    buffers = level.pixels.new_lm if level.pixels is not None else (s.new_lm,)
    for first, second in PASSES:
        for lane in range(level.lanes):
            _message(b, level, lane, first, buffers[lane], level.mm[lane][first])
        for lane in range(level.lanes):
            _message(b, level, lane, second, level.lm[lane][second], level.mm[lane][second])
        b.setp(label=f"{level.name}: commit {first}")
        for lane in range(level.lanes):
            b.mov(level.lm[lane][first], buffers[lane])


#: Patch-grid corner roles: the corner PE that computes the message from each direction, and the message that the
#: same PE leaves out of its cavity when it acts as the *sender* for the adjacent patch. The receiver's NEWS
#: neighbour across the patch edge is exactly the corner holding the matching sender role (e.g. the NW corner
#: receives from N, and the PE north of it is the SW corner of the patch above, whose cavity excludes LM_S).
CORNERS = {  # corner: (receives from, leaves out of its cavity, row mask, column mask, BCAST corner)
    "NW": ("N", "W", 0b000001, 0b000001, PatchCorner.NW),
    "NE": ("E", "N", 0b000001, 0b100000, PatchCorner.NE),
    "SW": ("W", "S", 0b100000, 0b000001, PatchCorner.SW),
    "SE": ("S", "E", 0b100000, 0b100000, PatchCorner.SE),
}


def _messages_corners(b: KernelBuilder, level: Level) -> None:
    """All four messages of the 10 x 10 patch grid at once, one per corner PE, then broadcast to the patch.

    Every PE of a patch holds the same node, so the four corners can each play one direction: a corner computes
    the cavity it would send across its two outer edges, receives the cavity of the adjacent patch's corner by one
    NEWS move, computes one new message, and BCAST.PATCH copies the four results to all 36 PEs. The other 32 PEs
    compute the NW role's values too, which are never used. The new values are written in place only by the
    broadcasts at the end, after every corner has read the old ones.
    """
    s, state = level.s, level.state
    lb, eb, mu = level.lb(0), s.eb[0], s.mu[0]
    b.setp(label=f"{level.name}: sender cavity per corner role")
    b.mov(s.corner_lm, level.lm[0]["W"])                        # every PE: the NW role ...
    b.mov(s.corner_hm, s.hm[(0, "W")])
    for corner in ("NE", "SW", "SE"):                            # ... then each other corner its own
        _, leave_out, rows, columns, _ = CORNERS[corner]
        b.predicate_immediate(ALUOps.AND, rows, columns)
        b.mov(s.corner_lm, level.lm[0][leave_out])
        b.mov(s.corner_hm, s.hm[(0, leave_out)])
    b.setp()
    b.op_ext(ALUOps.SUB, lb, s.corner_lm, into=s.cavity_lb)
    b.op_ext(ALUOps.SUB, eb, s.corner_hm, into=s.cavity_eb)
    for corner in ("NW", "NE", "SW", "SE"):
        receive, _, rows, columns, _ = CORNERS[corner]
        b.predicate_immediate(ALUOps.AND, rows, columns)
        value_from(b, s.cl.view(0, s.lb_bits), s.cavity_lb, receive)
        value_from(b, s.mm_dividend.view(0, s.eb_bits), s.cavity_eb, receive)
        value_from(b, s.mj.view(0, 9), mu, receive)
    b.setp()
    _huber_and_divide(b, s, mu, s.mj, s.new_lm, s.new_mm)
    b.setp(label=f"{level.name}: corners -> all 36 PEs")
    for corner in ("NW", "NE", "SW", "SE"):
        receive, _, _, _, bcast = CORNERS[corner]
        b.broadcast_patch(state.lm[receive], s.new_lm, corner=bcast)
        b.broadcast_patch(state.mm[receive], s.new_mm, corner=bcast)


def level_kernel(level: Level, *, messages: bool) -> Kernel:
    """One iteration of a level (``messages=True``), or its belief section alone (the read-out)."""
    b = L.new_kernel(f"{level.name}.{'iteration' if messages else 'belief'}")
    _belief(b, level)
    if messages:
        if level.mapping == "patch":
            _messages_corners(b, level)
        else:
            _messages_direct(b, level)
    return b.build()


# ── transfers between levels, and the output ────────────────────────────────────────────────────────────────────
def patch_to_nodes() -> Kernel:
    """Warm start of the 60 x 60 level from the 10 x 10 one (``gbp_fixed.warm_start``)::

        LM60_d = LM10_d of the node's patch           (already in the PE: the patch grid is replicated)
        MM60_d = value_from(MU10, d)                  (the neighbouring PE's copy of its patch mean)
    """
    b = L.new_kernel("patch_to_nodes")
    b.setp(label="warm-start 60x60 from the patch grid")
    for d in L.DIRECTIONS:
        b.mov(L.NODE_LEVEL.lm[d], L.PATCH_LEVEL.lm[d])
        value_from(b, L.NODE_LEVEL.mm[d], L.PATCH_LEVEL.mu, d)
    return b.build()


def nodes_to_pixels() -> Kernel:
    """Warm start of the 120 x 120 level from the 60 x 60 one: ``LM120_d = LM60_d``, ``MM120_d`` = the 60 x 60 mean
    of the node that holds the pixel's neighbour in direction d (this PE's own mean, or one NEWS move)."""
    b = L.new_kernel("nodes_to_pixels")
    b.setp(label="warm-start 120x120 from 60x60")
    for lane in range(4):
        for d in L.DIRECTIONS:
            b.mov(L.PIXEL_LM[lane][d], L.NODE_LEVEL.lm[d])
            if lane_neighbour(lane, d)[1]:
                value_from(b, L.PIXEL_MM[lane][d], L.NODE_LEVEL.mu, d)
            else:
                b.mov(L.PIXEL_MM[lane][d], L.NODE_LEVEL.mu)
    return b.build()


def store(lane: int) -> Kernel:
    """Output lane ``lane``: ``byte = (MU >> 1) & 255`` (eighths of a label), one STG per bit, into the capture
    buffer, which the host's UNLOAD.DRAM streams out. The four lanes leave as four 60 x 60 frames."""
    b = L.new_kernel(f"store{lane}")
    b.setp(label=f"store lane {lane}")
    b.store_u8(L.PIXEL_SCRATCH.common.mu[lane].view(1, 8))
    return b.build()
