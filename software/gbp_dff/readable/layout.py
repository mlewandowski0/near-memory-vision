"""The memory map of GBP-DFF: which bit planes of every PE's 1,024-plane memory hold which value.

How a value is stored
---------------------
Every PE has 1,024 one-bit planes. A ``b``-bit number occupies ``b`` consecutive planes, least significant bit first,
and the same planes in every PE: a *field* (``cereals.Register``) is therefore a whole image of numbers, one per PE.
An instruction names a field by its first plane and its width.

The 120 x 120 image and the 60 x 60 array
-----------------------------------------
The array has 60 x 60 PEs; the image is 120 x 120 pixels. PE (py, px) holds the four pixels (2py + a, 2px + b) of its
2 x 2 block, and each of the four is a *lane*: lane ``2a + b`` (``LANES``). A field written once per lane is therefore
four 60 x 60 images, the four polyphase components of the 120 x 120 image.

The three pyramid levels use three *mappings* of nodes to PEs (the paper's virtual patching, V pixels per PE):

====================  =========  ===============================================================================
level                 V          where one node lives
====================  =========  ===============================================================================
10 x 10 patch grid    1/36       one node per 6 x 6-PE patch, its value replicated in all 36 PEs of the patch
60 x 60               1          one node per PE
120 x 120             4          four nodes per PE, one per lane
====================  =========  ===============================================================================

Regions
-------
The map is the deployed program's (``tools/belief_propagation/gbp_cereals_pipeline.py``), unchanged:

=================  ==========  ==============================================================================
region             planes      contents
=================  ==========  ==============================================================================
``INPUTS``         0 .. 25     per lane the depth label (5 planes) and the observed flag; two patch masks
``PATCH_GRID``     26 .. 159   state of the 10 x 10 level (unary, 4 messages, mean)
``NODES``          160 .. 283  state of the 60 x 60 level (the same fields)
``PIXELS``         284 .. 571  messages of the 120 x 120 level: 4 lanes x 4 directions x (precision, mean)
``ARENA``          572 .. 998  scratch
(plane 999)                    never used: the host driver's hazard-gap plane (``KernelBuilder`` reserves it)
``ARENA_HIGH``     1000..1023  scratch
=================  ==========  ==============================================================================

Scratch is re-used: each kernel takes its working fields from regions that are *dead* while it runs. The focus stage
uses all of ``PATCH_GRID``, ``NODES`` and ``PIXELS`` (the solve has not started); the 120 x 120 level puts its beliefs
in ``PATCH_GRID`` and ``NODES`` (the coarser levels are finished). The deployed generator handed scratch out with a
bump allocator in a fixed order; the addresses below are the result, written out as data, so that a reader can see
every field and its width in one place. They are the only plane numbers in this folder.

Why the widths are what they are
--------------------------------
Every width is the bit length of the field's largest possible value (``gbp_fixed.py`` derives the bounds):

* a 120 x 120 node's unary precision LU = 1 + 21,333 (one prior unit plus one measurement) needs 15 planes; a 60 x 60
  node sums 4 pixels (17 planes); a patch-grid node sums 12 x 12 = 144 pixels (22 planes);
* the belief precision LB = LU + sum of 4 message precisions (each <= 255) has the same width as LU at these sizes;
  EB = EU + sum of 4 message informations needs 24, 26 and 31 planes;
* message precisions LM are 9 planes (<= 255, plus a zero top plane), means MM and MU 9 planes (labels x 16, <= 496).

Several working fields carry *zero planes* above or below the value (``padded`` in the comments). They let one
instruction read the value zero-extended or shifted by a plane without a copy: for example, the divisor of a
division must be two planes wider than the value, so LB is stored with two zero planes on top.
"""

from __future__ import annotations

from dataclasses import dataclass

from cereals import KernelBuilder, Register

#: Lane index 2a + b holds pixel (2 py + a, 2 px + b) of the 120 x 120 image.
LANES: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
#: The four message directions: the message "from N" is the one a node receives from its northern neighbour.
DIRECTIONS: tuple[str, ...] = ("N", "S", "W", "E")


def plane(address: int, bits: int, name: str) -> Register:
    """A field: ``bits`` consecutive planes from ``address`` (one number per PE)."""
    return Register(address=address, bits=bits, name=name)


# ── regions ──────────────────────────────────────────────────────────────────────────────────────────────────────
INPUTS = plane(0, 26, "INPUTS")
PATCH_GRID = plane(26, 134, "PATCH_GRID")
NODES = plane(160, 124, "NODES")
PIXELS = plane(284, 288, "PIXELS")
ARENA = plane(572, 427, "ARENA")
ARENA_HIGH = plane(1000, 24, "ARENA_HIGH")
REGIONS = (INPUTS, PATCH_GRID, NODES, PIXELS, ARENA, ARENA_HIGH)


def new_kernel(name: str) -> KernelBuilder:
    """A ``KernelBuilder`` that knows the six regions, so every field below can be used in it.

    ``KernelBuilder`` reserves plane 999 by default, which is exactly the plane the map leaves out.
    """
    b = KernelBuilder(name)
    for region in REGIONS:
        b.reg(region.name, region.bits, address=region.address)
    return b


# ── inputs (written by the focus stage, read by the solve) ───────────────────────────────────────────────────────
#: Lane l's depth label (0..31, the sharpest focal slice) in planes 6l .. 6l + 4.
LABEL = tuple(plane(6 * lane, 5, f"label{lane}") for lane in range(4))
#: Lane l's observed flag (1 where the focus measure is in the top quarter) in plane 6l + 5.
OBSERVED = tuple(plane(6 * lane + 5, 1, f"observed{lane}") for lane in range(4))
#: 1 where the PE is not in column 0 of its 6 x 6 patch / not in row 5 (masks of the patch sums in ``restrict``).
NOT_COLUMN0 = plane(24, 1, "not_column0")
NOT_ROW5 = plane(25, 1, "not_row5")


# ── persistent state of a pyramid level ──────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class LevelState:
    """What a coarse level keeps between iterations: unary (LU, EU), four messages (LM, MM) and the mean MU.

    The 10 x 10 and 60 x 60 levels store one node per PE (replicated over the patch for the 10 x 10 level); LU and EU
    are written by ``restrict``. MU lives at a fixed address because the transfer to the next level reads it.
    """

    lu: Register
    eu: Register
    lm: dict[str, Register]
    mm: dict[str, Register]
    mu: Register


def _level_state(base: int, lu_bits: int, eu_bits: int, tag: str) -> LevelState:
    messages = base + lu_bits + eu_bits                     # then 4 x (LM 9, MM 9), then MU 9
    return LevelState(
        lu=plane(base, lu_bits, f"LU{tag}"),
        eu=plane(base + lu_bits, eu_bits, f"EU{tag}"),
        lm={d: plane(messages + 18 * i, 9, f"LM{tag}_{d}") for i, d in enumerate(DIRECTIONS)},
        mm={d: plane(messages + 18 * i + 9, 9, f"MM{tag}_{d}") for i, d in enumerate(DIRECTIONS)},
        mu=plane(messages + 72, 9, f"MU{tag}"),
    )


#: The 10 x 10 patch grid (V = 1/36) in ``PATCH_GRID`` and the 60 x 60 level (V = 1) in ``NODES``.
PATCH_LEVEL = _level_state(26, 22, 31, "10")
NODE_LEVEL = _level_state(160, 17, 26, "60")

#: The 120 x 120 level (V = 4): lane l's message from direction d. Its unary terms are not stored: they are
#: recomputed from the label and the observed flag in every belief update (they cost a few instructions, and
#: storing them would need 4 x 39 more planes).
PIXEL_LM = tuple({d: plane(284 + 72 * lane + 18 * i, 9, f"LM120.{lane}_{d}") for i, d in enumerate(DIRECTIONS)}
                 for lane in range(4))
PIXEL_MM = tuple({d: plane(284 + 72 * lane + 18 * i + 9, 9, f"MM120.{lane}_{d}") for i, d in enumerate(DIRECTIONS)}
                 for lane in range(4))


# ── scratch of one level's belief + message kernel ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MessageScratch:
    """Working fields of one level kernel (belief update, then new messages). ``lb`` and ``eb`` widths: LB, EB.

    The message computation needs, per receiving node and direction, the *cavity* of the sending neighbour (its
    belief without the message it got from the receiver), CL / CE; the Huber weight from |MU - MJ|; then two
    divisions. The fields below follow that order.
    """

    lb_bits: int
    eb_bits: int
    lb_padded: tuple[Register, ...]     # per lane: LB, then 2 zero planes (LB + 2 planes is the divisor of MU)
    eb: tuple[Register, ...]            # per lane: EB
    mu: tuple[Register, ...]            # per lane: the belief mean MU (9 planes)
    mu_padded: tuple[Register, ...]     # per lane: MU and one zero plane above (10 planes), () if not used
    new_lm: Register                    # a new message precision that must wait (its old value is still read)
    new_mm: Register | None             # the same for the mean (patch grid only)
    cavity_lb: Register                 # CL = LB - LM_opposite, computed at the sender, before it moves
    cavity_eb: Register                 # CE = EB - HM_opposite
    cl_frame: Register                  # 1 zero plane, CL (lb planes), 10 zero planes: CL read shifted or widened
    hm: dict[tuple[int, str], Register]  # (lane, direction): message information HM = LM * MM, kept from the belief
    thermometer: Register               # U: the five Huber flags as a thermometer code (plane 5 = 1)
    one_hot: Register                   # H: one-hot code of k, the number of Huber flags set
    shift_a: Register                   # frame for the first two shifts of A * CL (2 zero planes below, 2 above)
    shift_b: Register                   # frame for the last shift (5 zero planes below, 6 above)
    lm_dividend: Register               # A * CL, then the LM division's partial remainders
    mm_dividend: Register               # EB (belief) or CE + CL/2 (message), then the partial remainders
    mj: Register                        # the sender's mean MJ, 10 planes (plane 9 zero)
    corner_lm: Register | None = None   # patch grid: the LM that each corner PE leaves out of its cavity
    corner_hm: Register | None = None   # patch grid: the matching HM

    # Views with a meaning of their own (offsets inside the fields above):
    @property
    def cl(self) -> Register:
        """CL as the divisor's zero-padded base: ``cl_frame`` planes 1 .. lb."""
        return self.cl_frame.view(1, self.lb_bits + 10, name="CL_padded")

    @property
    def difference(self) -> Register:
        """MJ - MU (10 planes, signed), inside ``shift_a`` (dead until the shifts)."""
        return self.shift_a.view(2, 10, name="MJ_minus_MU")

    @property
    def distance(self) -> Register:
        """|MJ - MU| + 1023 (11 planes), inside ``shift_b``."""
        return self.shift_b.view(5, 11, name="distance")

    @property
    def lm_divisor(self) -> Register:
        """D = CL + A (lb + 3 planes), inside ``shift_b``: written after the last shift has read it."""
        return self.shift_b.view(5, self.lb_bits + 3, name="D")

    def zero_planes(self) -> list[Register]:
        """Every zero plane the kernel relies on, cleared at the start of the belief section, in deployed order."""
        pads: list[Register] = []
        for lane, lbp in enumerate(self.lb_padded):
            pads.append(lbp.view(self.lb_bits, 2))
            if self.mu_padded:
                pads.append(self.mu_padded[lane].view(9, 1))
        pads += [self.cl_frame.view(0, 1), self.cl_frame.view(self.lb_bits + 1, 10)]
        lb = self.lb_bits
        pads += [self.shift_a.view(0, 2), self.shift_a.view(lb + 3, 2), self.shift_b.view(0, 5),
                 self.shift_b.view(lb + 8, 6)]
        if self.mj.address != self.shift_b.address + 5:         # MJ has its own field (not inside shift_b)
            pads.append(self.mj.view(9, 1))
        return pads


def _scratch(lb: int, eb: int, *, lanes: list[tuple[int, int, int]], new_lm: int, new_mm: int | None,
             cavity: tuple[int, int], cl_frame: int, hm: list[int], codes: tuple[int, int],
             shifts: tuple[int, int], mj: int | None, dividends: tuple[int, int], mu_fixed: Register | None,
             corner: tuple[int, int] | None = None) -> MessageScratch:
    """Build a level's scratch from the first plane of each field (widths follow from LB and EB)."""
    n = len(lanes)
    shift_b = plane(shifts[1], lb + 14, "shift_b")
    if mu_fixed is not None:
        mu, mu_padded = (mu_fixed,), ()
    else:
        mu_padded = tuple(plane(m, 10, f"MU120.{i}_padded") for i, (_, _, m) in enumerate(lanes))
        mu = tuple(p.view(0, 9, name=f"MU120.{i}") for i, p in enumerate(mu_padded))
    keys = [(lane, d) for lane in range(n) for d in DIRECTIONS]
    return MessageScratch(
        lb_bits=lb, eb_bits=eb,
        lb_padded=tuple(plane(a, lb + 2, f"LB{i}_padded") for i, (a, _, _) in enumerate(lanes)),
        eb=tuple(plane(e, eb, f"EB{i}") for i, (_, e, _) in enumerate(lanes)),
        mu=mu, mu_padded=mu_padded,
        new_lm=plane(new_lm, 9, "new_LM"),
        new_mm=None if new_mm is None else plane(new_mm, 9, "new_MM"),
        cavity_lb=plane(cavity[0], lb, "CL_at_sender"), cavity_eb=plane(cavity[1], eb, "CE_at_sender"),
        cl_frame=plane(cl_frame, lb + 11, "CL_frame"),
        hm={key: plane(a, 17, f"HM{key[0]}_{key[1]}") for key, a in zip(keys, hm)},
        thermometer=plane(codes[0], 6, "U"), one_hot=plane(codes[1], 6, "H"),
        shift_a=plane(shifts[0], lb + 5, "shift_a"), shift_b=shift_b,
        lm_dividend=plane(dividends[0], lb + 10, "LM_dividend"),
        mm_dividend=plane(dividends[1], lb + 10, "MM_dividend"),
        mj=shift_b.view(5, 10, name="MJ") if mj is None else plane(mj, 10, "MJ"),
        corner_lm=None if corner is None else plane(corner[0], 9, "corner_LM"),
        corner_hm=None if corner is None else plane(corner[1], 17, "corner_HM"),
    )


#: The 10 x 10 patch grid: scratch in PIXELS and ARENA (the 120 x 120 messages are not yet in use).
PATCH_SCRATCH = _scratch(
    22, 31, lanes=[(284, 308, 0)], new_lm=339, new_mm=348, cavity=(375, 397), cl_frame=428,
    corner=(461, 538), hm=[470, 487, 504, 521], codes=(555, 561), shifts=(572, 599), mj=635, dividends=(645, 677),
    mu_fixed=PATCH_LEVEL.mu)

#: The 60 x 60 level: scratch in PIXELS and ARENA.
NODE_SCRATCH = _scratch(
    17, 26, lanes=[(284, 303, 0)], new_lm=329, new_mm=None, cavity=(338, 355), cl_frame=381,
    hm=[409, 426, 443, 460], codes=(477, 483), shifts=(489, 511), mj=542, dividends=(572, 599),
    mu_fixed=NODE_LEVEL.mu)


@dataclass(frozen=True)
class PixelScratch:
    """The 120 x 120 level: ``MessageScratch`` plus four buffers (one per lane) and the unary constants."""

    common: MessageScratch
    new_lm: tuple[Register, ...]        # per lane: the first direction's new LM, held until the pair is done
    obs_lu: Register                    # 21,333: the precision of one measurement (inside the LM divisor's field)
    prior_lu: Register                  # 1: the prior's precision (inside CL_at_sender, dead during the belief)
    prior_eu_high: Register             # 248 >> 4 = 15: the prior's information above plane 4 (inside CE_at_sender)
    measurement: Register               # 21,333 x label (20 planes, inside the LM dividend)


def _pixel_scratch() -> PixelScratch:
    hm = [736 + 17 * i for i in range(15)] + [1000]          # 16 terms: 15 fit in ARENA, the last in ARENA_HIGH
    common = _scratch(
        15, 24, lanes=[(26, 43, 67), (77, 94, 118), (128, 160, 145), (184, 201, 225)], new_lm=235, new_mm=None,
        cavity=(572, 587), cl_frame=611, hm=hm, codes=(271, 277), shifts=(637, 657), mj=None,
        dividends=(686, 711), mu_fixed=None)
    return PixelScratch(
        common=common,
        new_lm=tuple(plane(235 + 9 * lane, 9, f"new_LM{lane}") for lane in range(4)),
        obs_lu=common.lm_divisor.view(0, 15, name="OBS_LU"),
        prior_lu=common.cavity_lb.view(0, 15, name="PRIOR_LU"),
        prior_eu_high=common.cavity_eb.view(0, 20, name="PRIOR_EU_high"),
        measurement=common.lm_dividend.view(0, 20, name="measurement"),
    )


#: The 120 x 120 level: beliefs in PATCH_GRID and NODES (finished levels), the rest in ARENA and ARENA_HIGH.
PIXEL_SCRATCH = _pixel_scratch()


# ── scratch of the restriction (120 x 120 measurements -> 60 x 60 -> 10 x 10) ───────────────────────────────────
@dataclass(frozen=True)
class RestrictScratch:
    obs_lu: Register = plane(604, 15, "OBS_LU")              # the constant 21,333
    lu: Register = plane(619, 15, "LU120")                   # one lane's unary precision
    eu: Register = plane(634, 24, "EU120")                   # one lane's unary information
    measurement: Register = plane(658, 20, "measurement")    # 21,333 x label
    running: Register = plane(694, 32, "running_sum")        # the patch-sum registers, 32 planes each
    shifted: Register = plane(726, 32, "shifted")
    next_sum: Register = plane(758, 32, "next_sum")
    row_sums: Register = plane(790, 32, "row_sums")
    value: Register = plane(822, 32, "value")


# ── the focus stage ──────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class FocusFields:
    """Fields of the focus stage, all in the (still unused) solve state.

    Input lane l: plane 0 zero, planes 1..8 the uint8 sample, planes 9..11 zero, so the 11-plane views at offset 0
    and 1 are 2I and I, both already zero-extended to the signed working width of the Laplacian.
    """

    pixel: tuple[Register, ...] = tuple(plane(26 + 12 * lane, 12, f"pixel{lane}") for lane in range(4))
    from_west_east: Register = plane(74, 11, "neighbour_WE")      # NEWS targets (planes 8..10 stay zero)
    from_north_south: Register = plane(85, 11, "neighbour_NS")
    work: Register = plane(96, 11, "work")                        # 2I - W - E, then 2I - N - S
    response: Register = plane(107, 11, "response")               # |2I - W - E|, then the whole response
    response_ns: Register = plane(118, 11, "response_NS")         # |2I - N - S|
    difference: Register = plane(129, 11, "difference")           # a - b; plane 10 is the sign (a < b)
    peak: tuple[Register, ...] = (plane(140, 11, "peak0"), plane(160, 11, "peak1"), plane(171, 11, "peak2"),
                                  plane(182, 11, "peak3"))
    previous: tuple[Register, ...] = tuple(plane(193 + 11 * lane, 11, f"previous{lane}") for lane in range(4))
    left: tuple[Register, ...] = tuple(plane(237 + 10 * lane, 10, f"left{lane}") for lane in range(4))
    right: tuple[Register, ...] = tuple(plane(284 + 10 * lane, 10, f"right{lane}") for lane in range(4))
    pending: tuple[Register, ...] = tuple(plane(151 + lane, 1, f"pending{lane}") for lane in range(4))
    slice_index: Register = plane(155, 5, "slice_index")
    threshold: Register = plane(324, 11, "threshold")
    candidate: Register = plane(335, 11, "candidate")
    below: Register = plane(277, 3, "count_below")                # lanes of this PE below the candidate, 0..4
    total: Register = plane(346, 15, "total_below")               # the reduced count, broadcast back
    keep_limit: Register = plane(361, 15, "keep_limit")           # N - ceil(N / 4) + 1

    #: Everything the stage writes, cleared before and after it (the used prefix of each region).
    scratch: tuple[Register, ...] = (plane(26, 134, "PATCH_GRID[0:134]"), plane(160, 120, "NODES[0:120]"),
                                     plane(284, 92, "PIXELS[0:92]"))


FOCUS = FocusFields()
RESTRICT = RestrictScratch()
