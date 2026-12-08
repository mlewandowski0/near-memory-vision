"""The MNIST CNN's convolution as additions: which sums the program computes, and how many planes each needs.

The layer has 64 filters of 4 x 4 weights, each +1 or -1, over one 8-bit image. With the 16 *taps*
``tap_k(y, x) = image(y + i - 1, x + j - 1)``, ``k = 4 i + j`` (the 4 x 4 window, padding 1 before and 2 after),

    conv_c = sum_k  s_ck * tap_k,          s_ck in {-1, +1}.

There is no multiplier to use and none is needed. With ``Box = sum_k tap_k`` (the plain 4 x 4 box sum) and
``M_c`` the taps whose weight is -1,

    conv_c = Box - 2 * sum_{k in M_c} tap_k,

and if more than half the weights are -1, the same identity with the +1 taps ``P_c`` and a final negation:
``conv_c = -(Box - 2 * sum_{k in P_c} tap_k)``. So a channel costs Box (computed once) plus at most 8 tap additions.

The weights are not stored in the PEs: they decide *which registers the program adds*. Every PE runs the same
instruction stream, so all 1,024 pixels of the digit get the same filter at once, one channel after the other.

Shared partial sums ("terms"). Many channels add the same pairs of taps. A greedy plan, the one the measured program
uses (chip_head_to_head ``bose_ll.plan_terms``), finds the pair of *items* (taps or earlier terms) that occurs together
in the most of the 64 subsets and in Box, makes it a new item computed once, replaces the pair by it in every subset
that holds both, and repeats until 32 terms are made or no pair occurs twice. Ties go to the pair with the smallest
first item, then the smallest second item.

Widths. A tap is 8 bits (0 .. 255). An item's *width* is the number of planes of its largest possible value (a term of
two taps: 9 bits). A channel's sum and Box get the width of their largest value; ``conv`` is one plane wider than Box,
for the sign. The adds are three-address (``term = a + b``) and read the first operand ``a`` at the width of the
result, so ``a``'s register needs that many planes, the planes above its own width being zeros that are never written
(``need``): that is why the 8-bit taps live in 11-plane registers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

#: The 16 taps of a 4 x 4 window.
TAPS = 16
#: The largest value of a tap: the digit is 8-bit grey.
TAP_MAX = 255
#: How many shared terms the measured program makes (``Bose2L(p, max_terms=32)``).
MAX_TERMS = 32


def bits_for(max_value: int) -> int:
    """Planes needed for an unsigned value up to ``max_value``."""
    return max(1, int(max_value).bit_length())


def share_pairs(subsets: list[list[int]], n_items: int, max_terms: int) -> tuple[list[tuple[int, int]],
                                                                                    list[list[int]]]:
    """Greedy common-subexpression plan: returns ``terms`` (term t is item ``n_items + t`` = ``a + b``) and every
    subset rewritten as a sorted list of items."""
    sets = [set(s) for s in subsets]
    terms: list[tuple[int, int]] = []
    while len(terms) < max_terms:
        pairs: Counter[tuple[int, int]] = Counter()
        for s in sets:
            pairs.update(combinations(sorted(s), 2))
        if not pairs:
            break
        (a, b), count = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        if count < 2:
            break
        new = n_items + len(terms)
        terms.append((a, b))
        for s in sets:
            if a in s and b in s:
                s -= {a, b}
                s.add(new)
    return terms, [sorted(s) for s in sets]


@dataclass(frozen=True)
class ConvPlan:
    """What the CONV kernel adds, derived from the signs of the 64 filters.

    Items ``0 .. 15`` are the taps, items ``16 ..`` the shared terms.
    """

    terms: tuple[tuple[int, int], ...]          # term t = item a + item b
    channel_items: tuple[tuple[int, ...], ...]  # the items whose sum is subtracted twice from Box, per channel
    negate: tuple[bool, ...]                    # True if the channel subtracts its +1 taps and negates at the end
    box_items: tuple[int, ...]                  # the items whose sum is Box
    width: tuple[int, ...]                      # planes written for each item
    need: tuple[int, ...]                       # planes of each item's register (zeros above ``width``)
    sum_width: tuple[int, ...]                  # planes of each channel's subset sum
    box_width: int
    conv_width: int                             # Box - 2 * sum, signed

    @property
    def n_items(self) -> int:
        return len(self.width)

    def sum_planes(self) -> int:
        """The channel-sum register holds the widest channel sum."""
        return max(self.sum_width)


def plan(signs: np.ndarray, *, max_terms: int = MAX_TERMS) -> ConvPlan:
    """``signs`` (64, 16): the +-1 weight of tap ``k = 4 i + j`` of each filter."""
    channel_sets, negate = [], []
    for row in np.asarray(signs, dtype=np.int64):
        minus = [k for k in range(TAPS) if row[k] < 0]
        plus = [k for k in range(TAPS) if row[k] > 0]
        use_minus = len(minus) <= len(plus)
        channel_sets.append(minus if use_minus else plus)
        negate.append(not use_minus)
    box = list(range(TAPS))
    terms, rewritten = share_pairs(channel_sets + [box], TAPS, max_terms)
    channel_items, box_items = rewritten[:-1], rewritten[-1]

    vmax = [TAP_MAX] * TAPS
    for a, b in terms:
        vmax.append(vmax[a] + vmax[b])
    width = [bits_for(v) for v in vmax]
    sum_width = [bits_for(sum(vmax[i] for i in items)) if items else 1 for items in channel_items]
    box_width = bits_for(TAP_MAX * TAPS)
    conv_width = box_width + 1

    # A three-address add "c = a + b" at width w reads a's register over w planes.
    need = list(width)
    for t, (a, _b) in enumerate(terms):
        need[a] = max(need[a], width[TAPS + t])
    for items, w in zip(channel_items, sum_width):
        if len(items) >= 2:
            need[items[0]] = max(need[items[0]], w)
    if len(box_items) >= 2:
        need[box_items[0]] = max(need[box_items[0]], box_width)

    return ConvPlan(tuple(terms), tuple(tuple(i) for i in channel_items), tuple(negate), tuple(box_items),
                    tuple(width), tuple(need), tuple(sum_width), box_width, conv_width)
