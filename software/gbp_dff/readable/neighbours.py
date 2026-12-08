"""Neighbours on the array: where the value "from direction d" comes from, for each mapping.

``value_from(x, d)`` is the image ``x`` seen from each node's neighbour in direction ``d`` (``gbp_fixed.value_from``):
``value_from(x, "N")[y, x] = x[y - 1, x]``, and zero outside the image.

* One node per PE (60 x 60): one NEWS move. NEWS names the direction the data *moves*, so the value from the
  northern neighbour arrives by a move to the south (``FROM["N"] = SOUTH``).
* Four pixels per PE (120 x 120): the neighbour of lane (a, b) is lane (a + dy, b + dx). Inside the 2 x 2 block it
  is another lane of the same PE, read in place with no move; outside it is that lane of the adjacent PE, one NEWS
  move (``lane_neighbour``).
* One node per patch (10 x 10): handled in ``solve.py`` with NEWS plus a patch broadcast.
"""

from __future__ import annotations

from cereals import KernelBuilder, NEWS_DIR, Register

from .layout import LANES

#: The NEWS move that brings the value of the neighbour in direction d (measured in the deployed generator).
FROM = {"N": NEWS_DIR.SOUTH, "S": NEWS_DIR.NORTH, "W": NEWS_DIR.EAST, "E": NEWS_DIR.WEST}
OFFSET = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}
OPPOSITE = {"N": "S", "S": "N", "W": "E", "E": "W"}


def value_from(b: KernelBuilder, dst: Register, src: Register, d: str) -> None:
    """``dst = value_from(src, d)``: one NEWS move (zeros enter at the array edge)."""
    b.news(dst, src, FROM[d])


def lane_neighbour(lane: int, d: str) -> tuple[int, bool]:
    """(the lane holding the neighbour of ``lane`` in direction ``d``, whether it lives in the adjacent PE)."""
    (ra, rb), (dy, dx) = LANES[lane], OFFSET[d]
    sa, sb = ra + dy, rb + dx
    return LANES.index((sa % 2, sb % 2)), not (0 <= sa <= 1 and 0 <= sb <= 1)
