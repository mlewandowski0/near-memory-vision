"""The memory map of DIP S10 on the 60 x 60 array: what every bit plane of a PE holds, and when.

Virtual patching
----------------
The frame is 240 x 240 pixels and the array has 60 x 60 PEs, so every PE holds a 4 x 4 block of pixels (R = 4,
V = R * R = 16 pixels per PE). PE (y, x) holds the pixels (4y .. 4y + 3, 4x .. 4x + 3). The pixel at offset (ry, rx)
inside its block is the PE's *region* r = 4 * ry + rx. Every PE has the same 16 regions, so region r over the whole
array is the 60 x 60 sub-image ``frame[ry::4, rx::4]``.

Each region gets its own copy of every per-pixel variable: region r occupies the 63 consecutive bit planes
``63 * r .. 63 * r + 62`` of the PE memory (16 x 63 = 1,008 of the 1,024 planes; the last 16 are free, and the driver's
hazard-gap plane is moved to 1,023 so that it lies outside them). A variable of ``b`` bits at offset ``o`` in the
region is stored least-significant bit first in planes ``63 r + o .. 63 r + o + b - 1``, the same in every region.
A kernel that applies one operation to all 16 regions is therefore a hardware loop (REPEAT) of 16 iterations whose
addresses advance by 63 planes per iteration.

Why 63 planes and not more
--------------------------
1,024 planes / 16 regions leaves at most 64 planes per pixel. The program fits in 63 by giving every value its exact
width and reusing one *transient block* (offsets 13 .. 51) stage by stage: the image and its shifted copies during the
response, the ring maximum during isolation, the hill-climbing objective during tracking, the window maximum during
detection. The widths are exact because they follow from the 8-bit image (``|I(p) - I(q)| <= 255``):

* response MAP: a sum of 8 terms of at most 255 in magnitude, ``|MAP| <= 2,040 < 2,048``: 12 bits plus one sign plane
  (13 planes, so that the 13-plane comparisons below can read a sign-extended value);
* isolation ISO = MAP - max(ring): ``|ISO| <= 4,080 < 4,096``: 13 bits;
* tracking objective TRK: 16 planes (see ``kernels.tracking_objective``).

The plane lifetimes and the peak of 63 live planes (in ``k_isomax``) are derived in
``research/paper/cereals_v1_2026_10/studies/2026-10-24_dip_plane_lifetimes.md``. The deployed generator states the
same map in the header of ``software/dip/cereals/kernels_rs63.hpp``.

This module is the only place where plane numbers appear.
"""

from __future__ import annotations

from dataclasses import dataclass

# ── geometry ─────────────────────────────────────────────────────────────────────────────────────────────────────
ARRAY_SIDE = 60                 #: PEs per side of the deployed array (10 x 10 patches of 6 x 6 PEs)
R = 4                           #: pixels per PE along each axis (virtual patching factor)
V = R * R                       #: regions (pixels) per PE
N = R * ARRAY_SIDE              #: frame side in pixels: 240
RS = 63                         #: bit planes per region ("region stride")
PLANES = 1024                   #: bit planes per PE


@dataclass(frozen=True)
class Field:
    """One named variable of a pixel: ``bits`` planes from ``offset`` in every region."""

    name: str
    offset: int
    bits: int
    kind: str          # persistent | input | output | transient (the plane-map figure's colours)
    live: str          # which kernels write and last read it
    meaning: str
    signed: bool = False
    row: str = ""      # the plane-map row it is drawn on (fields that reuse planes share a row)


#: Every field of one region, in plane order within each stage. Several fields share planes: they are live in
#: different stages (the ``live`` column says when).
FIELDS: tuple[Field, ...] = (
    # planes 0..12: layout temporaries during the layout stage, then the response map
    Field("M", 0, 1, "transient", "k_start -> k_m2_init", "layout mask: cells reached by a feature's patch",
          row="layout"),
    Field("T0", 1, 1, "transient", "inside one dilation step", "dilation temporary: the cells taken in this step",
          row="layout"),
    Field("T1", 2, 1, "transient", "inside one dilation step", "dilation temporary: NOT mask", row="layout"),
    Field("NF", 3, 1, "transient", "k_start -> k_sdesc", "NOT F: cells without a feature", row="layout"),
    Field("MAP", 0, 13, "transient", "k_response -> k_detect",
          "descriptor response (12 bits + a sign plane); -2048 outside the border after k_mask_map",
          signed=True, row="map"),
    # the transient block 13..51, stage by stage
    Field("I", 13, 9, "input", "k_ldg -> k_response", "image (8 planes from LDG) and a zero ninth plane",
          row="response"),
    Field("Q", 22, 9, "transient", "k_response", "image shifted by +-2 rows (for the diagonal rays)", row="response"),
    Field("P", 31, 12, "transient", "k_blur, k_response",
          "shifted image, then the response term -(I - shift(I)) sign-extended", signed=True, row="response"),
    Field("ANN", 13, 13, "transient", "k_isomax -> k_trk", "ring maximum of MAP, then ISO in place (k_gate)",
          signed=True, row="isolation"),
    Field("MXI", 26, 13, "transient", "k_isomax", "row / column maxima of MAP", signed=True, row="isolation"),
    Field("SCI", 39, 13, "transient", "k_isomax", "shift scratch of the maxima", signed=True, row="isolation"),
    Field("GT", 26, 14, "transient", "k_gate, k_trk", "comparison temporary (ISO - threshold)", signed=True,
          row="gate"),
    Field("CGATE", 50, 1, "transient", "k_gate -> k_detect", "isolation gate: ISO >= thr_iso", row="gate"),
    Field("SC16", 13, 16, "transient", "k_lmt_flags", "shift scratch / difference of the objective", signed=True,
          row="tracking"),
    Field("TRK", 29, 16, "transient", "k_trk -> k_lmt_flags", "hill-climbing objective TRK''", signed=True,
          row="tracking"),
    Field("G", 45, 4, "transient", "k_lmt_flags -> k_lmt", "move flags G_W, G_E, G_N, G_S", row="tracking"),
    Field("PARK", 49, 1, "transient", "k_trk -> k_track", "survival bit BM & (ISO >= kthr)", row="tracking"),
    Field("CTRK", 51, 1, "transient", "k_lmt -> k_end", "the tracked features", row="tracking"),
    Field("TIN", 13, 1, "transient", "k_lmt", "features moving into a cell", row="hill climbing"),
    Field("TOUT", 14, 1, "transient", "k_lmt", "cells those features left", row="hill climbing"),
    Field("TNOT", 15, 1, "transient", "k_lmt", "NOT TOUT", row="hill climbing"),
    Field("MX", 13, 13, "transient", "k_max -> k_detect", "5 x 5 maximum of the masked MAP", signed=True,
          row="detection"),
    Field("SC", 26, 13, "transient", "k_max", "shift scratch of the maximum", signed=True, row="detection"),
    Field("NEWP", 39, 1, "transient", "k_detect -> k_end", "the newborn features", row="detection"),
    # persistent state
    Field("X1", 52, 1, "transient", "k_m2_init -> k_detect", "birth exclusion: the layout mask dilated by 3 more",
          row="state"),
    Field("DESC", 53, 8, "persistent", "every frame", "the descriptor of the feature a cell belongs to", row="state"),
    Field("F", 61, 1, "output", "every frame", "the feature plane (the output, read back by STG)", row="state"),
    Field("BM", 62, 1, "persistent", "loaded once per tracker start", "border mask: 6 <= y, x < 234", row="state"),
)

#: The whole region as one field, for the kernel that clears every plane once per tracker start (k_init).
WHOLE_REGION = Field("REGION", 0, RS, "transient", "k_init", "all 63 planes of the region")

_BY_NAME = {f.name: f for f in (*FIELDS, WHOLE_REGION)}


def field(name: str) -> Field:
    """The field called ``name``."""
    return _BY_NAME[name]


def address(name: str, region: int = 0, first: int = 0) -> int:
    """The plane of bit ``first`` of field ``name`` in region ``region``."""
    if not 0 <= region < V:
        raise ValueError(f"region {region} outside 0..{V - 1}")
    f = _BY_NAME[name]
    return region * RS + f.offset + first


def region_of_pixel(ry: int, rx: int) -> int:
    """The region that holds the pixel at offset (ry, rx) of a PE's 4 x 4 block."""
    return ry * R + rx


def check() -> None:
    """Every field fits in its region; the regions fit in the PE memory."""
    for f in FIELDS:
        assert 0 <= f.offset and f.offset + f.bits <= RS, f
    assert V * RS <= PLANES - 1, "the driver's hazard-gap plane 1023 must stay free"
