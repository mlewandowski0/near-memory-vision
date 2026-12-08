"""The RETINE CNN's memory map: every named value in a PE's 1,024 bit planes, and which values are alive in which
launch.

Planes 0 .. 624 are *resident*: written once by the host before the first digit, never changed (the weights of all
four layers, arranged so that each PE holds the weights of the output it computes; masks; eight zero planes). Planes
625 .. 725 are scratch, re-used from launch to launch; the table ``SCRATCH`` gives each scratch field's planes, and
``LIVE`` which fields hold a value during each launch (a test checks that no two of them share a plane).

Weights are 4-bit two's complement (-8 .. 7) and activations 4-bit unsigned (0 .. 15), as in Lepecq et al. 2023.
The accumulator widths are the worst case over all inputs, from the weights (``accumulator_bits``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cnn_common import Field, check_disjoint, pack

#: Bits of a weight (``wb = 4`` in the measured network) and of an activation.
WEIGHT_BITS, ACT_BITS = 4, 4
#: CONV2: 4 input channels (one quadrant) x 5 x 5 window = 100 inputs per output; FC1: 24 channels per position.
CONV2_INPUTS, FC1_INPUTS = 4 * 5 * 5, 24
CONV1_TAPS = 16
FC2_OUTPUTS = 10
#: Bits of an inner-product counter, and how many 4-bit inputs it can add before it could overflow (17 x 15 = 255).
COUNTER_BITS, FLUSH_EVERY = 8, 17
#: An FC2 product (4-bit activation x 4-bit weight) offset by 2^7 to be unsigned, and a logit.
PRODUCT_BITS, LOGIT_BITS = ACT_BITS + WEIGHT_BITS, 16

#: The scratch fields: (name, first plane, planes, kind, meaning). Widths 7 and 15 are ``accumulator_bits``.
SCRATCH = (
    ("digit", 625, 4, "input", "a 2 x 2 block of the binary digit (bit 2a + b = pixel (a, b)); then 16 copies"),
    ("replica", 629, 4, "transient", "CONV1: the digit moved by 12 or 24 PEs"),
    ("replica_tmp", 633, 4, "transient", "CONV1: ping-pong buffer of the moves"),
    ("east_block", 637, 4, "transient", "CONV1: the east neighbour's 2 x 2 block"),
    ("south_block", 641, 4, "transient", "CONV1: the south neighbour's 2 x 2 block"),
    ("southeast_block", 645, 4, "transient", "CONV1: the south-east neighbour's 2 x 2 block"),
    ("acc1", 649, 7, "transient", "CONV1 accumulator (bias included), signed"),
    ("a1", 656, 4, "transient", "CONV1 output, 4 bits, one channel per 12 x 12 region"),
    ("quadrant_maps", 625, 16, "transient", "the 4 CONV1 channels of each quadrant, at its origin (4 x 4 bits)"),
    ("gather_tmp", 641, 4, "transient", "gather: ping-pong buffer"),
    ("row_expanded", 660, 16, "transient", "window expansion after the row step"),
    ("windows", 676, 16, "transient", "each CONV2 patch's 5 x 5 x 4 input window, in local PEs (i, j) <= 4"),
    ("expand_cur", 692, 16, "transient", "window expansion: the moved copy"),
    ("expand_tmp", 708, 16, "transient", "window expansion: ping-pong buffer"),
    ("counter0", 625, 8, "transient", "inner-product counter of weight bit 0"),
    ("counter1", 633, 8, "transient", "inner-product counter of weight bit 1"),
    ("counter2", 641, 8, "transient", "inner-product counter of weight bit 2"),
    ("counter3", 649, 8, "transient", "inner-product counter of weight bit 3 (the sign bit)"),
    ("acc2", 657, 15, "transient", "CONV2 accumulator: one quadrant's partial sum, then all four, signed"),
    ("acc2_moved", 672, 15, "transient", "CONV2: a quadrant's partial sum moved by 24 PEs"),
    ("acc2_tmp", 687, 15, "transient", "CONV2: ping-pong buffer"),
    ("a2", 702, 4, "transient", "CONV2 output, 4 bits: channel L at local PE L of patch (oy, ox)"),
    ("fc1_inputs", 657, 4, "transient", "CONV2's outputs rearranged into five 2 x 8 blocks of patches"),
    ("dist_u", 661, 4, "transient", "FC1 distribute: a moved copy"),
    ("dist_tmp", 665, 4, "transient", "FC1 distribute: ping-pong buffer"),
    ("dist_v", 669, 4, "transient", "FC1 distribute: a moved copy"),
    ("acc3", 661, 15, "transient", "FC1 accumulator: one position's partial sum, then all 16, signed"),
    ("acc3_moved", 676, 15, "transient", "FC1: a partial sum moved by 6 to 24 PEs"),
    ("acc3_tmp", 691, 15, "transient", "FC1: ping-pong buffer"),
    ("a3", 706, 4, "transient", "FC1 output, 4 bits: output 30 h + L at local PE L of patch (2 h, 0)"),
    *((f"product{k}", 625 + PRODUCT_BITS * k, PRODUCT_BITS, "transient",
       f"FC2: a3 x weight of logit {k}, plus 128") for k in range(FC2_OUTPUTS)),
    ("logits", 710, 16, "output", "the ten logits, at PEs (k // 6, k % 6)"),
)

#: What holds a value during each launch: the fields it uses and those it carries to a later launch.
LIVE = {
    "load": ("digit",),
    "conv1": ("digit", "replica", "replica_tmp", "east_block", "south_block", "southeast_block", "acc1", "a1"),
    "conv2_gather": ("a1", "quadrant_maps", "gather_tmp", "row_expanded", "windows", "expand_cur", "expand_tmp"),
    "conv2": ("windows", "counter0", "counter1", "counter2", "counter3", "acc2"),
    "conv2_reduce": ("counter0", "counter1", "counter2", "counter3", "acc2", "acc2_moved", "acc2_tmp", "a2"),
    "fc1_distribute": ("counter0", "counter1", "counter2", "counter3", "a2", "fc1_inputs", "dist_u", "dist_tmp",
                       "dist_v"),
    "fc1": ("counter0", "counter1", "counter2", "counter3", "fc1_inputs", "acc3"),
    "fc1_reduce": ("acc3", "acc3_moved", "acc3_tmp", "a3"),
    "fc2": ("a3", *(f"product{k}" for k in range(FC2_OUTPUTS))),
    "fc2_out": ("logits",),
    "fc2_out_hi": ("logits",),
}


def _resident_specs() -> list[tuple[str, int, str, str]]:
    specs = [(f"w1_{ky}{kx}", WEIGHT_BITS, "constant", f"CONV1 weight of tap ({ky}, {kx}) of the region's channel")
             for ky in range(4) for kx in range(4)]
    specs += [(f"row_mask{k}", 1, "constant", f"window rows of step {k}") for k in range(4)]
    specs += [(f"col_mask{k}", 1, "constant", f"window columns of step {k}") for k in range(4)]
    specs += [(f"w2_{t:03d}", WEIGHT_BITS, "constant", f"CONV2 weight of input {t} for the PE's output channel")
              for t in range(CONV2_INPUTS)]
    specs += [(f"w3_{t:02d}", WEIGHT_BITS, "constant", f"FC1 weight of channel {t} at the patch's position")
              for t in range(FC1_INPUTS)]
    specs.append(("fc1_out_mask", 1, "constant", "the 150 PEs that hold an FC1 output"))
    specs += [(f"w4_{k}", WEIGHT_BITS, "constant", f"FC2 weight of logit {k} on the PE's FC1 output")
              for k in range(FC2_OUTPUTS)]
    specs += [("mask_r1_c0_3", 1, "constant", "patch row 1, columns 0-3"),
              ("mask_r0_c4_7", 1, "constant", "patch row 0, columns 4-7"),
              ("mask_r1_c4_7", 1, "constant", "patch row 1, columns 4-7")]
    specs += [(f"mask_block{h}", 1, "constant", f"patch rows {2 * h}-{2 * h + 1}, columns 0-7") for h in range(5)]
    specs.append(("bcast_tmp", COUNTER_BITS, "constant",
                  "BCAST.LOCAL target: planes 0-3 written, 4-7 always zero"))
    return specs


ROWS = {"w1_": "CONV1 weights (16 taps)", "row_mask": "masks", "col_mask": "masks", "w2_": "CONV2 weights (100 inputs)",
        "w3_": "FC1 weights (24 channels)", "fc1_out": "masks", "w4_": "FC2 weights (10 logits)", "mask_": "masks",
        "counter": "inner-product counters", "product": "FC2 products"}


@dataclass(frozen=True)
class Layout:
    fields: dict[str, Field]
    resident: tuple[str, ...]

    def __getitem__(self, name: str) -> Field:
        return self.fields[name]

    @property
    def resident_planes(self) -> int:
        return sum(self.fields[n].bits for n in self.resident)


def build() -> Layout:
    resident = pack(_resident_specs(), 0)
    scratch = [Field(n, s, b, k, m) for n, s, b, k, m in SCRATCH]
    assert scratch[0].start == sum(f.bits for f in resident), "scratch starts right after the resident planes"
    fields = {}
    for f in resident + scratch:
        row = next((r for p, r in ROWS.items() if f.name.startswith(p)), None)
        signed = f.name.startswith("acc") or f.name == "logits"
        fields[f.name] = Field(f.name, f.start, f.bits, f.kind, f.meaning, signed=signed, row=row)
    for launch, alive in LIVE.items():
        check_disjoint(resident + [fields[n] for n in alive], f"RETINE CNN layout, launch {launch}")
    return Layout(fields, tuple(f.name for f in resident))


def signed_bits(lo: int, hi: int) -> int:
    """Planes of a two's complement number that holds every value in ``lo .. hi``."""
    w = 1
    while not (-(1 << (w - 1)) <= lo and hi < (1 << (w - 1))):
        w += 1
    return w


def accumulator_bits(p: dict) -> dict[str, int]:
    """The worst-case accumulator widths, as the measured program sizes them (``retine_ll.Retine.build``).

    CONV1 adds binary pixels times weights: its range is the bias plus the sums of the negative and of the positive
    weights of a filter. CONV2 and FC1 add 4-bit activations (at most 15) times weights. Each is at least ``n + 5``
    planes so that ``clip(acc >> n, 0, 15)`` has 4 bits and a sign above them.
    """
    w1, w2, w3 = (np.asarray(p[k], dtype=np.int64) for k in ("w1", "w2", "w3"))
    b1, b2, b3 = int(p["b1"]), int(p["b2"]), int(p["b3"])
    n1, n2, n3 = int(p["n1"]), int(p["n2"]), int(p["n3"])
    pos1, neg1 = np.clip(w1, 0, None).sum((1, 2, 3)), np.clip(w1, None, 0).sum((1, 2, 3))
    acc1 = max(signed_bits(b1 + int(neg1.min()), b1 + int(pos1.max())), n1 + 5)
    pos2, neg2 = 15 * np.clip(w2, 0, None).sum((1, 2, 3)), 15 * np.clip(w2, None, 0).sum((1, 2, 3))
    acc2 = max(signed_bits(int(neg2.min()) + min(b2, 0), int(pos2.max()) + max(b2, 0)), n2 + 5)
    pos3, neg3 = 15 * np.clip(w3, 0, None).sum(1), 15 * np.clip(w3, None, 0).sum(1)
    acc3 = max(signed_bits(int(neg3.min()) + min(b3, 0), int(pos3.max()) + max(b3, 0)), n3 + 5)
    return {"acc1": acc1, "acc2": acc2, "acc3": acc3}
