"""The MNIST CNN's memory map: every named value in a PE's 1,024 bit planes.

One digit (32 x 32 pixels) occupies PEs (y, x) with y, x < 32: one pixel per PE, 1,024 of the 3,600 PEs. Every PE
has the same map. Nothing is ever freed, so the map is simply the fields placed one after another from plane 0, in the
order below; the first 635 planes are *resident*: written by the host once, before the first digit (weight masks,
and zero planes that must stay zero above the bits the program writes), and the rest are scratch.

Plane widths of the convolution's registers come from ``conv_plan`` (they depend on the filters' signs):

=================  =======  ============================================================================
field              planes   holds
=================  =======  ============================================================================
tap00 .. tap33     11 each  the digit moved by (1 - i, 1 - j): tap (i, j) of the 4 x 4 window; tap11 *is*
                            the digit (LDG writes it); 8 bits written, 3 zero planes above
term00 .. term31   9 .. 12  shared partial sums of taps (``conv_plan``)
channel_sum        11       one channel's subset sum
box                13       the 4 x 4 box sum (12 bits) and a zero plane above it
block_mask_jj      1 each   PE (y, x) with (y % 4, x % 4) = (jy, jx), inside the digit (16 masks)
region             1        PE inside the 32 x 32 digit
fc_plus/minus_o_s  1 each   FC weight of output o on the input in slot s is +1 / -1 (80 masks)
pooled             4        a channel's ReLU'd 3-bit value, then its 4 x 4 maximum; plane 3 stays zero
fc_inputs          12       four 3-bit slots: the 4,096 pooled values, four per PE
conv ... logits    scratch  one channel's convolution, pooling temporaries, the FC sum, the logits
=================  =======  ============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

from cnn_common import Field, check_disjoint, pack

from .conv_plan import TAPS, ConvPlan

#: The digit's side: one pixel per PE.
IMAGE = 32
#: 4 x 4 max pooling.
POOL = 4
#: Channels of the CONV layer, outputs of the FC layer.
CHANNELS, CLASSES = 64, 10
#: FC inputs per PE: 64 channels x 8 x 8 pooled positions = 4,096 values over 1,024 PEs.
SLOTS = CHANNELS * (IMAGE // POOL) ** 2 // IMAGE ** 2
#: Bits of an activation after ReLU (``y = clip(conv >> n1, 0, 7)``, chip_head_to_head ``nets.bose2l``).
ACT_BITS = 3
#: Bits of the per-PE FC sum (offset by FC_OFFSET so that it is never negative, see ``kernels.fully_connected``).
FC_SUM_BITS = 6
#: Bits of a logit as the host reads it.
LOGIT_BITS = 16


def tap_name(i: int, j: int) -> str:
    return f"tap{i}{j}"


def item_name(item: int) -> str:
    """Register of an item of the convolution plan: a tap, or a shared term."""
    return tap_name(*divmod(item, 4)) if item < TAPS else f"term{item - TAPS:02d}"


@dataclass(frozen=True)
class Layout:
    fields: dict[str, Field]
    resident: tuple[str, ...]          # the fields the host writes before the first digit

    def __getitem__(self, name: str) -> Field:
        return self.fields[name]

    @property
    def resident_planes(self) -> int:
        return sum(self.fields[n].bits for n in self.resident)


def build(plan: ConvPlan) -> Layout:
    """Place every field, from plane 0, in a fixed order."""
    taps = [(tap_name(i, j), plan.need[4 * i + j], "input" if (i, j) == (1, 1) else "transient",
             "the digit" if (i, j) == (1, 1) else f"the digit moved by ({1 - i}, {1 - j})")
            for i in range(4) for j in range(4)]
    terms = [(item_name(TAPS + t), plan.need[TAPS + t], "transient", f"{item_name(a)} + {item_name(b)}")
             for t, (a, b) in enumerate(plan.terms)]
    sums = [("channel_sum", plan.sum_planes(), "transient", "sum of one channel's subset of items"),
            ("box", plan.conv_width, "transient", "4 x 4 box sum of the digit")]
    masks = [(f"block_mask_{j // 4}{j % 4}", 1, "constant", f"(y % 4, x % 4) = ({j // 4}, {j % 4}) in the digit")
             for j in range(POOL * POOL)]
    masks.append(("region", 1, "constant", "inside the 32 x 32 digit"))
    fc = []
    for o in range(CLASSES):
        for s in range(SLOTS):
            fc.append((f"fc_plus_{o}_{s}", 1, "constant", f"FC weight +1 for output {o}, slot {s}"))
            fc.append((f"fc_minus_{o}_{s}", 1, "constant", f"FC weight -1 for output {o}, slot {s}"))
    pooled = [("pooled", ACT_BITS + 1, "transient", "ReLU'd channel, then its 4 x 4 maximum (top plane zero)"),
              ("fc_inputs", SLOTS * ACT_BITS, "transient", "the FC layer's inputs, four 3-bit slots")]
    resident_specs = taps + terms + sums + masks + fc + pooled
    scratch = [("conv", plan.conv_width, "transient", "one channel's convolution, signed"),
               ("shifted", ACT_BITS, "transient", "pooling: the image moved by one or two PEs"),
               ("shift_tmp", ACT_BITS, "transient", "ping-pong buffer of multi-PE moves"),
               ("moved", ACT_BITS, "transient", "a pooled value moved into its FC slot position"),
               ("difference", ACT_BITS + 1, "transient", "pooled - shifted, for the maximum"),
               ("fc_sum", FC_SUM_BITS, "transient", "one PE's FC partial sum, offset by 32"),
               ("logits", LOGIT_BITS, "output", "the ten logits, at PEs (k // 6, k % 6)")]
    rows = {"tap": "taps (input digit and its 15 moves)", "term": "shared partial sums",
            "block_mask": "masks (pool store, digit region)", "region": "masks (pool store, digit region)",
            "fc_plus": "FC weight masks (+1 / -1)", "fc_minus": "FC weight masks (+1 / -1)"}
    placed = pack(resident_specs, 0) + pack(scratch, sum(s[1] for s in resident_specs))
    fields = {}
    for f in placed:
        prefix = next((p for p in rows if f.name.startswith(p)), None)
        signed = f.name == "conv" or f.name == "difference" or f.name == "logits"
        fields[f.name] = Field(f.name, f.start, f.bits, f.kind, f.meaning, signed=signed,
                               row=rows[prefix] if prefix else None)
    check_disjoint(list(fields.values()), "MNIST CNN layout")
    return Layout(fields, tuple(s[0] for s in resident_specs))
