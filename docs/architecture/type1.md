# Type-1 bit-serial arithmetic

Every PE has a 1-bit ALU. A b-bit operation walks through b consecutive bit planes, one per cycle, for all PEs at once, so precision is chosen by each instruction and costs exactly what it uses. Multiplication is the exception, which is why the [Type-2 lanes](type2.md) exist.
{: .lead }

{{ video("bit_serial") }}

## One bit per cycle, every PE at once

During each Type-1 step, the two source words of the patch memory provide one bit of each operand
to every PE, the ALU combines them with the carry from the previous bit, and the result bit is
written back if the PE's [predicate](predication.md) allows it. A b-bit addition therefore takes b
cycles regardless of how many PEs take part.

The clip above follows the first instructions of the production Descriptor-in-Pixel kernel inside
one PE: copy the image (8 cycles), clear the upper bits (7), subtract the previous image as a
9-bit signed value (9), sign-extend the result (6), and move the sign bit into the predicate (1):
31 cycles in all, for every PE in the array.

## Precision is set by the instruction

The same PE hardware manipulates a 1-bit mask, a 3-bit index, an 8-bit pixel or a 26-bit sum;
the instruction states the width, from 1 to 32 bits. Lower precision completes in fewer cycles and
occupies fewer planes, and higher precision needs no wider datapath. The
[GBP depth workload](../workloads/gbp-dff.md) uses this throughout: its messages are 9-bit
fixed-point values, and its sums are sized to their range at each level of its pyramid.

| Operation | What it does | Cycles |
|---|---|---:|
| `ADD`, `SUB` | `dest ← dest ± src`, carry or borrow kept per PE | b |
| `AND`, `OR`, `XOR`, `NOT`, `NEG` | bitwise logic, negation | b |
| `MOV`, `MOVI` | copy a value, or write a constant | b |
| `ADDI`, `SUBI`, … | the same with an immediate operand, up to 1,023 | b |
| `ABS` | absolute value | b + 1 |
| `SEXT` | sign extension | b |

Instructions use a two-address form, `dest ← dest op src`, as the clip shows: an operation whose
result must go to a separate destination needs a copy first. (Profiling the 48 × 48 programs of the
30 September 2026 image estimated that a three-address form would have shortened the active time of DIP
by {{ num("cf.dip.three_addr") }} and of GBP-DFF by {{ num("cf.gbp.three_addr") }}. Cereals v1 adds
`XOP`, a prefix that gives the next instruction a narrow source operand and a separate destination, and
its PyrLK and GBP-DFF programs use it; see the [ISA](../ISA.md) and [where the time goes](../results/profile.md).)

## Why a 1-bit PE

Wider PEs would also work with the bit-plane layout and would take fewer cycles per operation, but
they would increase area and reduce the number of PEs that fit in a given silicon budget. Cereals
instead favours a large number of simple processors, as other PPAs do [@SCAMP; @dudek2005scamp].
This preserves the fine-grained execution model of existing PPA algorithms while giving a
software-defined trade-off between time and precision.

## Multiplication is the exception

A bit-serial b × b-bit product takes on the order of b² cycles: one signed 8-bit
multiply–accumulate costs {{ num("mac.bitserial_cycles") }} cycles, so all 3,600 PEs of Cereals v1
together manage only about {{ num("v1.mac.bitserial_per_cycle") }} per cycle. Multiplications by constants are
cheaper, because a constant's zero bits cost nothing and the weight can live in the instruction
stream, which is how binary and ternary convolutions run on Type-1. Dense learned layers with many
int8 weights instead use the shared [Type-2 MAC lanes](type2.md).

Next: [predication](predication.md).
