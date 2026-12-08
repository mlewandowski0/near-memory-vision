# Porting from SCAMP

Cereals keeps SCAMP's programming model: one instruction stream, a PE per pixel, NEWS shifts and a flag that makes writes conditional. A SCAMP program therefore translates operation by operation. What changes is that registers become named bit ranges of a width you choose, and the arithmetic is exact.
{: .lead }

## The model is the same

| SCAMP-5 concept [@Chen2018Scamp5dVS] | Cereals equivalent | Cost on Cereals |
|---|---|---|
| a PE per pixel, one instruction stream for the whole array | the same; optionally several pixels per PE ([virtual patching](../architecture/virtual-patching.md)) | — |
| six general-purpose analogue registers | named registers of any width in the PE's 1,024 bits (`KernelBuilder.reg(name, bits)`) | — |
| 13 one-bit digital registers | 1-bit registers, same mechanism | — |
| FLAG: conditional execution | the predicate: `SETP`, `MOVP`, `INVP`, `ANDP`, … | 1 cycle |
| copy a register | `MOV` | b cycles |
| read a neighbour's value (shift north, east, south, west) | NEWS | b cycles; west b + 2 |
| add, subtract, negate | `ADD`, `SUB`, `NEG` | b cycles |
| halve (divide by two) | read the value one plane higher, then sign-extend | about b cycles |
| absolute value | `ABS` | b + 1 cycles |
| set FLAG where a value is positive or negative | `MOVP` from the sign bit (after a subtraction for a comparison) | 1 cycle |
| global OR of a register, or a count of flagged pixels | `REDUCE` OR, or SUM | 14 + 10b cycles of reducer time |
| read out an image or a few values | `STG` of the planes you need, by DMA | 11 cycles per plane to issue |
| load an image from the host (slow, for debugging) | `LDG` by DMA, fast enough to use every frame | 12 cycles per plane |

Costs are issue cycles for a b-bit value on the deployed 10 × 10-patch array ([ISA tour](../architecture/programming-model.md)); `REDUCE`, `STG` and `LDG` grow with the number of patch columns, and on an 8 × 8 grid they are 12 + 8b, 9 and 10.

## What you have to decide

**Numbers.** SCAMP's analogue registers hold values roughly comparable to signed 8-bit numbers, with
noise and saturation. On Cereals, every value is an exact integer of the width you give it. Decide
the scale of each analogue quantity and give each register enough bits for its range: wider values are
correct and cost only a few more cycles. If the original algorithm relied on saturation, write the clip
explicitly.

**Multiplication.** SCAMP composes products from additions and halvings. Keep that if the factors are
constants (it is cheap bit-serially too). For dense int8 products with many weights, use the
[Type-2 MAC lanes](../architecture/type2.md).

**Resolution.** SCAMP-5 is 256 × 256. The deployed Cereals v1 array is 60 × 60, so a port either
runs at a lower resolution or holds several pixels in each PE: on the 48 × 48 image of 30 September
2026, [DIP](../workloads/dip.md) and [optical flow](../workloads/pyrlk.md) ran at 144 × 144 with nine
pixels per PE; on Cereals v1 optical flow runs at 180 × 180 (nine pixels per PE) and DIP at
240 × 240 (sixteen). Size the registers
first, then check the [memory budget](../design/budget.md).

**Readout.** Because data is exact and I/O is fast, a port can return dense intermediate results for
checking, then switch to a compact output once it matches.

## A workflow that works

1. **Write an exact reference** in NumPy that reproduces the SCAMP algorithm in integer arithmetic at
   the widths you chose. This is the oracle for every later step.
2. **Allocate registers** with `KernelBuilder.reg()`, named after the SCAMP registers they replace.
3. **Translate operation by operation**, using the table above. Keep the SCAMP structure: the same
   sequence of shifts, additions and flag updates.
4. **Compare the complete output** with the reference in the simulator, bit for bit, then read the
   cycle report and the debugger to see where the time goes
   ([first kernel](first-kernel.md)).
5. **Optimise**: hold several pixels per PE for resolution, give values their minimal widths, replace
   long addition chains by exact operations, and keep state resident between frames.
6. **Run on the board** with the exported bundle and the same output check.

## Two ports to learn from

- **[Descriptor-in-Pixel](../workloads/dip.md)**, a SCAMP-7 algorithm [@Bose_2025_CVPR]. The original
  code has not been released, so we reimplemented it from the paper. It uses only neighbour operations
  and predication, keeps 109 bits of state per pixel, and holds nine pixels per PE.
- **[PixelRNN](../workloads/pixelrnn.md)**, a SCAMP-5 recurrent encoder [@So_2024_CVPR], ported from the
  authors' released model. Its binary weights and recurrent state stay in the array for the whole
  sequence.

!!! warning "Limitation"
    There is no automatic translator or compiler yet: every mapping on this site was written by hand.
    A compiler from a SCAMP-like or array-language description is one of the open problems
    ([roadmap](../project/limitations.md)).
