# Type-2 shared MACs

Each patch has four signed int8 multiply–accumulate lanes with 24-bit accumulators. They work on the same patch memory as the PEs, read sideways: IMPORT turns bit planes into packed int8 words, MAC multiplies and accumulates four lanes per cycle, SCALE/CLIP requantises, and EXPORT turns the results back into bit planes. 64 patches give 256 int8 MACs per cycle.
{: .lead }

{{ video("type2_patch") }}

## Why a second execution mode

Bit-serial arithmetic keeps each PE small, but it is slow for the repeated multiply–accumulates
that dominate neural networks: one signed 8-bit multiply–accumulate takes
{{ num("mac.bitserial_cycles") }} cycles on a PE. A word-parallel multiplier would remove that cost,
but one per PE would greatly reduce the number of PEs that fit
([memory is the chip](../design/memory-first.md)). Cereals therefore places T shared int8 lanes in
each patch: expensive arithmetic at a coarser granularity than the PEs, with T as an explicit
trade-off between parallelism and wide arithmetic. In the 45 nm layout of Cereals v1, the four lanes of every
patch, with their accumulators, take {{ num("asic45.t2_share_cm") }} of the chip's cells and memories, and they give
{{ num("mac.gain") }} the multiply–accumulate throughput of bit-serial execution.
{{ badge("asic") }}

## One memory, two layouts

Type-1 reads the patch memory as **bit planes**: one address holds one bit of all 36 PEs. Type-2
reads it as **packed words**: one 36-bit address holds four 8-bit values side by side (32 bits used),
so nine addresses hold all 36 values of a patch. Dedicated instructions convert between the two;
the conversion is a transposition, the same operation processing-in-memory systems use to move data
between horizontal and vertical layouts [@simdram].

| Instruction | What it does | Cycles |
|---|---|---:|
| `IMPORT` | 8 bit planes → 9 packed words of four int8 values ("corner turn") | 17 |
| `START` | seed the four 24-bit accumulators with the rounding bias | 1 |
| `MAC` | four products `A[lane] · B[lane]` added to the accumulators; A and B are packed words in memory | 1 |
| `SCALE_CLIP` | shift each accumulator right and clamp to int8: one packed result word | 1 |
| `EXPORT` | packed words → bit planes | 17 |

`SCALE_CLIP` is the requantisation step of integer neural-network inference [@jacob2018quantization]:
products accumulate at higher precision, then return to int8.

## Reuse amortises the transposition

IMPORT and EXPORT have a fixed cost, so programs reuse each packed operand across many
multiply–accumulates before converting results back. A 64-input dot product, for example, costs
17 + 64 + 17 cycles: one transposition in, one MAC per input, one transposition out. Because both
modes share the memory and the instruction stream, Type-1 and Type-2 form one heterogeneous fabric,
not two accelerators connected through an external memory hierarchy: a value computed bit-serially
can feed a matrix product and come back without leaving the patch.

## Where it is used

Among the five workloads, the [foveated ViT encoder](../workloads/fvit.md) uses Type-2 for its linear
layers, with one token held in each patch: their weights are shared by all tokens and can be broadcast to
every patch. The attention products QKᵀ and P·V differ for every pair of tokens, so they run bit-serially
on the PEs. In its profile, the MAC lanes take
{{ num("fvit.type2") }} of the active time; even infinitely fast lanes would shorten an encoder pass by
at most {{ num("cf.fvit.mac") }}, because the rest of the time goes to Type-1 work and to the host.
{{ badge("model") }}

[Type-2 compute](../type2_compute.md) works through a small example by hand, and
[Type-2 in depth](../type2_in_depth.md) follows it through the RTL.

Next: [systolic mode](systolic.md).
