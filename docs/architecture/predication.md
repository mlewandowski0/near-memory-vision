# Predication

Every PE has a 1-bit predicate. Instructions are still broadcast to the whole array, but only PEs whose predicate is set commit their result. Updating the predicate takes one cycle, and it can be saved to and restored from memory, which gives each virtual region its own mask.
{: .lead }

{{ video("predication") }}

## Data-dependent decisions in a SIMD array

Cereals runs a single instruction stream, but that does not mean every PE must update its state
on every instruction. Each PE contains a predicate register that controls whether the result of
an incoming instruction is written to memory. SCAMP-5's FLAG register plays the same role
[@Chen2018Scamp5dVS], so conditional SCAMP code maps directly onto it.

Thresholding is the simplest example. The image is compared with a value, which sets the predicate
only where the condition holds. Subsequent instructions are still broadcast to every PE, but only
the selected PEs write their destination. This is the complete threshold kernel from
[`simulation/examples/threshold.py`](../../simulation/examples/threshold.py):

```python
source = builder.reg("source", 8)
delta = builder.reg("delta", 8, signed=True)
output = builder.reg("output", 8)

builder.setp(label="enable all PEs")
builder.load_u8(source, label="load input")
builder.mov(delta, source)
builder.subi(delta, 128)                                   # delta = pixel − 128
builder.predicate_from(delta, bit=7, label="select input below 128")   # p ← sign bit
builder.movi(output, 0)                                    # where p: output = 0
builder.invp()                                             # p ← not p
builder.movi(output, 255)                                  # where p: output = 255
builder.setp(label="enable output transfer")
builder.store_u8(output, label="store output")
```

The comparison is an ordinary subtraction; its sign bit becomes the predicate (`MOVP`, one cycle).
The two `MOVI` instructions then write different constants into complementary sets of PEs.

## Predicate instructions

| Instruction | Effect | Cycles |
|---|---|---:|
| `SETP` | predicate = 1 in every PE | 1 |
| `INVP` | invert the predicate | 1 |
| `MOVP` | predicate ← one bit plane of memory: this is how data becomes control | 1 |
| `ANDP`, `ORP`, `XORP` | combine the predicate with a bit plane | 1 |
| `STP` | store the predicate to a bit plane (itself predicated) | 1 |
| `PI` patterns | predicate ← a row mask combined with a column mask, both given in the instruction | 1 |

Ordinary memory writes are predicated; predicate updates are not gated by the old predicate.
`STP` writes only where the predicate is set, so clear its destination first if you need a complete
0/1 mask. The [ISA](../ISA.md#43-predicate-p-type-4-and-pi-type-5) has the encodings.

## A mask for every virtual region

Because the predicate is loaded from any bit plane in one cycle, every
[virtual region](virtual-patching.md) can keep its own mask: the program computes each region's
condition into that region's memory and loads it with `MOVP` before working on the region. `STP`
stores the current predicate when it has to be kept for later.

## How much of the array is enabled

Predication disables part of the array whenever a condition selects a subset of pixels. Across the
workloads, the share of possible Type-1 arithmetic and logic writes that the predicate enables
ranges from {{ num("dip.coverage") }} in Descriptor-in-Pixel to {{ num("pixelrnn.coverage") }} in
PixelRNN ([where the time goes](../results/profile.md)). {{ badge("model") }}

Next: [neighbours, reductions and broadcast](communication.md).
