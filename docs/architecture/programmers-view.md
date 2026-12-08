# The programmer's view

For Type-1 code the patches disappear. Column k of a patch memory is exactly the M bits of PE k, so the programmer sees a uniform array of PEs (60 × 60 on the deployed Cereals v1), each with M single-bit addresses and NEWS neighbours that work across patch borders: the SCAMP programming model, with much more memory.
{: .lead }

{{ video("equivalent_model") }}

## One PE per pixel, M bits each

Physically, every patch has one M × 36 memory feeding 36 PEs. Read the same memory by columns
instead of rows, and column k is the private memory of PE k: M single-bit addresses,
0 … M − 1. No Type-1 instruction depends on which patch a PE belongs to:

- every PE executes the same instruction on its own column;
- NEWS shifts cross patch borders, so the array behaves as one 60 × 60 grid, with zeros entering at
  its outer edge;
- each PE has its own predicate, carry and borrow.

This is what keeps Cereals backward compatible with PPA algorithms: SCAMP programs are written
against exactly this model of a uniform grid of identical PEs.

## There are no types, only addresses and widths

A PE's memory is a column of bits. A program decides what lives where: an 8-bit pixel is 8
consecutive addresses, a predicate mask is 1, a 26-bit sum is 26. Every instruction states the
width it operates on, from 1 to 32 bits, and costs that many cycles. Rebasing an address exposes the
upper planes of a value without copying it.

The Python API names these ranges so that programs stay readable:

```python
from cereals import KernelBuilder

b = KernelBuilder("difference")
image = b.reg("image", 8)                  # addresses 0–7
previous = b.reg("previous", 9)            # addresses 8–16: last frame, top plane kept zero
delta = b.reg("delta", 9, signed=True)     # addresses 17–25
b.setp()                                   # enable every PE
b.load_u8(image)                           # the new frame into planes 0–7
b.mov(delta.view(0, 8), image)             # copy into the low 8 planes: 8 cycles
b.movi(delta.view(8, 1), 0)                # clear the ninth plane: 1 cycle
b.sub(delta, previous)                     # delta = image − previous, signed: 9 cycles
b.mov(previous.view(0, 8), image)          # keep this frame for the next call: 8 cycles
kernel = b.build()
print(kernel.listing())                    # the exact 32-bit RTL instruction words
```

Run on two random frames in the simulator, `delta` equals the second frame minus the first at
all 3,600 PEs of the deployed array. The state in `previous` stays in the array between calls, which is how PPA programs
carry information from frame to frame.

A real layout is denser. The production [Descriptor-in-Pixel](../workloads/dip.md) kernel keeps
eleven variables, 109 bits, for each pixel, and nine pixels in every PE.

## Explore the layout

Click any pixel. The eight bit planes show where its value lives; the column is the PE's view
(addresses 0–7), and the rows below are the physical view of its patch memory, one 36-bit word per
plane.

{{ widget("bitplanes") }}

Next: [Type-1 bit-serial arithmetic](type1.md).
