# Type-2 Compute — DSP MAC, explained

Type-2 provides signed int8 multiplication and accumulation shared by each
patch. The deployed patch has four MAC lanes and 24-bit accumulators.
This speeds arithmetic-heavy inner loops; application benefit also depends
on packing, transfers and the work left on the host. See [performance](results/performance.md).

This page explains how it works, with small worked examples you can follow by hand.

---

## 1. The core idea

A linear layer computes, for each output channel `oc`:

```
Y[oc] = clip( ( round + Σ_k  X[k] · W[oc,k] ) >> s )
```

`X` is the input vector, `W` the weight matrix, `s` a fixed right-shift that rescales
the signed 24-bit accumulator back to int8 (in the encoder `s = 6`, `round = 2^(s-1) = 32`).

Type-2 maps this onto the **integrated 24-bit accumulator (`P`)**: seed `P` with
the round bias, then accumulate `X[k]·W[oc,k]` one input channel at a time. The behavioral RTL requests DSP inference for this operation.
The patch overrides the standalone unit's 48-bit default with 24 bits;
accumulation wraps at that width before output clipping.

---

## 2. Two memory layouts: bit-planes vs packed

This is the one concept everything else hangs on.

**Type-1 stores numbers as bit-planes.** Each memory address holds *one bit* of every
PE. An int8 value occupies 8 consecutive addresses. Good for bit-serial ALUs (process
one plane per cycle), useless for a DSP (which wants a whole byte at once).

**Type-2 stores numbers packed.** One 36-bit address holds **four 8-bit PE values**
side by side (4×8 = 32 bits, 4 spare). Nine addresses cover a patch's 36 PEs. Now a
single read hands the DSP a whole operand.

```
  Four PE values 40,41,42,43 (one "group" of 4 lanes)

  BIT-PLANE layout (Type-1)          PACKED layout (Type-2)
  addr  bit of each PE               addr  the four bytes
  ----  ----------------            ----  -----------------------
   p0   0 1 0 1   (LSBs)             w0   [ 40 | 41 | 42 | 43 ]
   p1   0 0 1 1
   p2   0 0 0 0                       one read → four operands
   p3   1 1 1 1
   p4   0 0 0 0
   p5   1 1 1 1
   p6   0 0 0 0
   p7   0 0 0 0   (MSBs)
   ^ 8 addresses, 1 bit/PE           ^ 1 address, 4 bytes
```

The **corner-turn** (`IMPORT`/`EXPORT`) converts between these two — it's a transpose.
See §5.

---

## 3. The operations

| Op | What it does |
|----|--------------|
| `IMPORT` | bit-planes → packed words (corner-turn in) |
| `START`  | seed the DSP accumulators with the round bias |
| `MAC`    | `P[lane] += A[lane] · B[lane]` for 4 lanes, one cycle |
| `SCALE_CLIP` | `out[lane] = clip( P[lane] >> s )` → one packed result word |
| `EXPORT` | packed words → bit-planes (corner-turn out) |
| `IMPORT.REPL` | replicated-operand import; behavior depends on corner-turn style |
| `SYS.STEP` | dedicated packed systolic step; see the systolic page. Not built in Cereals v1, where it is a reported NOP |

The arithmetic sequence is **IMPORT → START → MAC loop → SCALE_CLIP → EXPORT**,
with staging and reuse chosen by the mapping.

---

## 4. A worked example — 4 output channels

One patch computes 36 output channels, in **9 groups of 4** (the 4 DSP lanes). Let's
follow **one group** (4 outputs) with a 2-element input. Scale `s = 6`, `round = 32`.

**Inputs**

```
X = [40, 30]                 (input vector, in_dim = 2)

weights W[output][input]:
  W[0] = [50, 60]
  W[1] = [10, -20]
  W[2] = [-30, 40]
  W[3] = [ 5,  5]
```

**Reference answer** (compute it the plain way):

```
Y[0] = clip((32 + 40·50 + 30·60 ) >> 6) = clip(3832 >> 6) = clip(59) = 59
Y[1] = clip((32 + 40·10 + 30·-20) >> 6) = clip(-168 >> 6) = clip(-3) = -3
Y[2] = clip((32 + 40·-30+ 30·40 ) >> 6) = clip(  32 >> 6) = clip( 0) =  0
Y[3] = clip((32 + 40·5  + 30·5  ) >> 6) = clip( 382 >> 6) = clip( 5) =  5
```

**Packed operands.** The activation is *broadcast* (every lane gets the same `X[k]`);
the weights are *per-lane* (lane `oc` gets its own row):

```
A-word[k] = X[k] replicated ×4         B-word[k] = the 4 weights for input k
  A-word[0] = [40,40,40,40]              B-word[0] = [W0,0 W1,0 W2,0 W3,0] = [ 50, 10,-30, 5]
  A-word[1] = [30,30,30,30]              B-word[1] = [W0,1 W1,1 W2,1 W3,1] = [ 60,-20, 40, 5]
```

**Run the ops** (track the four DSP accumulators `P[0..3]`):

```
START  seed=32        P = [   32,    32,    32,    32]
MAC  A-word[0],B-word[0]   P += 40·[50,10,-30,5]
                       P = [ 2032,   432, -1168,   232]
MAC  A-word[1],B-word[1]   P += 30·[60,-20,40,5]
                       P = [ 3832,  -168,    32,   382]
SCALE_CLIP            Y = clip(P >> 6)
                       Y = [   59,    -3,     0,     5]   ✓ matches the reference
```

The four outputs were computed **in parallel** by the four DSP lanes, and the input
was streamed in **one channel per `MAC`**.

---

## 5. The corner-turn (`IMPORT` / `EXPORT`)

The layer's inputs arrive in Type-1 **bit-plane** form (that's what the bit-serial
ops produce) and the results must leave in bit-plane form (so the next bit-serial op
can use them). The DSP needs **packed** form. `IMPORT`/`EXPORT` bridge the two — a pure
bit-transpose.

```
IMPORT:  read 8 bit-planes  ──►  write 9 packed words   (using the example from §2)

   p0..p7  (8 addresses, 1 bit/PE)        w0..w8 (9 addresses, 4 bytes each)
   for the first group:                   w0 = [40, 41, 42, 43]
     bit b of value = plane p_b           (each byte reassembled from its 8 planes)

EXPORT:  the reverse — read 9 packed words ──► write 8 bit-planes
```

Each default-style corner turn occupies `8 + 9 = 17` issue cycles.
How often it is paid depends on the operand layout, group loop and reuse;
it is not necessarily once per layer. Style 1 costs 81 cycles for IMPORT
and 80 for EXPORT, while IMPORT.REPL remains 17. Under style 0, replicated
source planes must already represent the intended repeated values.

---

## 6. Scaling to a full patch — the hybrid loop

A patch has 36 PEs = 36 output channels, but only 4 DSP lanes. So the patch loops
**9 groups** (outer) × **in_dim input channels** (inner):

```
for group g in 0..8:                 # 9 groups of 4 output channels
    START                            #   seed P with round
    for k in 0..in_dim-1:            #   stream the input vector
        MAC  A-word[k], B-word[g][k] #   accumulate one channel (4 lanes)
    SCALE_CLIP → result word[g]      #   rescale + pack the 4 outputs
```

In firmware this is a **nested REPEAT loop** (compact: one loop body, the addresses
auto-stride), not 9× unrolled. Each patch runs the same broadcast program on its own
token's data (SIMD across 64 patches).

**Round-in-DSP trick.** The `round` bias is folded into the `START` *seed* rather than
added by `SCALE_CLIP`. Because `round + Σ A·B` equals the rounded sum (addition
commutes), this keeps the accumulator in a **single DSP per lane** — a separate
"add the round" step would have inferred a second DSP and doubled the DSP count.

---

## 7. Why it's lean in hardware

- The multiply + 24-bit accumulate live **entirely in the DSP** (`(* use_dsp="yes" *)`
  on a behavioral `a*b+p` — Verilator simulates it, Vivado maps it to a DSP48E2).
- **Sync reset** on the accumulator keeps `P` inside the DSP's own register; an async
  reset would spill the 24-bit accumulator into fabric flip-flops.
- `SCALE_CLIP`'s shift is a fixed *wire window* (`acc[s +: 8]`), so only the int8
  saturate is real logic.
- The deployed grid contains 256 MAC lanes. Full-system utilization and
  timing are recorded in [performance](results/performance.md); historical
  single-patch synthesis deltas are not whole-application speedups.

## 8. Integration and scope

The MAC unit exposes parameters when instantiated on its own, but the
integrated patch derives its lane count from the memory word width and caps
it at four. Changing only a standalone-unit parameter does not change the
deployed array's arithmetic granularity.

The linear-layer path uses IMPORT, START, MAC, SCALE_CLIP and EXPORT,
with address-strided REPEAT loops. Applications must fit live operands and
scratch regions in local memory and account for finite accumulator width.
See [Type-2 in depth](type2_in_depth.md) for the memory path and
[systolic mode](systolic_array_mode.md) for the separate, RTL-tested overlay.
