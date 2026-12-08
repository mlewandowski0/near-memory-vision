# Optical flow on CEREALS: `lkpyr`

> **Scope.** This page describes the 48 × 48 `lkpyr` program of the 30 September 2026 release
> (`examples/optical_flow/`, `hardware/fpga/release_200mhz_2026_09_30/`). The Cereals v1 port, which takes
> 180 × 180 frames on the 60 × 60 array through the io-boost command lists, is in
> [`software/pyrlk/`](../software/pyrlk/README.md).

`lkpyr` is a pyramidal Lucas-Kanade optical flow program that runs entirely on the
array. It takes two 144×144 greyscale frames and returns one motion vector per PE,
a 48×48 field in which each vector covers its PE's 3×3-pixel block. The host only
tiles the frames, runs the DMA transfers, starts cached kernels and unpacks the
result.

This page explains the algorithm, how it is laid out in PE memory, the fixed-point
arithmetic, and how each stage maps onto the ISA. The source is the reference:

| File | Contents |
|---|---|
| [`examples/optical_flow/reference.py`](../examples/optical_flow/reference.py) | Independent NumPy specification, about 30 lines for the algorithm itself (`lkpyr()`) |
| [`examples/optical_flow/kernels.hpp`](../examples/optical_flow/kernels.hpp) | Kernel generators for every stage, the plane map, and the bit-exact C reference `pyr::reference_lkpyr` |
| [`examples/optical_flow/lk_kernels.hpp`](../examples/optical_flow/lk_kernels.hpp) | Lucas-Kanade building blocks: fine-level products, solve, divider, quarter-pixel warp |
| [`examples/optical_flow/main.cpp`](../examples/optical_flow/main.cpp) | Host program: kernel cache, tiling, DMA, the stage schedule (`run_unit`), readback, checks |
| [`examples/optical_flow/README.md`](../examples/optical_flow/README.md) | Contract and reproduction commands |

The earlier Flow192 program is kept as `hardware/fpga/sw/optical_flow_old/`.
`lkpyr` reuses its driver and instruction encoding.

## Contract

| | |
|---|---|
| Input | Two 144×144 `uint8` frames, A (earlier) and B (later) |
| Output | 48×48 records of two little-endian `uint16`, `(Fu, Fv)`, row-major |
| Encoding | 12-bit Q.7 with a 16 px bias: `u = Fu / 128 − 16` px, range [−16, 16) px, resolution 1/128 px |
| Meaning | B(p + d) ≈ A(p): the vector is where the content of A's block moved to in B |
| Modes | `pairs`: unit u uses frames (2u, 2u+1). `stream`: unit u uses frames (u, u+1) and the array moves the newer frame into the older slot instead of reloading it |
| Fabric | 69 cached kernels, 7,270 of 8,128 IMEM words. 18 input DMA frames per pair (9 in stream mode) and 3 readback frames |

## 1. Background: Lucas-Kanade and the pyramid

### The LK equation

Lucas-Kanade assumes that a pixel keeps its brightness as it moves. To first order,
for a displacement (u, v):

```
Ix·u + Iy·v + It = 0
```

Here `Ix, Iy` are the spatial gradients of A and `It = B − A`. One pixel gives one
equation in two unknowns, so LK assumes the motion is constant over a window and
solves the least-squares system:

```
| Sxx  Sxy | |u|     | Sxt |        Sxx = ΣIx²   Syy = ΣIy²   Sxy = ΣIx·Iy
| Sxy  Syy | |v| = − | Syt |        Sxt = ΣIx·It Syt = ΣIy·It
```

Cramer's rule gives the solution:

```
det = Sxx·Syy − Sxy²
u   = (Sxy·Syt − Syy·Sxt) / det
v   = (Sxy·Sxt − Sxx·Syt) / det
```

These are exactly the expressions in `solve()` ([reference.py](../examples/optical_flow/reference.py)
and `lk::build_solve` in [lk_kernels.hpp](../examples/optical_flow/lk_kernels.hpp)).

### Why a pyramid

The linearisation only holds for motions well under one sample of the gradient
spacing. To reach larger motions, the program:

1. measures motion on a blurred, coarse image, where a large motion is a small one;
2. moves (warps) B back by the current estimate, so only a small leftover motion remains;
3. measures that leftover at a finer scale and adds it to the estimate.

`lkpyr` uses two coarse levels and one full-resolution level. Each solve is clipped
to a correction of at most one unit of its level, so the coarse levels catch the
large motion and the fine level refines it.

### How the code scales the gradients

Every level computes gradients and temporal differences with the same factor of 2,
so the LK quotient comes out directly in units of the gradient spacing `s`:

- `ix = A(x+s) − A(x−s) ≈ 2s · ∂A/∂x`
- `it = 2 · (Bwarped − A)`, computed as `BWC − 2A` (coarse) or `(BW4 − 4A) >> 1` (fine)

Substituting `B(x) = A(x − d)` gives `it ≈ −2d · ∂A/∂x`, so `u = −Σix·it / Σix² = d / s`.
The quotient is the displacement in units of `s` samples. This is why a level-2 unit
is 3 PEs, a level-1 unit is one PE, and a fine unit is one pixel.

## 2. Data layout on the array

### R = 3 virtual patching

The array is 48×48 PEs and the frame is 144×144, so each PE owns a 3×3 pixel block.
PE memory is divided into nine **regions** of `RS = 111` planes
([lk_kernels.hpp](../examples/optical_flow/lk_kernels.hpp): `R = 3, RS = 111, NREG = 9`),
using 999 planes in total. Region `r` holds the pixel at offset `(r / 3, r % 3)`
inside the PE's block:

```
frame[(py*3 + r/3), (px*3 + r%3)]  lives in PE (py, px), region r
```

The host does this tiling in `tile_into_txbuf` ([main.cpp](../examples/optical_flow/main.cpp)):
one 48×48-byte DMA frame per region, followed by one `LDG` kernel (a 3-word `REPEAT`
of 8 `LDG`s) that writes the 8 bit planes of that region.

A full-resolution operation therefore runs its instruction sequence once per region.
A one-pixel move goes through `vp::vshift_one`, which either changes region inside
the PE or hops one PE through NEWS, depending on the region.

### Plane map

Region-relative planes (the same offsets repeat in every region):

| Planes | Contents |
|---|---|
| 0..7 | Frame A pixel (`F_S0`) |
| 8..15 | Frame B pixel (`F_S1`) |
| 16..60 | "Chunk A" (`CA(r)`, 45 planes): per-PE LK sums and temporaries, warp codes and gathers |
| 61..70 | `BW4`: 4× warped B pixel (10 planes) |
| 71..80 | "Q chunk" (`Q(r)`, 10 planes): coarse images, the block-shifted frame B (`F_BS`, 71..78) |
| 81..110 | "Chunk B" (`CB(r)`, 30 planes): persistent per-PE fields |

Per-PE quantities need only one copy per PE, not one per region, so they live at
absolute plane addresses inside a particular region's chunk. For example, the flow
field `FU_` / `FV_` (12 planes each) and the four grid-edge flags sit in chunk B of
region 3. The coarse images `A1_`, `B1_`, `A2_`, `B2_` occupy the Q chunks of
regions 1–4. Many `static_assert`s in [kernels.hpp](../examples/optical_flow/kernels.hpp)
check that the temporaries of each stage do not overlap live data.

## 3. Fixed-point conventions

All arithmetic is integer, and every value has a fixed width chosen for its proven
range.

### Fields

A flow field is stored as an unsigned biased Q.7 number: 1/128 of the level's unit,
plus a bias that keeps it non-negative.

| Level | Unit | Bias | Field width | Notes |
|---|---|---|---|---|
| Level 2 | 3 PEs = 9 px | 512 (4 units) | 12 planes | `F2 = 512 + q` |
| Level 1 | 1 PE = 3 px | 2048 (16 units) | 12 planes | `F1 = 2048 + 3·(F2 − 512)` at hand-over |
| Fine | 1 px | 2048 (16 px) | 12 planes | `F = clip(2048 + 3·(F1 − 2048), 0, 4095)` at hand-over |

Going down a level multiplies the field by 3 because the unit shrinks by 3.

### Value widths

| Quantity | Width | Bound |
|---|---|---|
| Frame pixels | 8 bits | 0..255 |
| Block images A1, B1 (sum of 9 px >> 3) and A2, B2 | 9 bits (10 planes with a zero plane) | < 512 |
| Coarse gradients `IX`, `IY` | 10-bit signed | \|A\| < 512 |
| Coarse temporal `IT = BWC − 2A` | 11-bit signed | |
| Fine gradients | 10-bit signed | \|ix\| ≤ 255 |
| Fine temporal `(BW4 − 4A) >> 1` | 10-bit signed | \|it\| ≤ 510 |
| Products | 22 planes (coarse), 20 planes (fine) | \|ix·it\| < 2^20 / < 2^17 |
| Windowed sums | 26 planes | Worst case about 13.1M < 2^25 (bound derived in `build_pyr_box`) |
| Normalised sums | 12-bit signed | Block floating point (Section 4.4) |
| Solve products, `det`, numerators | 24-bit signed | 12×12-bit products |
| Quotient `q` | 9-bit signed Q.7 | \|q\| ≤ 128 = one unit |

## 4. The LK solve on the array

Every level uses the same five steps: products, window, normalise, solve, divide.
In [main.cpp](../examples/optical_flow/main.cpp), `window_solve(box)` runs the last
four as kernels `box → norm → solve → divu → divv`.

### 4.1 Gradients and products

- **Coarse** (`build_pyr_cprod`, s = 3 at level 2 and s = 1 at level 1): the program
  forms `IT11 = BWC − 2A`, then `IX = A(x+s) − A(x−s)` and `IY` by chaining `s` NEWS
  hops (`pe_chain`). Where any ±s neighbour lies outside the array, an OR of the
  four edge flags (`EDGE_` for s = 1, `EDGE3_` for s = 3) predicates `IX` and `IY`
  to zero.
- **Fine** (`lk::build_products`, per region): `IT = (BW4 − 4A) >> 1` and
  one-pixel central differences through `vshift_one`. Gradients are zeroed on the
  frame's outer 1-pixel ring, i.e. regions `r < 3` on the top PE row, `r ≥ 6` on the
  bottom row, `r % 3 == 0` on the left column and `r % 3 == 2` on the right column.

The five products `ix², iy², ix·iy, ix·it, iy·it` use the bit-serial multiplier
`vp::mul_pe`. Each product is sign-extended and added into a 26-plane sum
`SUMP(k)`. In the fine level the same five sums accumulate across all nine
regions, so **the sum over each PE's 3×3 pixel block comes free from the region loop**.

### 4.2 Window

`build_pyr_box(spacing, taps)` is one separable box pass over the five sums: rows,
then columns. Taps are `spacing` PEs apart and the window has zero fill outside the
array. Each tap chains from the previous one, so a 5-tap axis costs 2 × spacing NEWS
hops per direction.

| Level | Window | Pixels covered |
|---|---|---|
| Level 2 | 5×5, taps 3 PEs apart | 45×45 px |
| Level 1 | 5×5, taps 1 PE apart | 15×15 px |
| Fine | 3×3 PEs over per-block sums | 9×9 px |

### 4.3 Why normalise

A bit-serial multiply of an a-bit and a b-bit operand costs roughly a·b issue steps.
Multiplying 26-bit sums directly would be expensive, so the sums are first reduced
to 12 bits.

### 4.4 Block floating point (`build_pyr_norm`)

All five sums of a PE share one right-shift `k`, chosen so that the largest
magnitude fits in 12 signed bits:

```
Mx = |Sxx| | |Syy| | |Sxy| | |Sxt| | |Syt|          (bitwise OR has the same leading bit as the max)
k  = max(bitlen(Mx) − 11, 0)
S' = S >> k                                     (arithmetic shift, i.e. floor)
```

Because the shift is shared, the ratios that determine (u, v) are preserved. On the
array, a prefix OR of `Mx` from the top bit down gives one flag per bit position,
and the shift is applied as four predicated in-place stages of 8, 4, 2 and 1 planes.
This avoids a separate copy for every possible `k`.

### 4.5 Solve and gate (`lk::build_solve`)

Six 12×12 → 24-bit multiplies form `det`, `num_u` and `num_v`. The program also
computes a reliability gate:

```
gate = det > Sxx + Syy        (on the array: the sign bit of det − trace − 1)
```

A small determinant relative to the trace means the window has no texture or only a
single edge (the aperture problem). There, the update is forced to 0 instead of
dividing by a near-singular matrix. The smoothing that follows each solve fills
these PEs from their neighbours.

### 4.6 Division (`lk::build_div`)

`q = clip(sign(num) · (|num| << 7) / det, ±128)` is computed by a restoring
bit-serial divider:

- The dividend `|num| << 6` is placed in a 32-plane register.
- Seven restoring steps produce bits 7..1 of q.
- The last bit comes from one more step on the doubled remainder.
- If bit 7 is set, then q ≥ 128, and q is clipped to exactly 128. A wider quotient
  is never needed: bit 7 is set exactly when the true quotient reaches 128.
- The sign is applied with `XORI 511` + `ADDI 1` under a predicate on the
  numerator's sign bit.
- Where the gate is false, q is set to 0.

One solve therefore moves the estimate by at most one unit of its level.

## 5. Warping

Each PE (and at the fine level each pixel) needs B sampled at its own displacement,
but NEWS only moves the whole array one PE in one direction. Warps are built from
**predicated gathers**: all candidate displacements are produced in turn, and each
PE keeps the one whose code matches its own.

```
dst = src                                         (offset 0)
for h in 1..H, both directions:
    cur = NEWS(cur)                               (src moved h hops, zero fill)
    flag = (my_code == ±h)
    MOVP flag ; MOV dst, cur ; SETP
```

The cost grows with the range H, not with the number of distinct displacements in
the image. A 2D shift runs in two stages: rows by the vertical offset, then columns
by the horizontal offset. The column stage reads the **neighbour's** row-gathered
value. Where neighbouring PEs have different vertical offsets, this is not an exact
2D translation. The C reference and the NumPy specification (`gather_axis(gather_axis(b, Kv, 0), Ku, 1)`)
model exactly this behaviour.

A displacement is split into an integer shift and a quarter-unit remainder:

1. **Integer shift.** Level 1 shifts each PE by `K1 ∈ [−6, 6]` PEs (`emit_k1_gather`).
   The fine level shifts B once per block by `K ∈ [−4, 4]` blocks = ±12 px
   (`build_pyr_kshift`, over all 9 regions).
2. **Quarter-unit bilinear remainder.** The remainder is clamped to ±2 units and
   rounded to quarter units, giving an integer part `k ∈ [−2, 2]` and a weight
   `w ∈ {0, 1, 2, 3}`. The gathers fetch `X0 = B(y+k)` and `X1 = B(y+k+1)`, then the
   four corners `Ya..Yd` from those along x, and blend them:

   ```
   R0 = 4·Ya + wx·(Yb − Ya)        R1 = 4·Yc + wx·(Yd − Yc)
   S  = 4·R0 + wy·(R1 − R0)
   ```

   Because `w` has 2 bits, multiplying by `w` is two predicated adds: `+D` under
   bit 0 and `+2D` (an add one plane up) under bit 1. Level 1 keeps `BWC = S >> 3`
   (2× the warped value). The fine level keeps `BW4 = S >> 2` (4× the warped value).

After a solve, the new field is `shift + quarter-rounded residual + q`. The base is
the position B was **actually** sampled at, so quantising the warp does not bias
the estimate: the solve measures motion relative to that exact position.

## 6. Field cleaning: medians and binomial smoothing

The program cleans the field after each coarse solve and between fine iterations.

**Median of 3** (`build_pyr_median`) is separable, x then y, with taps `s` PEs apart.
A neighbour outside the array counts as the bias value, i.e. zero motion. The
comparison logic is `med3(lo, c, hi) = max(min(lo, c), min(max(lo, c), hi))`,
evaluated from three sign bits and two predicated moves. It removes isolated wrong
vectors.

**Binomial rounds** (`build_pyr_sshift` + `build_pyr_sblend`) apply
`F = (lo + 2F + hi + 2) >> 2` along y, then x, with tap spacing `s`. A neighbour
outside the array is replaced by the centre value (replicate). A schedule of growing
spacings spreads reliable estimates into gated or textureless areas at little cost:

| Schedule | Spacings | Used after |
|---|---|---|
| `SCHED2` | 3, 6, 9, 12 | The level-2 solve |
| `SCHED1` | 1, 2, 3, 4, 6 | Each level-1 solve |
| `SCHED0` | 1, 2, 3 | Between the two fine iterations, and at the end |

Implementation details:

- The u field, the v field and a constant-1 plane are packed into one 29-plane word
  (`[u 12][0 0][v 12][0 0][ones 1]`). One NEWS chain therefore moves both fields and
  an "exists" flag together.
- Hops 2..s run as a 2-word `REPEAT` body, so the kernel size does not grow with `s`.
- The chained ones-plane is 1 where the neighbour exists, and selects between the
  value that arrived and the outside rule.
- Each distinct `(axis, s)` pair gets one fetch kernel, and a single blend kernel
  serves all of them.

## 7. The full pipeline

The stages below follow `run_unit` in [main.cpp](../examples/optical_flow/main.cpp).
Kernel names are those built in `build_kernels()`. The NumPy function `lkpyr()` in
[reference.py](../examples/optical_flow/reference.py) follows the same order.

### 7.0 Load

| Step | Kernel(s) |
|---|---|
| Stream mode only: copy B → A on the array (8 planes × 9 regions) | `kc_shift` |
| For each frame and each region: tile, DMA, LDG 8 planes | `kc_ldg[slot][r]` |
| Grid-edge flags: 1-hop `EDGE_` and 3-hop `EDGE3_` (N, S, W, E), constant-1 plane | `kc_edges` |

### 7.1 Coarse images

```
A1 = (sum of the PE's 9 region pixels) >> 3          9 bits                 kc_block
B1 likewise
A2 = (3×3 PE box of A1 + 4) >> 3                     the same 9×9 px blur   kc_l2img
B2 likewise
A2, B2 ← one binomial round with spacing 3           presmooth              kc_pre2[0], smooth_round(3), kc_pre2[1]
```

Level 2 is **not stored at lower resolution**: every PE holds an A2 sample, and
coarseness comes from tap spacing (3 PEs) in the gradients, window and smoothing,
in the same way as a dilated convolution. The presmooth reuses the field-smoothing
kernels by temporarily copying A2 and B2 into the `FU_` / `FV_` planes.

### 7.2 Level 2: one solve

```
BWC = 2·B2                                           no warp                kc_bwc2
products with s = 3                                                         kc_cprod[1]
5×5 window, taps 3 apart; norm; solve; divide                               window_solve(kc_box[2])
F2 = 512 + q                                                                kc_cfield2
median of 3 (s = 3); binomial SCHED2                                        kc_med[1], smooth(SCHED2)
F1 = 3·F2 + 512                                      hand-over to level 1   kc_hand[1]
```

### 7.3 Level 1: two solves, each after a warp

```
repeat 2×:
  K1 = clip(round((F1 − 2048) / 128), −6, 6)         integer PE shift       kc_cwarp1
  Fr = F1 − 128·K1                                    residual
  BS1 = B1 gathered by (K1v, K1u)                     predicated two-stage gather
  BWC = 2 × bilinear(BS1 at clamp(Fr, ±2 units))      quarter units
  products with s = 1                                                       kc_cprod[0]
  5×5 window; norm; solve; divide                                           window_solve(kc_box[1])
  F1 = 128·K1 + qbase(Fr) + q                                               kc_cfield1
  median of 3 (s = 1); binomial SCHED1                                      kc_med[0], smooth(SCHED1)
F = clip(3·F1 − 4096, 0, 4095)                       hand-over to pixels    kc_hand[0]
```

`K1` depends only on the field, which does not change between the warp and the
update. `kc_cfield1` therefore recomputes `K1` instead of keeping the codes alive
across the solve, which saves planes.

### 7.4 Fine level: two block-LK iterations

```
K = clip(floor((F − 2048 + 192) / 384), −4, 4)       nearest block (384 = 3 px)    kc_kladder
BS = B shifted per block by (3·Kv, 3·Ku) px          computed once, both iterations  kc_kshift[0], kc_kshift[1]
repeat 2× (the second time after binomial SCHED0):
  T = 12-bit upsample of F to every pixel                                          kc_split
  U = 512 + clip(T − 2048 − 384·K, ±256)             residual, ±2 px around the block shift
  quarter codes per region; FQ = the PE's own centre code
  BW4 = 4 × bilinear(BS at U, V)                     y stage, then x stage + blend   kc_warpy, kc_warpx
  clear sums; per-region gradients and products                                     kc_lkinit, kc_fprod
  3×3 PE window; norm; solve; divide                                                window_solve(kc_box[0])
  F = clip(384·(K + 4) + (FQ << 5) + q, 0, 4095)                                    kc_ffield
binomial SCHED0                                                                     smooth(SCHED0)
```

Notes on the fine level:

- **`kladder`** computes `K + 4` without a divider: it counts the thresholds
  `F − 320 ≥ 384·j` for j = 1..8 with eight predicated subtract-and-increment
  steps. It also precomputes the eight one-plane flags `(K == c)` that `kshift`
  predicates on.
- **Upsample.** The centre pixel of a block takes the PE's value. Off-centre pixels
  take `(3·P + P_neighbour + 2) >> 2`, vertically and then horizontally, replicating
  at the grid edge. This makes the warp vary smoothly inside a block instead of
  jumping at block boundaries.
- **The residual window.** The block shift `K` is fixed for both iterations. The
  per-pixel warp can therefore reach ±2 px around `3K` px, and the field can reach
  about ±14 px before the final 12-bit clip.
- `384·(K + 4) + (FQ << 5)` equals `2048 + 384·K − 512 + quarter-rounded residual`:
  the update is again relative to the sampled position.

### 7.5 Readback

`FU_` and `FV_` are contiguous (24 planes). Three `STG` kernels each stage 8 planes
as one byte per PE (a V = 1 layout), and each is followed by one DMA receive.
`untile_pe_bits` reassembles a 24-bit word per PE, which the host splits into two
12-bit values. `kc_zero24` clears the plane that `STG` uses as its zero source.

## 8. Edge rules at a glance

| Operation | Outside the array or frame |
|---|---|
| NEWS move / gather | Zero fill |
| Coarse gradients | Zero where any ±s neighbour is outside |
| Fine gradients | Zero on the frame's outer 1-px ring |
| LK window, 3×3 block box | Zero fill |
| Median of 3 | Bias, i.e. zero motion |
| Binomial round | Replicate the centre |
| Upsample | Replicate the edge PE |

The C reference and the NumPy specification reproduce each rule exactly. A changed
edge rule shows up as a bit mismatch.

## 9. Range and resolution

| Level | Largest correction per solve | Solves | Warp range |
|---|---|---|---|
| Level 2 | 1 unit = 9 px | 1 | None (B unwarped) |
| Level 1 | 1 unit = 3 px | 2 | ±6 PEs integer + ±2 units residual |
| Fine | 1 px | 2 | ±4 blocks (±12 px) + ±2 px residual |

The output is clipped to [−16, 16) px with a step of 1/128 px. Accuracy depends on
texture: gated PEs take their value from smoothing alone.

## 10. Verification

Three implementations of the same arithmetic are kept in step:

1. **The fabric program**: the kernels generated by `kernels.hpp` and
   `lk_kernels.hpp`, run on the host simulator or the KV260.
2. **`pyr::reference_lkpyr`**: a bit-exact C model in `kernels.hpp`. `main.cpp`
   compares every unit against it, and its PASS line means all 2,304 vectors
   matched.
3. **`reference.py`**: an independent NumPy specification that shares no source with
   the C model. `reference.py check` compares the app's output files byte for byte.

Because all three use integer arithmetic, agreement means identical bits.

Dataset-free check from the repository root. It writes eight synthetic pairs: a
band-limited random texture moved by 0.3 to 6 px plus a small rotation.

```bash
make -C examples/optical_flow test
```

A run on 7 October 2026 reported 0/2,304 mismatches against the C reference for all
8 units, and `8/8 units byte-identical` against the NumPy specification, with
SHA-256 `a59ed171c79a53c2…` for both outputs.

Any 144×144 pair file, for example a High-Speed Sintel corpus written by
`tools/flow_data/onchip_corpus.py export --size 144`:

```bash
python examples/optical_flow/reference.py expect pairs_144.bin expected.bin
make -C examples/optical_flow simulator
build/optical_flow/optical_flow_sim pairs_144.bin pairs sim
python examples/optical_flow/reference.py check sim expected.bin
```

On a configured KV260, follow [KV260 board care](board_care.md), then:

```bash
make -C hardware/fpga/linux optical-flow
sudo -n make -s -C hardware/fpga/linux run-optical_flow RUN_ARGS="$PWD/pairs_144.bin pairs $PWD/board"
```

## 11. Cost and evidence boundaries

- **IMEM:** 69 cached kernels, 7,270 of 8,128 words, built once in a fixed order
  that fixes every kernel's address. The count includes 407 hazard-gap words: the
  `make optical-flow` build does not define `CEREALS_NO_MOV_GAPS`. Those gaps cost
  1,478 cycles per field (0.99 %).
- **Cycle model (RTL-exact, 200 MHz image):**
  - 149,237 cycles per field in stream mode (157 launches), or 0.746 ms;
  - 149,933 cycles in pairs mode (165 launches);
  - of these, the 144 compute launches take 147,695 cycles.

  The host simulator's own micro-cycle figure (143,718 with default flags, printed
  as 0.862 ms at 166.67 MHz) is a model, not a board measurement.
- **Board timing** (30 Sep image at 200 MHz, 7 October 2026, Table V protocol;
  evidence in `research/paper/pyrlk_20261007/`):

  | | ms per field |
  |---|---|
  | Array, stream | 0.8965 |
  | Array, pairs | 0.9496 |
  | Four A53 cores | 1.728 |
  | One A53 core | 5.934 |

  The measured kernel interval is within 0.4 % of the cycle model. Every timed field
  was bit-exact.
- **Bench mode:** `optical_flow <bundle> <out> <seconds> <windows>` runs the timing
  windows (`CEREALS_PYRLK_MODE=stream|pairs`). The CPU baseline is
  `examples/optical_flow/cpu_lkpyr.hpp`, checked by `make -C examples/optical_flow cpu-test`.
- **Accuracy:** the bit-exactness checks show that the fabric computes the specified
  algorithm. They do not measure flow accuracy, and no accuracy evaluation of
  `lkpyr` has been recorded. `research/paper/flow_onchip_2026-09-20/` covers the
  earlier on-chip flow programs.
