# Neighbours, reductions and broadcast

NEWS moves a bit plane one PE north, east, south or west per cycle, across patch borders. A central reducer combines a value from every selected PE into one exact integer, and broadcasts send a scalar back to every PE or copy one PE's value to its whole patch. Each path has its own cost.
{: .lead }

{{ video("news_reduce_broadcast") }}

## NEWS: neighbour shifts

Many vision operations combine nearby pixels: convolutions, filters, morphology, feature extraction.
Cereals arranges its PEs in a two-dimensional grid with direct links between north, east, south
and west neighbours. A NEWS instruction reads a value from the adjacent PE instead of the local
one; applied to the whole array, it shifts the image by one pixel.

- A b-bit shift north, east or south takes **b cycles**; west takes **b + 2** on the deployed image,
  because the data flows against the eastward instruction pipeline.
- Shifts **cross patch borders**: during Type-1 execution the array is one 60 × 60 grid and the
  patch hierarchy is invisible, which keeps SCAMP algorithms valid.
- Values from beyond the outer edge of the array read as **zero**.

Together with the state that stays in each PE between frames, NEWS lets local algorithms exploit
spatial locality within an image and temporal locality across frames without a central network.

{{ video("news_patch_move") }}

The 30 September 2026 image also had `PATCH.E`, which passed every patch's plane to the patch k
places east in b(k + 1) cycles instead of the 6·k·b cycles that NEWS would need. Cereals v1 removes
`PATCH.E` and `PATCH.HOPS` (they retire as reported NOPs), so whole-patch moves use NEWS.

## Reductions: the whole array to one number

Some computations need information from the whole frame: image statistics, the number of pixels
that satisfy a condition, a threshold derived from the image, global pooling, the normalising sums
of attention. Many vision pipelines are also compressive: they reduce dense pixel data to a small
representation [@Bose_2025_CVPR; @So_2024_CVPR; @caron2021emerging].

A reduction combines the values of the selected PEs. The predicate decides which PEs take part, and
the instruction gives the source field and the operation. A sum over a B-bit field at address A is

\[
\mathrm{REDUCE}_{\mathrm{sum}}(A, B) = \sum_x \sum_y p_{x,y}\, q_{x,y}[A : A + B - 1],
\]

where q<sub>x,y</sub> is the value held by the PE at (x, y) and p<sub>x,y</sub> ∈ {0, 1} its
predicate. Besides SUM, the reducer supports AND, OR and XOR. A reduction produces either one
global scalar or one value per row of patches.

The masked data streams east, one patch column per clock, into the **central reducer** at the east
edge of the array, one clock per patch column for each bit plane: ten on the deployed 10 × 10 grid,
eight on the 8 × 8 grid. The result goes to a scalar buffer
in the sequencer, from which the host can read it or a broadcast can send it back into the array.
Because the arithmetic is exact integer arithmetic, the result does not depend on the order of
accumulation, and is the same on every run.

| Instruction | Cost |
|---|---|
| `REDUCE` (SUM, AND, OR, XOR; global or per patch row) | (P + 4) + P·b cycles of reducer occupancy for P patch columns: 14 + 10b on the deployed 10 × 10 grid, 12 + 8b on the 8 × 8 grid, where a complete `[SETP, REDUCE]` kernel measures 8b + 29 in RTL simulation |

Reductions run alongside other instructions: the sequencer issues the next instruction in the
following cycle unless it depends on the reduction in progress.

## Broadcasts: one value to many PEs

| Instruction | What it does | Cycles |
|---|---|---:|
| `BROADCAST.PE` | a scalar from the sequencer's buffer to every PE in the array, one bit per cycle to every PE at once | b + 1 |
| `BCAST.PATCH` | the value of one corner PE of each patch to all 36 PEs of that patch | b |

The global broadcast is not a wave that travels patch by patch: bit k reaches every PE on clock k.

The patch broadcast, combined with NEWS shifts that gather values inside a patch, implements the
replicated V < 1 mapping of [virtual patching](virtual-patching.md). The coarse level of the
[GBP depth workload](../workloads/gbp-dff.md) uses it that way: each patch holds one node, whose
value is summed into one PE by NEWS shift-and-add and then broadcast to all 36 PEs of the patch.
The same workload computes its confidence threshold with a reduction and broadcasts it back.

Next: [virtual patching](virtual-patching.md).
