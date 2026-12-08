# Limitations and roadmap

Cereals is a research prototype. It has no image sensor, every mapping is written by hand, the vision transformer is limited by its host interface, and chip-level figures are 45 nm estimates. This page lists what is not done, and what we think should come next.
{: .lead }

## What the prototype is not

- **No sensor.** Frames come from DRAM by DMA. Board measurements therefore include transfers that a
  stacked sensor would replace with a cheaper link, and board power is the whole system-on-module, not
  the accelerator alone.
- **One built configuration.** Only Cereals v1, `(6, 100, 1024, 4)`, runs on the board; the earlier
  `(6, 64, 1024, 4)` image is kept for reference. Other configurations are evaluated with the cycle-level model
  and the 45 nm flow; building them requires further RTL and implementation work.
- **Estimates, not silicon.** Area, clock and energy at 45 nm come from an open predictive flow with
  modelled SRAM macros, at the typical corner only. Cereals v1 is placed and routed in that flow
  ([the 45 nm chip](../results/area.md)); it is not a tape-out-ready design.
- **A CPU baseline only.** The comparison is with the Arm Cortex-A53 cores on the same chip. We have not
  compared with GPUs or with dedicated accelerators on the system-on-chip.
- **Indicative comparisons with SCAMP.** DIP is a reimplementation from its paper at a different
  resolution; PixelRNN runs the published digital model, not SCAMP's analogue behaviour.

## What limits the workloads today

- **The host interface, for token-based models.** The vision transformer streams its weights into the
  array in every pass and exchanges keys and values through the host, which makes it slower than four
  CPU cores ([fViT](../workloads/fvit.md), [where the time goes](../results/profile.md)).
- **Copies.** The two-address instruction form costs extra copies; a three-address form would save
  {{ num("cf.dip.three_addr") }} of DIP's active time.
- **Dense readout.** DIP returns a dense map although it tracks only about {{ num("dip.features_mean") }}
  features; a sparse readout would save up to {{ num("cf.dip.sparse") }} of its time per frame.
- **Static power.** At low output rates idle power dominates: the array should be clock-gated or powered
  down between outputs ([energy](../results/energy.md)).
- **Systolic mode is unused.** It is implemented and validated in RTL, but no workload maps onto it yet.

## Open problems we would like help with

1. **A compiler.** All mappings, including the choice of pixels per PE and the bit widths of every
   variable, are written by hand. A compiler from an array language, or from SCAMP-style code, that
   chooses V and widths automatically would make the platform far easier to use.
2. **Algorithms designed for this fabric.** The five workloads were mostly adapted from other hardware.
   Which algorithms become possible with a kilobit per pixel, exact arithmetic and a CPU next door?
3. **Exchange across the whole array.** Attention and other global operations need better ways to move
   data between distant patches than going through the host.
4. **A leaner host interface**: sparse readout, fewer launches, overlap of transfers and computation.
5. **The division of memory.** Our [memory vs parallelism](../results/memory-vs-parallelism.md) study
   suggests that a balanced 256 bits per PE may suit encoders better than the prototype's 1,024. A wider
   study of workloads would settle it.
6. **Integration with a sensor**, in a stacked chip or with a fast camera on the FPGA.

If any of these interest you, see [give feedback](feedback.md).
