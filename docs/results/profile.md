# Where the time goes

For Cereals v1 there is no activity profile like the one made for the 30 September image: what exists is a cycle count of each program and, for some workloads, measured host phases. They show that GBP-DFF and PyrLK spend almost all of their measured time in the array, that DIP and PixelRNN also spend part of it on the host, and that fViT's board time exceeds its cycle model by an amount not yet explained. {{ badge("model") }} {{ badge("measured") }}
{: .lead }

!!! note "What this page holds"
    The first part covers Cereals v1 (60 × 60 PEs). It sets each workload's board median from the
    final session against the array time of its cycle model and the host phases that were measured,
    as documented in each workload's `cereals/README.md` under [`software/`](../../software/README.md).
    The second part is the detailed activity profile of the **30 September 2026 image** (48 × 48 PEs),
    kept as a historical analysis because no v1 equivalent exists. It describes other programs at
    other sizes.

## Cereals v1: array time against board time

| Workload | Board median (final session) | Array time per output (cycle model) | Model kind | Other parts of the timed interval |
|---|---:|---:|---|---|
| DIP S10, 240 × 240 frame | {{ num("v1.dip.ll_ms") }} | {{ num("v1.prof.dip.array_us") }} | host-simulator cost model; no DIP kernel replayed on the 60 × 60 RTL | host decode of the sparse feature records, {{ num("v1.prof.dip.decode_us") }} measured, after a list of {{ num("v1.prof.dip.list_us") }} (single pass, 24 October) |
| PyrLK, 60 × 60 field | {{ num("v1.pyrlk.ll_ms") }} | {{ num("v1.prof.pyrlk.array_us") }} | equal to the RTL on every distinct program | the list timeline, with waits for input and output, is {{ num("v1.prof.pyrlk.list_us") }}; the board takes {{ num("v1.prof.pyrlk.residual_us") }} more |
| GBP-DFF S11, 120 × 120 depth map | {{ num("v1.gbp.ll_ms") }} | {{ num("v1.prof.gbp.busy_us") }} | every launch kind equal to the RTL | the list makespan, with waits for input and output, is {{ num("v1.prof.gbp.list_us") }}; the board takes {{ num("v1.prof.gbp.residual_us") }} more, host and DMA set-up |
| PixelRNN, 16 frames of 64 × 64 | {{ num("v1.pixelrnn.ll_ms") }} | {{ num("v1.prof.pixelrnn.array_us") }} | host simulator; not replayed on the RTL | measured phases: host pack {{ num("v1.prof.pixelrnn.pack_us") }}, then a tail of {{ num("v1.prof.pixelrnn.tail_us") }} (list, output DMA), plus {{ num("v1.prof.pixelrnn.load_unpack_us") }} of load and unpack |
| fViT, 6 / 3 passes | {{ num("v1.fvit6.ll_ms") }} / {{ num("v1.fvit3.ll_ms") }} | {{ num("v1.prof.fvit6.list_ms") }} / {{ num("v1.prof.fvit3.list_ms") }} (list makespan) | list model | the board is {{ num("v1.prof.fvit6.gap") }} / {{ num("v1.prof.fvit3.gap") }} above the model; not explained |

The board medians are measurements. The array times are cycle counts converted at 200 MHz, and the
model kind column says how far each count has been checked against the RTL. The two kinds are shown side
by side and are not combined into one share.

- **GBP-DFF and PyrLK** are almost entirely array time. Their cycle models match the RTL launch by
  launch (GBP-DFF) or program by program (PyrLK), and the board medians lie within a few tens of
  microseconds of the list timelines. In GBP-DFF the array is idle only while its focus stage waits for
  parts of the focal stack and while the output is drained.
- **DIP** adds host work after the array: the output is a sparse list of feature records, which the
  host decodes into the 240 × 240 feature plane inside the timed interval. The next frame's input
  transfer overlaps the current frame's list.
- **PixelRNN** packs its input on the host inside the interval. The host sign-quantises and packs the
  16 frames in two rounds. The first round is on the critical path, because the array waits for it,
  while the second overlaps the array, so the measured pack phase and the array time overlap. Packing on more than one A53 core would shorten the output time
  but has not been tried ([`software/pixelrnn/cereals/`](../../software/pixelrnn/cereals/README.md)).
- **fViT** runs one command list per output with no host work inside it. The difference between board
  and model has candidate causes (the list reader's traffic in the store, a per-launch cost, the new
  LDG.TILE and IMPORT.REPL.SEL paths, more host time per output than estimated), but none has been
  confirmed. The deciding check, an RTL replay of the list, has
  not been done ([`software/fvit/cereals/`](../../software/fvit/cereals/README.md#model-against-board)).

The v1 instruction set already contains the main change that the 30 September profile suggested (below):
a three-address form, XOP, used by PyrLK and GBP-DFF together with the DIVSTEP division step.

## Earlier image: 30 September 2026 (48 × 48)

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    Everything below describes the 48 × 48 programs and image of the 30 September 2026 release, with
    the workloads at their earlier sizes (DIP v1.2 at 144 × 144, PyrLK at 144 × 144, GBP-DFF at 96 × 96,
    the September fViT model). It is kept because it is the only full activity profile of the array.
    It is not a profile of Cereals v1.

On that image, the array was busy for most of the measured time in three workloads, and arithmetic
dominated the busy time. The array waited most in DIP and fViT, where the host prepared data or took part
in every block.

To find what limited each workload, its time per output was divided into the time in which the array is
active (at least one PE busy) and the time in which it waits. Active cycles come from the cycle-level
model, which also attributes them to instruction classes. While the array waits, the host may be
moving data, computing, launching kernels, or idle.

<figure class="ll-fig" markdown>
[![Execution time per output of the five workloads on the 30 September 2026 image, split into array activity by instruction class and array idle time by host activity](../assets/figures/workload_activity.png)](../assets/figures/workload_activity.png)
<figcaption>30 September 2026 image (48 × 48). Execution time per output (ms). Coloured: time in which the
array is active, by instruction class (cycle-level model). Grey: time in which the array is idle,
divided by what the host is doing (traced runs; proportions applied to the untraced idle time). Right:
measured time per output and predicate coverage of Type-1 operations.</figcaption>
</figure>

### Active and idle time

| 30 September image | DIP | PixelRNN | GBP-DFF | PyrLK | fViT |
|---|---:|---:|---:|---:|---:|
| Array active, share of the measured time | {{ num("dip.active") }} | {{ num("pixelrnn.active") }} | {{ num("gbp.active") }} | {{ num("pyrlk.active") }} | {{ num("fvit.active") }} |
| Idle: transfers and waiting | {{ num("dip.idle.dma") }} | {{ num("pixelrnn.idle.dma") }} | {{ num("gbp.idle.dma") }} | | {{ num("fvit.idle.dma") }} |
| Idle: host computation | {{ num("dip.idle.host") }} | {{ num("pixelrnn.idle.host") }} | {{ num("gbp.idle.host") }} | | {{ num("fvit.idle.host") }} |
| Idle: kernel launches | {{ num("dip.idle.launch") }} | {{ num("pixelrnn.idle.launch") }} | {{ num("gbp.idle.launch") }} | | {{ num("fvit.idle.launch") }} |

The idle rows come from traced runs. The array was active for most of the time in GBP-DFF, PyrLK and
PixelRNN, for about half in fViT, and for {{ num("dip.active") }} in DIP. In DIP and PixelRNN the
host's computation was spent preparing and sending input: it split each DIP frame into the nine
sub-images of the virtual regions, and packed the PixelRNN frames. The September fViT depended on the
host in every transformer block. Each pass streamed its weights into the array, because they did not fit
beside its activations, and exchanged keys and values between patches through the host. Together these
moved {{ num("fvit.bytes_in") }} into the array and {{ num("fvit.bytes_out") }} out of it per pass. The
Cereals v1 fViT keeps its weights resident in the on-chip store and its keys and values on chip.

### Inside the active time

| Share of the active time, 30 September image | DIP | PixelRNN | GBP-DFF | PyrLK | fViT |
|---|---:|---:|---:|---:|---:|
| Type-1 arithmetic | {{ num("dip.arith") }} | {{ num("pixelrnn.arith") }} | {{ num("gbp.arith") }} | {{ num("pyrlk.arith") }} | {{ num("fvit.arith") }} |
| Type-2 MAC lanes | — | — | — | — | {{ num("fvit.type2") }} |
| NEWS shifts and copies | {{ num("dip.movement") }} | {{ num("pixelrnn.movement") }} | {{ num("gbp.movement") }} | {{ num("pyrlk.movement") }} | {{ num("fvit.movement") }} |
| Control: loops, fetch and resource stalls, launch | {{ num("dip.control") }} | {{ num("pixelrnn.control") }} | {{ num("gbp.control") }} | {{ num("pyrlk.control") }} | {{ num("fvit.control") }} |
| Predicate coverage of Type-1 arithmetic and logic | {{ num("dip.coverage") }} | {{ num("pixelrnn.coverage") }} | {{ num("gbp.coverage") }} | {{ num("pyrlk.coverage") }} | {{ num("fvit.coverage") }} |

Arithmetic dominated the active time of PixelRNN, GBP-DFF, PyrLK and fViT
({{ num("fvit.arith_total") }} in fViT, counting the MAC lanes). Only DIP spent about half of its
active time, {{ num("dip.movement") }}, moving data with shifts and copies. Predication disabled part of
the array: most possible writes were enabled in DIP, and about half in PixelRNN.

### What would help, as estimated then

| Change | Saving on the 30 September programs | Kind |
|---|---|---|
| A three-address instruction form, writing to a separate destination without a copy | {{ num("cf.dip.three_addr") }} of DIP's active time, {{ num("cf.gbp.three_addr") }} of GBP-DFF's | inside the array |
| Infinitely fast MAC lanes | at most {{ num("cf.fvit.mac") }} of an fViT pass | inside the array |
| Hardware support for virtual regions | {{ num("cf.dip.vr") }} (DIP), {{ num("cf.pixelrnn.vr") }} (PixelRNN), {{ num("cf.gbp.vr") }} (GBP-DFF) of the active time | inside the array |
| A sparse readout that sends only DIP's {{ num("dip.features_mean") }} feature positions, {{ num("dip.sparse_bytes") }} per frame, in one transfer | at most {{ num("cf.dip.sparse") }} of DIP's time per frame | at the host boundary |

The estimate was that the remaining gains inside the array were modest and the larger ones lay at the
boundary with the host. Two of these changes were later made: Cereals v1 has the three-address XOP form,
and DIP S10 reads out its features sparsely. Moving work from the host into the array had already paid
off: an earlier fViT computed its softmax on the host, and moving it into the array with patch broadcasts
cut the time of a pass by {{ num("fvit.softmax_saving_pct") }} {{ badge("measured") }}
([`fvit_softmax_cf7.py`](../../simulation/examples/fvit_softmax_cf7.py) reproduces the host softmax
bit-exactly on the fabric).

Next: [energy](energy.md).
