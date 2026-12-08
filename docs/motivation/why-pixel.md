# Why compute at the pixel

A conventional camera reads out every pixel of every frame before any task-specific computation starts, which limits frame rate and latency and costs energy. Computing inside the sensor sends out only a compact result, and changes which algorithms are practical at all.
{: .lead }

## The conventional camera pipeline

Robots, drones and AR/VR headsets must estimate motion, depth and scene structure within tight
latency and power budgets. For a fast-flying drone, the time between a photon arriving and the
controller reacting decides how fast it can safely fly [@falanga_howfitf].

In a conventional camera pipeline, every pixel of every frame is read out of the image sensor,
transferred to a system-on-chip and written to DRAM before any task-specific computation begins.
Three consequences follow:

1. **Frame rate is limited by the readout.** The whole frame has to cross the sensor interface
   before the next one can.
2. **Latency includes the transfer and buffering of every whole frame**, even when the task needs
   only a few hundred bytes of it (a handful of feature positions, a motion vector, a latent code).
3. **Moving the data costs energy.** In mobile consumer workloads, including video capture,
   62.7 % of total system energy is spent moving data through the memory hierarchy on average
   [@boroumand_google_2018; @mutlu_enabling_2019]. For a camera, sending a byte off the sensor
   over a MIPI interface costs about two orders of magnitude more energy than sending it to a
   logic die stacked beneath the pixel array through micro through-silicon vias
   [@feng_invited_2023].

--8<-- "docs/includes/widgets/pipeline.html"

Computing inside the sensor reduces the data that crosses this link, provided that the
computation costs less energy than the transfer it avoids.

!!! success "What we found"
    The energy argument is weaker than the latency argument. For all five Cereals workloads, the
    interface energy is microjoules per output while the computation costs millijoules, so whether
    in-sensor computing saves energy is decided by how efficiently the fabric computes, not by how
    many bytes it avoids sending. This agrees with CamJ's conclusion [@ma_camj_2023]. See
    [Energy](../results/energy.md).

## The readout decides which algorithms are practical

The readout interface does more than set a cost: it determines which algorithms can be run.
Event cameras illustrate this. By reporting per-pixel brightness changes rather than frames, they
achieve microsecond-scale latency and high dynamic range, and they support tasks that frame-based
cameras cannot [@gallego_event-based_2022].

Programmable compute-in-sensor devices extend the same principle:

- **Depth from focus** reduces a focal sweep of many frames to a sparse depth map inside the
  sensor [@martel_DFF].
- **Descriptor-in-Pixel** tracks point features at over 3,000 frames per second and returns only
  sparse feature locations and descriptors [@Bose_2025_CVPR].
- **Neural sensors** learn a per-pixel exposure pattern for high-dynamic-range imaging and
  compressive high-speed video [@martel_neural_2020].

In each case the data is reduced before it leaves the sensor, and only a compact, task-specific
representation is transmitted. Co-designing sensing and computation therefore changes *which*
algorithms can be run, not only how efficiently they run [@zhu_imaging_2024].

## Where the computation should live

Efficient computing depends on data locality: moving data typically costs more time and energy
than operating on it [@energy_problem_horowitz], so an architecture should place computation as
close as possible to the data it uses. General-purpose processors also spend much of their energy
on fetching, decoding and scheduling instructions rather than on the computation itself, which is
one reason domain-specific architectures win so much performance and efficiency
[@hennessy2025computer; @hennessy_golden].

Cereals's view of a vision system is a tight coupling between three parts:

| Part | Does what it is good at |
|---|---|
| **Image sensor** | captures light and converts it to digital values |
| **Vision fabric** (Cereals) | parallel, local computation close to where the image is captured, with state kept between frames |
| **CPU** | memory management, irregular control and arithmetic, the parts of a pipeline that are not spatially parallel |

Only the resulting representation, rather than full frames, then needs to reach the rest of the
system. In a future stacked chip, the fabric would sit on a logic die beneath the pixel array
[@stacking_meta; @CEA_BSI_chip]. The prototype described on this site is the digital fabric alone,
on an FPGA, with frames supplied from memory: its purpose is to make research into in-sensor
algorithms possible without building custom silicon.

Next: [pixel-processor arrays in five minutes](ppa-primer.md).
