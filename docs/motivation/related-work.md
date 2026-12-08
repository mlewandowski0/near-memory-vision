# Where Cereals sits

Cereals sits between programmable pixel-processor arrays and neural-network accelerators. It keeps the SIMD programming model and spatial locality of PPAs, uses the bit-serial PE and bit-plane memory of early SIMD arrays and of processing-in-memory to keep each PE small, and shares wider arithmetic at the level of a patch.
{: .lead }

## Computing in and near the sensor

**Pixel-processor arrays.** SCAMP integrates processing with every pixel
[@SCAMP; @dudek2005scamp]; point-feature tracking runs on it at thousands of frames per second while
drawing about 1 W [@Bose_2025_CVPR]. Many other systems
[@riku_bitvo; @Bose_2017_ICCV; @Bose_gaze_tracking; @Bose_2019_ICCV_camcnn; @So_2024_CVPR; @Zhang_2025_ICCV]
show that useful vision runs entirely with neighbour-to-neighbour communication and SIMD
processing. See the [PPA primer](ppa-primer.md).

**Near-sensor accelerators.** ShiDianNao places a CNN accelerator next to the sensor and keeps the
weights in local SRAM, so image data need not pass through external DRAM [@du2015shidiannao].
RedEye runs early convolutional layers in the analogue domain before quantisation, reducing both
readout and downstream computation [@likamwa2016redeye]. Processing-in-pixel-in-memory (P²M)
architectures integrate multi-channel convolution directly into the pixels of a CMOS image sensor
[@datta2022processing].

**Stacked sensors.** A logic die beneath the pixel array shortens the connection between the two,
reducing the latency and energy of moving pixel data. Sony's IMX500 integrates a CNN processor this
way [@eki2021cnn]; stacked vision chips with column-parallel [@yamazaki2017vision] or
cluster-parallel [@millet20195500; @schmitz2017vision] processing reach 1,000 to 5,500 frames per
second; stacked designs are being developed for wearable devices [@stacking_meta].

**What to compute, and where.** LeCA learns a compressive encoding to apply inside the sensor
[@ma2023leca], and CamJ provides an energy model for deciding where in the camera a computation
should take place [@ma_camj_2023].

These works show that computation in or near the sensor is practical and can save energy. Most,
however, either fix a particular operation in hardware, usually the early layers of a CNN, or
provide a processor that is not parallel at both the feature and the pixel level. Few are available
in a form that other researchers can obtain, modify or reproduce. Cereals instead provides a
programmable architecture in which memory, communication and arithmetic precision are under
software control, and releases the RTL, the instruction-set simulators, the runtime and a low-cost
FPGA implementation, so that new algorithms and architectural variants can be evaluated without
building custom silicon.

## Bit-serial SIMD arrays: the heritage

Cereals's bit-serial mode is inspired by the massively parallel SIMD computers of the 1970s and
1980s:

| Machine | What Cereals takes from it |
|---|---|
| **ICL DAP**: 1-bit PEs, 4 Kbit of local memory each, activity bits that stop selected PEs writing, nearest-neighbour shifts [@dap_reddaway] | bit-serial PEs, predicated writes, NEWS |
| **Goodyear MPP**: 128 × 128 1-bit PEs with 1,024 bits each, a mask register, NEWS links, and a staging memory that turned host words into bit planes [@batcher1980design] | the same 1,024 bits per PE; bit-plane I/O |
| **Connection Machine CM-2**: 1-bit PEs with 64 Kbit each, one floating-point unit per 32 PEs through a 32-bit transposing interface, and a *virtual-processor ratio* that time-slices each PE over regions of its memory [@hillis_connection_machine; @tucker_connection_machine] | shared wide arithmetic fed by a transpose (Cereals's Type-2 lanes with IMPORT and EXPORT); virtual processors, which Cereals's [virtual patching](../architecture/virtual-patching.md) applies to a PPA and extends to several PEs per pixel |

## The same layout in processing in memory

The bit-plane layout has returned in recent processing-in-memory (PIM) systems. Neural Cache turns
cache arrays into bit-serial SIMD engines with a transpose unit [@neural_cache]; Duality Cache
extends this to SIMT execution with predication [@fujiki_duality]. Ambit and SIMDRAM perform bulk
bitwise and bit-serial operations inside DRAM [@ambit_vivek; @simdram; @seshadri_-dram_2020]. On
FPGAs, CoMeFa places single-bit PEs at the sense amplifiers of block RAMs [@CoMeFa_fpga], and Kabir
et al. build two-dimensional arrays of bit-serial SIMD processors with NEWS links on unmodified
block RAM [@BRAM_is_limit_kabir].

Two results from this line of work bound the approach:

- **Bit-serial arithmetic is slow for wide operations.** EVE turns cache SRAM into a vector engine
  and finds that processing 4 to 8 bits at a time beats a pure bit-serial layout on its workloads
  [@eve_vector_machine].
- **Transposition has a cost.** BRAMAC adds multiply–accumulate to FPGA block RAMs and combines
  bit-serial and bit-parallel arithmetic because transposing during execution is costly
  [@bramac_chen].

Cereals answers the first by adding word-parallel MAC lanes for the operations in which bit-serial
execution is slowest, while keeping 1-bit PEs to maximise the number of PEs in a given area and to
preserve the PPA programming model. It answers the second by reusing each packed operand across
many multiply–accumulates, so the fixed cost of IMPORT and EXPORT is amortised.

## Precision-flexible accelerators

Bit-serial arithmetic has also been used in neural-network accelerators to match hardware work to
numerical precision. Stripes executes bit-serially so that latency scales with operand precision
[@stripes_bitserial_dnn]; Bit Fusion composes small bit-level units into wider arithmetic at run
time [@bitfusion]; BISMO provides bit-serial matrix multiplication with run-time precision on FPGAs
[@bismo]. Cereals uses bit-serial arithmetic for the same reason: the program states the operand
width, from 1 to 32 bits, in every instruction, so a quantity that needs fewer bits runs in fewer
cycles and occupies fewer bit planes.

## Three differences

Cereals differs from these arrays in three respects:

1. **Virtual patching** lets one program change the number of pixels per PE between stages, from
   several PEs per pixel to several pixels per PE.
2. **Its MAC lanes read the same bit-plane scratchpad as the PEs**, so both execution modes work on
   shared state, not on two memories connected through an external hierarchy.
3. **It keeps the instruction semantics of SCAMP**, so existing PPA programs run without
   restructuring: two of the five [workloads](../workloads/index.md) are published SCAMP
   algorithms.

Next: the [design principles](../design/index.md) that follow from all this.
