# FAQ

??? question "Is Cereals a chip?"
    Not yet. It is an architecture with synthesizable RTL. It runs on an AMD Kria KV260 FPGA, and an open
    45 nm flow estimates its area, clock and energy as a chip. The placed and routed Cereals v1 is
    {{ num("asic45.die") }} and meets {{ num("asic45.clock") }}. Those estimates describe cost and scaling, not a tape-out-ready design.
    See [the 45 nm chip](../results/area.md).

??? question "Does it include an image sensor?"
    No. The prototype receives frames from DRAM by DMA. The intended future system is a stacked chip,
    with the pixel array on one die and Cereals on a logic die beneath it. The prototype is meant to let
    researchers develop in-sensor algorithms without custom silicon.

??? question "How is it different from SCAMP?"
    It keeps SCAMP's programming model (one instruction stream, a PE per pixel, NEWS and a flag) but is
    fully digital, with 1,024 exact bits per PE instead of a few analogue registers, shared int8
    multipliers, exact reductions, fast I/O, and software control over how many pixels each PE holds.
    SCAMP has the photodiodes and far more PEs. See [the primer](../motivation/ppa-primer.md#what-cereals-keeps-and-what-it-changes).

??? question "And from SCAMP-7, which also has digital memory?"
    SCAMP-7 adds digital memory to each pixel [@bose_live_2023], which is what made Descriptor-in-Pixel
    possible. Cereals goes further in the same direction: kilobits rather than tens of bits per PE,
    memory shared between pixels through virtual patching, and shared multipliers. It is also open and
    runs on a cheap FPGA.

??? question "Why bit-serial PEs, which are slow?"
    Because they are tiny, so many fit, and because precision then becomes a choice of the program: a
    3-bit operation costs 3 cycles. The arithmetic where bit-serial execution is really slow, dense
    multiply–accumulate, goes to shared int8 lanes. See [Type-1](../architecture/type1.md) and
    [Type-2](../architecture/type2.md).

??? question "Why only 60 × 60 PEs?"
    The deployed design, Cereals v1, fills a low-cost FPGA, whose block RAMs are 1,024 words of 36 bits:
    that sets 6 × 6 PEs per patch and 1,024 bits per PE, and the FPGA's logic limits the number of
    patches (the 10 × 10-patch image uses 86 % of the device's LUTs). Each patch double-pumps one block
    RAM; the earlier 48 × 48 image of 30 September 2026 used two per patch. The RTL is parameterised.
    With virtual patching the 60 × 60 array runs workloads of up to 240 × 240 pixels, and
    [memory vs parallelism](../results/memory-vs-parallelism.md) compares larger, shallower arrays.

??? question "Is it faster than a GPU?"
    Not than a modern one. Our main baseline is the four Arm Cortex-A53 cores on the same chip, because
    the question is whether a vision fabric next to the sensor beats the embedded CPU it would otherwise
    use. Against competent implementations on those cores, Cereals v1 is {{ num("v1.speedup_min") }} to
    {{ num("v1.speedup_max") }} faster on all five workloads. A GPU comparison exists only where a GPU port
    runs the same task at the same size, PixelRNN and fViT (Jetson ports by N. Fry, not re-measured by
    us): the Jetson AGX Orin is {{ num("v1.pixelrnn.orin_faster") }} faster than Cereals on PixelRNN and
    {{ num("v1.fvit6.orin_faster") }} on fViT, while the older Jetson Nano is slower on PixelRNN and on a par
    on fViT. The PyrLK and GBP-DFF GPU ports ran at other sizes and are not comparable, and DIP has no GPU
    port of the measured setting. See [performance](../results/performance.md).

??? question "Does computing in the sensor save energy?"
    Only if the fabric computes more efficiently than the alternative. For our workloads the interface
    energy is negligible next to the computation. Measured on the board, Cereals v1 uses
    {{ num("v1.e_ratio_min") }} to {{ num("v1.e_ratio_max") }} less total energy per output than the four
    Arm cores, with the idle power of the loaded FPGA image charged to it. Above the idle power of the
    board with the FPGA empty, one Arm core uses less energy than Cereals for PixelRNN and the vision
    transformer, and Cereals less for the other three. See [energy](../results/energy.md).

??? question "Can it run a vision transformer?"
    A small one. Cereals v1 runs the encoder of a small foveated vision transformer, 100 tokens of
    72 values through six passes of a transformer block, bit-exactly and {{ num("v1.fvit6.speedup") }}
    faster than four Arm cores. The model was designed with the array, and the time excludes the tokeniser,
    which runs on the CPU on every platform. A Jetson AGX Orin runs it {{ num("v1.fvit6.orin_faster") }}
    faster. See [fViT](../workloads/fvit.md).

??? question "Is there a compiler?"
    Not yet. Programs are written with a Python kernel builder or C++ encoders, and every workload's
    mapping was written by hand. A compiler is the most important open problem
    ([roadmap](../project/limitations.md)).

??? question "Can I try it without a board?"
    Yes. The Python simulator needs only NumPy and reports exact outputs and RTL-calibrated cycle counts.
    Start with the [first kernel](../guide/first-kernel.md).

??? question "Why is the Python package called `cereals`?"
    CEREALS is the project's code name. Code identifiers keep it; the architecture is called Cereals.
