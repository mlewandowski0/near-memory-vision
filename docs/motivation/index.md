# Motivation

Fast robots and wearable devices need to understand what they see within tight latency and power budgets. Computing next to the pixels helps, but the processors that do it today either run only part of a modern vision pipeline or run out of memory at every pixel. Cereals is designed around that memory.
{: .lead }

This section follows the introduction of the Cereals paper, with more background for readers new
to in-sensor computing. Read it in order, or jump to the page you need.

<div class="grid cards" markdown>

-   **[Why compute at the pixel](why-pixel.md)**

    ---

    The conventional camera pipeline moves every pixel of every frame before any computation
    starts. That costs latency and energy, and it decides which algorithms are practical.

-   **[Pixel-processor arrays in five minutes](ppa-primer.md)**

    ---

    What a PPA is, how it is programmed, what SCAMP devices have achieved, and where analogue
    processing reaches its limits.

-   **[The memory problem at the pixel](memory-problem.md)**

    ---

    The algorithms that make PPAs interesting keep state at every pixel. The recurring constraint
    is the memory per pixel and the fixed mapping of one processor to one pixel.

-   **[Vision workloads are heterogeneous](heterogeneous.md)**

    ---

    Large learned models and classical methods coexist in modern pipelines, so an in-sensor
    processor has to serve both.

-   **[Where Cereals sits](related-work.md)**

    ---

    Near-sensor accelerators, stacked sensors, and fifty years of bit-serial SIMD arrays and
    processing in memory.

</div>

Next: [why compute at the pixel](why-pixel.md).
