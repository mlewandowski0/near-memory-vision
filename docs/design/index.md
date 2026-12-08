# Design principles

Cereals is designed memory-first: memory sets the cost of the chip, so the architecture is built around one wide memory per group of PEs, tiny processors, shared multipliers, and a software-controlled split of memory between resolution, state and precision.
{: .lead }

The [motivation](../motivation/index.md) ended with two observations: in-sensor algorithms are
limited by the memory at each pixel and by the fixed one-PE-per-pixel mapping, while wide
arithmetic is needed only occasionally. This section turns them into three principles.

<div class="grid cards" markdown>

-   **[Memory is the chip](memory-first.md)**

    ---

    SRAM is {{ num("asic45.sram_share") }} of the silicon. Memory comes in wide macros, so a group of PEs should share
    one; multipliers are large, so a group of PEs should share those too.

-   **[Three levels for three scopes](three-levels.md)**

    ---

    Vision operations act on a pixel, a neighbourhood or the whole frame. Cereals provides
    PEs, patches and array-wide collectives to match, described by four parameters `(S, P, M, T)`.

-   **[One budget: resolution, state, precision](budget.md)**

    ---

    Every PE has M bits. A program divides them between how many pixels the PE holds, how many
    variables each pixel keeps, and how wide each one is, and may divide them differently at
    every stage.

</div>

Next: [memory is the chip](memory-first.md).
