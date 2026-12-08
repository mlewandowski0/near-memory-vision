# Results

The evaluation has two parts. One does not depend on any workload: what Cereals costs in area, what clock a chip could reach, and how the same memory is best divided between PEs. The other runs five workloads on the FPGA prototype: how fast, where the time goes, and how much energy they need against the CPU on the same chip. The reported board numbers come from the final session of Cereals v1 (60 × 60 PEs, 25 October 2026), against competent A53 baselines. Numbers from the earlier 48 × 48 image of 30 September 2026 appear only where they are labelled as such.
{: .lead }

<div class="grid cards" markdown>

-   **[How to read our numbers](reading-numbers.md)**

    ---

    What was measured on the board, what comes from a model, and what is a 45 nm estimate. Start
    here before quoting anything.

-   **[The 45 nm chip](area.md)**

    ---

    Cereals v1 placed and routed at 45 nm: {{ num("asic45.die") }}, {{ num("asic45.clock") }},
    {{ num("asic45.dip.uj") }} per DIP frame, {{ num("asic45.idle") }} idle; memory dominates the area.

-   **[Memory vs parallelism](memory-vs-parallelism.md)**

    ---

    For the same memory, many small PEs win on convolutions with few channels; a balanced
    256 bits per PE wins once an encoder reduces the resolution.

-   **[Performance on the KV260](performance.md)**

    ---

    All five workloads run {{ num("v1.speedup_min") }} to {{ num("v1.speedup_max") }} faster than
    four Cortex-A53 cores on the same chip, on resized, partly co-designed workloads.

-   **[Where the time goes](profile.md)**

    ---

    Array time from the cycle models against the board time, for Cereals v1; the full activity
    profile of the 30 September image.

-   **[Energy](energy.md)**

    ---

    {{ num("v1.e_ratio_min") }} to {{ num("v1.e_ratio_max") }} less total energy per output than the
    A53; above the PL-empty idle, one A53 core uses less for PixelRNN and fViT.

</div>
