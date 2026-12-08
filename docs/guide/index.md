# Build with it

Start in the Python simulator, which needs only NumPy and reports exact outputs and calibrated cycle counts. Move to the C++ runtime and a KV260 board when a result needs hardware evidence.
{: .lead }

<div class="grid cards" markdown>

-   **[Install and write a first kernel](first-kernel.md)**

    ---

    Ten minutes: run a kernel on a simulated 60 × 60 array, read its listing and cycle count, step
    through it, export it.

-   **[Hello, Cereals: two tutorial programs](hello-cereals.md)**

    ---

    An event camera and the Game of Life, each in Python and in C++ for the host simulator and the
    board: the whole programming model in two short files.

-   **[Algorithm development](../algorithm_development.md)**

    ---

    The public Python API: named registers, the SoC phase model, calibrated cycle and DMA models,
    the debugger, larger simulated arrays, and export to the board.

-   **[Simulator programming guide](../simulator_programming_guide.md)**

    ---

    The low-level instruction representation and NumPy functional simulator.

-   **[Porting from SCAMP](porting-from-scamp.md)**

    ---

    How SCAMP-5 registers, FLAG, NEWS and analogue arithmetic map onto Cereals.

-   **[Run on a KV260](../fpga_deployment.md)**

    ---

    The Linux driver, the C++ runtime and the release bitstream.

-   **[Looking after a KV260](../board_care.md)**

    ---

    The routine that keeps a development board healthy for years.

</div>

## A typical exploration

1. Write a plain NumPy or Python reference at the boundary you care about (frame in, result out).
2. Allocate named state with `KernelBuilder.reg()` and emit documented instructions.
3. Run with `SocSimulator` and compare the complete output with the reference.
4. Read `kernel.listing()`, `kernel.timing()` and `soc.report()`, and watch registers in the debugger
   when results or costs are unclear.
5. Vary `FabricConfig` (array size, clock) or `DmaConfig` for architectural questions.
6. Export a bundle with `kernel.export()` and run it on the board.
7. Keep the commands, configuration, inputs and output checks for any result you report.
