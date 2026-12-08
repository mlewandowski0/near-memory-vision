# Hello, Cereals

Two small programs, each written twice, show how the 60 × 60 Cereals v1 array is programmed:
in Python on the simulator, and in C++ for the KV260 (the same C++ also runs on a host simulator).

| Example | Python | C++ |
|---|---|---|
| **events**: the most naive event camera. Each pixel keeps the previous frame and reports ON or OFF where the brightness changed by more than T | [`python/events.py`](python/events.py) | [`cpp/events.cpp`](cpp/events.cpp) |
| **life**: Conway's Game of Life, one cell per processor, 30 generations without leaving the array | [`python/life.py`](python/life.py) | [`cpp/life.cpp`](cpp/life.cpp) |

The two versions of each example run the same instructions, word for word, and check the result against a
plain reference.

## The mental model

- **One processor (PE) per pixel, one instruction for all.** The array has 3,600 PEs and a single instruction
  stream; every PE applies each instruction to its own pixel.
- **Memory is bit planes.** A PE has 1,024 one-bit planes. A k-bit value is k consecutive planes, least
  significant bit first, and a register is just a name for such a range. One plane, seen across the array,
  is a 60 × 60 one-bit image.
- **Arithmetic is bit-serial and two-address.** `sub(d, prev)` means `d = d - prev`. It walks the planes one
  per cycle, so a 9-bit subtract takes 9 cycles, for one pixel or for all 3,600.
- **Choose the widths.** Pixels are 8 bits, but `new - prev` lies in −255..255, so it needs 9: the 9th plane is
  the sign.
- **Flags are planes too.** The sign plane of `T - |d|` says "changed"; ANDed with the sign plane of `d` it says
  "darker". Life uses predication instead: `predicate_from(plane)` lets only the PEs with a 1 in that plane write.
- **Data moves through buffers.** `LDG` loads one bit plane from the input buffer; `STG` copies one into the
  capture buffer. DMA moves frames between those buffers and DRAM.
- **State stays in the array.** `prev` and life's cells live at address 0, so each run of a kernel finds what
  the previous run left there.
- **Neighbours are one NEWS move away.** NEWS moves every value one PE north, east, south or west; zeros come in
  at the border, and a diagonal neighbour is two moves.

The events kernel's planes:

```text
 address  register   planes, LSB first                    plane 3 across the array
 0-8      prev       p0 p1 p2 p3 p4 p5 p6 p7 0            +---------- 60 PEs ----------+
 9-17     new        n0 n1 n2 n3 n4 n5 n6 n7 0            | 0 0 1 1 0 ... bit 3 of     |
 18-26    d          d0 d1 ...               d7 sign      | 0 1 1 1 0 ... every pixel  | 60
 27-35    mag        |d|                                  | ...                        |
 36-44    test       T - |d|   (sign = changed)           +----------------------------+
 45-52    event      bit 0 changed, bit 1 darker: 0 none, 1 ON, 3 OFF
```

## Run it

From the repository root:

```bash
PYTHONPATH=simulation python examples/hello_cereals/python/events.py    # Python, simulator
PYTHONPATH=simulation python examples/hello_cereals/python/life.py
make -C examples/hello_cereals/cpp check                                # C++, host simulator
printf '%s\n' "$PW" | examples/hello_cereals/cpp/run_board.sh           # C++, KV260
```

`run_board.sh` runs a whole board session by the rules of [board care](../../docs/board_care.md):

1. health check;
2. staging into `/tmp/hello-<date>`, then `make board` on the board;
3. load the image, run both programs, unload;
4. copy the logs to `build/hello_cereals_board/<date>/`;
5. delete the workspace and run the health check again.

`make cross` cross-compiles the board binaries on the workstation.

## Expected output

`events` prints the last frame's events around the square (`+` ON on its leading edge, `-` OFF on its trailing
edge, 10 rows of each), then `437 cycles per frame` in Python, then `PASS`.

`life` prints the top 20 rows after 30 generations (the glider has become a block in the corner), then
`31 live cells after 30 generations; one generation takes 77 cycles` (Python), then `PASS`.

The C++ programs print the same pictures and `PASS`, without cycles. C++ life reads its result out **sparse**:
UNLOAD.DRAM sends one record per live cell (`128 bytes instead of 3600`), as the DIP workload does with its
features.

The cycles are the RTL-calibrated command model: from the execute command to READY, for one kernel, without
DMA or host time. More than half of the event camera's 437 cycles go to its eight STGs, which wait for each plane's
capture to finish. A generation of life stores nothing and takes 77.

## What to read next

- [Install and write a first kernel](../../docs/guide/first-kernel.md): listings, timing, the debugger.
- [Algorithm development](../../docs/algorithm_development.md): the Python API and its models.
- [ISA](../../docs/ISA.md): every instruction, its encoding and its cost.
- `simulation/examples/`, and [`software/`](../../software/README.md) for the five measured workloads.
