# Cereals runtime: what the Cereals programs build against

The five Cereals programs (`software/<workload>/cereals/`, moved in from `examples/` on 25 October 2026) are host C++ that generate
array kernels and command lists and drive the accelerator through a small host runtime. That runtime **stays where it
is**, in `hardware/` and `simulation/`, because the RTL tests, the board tools and the older applications share it;
this page says which files each program uses and what each provides. Paths are from the repository root.

## The pieces

| File(s) | Provides | Used by |
|---|---|---|
| `hardware/fpga/host/driver.h`, `driver.cpp` | The driver API every program calls: `driver_init`, `upload` / `upload_at` (instruction words into the instruction memory), `execute`, register access, the legacy frame DMA (`dma_send` / `dma_recv`), the RAW-hazard peephole applied on upload. Bare-metal origin; on Linux it runs over `linux_xilinx_compat.cpp` | all five board builds (`-I hardware/fpga/host`, `driver.cpp` linked) |
| `hardware/fpga/host/encoding.h` | The instruction encoder: one function per ISA operation, producing the 32-bit words (`docs/ISA.md`). sha256 `6b3f209e878e…`; the copies in `sw/encoder/src` and `sw/small_test/src` are byte-identical; `sw/flow_app`, `sw/encoder_app` and `demo_sw/encoder` hold older, different versions that no Cereals v1 program uses | all five workloads (board and host simulator) |
| `hardware/fpga/linux/io_boost.hpp` | The io-boost host API (`namespace iob`): whole-input DMA into the accelerator's URAM store (`load_dram` / `store_load`), hardware command lists (`list_start`, `list_wait`), FETCH.CHIP / SPILL.CHIP / UNLOAD.DRAM, the receive buffer (`rx_arm`, `rx_wait`), the BUILD / FEATURES registers. The timed loop of every program is written against this API, so it is the same on the board and in the host simulator | all five |
| `hardware/fpga/linux/linux_xilinx_compat.cpp` (+ `.hpp`, `cereals_uapi.h`) | The Linux implementation of `driver.h` and `io_boost.hpp` on the KV260: maps the `/dev/cereals` register window and the DMA buffers (`mmap`), runs the AXI DMA, takes the board lock. Frame size from `CEREALS_PPA` (10 for the 60 × 60 array) | all five board builds (`-DCEREALS_LINUX -I hardware/fpga/linux`) |
| `hardware/fpga/linux/cereals_linux.c`, `Makefile` | The kernel module (`make module-200mhz` for the 200 MHz images: `CEREALS_MAX_PL_HZ=200000000`) and the board test programs (`testbench10`, `io_boost_test10`, `iob_spill_test10`, `iob_power_probe10`) | the board sessions (built on the board, gcc 11.4) |
| `hardware/fpga/hostsim/sim_backend.cpp` (+ `xinc/`, `utilization.h`) | The host simulator: an in-process, bit-exact model of the array that implements `driver.h` and `io_boost.hpp`, so the same program runs on the workstation (`-DCEREALS_HOST_SIM -DCEREALS_IOB60`). Switches used for the reported checks: `CEREALS_SIM_STRICT=1` (reserved encodings are fatal), `CEREALS_SIM_WEST_PIPELINE`, `CEREALS_SIM_LDG_HAZARD`, `CEREALS_SIM_ISSUE_REG`, `CEREALS_EFFECTIVE_SCRATCH_DEPTH`; `CEREALS_SIM_CYCLES` (on by default) counts sequencer micro-cycles | every `make check` / `sim` build of the five workloads |
| `simulation/cereals/timing.py` (`model_words`, `model_kernel`) | The RTL-calibrated command-cycle model: CMD_EXECUTE to READY per launch at the iob60 configuration (10 × 10 patches, issue register, pipelined WEST, LDG tile burst). An estimate, checked against RTL replays; the board timings are measured separately | the per-workload cycle tables (`software/pyrlk/cereals/cycles.py`, `software/pixelrnn/cereals/model_cycles.py`, `software/gbp_dff/cereals/list_model.py`, `software/fvit/cereals/list_model.py`) |

## The "final2" transport switches

All reported Cereals board numbers (sessions `lv1_board_20261024` and `final_board_20261025`) were built with two
opt-in switches of `linux_xilinx_compat.cpp`, passed as `-DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN` by each
workload's board build (`FINAL2` in the DIP and PyrLK Makefiles; the `native` target of the PixelRNN, GBP-DFF and fViT
`build.sh`):

- `CEREALS_LITE_BARRIERS`: no `dmb sy` barriers around accesses to the accelerator's own registers (instruction words,
  control, the io-boost window). They are one device mapping, so the CPU keeps their order; the DMA paths keep their
  barriers.
- `CEREALS_DMA_LEAN`: the AXI DMA's control and high-address registers are written once, the MM2S source address only
  when it changes and the S2MM destination once (it never changes).

Both change only host-side register traffic, never what the array computes; the outputs are checked bit-exact on the
board either way.
