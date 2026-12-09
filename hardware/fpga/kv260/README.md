# Run Cereals on a KV260

The FPGA image of Cereals v1 (60 × 60 processors, 200 MHz) for the AMD Kria KV260 Vision AI Starter Kit, and the
five steps to run a first program on it. The image is on the repository's
[Releases page](https://github.com/mlewandowski0/near-memory-vision/releases) as `cereals_v1_kv260.tar.gz`; the
RTL is not released yet.

## What you need

- A KV260 running the Ubuntu 22.04 image for Kria (kernel `5.15.0-*-xilinx-zynqmp`), with `fpgautil` and `xmutil`
  (both come with that image), `git`, `make`, `g++` and the kernel headers
  (`sudo apt install build-essential linux-headers-$(uname -r)`).
- The fan connected and running.

## Steps (all on the board)

```bash
# 1. The code and the image
git clone https://github.com/mlewandowski0/near-memory-vision.git && cd near-memory-vision
wget https://github.com/mlewandowski0/near-memory-vision/releases/download/v1.0-kv260/cereals_v1_kv260.tar.gz
tar -xzf cereals_v1_kv260.tar.gz

# 2. The driver and the two example programs
make -C hardware/fpga/linux module-200mhz
make -C examples/hello_cereals/cpp board

# 3. Load the image (replaces whatever is in the FPGA until you unload or reboot)
sudo hardware/fpga/kv260/load.sh cereals_v1_kv260

# 4. Run: each prints PASS after checking its result against a plain C++ reference
sudo build/hello_cereals/events
sudo build/hello_cereals/life

# 5. Unload when you are done
sudo hardware/fpga/kv260/unload.sh
```

`load.sh` must end with `IMAGE_LOADED` and report both FPGA clocks at 199,999,998 Hz. If it reports a clock
mismatch, run `unload.sh` and do not use the image.

The two programs are explained in [`examples/hello_cereals/`](../../../examples/hello_cereals/README.md); the same
programs run without a board on the simulator (`make -C examples/hello_cereals/cpp check`).

## Read before you load it

- **Validated on one board.** The image was tested on a single KV260 at up to 36 °C. Its setup slack is
  +0.182 ns at 200 MHz (hold +0.015 ns), a small margin; it has not been characterised on other boards or at
  other temperatures. If results are wrong on your board, that margin is the first suspect.
- **Keep the fan running**, and unload the image when the board will sit idle.
- **Nothing is written to the boot medium.** The image lives in the FPGA until `unload.sh` or a reboot. The driver
  is an unsigned out-of-tree kernel module.
- **One program at a time** may use `/dev/cereals`, and it needs root.
- These exact packaged steps were assembled from the scripts used for the paper's measurements; the package
  itself has not been re-run on a board since it was put together. Please open an issue if a step fails.

## What is in the kit

| File | Purpose |
|---|---|
| `cereals_lv1_200mhz.bit.bin` | the FPGA image, as `fpgautil` loads it |
| `cereals_lv1_200mhz.dtbo`, `.dts` | device-tree overlay (both FPGA clocks at 200 MHz) and its source |
| `SHA256SUMS` | checked by `load.sh` |

Identity registers of the image: BUILD (I/O register 16) reads `0x601c3cc3`, FEATURES (register 19) reads `0xf`.
