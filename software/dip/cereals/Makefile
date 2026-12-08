# DIP S10 on Cereals: the host-simulator builds, the KV260 build and the correctness checks (README.md, "Reproduce").
#   make          the three host simulators, the board binary built natively (on the KV260: the measured build) and,
#                 if the AMD Vitis compiler is present, the same board binary cross-compiled for aarch64 (a build check)
#   make check    the bit-exact checks on the host simulator: 240 x 240 on the 60 x 60 array (synthetic clip, the
#                 windows mode, and the 834-frame drone clip when build/data/drone_240 is present), then the 144 x 144
#                 regression on the 48 x 48 array; every frame against ../reference/reference.hpp (in the program) and
#                 ../reference/reference.py (NumPy, a separate process)
# The host runtime (driver, encoder, io-boost API, host simulator, Linux transport) stays in hardware/:
# ../../common/cereals_runtime/README.md.
ROOT := ../../..
CXX ?= g++
DRIVER := $(ROOT)/hardware/fpga/host
HOSTSIM := $(ROOT)/hardware/fpga/hostsim
LINUX := $(ROOT)/hardware/fpga/linux
REFDIR := ../reference
# Outputs stay in build/descriptor_in_pixel (the A53 bundles of software/common/a53_harness link to its test files).
BUILD := $(ROOT)/build/descriptor_in_pixel
PY := $(firstword $(wildcard $(ROOT)/.venv/bin/python) python3)
# SETTING: a row of kernels.hpp's settings table (s10, ctrl, a10p, a3, best, s8, s9, t4); R = 4 runs s10 only
SETTING ?= s10
# The RS = 63 layout (R = 4) ends at plane 1,007: the driver's hazard-gap plane must sit above it (default 999).
FLAGS := -O3 -std=c++17 -Wall -Wextra -Werror -DCEREALS_GAP_PLANE=1023 -DCEREALS_KC_BASE=128 -DDIP_SETTING=$(SETTING)
# The iob60 / cereals-v1 image (single-BRAM 60 x 60 fork): 10 x 10 patches, 8,192 IMEM words, no MOV RAW gaps (the
# same switches as hardware/fpga/linux's iob60 tools); DIP_IOB selects the io-boost I/O path.
IOB60 := -DCEREALS_PPA=10 -DCEREALS_IMEM_WORDS=8192 -DCEREALS_NO_MOV_GAPS -DDIP_IOB
# Board transport switches ("final2", hardware/fpga/linux/linux_xilinx_compat.cpp): no barriers on the
# accelerator registers, DMA registers written only when they change.  The board measurements used them.
FINAL2 := -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN
HEADERS := kernels.hpp kernels_rs63.hpp $(REFDIR)/reference.hpp $(DRIVER)/driver.h $(DRIVER)/encoding.h \
	$(ROOT)/hardware/fpga/common/profile.hpp
SIMDEPS := $(HOSTSIM)/sim_backend.cpp $(HOSTSIM)/utilization.h $(LINUX)/io_boost.hpp
SIM := $(BUILD)/descriptor_in_pixel_sim_$(SETTING)
SIM60 := $(BUILD)/descriptor_in_pixel_iob60_sim_$(SETTING)
SIM60L := $(BUILD)/descriptor_in_pixel_ppa10_sim_$(SETTING)
BOARD60 := $(BUILD)/descriptor_in_pixel_iob60_$(SETTING)
CROSS60 := $(BUILD)/aarch64/descriptor_in_pixel_iob60_$(SETTING)
# The designer's AMD Vitis 2025.2 install; elsewhere `make VITIS_GXX=<aarch64-linux-gnu-g++>` (`all` skips the cross
# build when it is absent; see ../../common/a53_harness/a53.mk).
VITIS_GXX ?= /opt/AMDTools/2025.2/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++
# Host-simulator switches of the deployed features: strict opcodes, the LDG hazard, the pipelined WEST.  (The
# BCAST-hazard switch of the old image is not set: the program emits no BCAST, and the outputs, programs and cycles
# were checked identical with and without it on 25 Oct 2026.)
SIMENV := CEREALS_SIM_STRICT=1 CEREALS_SIM_LDG_HAZARD=1 CEREALS_SIM_WEST_PIPELINE=1
DRONE240 := $(ROOT)/build/data/drone_240/frames.u8
.PHONY: all simulator simulator-iob60 simulator-ppa10 board-iob60 cross-iob60 check test test-iob60 test-windows \
	test-drone240
all: simulator simulator-iob60 simulator-ppa10 board-iob60 $(if $(wildcard $(VITIS_GXX)),cross-iob60)
check: test-iob60 test-windows test-drone240 test
$(BUILD):
	mkdir -p $@

# ---- Host simulator (workstation): the same program on an in-process, bit-exact model of the array ----
# 48 x 48 deployed image, legacy I/O path (n = 48, 144, 192): the regression of the older image.
simulator: $(SIM)
$(SIM): main.cpp $(HEADERS) $(SIMDEPS) | $(BUILD)
	$(CXX) $(FLAGS) -DCEREALS_IMEM_WORDS=4096 -DCEREALS_HOST_SIM -I$(DRIVER) -I$(HOSTSIM)/xinc main.cpp \
		$(HOSTSIM)/sim_backend.cpp -o $@

# 60 x 60 iob60 image, io-boost path (n = 60, 180, 240): one command list per frame.  The measured configuration.
simulator-iob60: $(SIM60)
$(SIM60): main.cpp $(HEADERS) $(SIMDEPS) | $(BUILD)
	$(CXX) $(FLAGS) $(IOB60) -DCEREALS_HOST_SIM -DCEREALS_IOB60 -I$(DRIVER) -I$(HOSTSIM)/xinc main.cpp \
		$(HOSTSIM)/sim_backend.cpp -o $@

# 60 x 60, legacy I/O path (a cross-check of the io-boost path; same kernels, whole layout kernels)
simulator-ppa10: $(SIM60L)
$(SIM60L): main.cpp $(HEADERS) $(SIMDEPS) | $(BUILD)
	$(CXX) $(FLAGS) $(filter-out -DDIP_IOB,$(IOB60)) -DCEREALS_HOST_SIM -DCEREALS_IOB60 -I$(DRIVER) \
		-I$(HOSTSIM)/xinc main.cpp $(HOSTSIM)/sim_backend.cpp -o $@

# ---- KV260 ----
# The board binary for the iob60 / cereals-v1 image, with the flags of the board sessions (harness/build_lv1.sh):
# built on the board after `make module-200mhz` in hardware/fpga/linux.  On the workstation the native build only
# checks that the Linux build compiles (the barriers are aarch64-only).  Not run by this Makefile.
IOB_ARCH := $(if $(filter aarch64,$(shell uname -m)),-mcpu=cortex-a53,)
board-iob60: $(BOARD60)
$(BOARD60): main.cpp $(HEADERS) $(LINUX)/linux_xilinx_compat.cpp $(LINUX)/io_boost.hpp | $(BUILD)
	$(CXX) $(FLAGS) $(IOB60) $(FINAL2) $(IOB_ARCH) -DCEREALS_LINUX -I$(LINUX) -I$(DRIVER) main.cpp $(DRIVER)/driver.cpp \
		$(LINUX)/linux_xilinx_compat.cpp -o $@

# The same binary cross-compiled on the workstation (AMD Vitis AArch64 GCC 13.4, as the A53 baselines): a build check
# only; the board sessions compiled on the board (gcc 11.4).
cross-iob60: $(CROSS60)
$(CROSS60): main.cpp $(HEADERS) $(LINUX)/linux_xilinx_compat.cpp $(LINUX)/io_boost.hpp
	mkdir -p $(dir $@)
	$(VITIS_GXX) $(FLAGS) $(IOB60) $(FINAL2) -mcpu=cortex-a53 -DCEREALS_LINUX -I$(LINUX) -I$(DRIVER) main.cpp \
		$(DRIVER)/driver.cpp $(LINUX)/linux_xilinx_compat.cpp -o $@

# ---- Correctness (host simulator) ----
# Each check: the program compares every frame with reference.hpp (REFERENCE PASS, or it exits non-zero), then
# reference.py check compares its feature and descriptor planes with the NumPy expectation.

# 240 x 240 (R = 4, S10) on the 60 x 60 host simulator, io-boost path: a synthetic clip (dataset-free).
test-iob60: $(SIM60)
	$(PY) $(REFDIR)/reference.py synth $(BUILD)/test/clip240.u8 --n 240 --frames 60
	$(PY) $(REFDIR)/reference.py expect $(BUILD)/test/clip240.u8 240 60 $(BUILD)/test/expected240_$(SETTING) --setting $(SETTING)
	$(SIMENV) $(SIM60) $(BUILD)/test/clip240.u8 240 60 $(BUILD)/test/iob240_$(SETTING)
	$(PY) $(REFDIR)/reference.py check $(BUILD)/test/iob240_$(SETTING) $(BUILD)/test/expected240_$(SETTING) 240 60

# The board's timing-window mode on the host simulator (one pass of the clip per window, 2 windows): every window
# frame's feature-plane hash against the C++ reference's hashes of the same cyclic sequence.
test-windows: $(SIM60)
	$(PY) $(REFDIR)/reference.py synth $(BUILD)/test/clip240.u8 --n 240 --frames 60
	$(SIMENV) $(SIM60) --windows $(BUILD)/test/clip240.u8 240 60 1 2 $(BUILD)/test/windows240
	$(SIM60) --ref-hashes $(BUILD)/test/clip240.u8 240 60 60 $(BUILD)/test/windows240/ref_hashes.csv
	$(PY) check_windows.py $(BUILD)/test/windows240/hashes.csv $(BUILD)/test/windows240/ref_hashes.csv

# The measured input: the 834-frame drone clip at 240 (build/data/drone_240, software/common/data); canonical
# SHA-256 82073c00...a5dfa7f1f7, as on the board.  Skipped, with a note, when the clip is not there.
test-drone240: $(SIM60)
	@if [ ! -f $(DRONE240) ]; then echo "$(DRONE240) not found: drone check skipped (software/common/data/DRONE.md)"; exit 0; fi; \
	set -ex; \
	$(PY) $(REFDIR)/reference.py expect $(DRONE240) 240 834 $(BUILD)/test/check_exp_drone240 --setting s10; \
	$(SIMENV) $(SIM60) $(DRONE240) 240 834 $(BUILD)/test/check_iob_drone240; \
	$(PY) $(REFDIR)/reference.py check $(BUILD)/test/check_iob_drone240 $(BUILD)/test/check_exp_drone240 240 834

# Regression: a synthetic 144 x 144 clip on the 48 x 48 host simulator (R = 3, the 110-plane program of kernels.hpp).
test: $(SIM)
	$(PY) $(REFDIR)/reference.py synth $(BUILD)/test/clip144.u8 --n 144 --frames 60
	$(PY) $(REFDIR)/reference.py expect $(BUILD)/test/clip144.u8 144 60 $(BUILD)/test/expected144_$(SETTING) --setting $(SETTING)
	$(SIMENV) $(SIM) $(BUILD)/test/clip144.u8 144 60 $(BUILD)/test/sim144_$(SETTING)
	$(PY) $(REFDIR)/reference.py check $(BUILD)/test/sim144_$(SETTING) $(BUILD)/test/expected144_$(SETTING) 144 60
