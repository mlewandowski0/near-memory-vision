# lkpyr (PyrLK) on the iob60 / cereals-v1 io-boost array: 60 x 60 PEs, 180 x 180 frames (PPA=10); the same
# sources build the 48 x 48 / 144 x 144 regression (PPA=8). See README.md ("Reproduce").
#   make          the host simulators (sim60, sim48)
#   make check    the workstation correctness check: synthetic pairs at 180 and 144 (test), then every stream unit of
#                 the drone clips at 180 and 144 (drone180, drone144) against the C++ and NumPy references
#   make board60  the KV260 binary (build on the board); make cross60: the same, cross-compiled (a build check)
# Outputs go to build/optical_flow60/ (the A53 bundles of software/common/a53_harness link its expectation files).
ROOT := ../../..
REF := ../reference
CXX ?= g++
DRIVER := $(ROOT)/hardware/fpga/host
HOSTSIM := $(ROOT)/hardware/fpga/hostsim
LINUX := $(ROOT)/hardware/fpga/linux
BUILD := $(ROOT)/build/optical_flow60
PY := $(firstword $(wildcard $(ROOT)/.venv/bin/python) python3)
HEADERS := kernels.hpp lk_kernels.hpp lk_rewrite.hpp vp_codegen.h main.cpp $(REF)/lkpyr_reference.hpp $(DRIVER)/driver.h $(DRIVER)/encoding.h \
	$(LINUX)/io_boost.hpp $(ROOT)/hardware/fpga/common/profile.hpp
# the iob60 flags (hardware/fpga/linux `make iob60`): no uploader MOV gaps, 8,192-word IMEM, kernel cache from 64
COMMON := -std=c++17 -Wall -Wextra -Werror -Wno-comment -DCEREALS_NO_MOV_GAPS -DCEREALS_IMEM_WORDS=8192 -DCEREALS_KC_BASE=64
SIMFLAGS := -O3 $(COMMON) -DCEREALS_HOST_SIM -DCEREALS_IOB60 -I$(DRIVER) -I$(HOSTSIM)/xinc
# host-simulator model switches of the iob3 / iob60 studies
SIMENV := CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1 CEREALS_SIM_ISSUE_REG=1 CEREALS_SIM_LDG_HAZARD=1
DATA := $(ROOT)/build/data

.PHONY: all check sim60 sim48 sim60-legacy sim48-legacy test drone180 drone144 cycles board60 cross60 clean
all: sim60 sim48
check: test drone180 drone144

$(BUILD):
	mkdir -p $@
sim60: $(BUILD)/optical_flow_iob_sim60
sim48: $(BUILD)/optical_flow_iob_sim48
$(BUILD)/optical_flow_iob_sim60: main_iob.cpp $(HEADERS) $(HOSTSIM)/sim_backend.cpp | $(BUILD)
	$(CXX) $(SIMFLAGS) -DCEREALS_PPA=10 main_iob.cpp $(HOSTSIM)/sim_backend.cpp -o $@
$(BUILD)/optical_flow_iob_sim48: main_iob.cpp $(HEADERS) $(HOSTSIM)/sim_backend.cpp | $(BUILD)
	$(CXX) $(SIMFLAGS) -DCEREALS_PPA=8 main_iob.cpp $(HOSTSIM)/sim_backend.cpp -o $@
# The legacy-path runner (main.cpp alone: per-region tile DMAs, kernels one by one, DMA readback), a cross-check of
# the io-boost path's outputs; no board result uses it.
sim60-legacy: $(BUILD)/optical_flow_legacy_sim60
sim48-legacy: $(BUILD)/optical_flow_legacy_sim48
$(BUILD)/optical_flow_legacy_sim60: $(HEADERS) $(HOSTSIM)/sim_backend.cpp | $(BUILD)
	$(CXX) $(SIMFLAGS) -DCEREALS_PPA=10 main.cpp $(HOSTSIM)/sim_backend.cpp -o $@
$(BUILD)/optical_flow_legacy_sim48: $(HEADERS) $(HOSTSIM)/sim_backend.cpp | $(BUILD)
	$(CXX) $(SIMFLAGS) -DCEREALS_PPA=8 main.cpp $(HOSTSIM)/sim_backend.cpp -o $@

# Dataset-free check at both sizes: synthetic pairs (pairs mode), self-checked against the C reference, then byte
# for byte against the NumPy reference.
test: sim60 sim48
	for n in 180 144; do w=$$([ $$n = 180 ] && echo 60 || echo 48); \
	  $(PY) $(REF)/reference.py synth $(BUILD)/test$$n/pairs.bin --size $$n && \
	  $(PY) $(REF)/reference.py expect $(BUILD)/test$$n/pairs.bin $(BUILD)/test$$n/expected.bin --size $$n && \
	  $(SIMENV) $(BUILD)/optical_flow_iob_sim$$w $(BUILD)/test$$n/pairs.bin pairs $(BUILD)/test$$n/sim && \
	  $(PY) $(REF)/reference.py check $(BUILD)/test$$n/sim $(BUILD)/test$$n/expected.bin --size $$n || exit 1; done

# Every stream unit of the drone clips: bench mode (each unit against the NumPy expectation and the C reference,
# then one simulated window), file mode (out_NNNNN.u8 for reference.py check and accuracy.py).
drone180: sim60
	mkdir -p $(BUILD)/drone180 && ln -sf ../../data/drone_180/frames.u8 $(BUILD)/drone180/frames.u8
	$(PY) $(REF)/reference.py stream $(DATA)/drone_180/frames.u8 $(BUILD)/drone180/expected_stream.bin --size 180
	$(SIMENV) $(BUILD)/optical_flow_iob_sim60 $(BUILD)/drone180 $(BUILD)/bench180 1 1
	$(SIMENV) CEREALS_PYRLK_EMIT=$(BUILD)/emit60 $(BUILD)/optical_flow_iob_sim60 $(DATA)/drone_180/frames.u8 stream $(BUILD)/file180
	$(PY) $(REF)/reference.py check $(BUILD)/file180 $(BUILD)/drone180/expected_stream.bin --size 180
	$(PY) $(REF)/accuracy.py $(BUILD)/file180 $(DATA)/drone_180/drone_truth.npz --json $(BUILD)/accuracy180.json
drone144: sim48
	mkdir -p $(BUILD)/drone144 && ln -sf ../../data/drone_144/frames.u8 $(BUILD)/drone144/frames.u8
	$(PY) $(REF)/reference.py stream $(DATA)/drone_144/frames.u8 $(BUILD)/drone144/expected_stream.bin --size 144
	$(SIMENV) $(BUILD)/optical_flow_iob_sim48 $(BUILD)/drone144 $(BUILD)/bench144 1 1
	$(SIMENV) CEREALS_PYRLK_EMIT=$(BUILD)/emit48 $(BUILD)/optical_flow_iob_sim48 $(DATA)/drone_144/frames.u8 stream $(BUILD)/file144
	$(PY) $(REF)/reference.py check $(BUILD)/file144 $(BUILD)/drone144/expected_stream.bin --size 144
	$(PY) $(REF)/accuracy.py $(BUILD)/file144 $(DATA)/drone_144/drone_truth.npz --json $(BUILD)/accuracy144.json

# Model cycles per field (needs the emit directories of drone180 / drone144).
cycles:
	PYTHONPATH=$(ROOT)/simulation $(PY) cycles.py $(BUILD)/emit60 --ppa 10 --json $(BUILD)/cycles_emit60.json --jsonl $(BUILD)/programs_emit60.jsonl
	PYTHONPATH=$(ROOT)/simulation $(PY) cycles.py $(BUILD)/emit48 --ppa 8 --json $(BUILD)/cycles_emit48.json --jsonl $(BUILD)/programs_emit48.jsonl

# KV260 binary for the iob60 / cereals-v1 image, with the flags of the board sessions (harness/build_lv1.sh of
# results/lv1_board_20261024): the iob60 flags, the "final2" transport switches (CEREALS_LITE_BARRIERS: no barriers
# on the accelerator registers; CEREALS_DMA_LEAN: DMA registers written only when they change) and
# -Wno-error=aggressive-loop-optimizations (the board's gcc 11.4 flags the scalar tail after the NEON unpack, which
# never runs on aarch64: 3,600 = 225 NEON steps; a diagnostic only).  Build on the board; not run by this Makefile.
BOARD_ARCH := $(if $(filter aarch64,$(shell uname -m)),-mcpu=cortex-a53,)
FINAL2 := -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN
BOARDFLAGS := -O3 -g $(BOARD_ARCH) $(COMMON) -DCEREALS_PPA=10 -Wno-error=aggressive-loop-optimizations $(FINAL2) \
	-DCEREALS_LINUX -I$(LINUX) -I$(DRIVER)
board60: | $(BUILD)
	$(CXX) $(BOARDFLAGS) main_iob.cpp $(DRIVER)/driver.cpp $(LINUX)/linux_xilinx_compat.cpp -o $(BUILD)/optical_flow_iob60
# The same binary cross-compiled on the workstation (AMD Vitis AArch64 GCC 13.4, as examples/baselines `cross-a53`):
# a build check only; the board sessions compiled on the board. The default is the designer's Vitis 2025.2 install;
# elsewhere `make cross60 VITIS_GXX=<aarch64-linux-gnu-g++>`.
VITIS_GXX ?= /opt/AMDTools/2025.2/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++
cross60: | $(BUILD)
	mkdir -p $(BUILD)/aarch64
	$(VITIS_GXX) $(filter-out $(BOARD_ARCH),$(BOARDFLAGS)) -mcpu=cortex-a53 main_iob.cpp $(DRIVER)/driver.cpp \
	  $(LINUX)/linux_xilinx_compat.cpp -o $(BUILD)/aarch64/optical_flow_iob60

clean:
	rm -f $(BUILD)/optical_flow_iob_sim60 $(BUILD)/optical_flow_iob_sim48 $(BUILD)/optical_flow_iob60 \
	  $(BUILD)/optical_flow_legacy_sim60 $(BUILD)/optical_flow_legacy_sim48 $(BUILD)/aarch64/optical_flow_iob60
