# Build the two C++ examples against the Cereals v1 runtime (software/common/cereals_runtime/README.md).
#   make sim      host simulator: the same programs on a bit-exact model of the array, run on this machine
#   make check    build the host-simulator binaries and run both; each prints PASS or FAIL
#   make board    on the KV260 (aarch64): the binaries for /dev/cereals, run as root with the image loaded
#   make cross    the board binaries cross-compiled on the workstation (a build check only)
# Binaries go to build/hello_cereals/ (sim, board) and build/hello_cereals/aarch64/ (cross).
ROOT := ../../..
DRIVER := $(ROOT)/hardware/fpga/host
LINUX := $(ROOT)/hardware/fpga/linux
HOSTSIM := $(ROOT)/hardware/fpga/hostsim
OUT := $(ROOT)/build/hello_cereals
CXX ?= g++
VITIS_GXX ?= /opt/AMDTools/2025.2/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++
# The 60 x 60 Cereals v1 image: 10 x 10 patches, 8,192 instruction words, no driver MOV gaps.
FLAGS := -O2 -std=c++17 -Wall -Wextra -Werror -DCEREALS_PPA=10 -DCEREALS_IMEM_WORDS=8192 -DCEREALS_NO_MOV_GAPS \
	-I$(DRIVER) -I$(LINUX)
SIMFLAGS := $(FLAGS) -DCEREALS_HOST_SIM -DCEREALS_IOB60 -I$(HOSTSIM)/xinc
BOARDFLAGS := $(FLAGS) -DCEREALS_LINUX
# Host-simulator switches: strict opcodes and the deployed timing features. CEREALS_SIM_LDG_HAZARD stays off: it
# models an LDG -> ALU-read hazard of older hardware that the current RTL does not have (docs/ISA.md section 7),
# and events reads the planes it loads in the same kernel, as the Python version does.
SIMENV := CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1 CEREALS_SIM_ISSUE_REG=1
DEPS := $(DRIVER)/driver.h $(DRIVER)/encoding.h $(LINUX)/io_boost.hpp
EXAMPLES := events life

.PHONY: sim check board cross clean
sim: $(EXAMPLES:%=$(OUT)/%_sim)
check: sim
	$(SIMENV) $(OUT)/events_sim
	$(SIMENV) $(OUT)/life_sim
board: $(EXAMPLES:%=$(OUT)/%)
cross: $(EXAMPLES:%=$(OUT)/aarch64/%)

$(OUT)/%_sim: %.cpp $(DEPS) $(HOSTSIM)/sim_backend.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(SIMFLAGS) $< $(HOSTSIM)/sim_backend.cpp -o $@
$(OUT)/%: %.cpp $(DEPS) $(DRIVER)/driver.cpp $(LINUX)/linux_xilinx_compat.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(BOARDFLAGS) $(if $(filter aarch64,$(shell uname -m)),-mcpu=cortex-a53) $< $(DRIVER)/driver.cpp \
		$(LINUX)/linux_xilinx_compat.cpp -o $@
$(OUT)/aarch64/%: %.cpp $(DEPS) $(DRIVER)/driver.cpp $(LINUX)/linux_xilinx_compat.cpp
	@mkdir -p $(dir $@)
	$(VITIS_GXX) $(BOARDFLAGS) -mcpu=cortex-a53 $< $(DRIVER)/driver.cpp $(LINUX)/linux_xilinx_compat.cpp -o $@

clean:
	rm -f $(EXAMPLES:%=$(OUT)/%_sim) $(EXAMPLES:%=$(OUT)/%) $(EXAMPLES:%=$(OUT)/aarch64/%)
