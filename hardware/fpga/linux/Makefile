CXX ?= g++
CXXFLAGS ?= -O2 -g -std=c++17 -Wall -Wextra -Werror
FVT_FLAGS := -O3 -fopenmp -ffast-math
ifeq ($(shell uname -m),aarch64)
FVT_FLAGS += -mcpu=cortex-a53
endif

.PHONY: all firmware module module-200mhz foveated-encoder foveated-host-test optical-flow optical-flow-old descriptor-in-pixel \
	descriptor-in-pixel-old
all: build/control_test build/testbench

build:
	mkdir -p build

build/control_test: control_test.cpp ../sw/small_test/src/encoding.h | build
	$(CXX) $(CXXFLAGS) control_test.cpp -o $@

build/corpus_test: corpus_test.cpp device.hpp cereals_uapi.h ../sw/small_test/src/encoding.h | build
	$(CXX) $(CXXFLAGS) corpus_test.cpp -o $@

build/testbench: testbench.cpp device.hpp cereals_uapi.h ../sw/small_test/src/encoding.h | build
	$(CXX) $(CXXFLAGS) testbench.cpp -o $@

# Same campaign for a 10 x 10 (60 x 60 PE) image; it checks the frame size against the hardware first.
build/testbench10: testbench.cpp device.hpp cereals_uapi.h ../sw/small_test/src/encoding.h | build
	$(CXX) $(CXXFLAGS) -DCEREALS_PPA=10 testbench.cpp -o $@

ENCODER_DIR := ../sw/encoder_app/src
ENCODER_SOURCES := $(ENCODER_DIR)/main.cpp $(ENCODER_DIR)/driver.cpp \
	$(ENCODER_DIR)/host_ops.cpp $(ENCODER_DIR)/kernels.cpp \
	$(ENCODER_DIR)/reference_data.cpp $(ENCODER_DIR)/verify.cpp \
	linux_xilinx_compat.cpp foveated_host.cpp
ENCODER_HEADERS := ../common/profile.hpp \
 $(wildcard $(ENCODER_DIR)/*.h) linux_xilinx_compat.hpp \
	cereals_uapi.h foveated_host.hpp

foveated-encoder: build/foveated_encoder

build/foveated_encoder: $(ENCODER_SOURCES) $(ENCODER_HEADERS) | build
	$(CXX) $(CXXFLAGS) -Wno-comment -Wno-unused-variable \
		-Wno-unused-function -Wno-sign-compare \
		$(FVT_FLAGS) -DCEREALS_LINUX -DCEREALS_NO_DEBUG \
		-DUSE_TYPE2_LINEARS -DCEREALS_IMEM_WORDS=8192 \
		-I. -I$(ENCODER_DIR) $(ENCODER_SOURCES) -o $@

foveated-host-test: build/foveated_host_test

build/foveated_host_test: foveated_host_test.cpp foveated_host.cpp foveated_host.hpp | build
	$(CXX) $(CXXFLAGS) $(FVT_FLAGS) foveated_host_test.cpp foveated_host.cpp -o $@

FLOW_DIR := ../sw/optical_flow_old/src
FLOW_SOURCES := $(FLOW_DIR)/main.cpp $(FLOW_DIR)/driver.cpp $(FLOW_DIR)/flow_data.cpp \
	linux_xilinx_compat.cpp
FLOW_HEADERS := ../common/profile.hpp \
 $(wildcard $(FLOW_DIR)/*.h) linux_xilinx_compat.hpp cereals_uapi.h

# Flow192, the earlier block-matching optical flow (192x192, R = 4); its folder also holds the driver the
# on-chip programs below share.
optical-flow-old: build/optical_flow_old

build/optical_flow_old: $(FLOW_SOURCES) $(FLOW_HEADERS) | build
	$(CXX) $(CXXFLAGS) -O3 -DCEREALS_LINUX -DCEREALS_IMEM_WORDS=4096 \
		-DCEREALS_KC_BASE=64 -I. -I$(FLOW_DIR) $(FLOW_SOURCES) -o $@

# On-chip flow programs (plans/flow_onchip_2026-09-20/DESIGN.md). They reuse optical_flow_old's driver and
# headers; IMEM is 8192 words on the 166.7 MHz release (INSTR_MEM_DEPTH in its .hwh).
ONCHIP_FLAGS := -O3 -DCEREALS_LINUX -DCEREALS_IMEM_WORDS=8192 -DCEREALS_KC_BASE=64 -I. -I$(FLOW_DIR)
ONCHIP_COMMON := $(wildcard ../sw/onchip_common/*.h)
define ONCHIP_APP
$(1): build/$(1)
build/$(1): ../sw/$(2)/src/main.cpp $$(wildcard ../sw/$(2)/src/*.h) $$(ONCHIP_COMMON) $$(FLOW_DIR)/driver.cpp $$(FLOW_HEADERS) linux_xilinx_compat.cpp | build
	$$(CXX) $$(CXXFLAGS) $$(ONCHIP_FLAGS) -Wno-comment ../sw/$(2)/src/main.cpp $$(FLOW_DIR)/driver.cpp linux_xilinx_compat.cpp -o $$@
endef
$(eval $(call ONCHIP_APP,box5h,box5h_app))
$(eval $(call ONCHIP_APP,c2f,c2f_app))
$(eval $(call ONCHIP_APP,lk,lk_app))
# lkpyr, the optical-flow workload (examples/optical_flow): 144x144 in, the 48x48 field out.
OPTICAL_FLOW_DIR := ../../../examples/optical_flow
optical-flow: build/optical_flow

build/optical_flow: $(OPTICAL_FLOW_DIR)/main.cpp $(wildcard $(OPTICAL_FLOW_DIR)/*.hpp) $(ONCHIP_COMMON) $(FLOW_DIR)/driver.cpp $(FLOW_HEADERS) linux_xilinx_compat.cpp | build
	$(CXX) $(CXXFLAGS) $(ONCHIP_FLAGS) -Wno-comment $(OPTICAL_FLOW_DIR)/main.cpp $(FLOW_DIR)/driver.cpp linux_xilinx_compat.cpp -o $@
# `sudo make run-<app> RUN_ARGS="..."` runs the binary as root (the device node is root-only),
# e.g. run-optical_flow, run-optical_flow_old, run-descriptor_in_pixel.
run-%: build/%
	./build/$* $(RUN_ARGS)

# Descriptor-In-Pixel (examples/descriptor_in_pixel): a grayscale clip in, the feature and descriptor planes out.
# SETTING picks a row of its settings table: s10 (official-faithful, the default) -> build/descriptor_in_pixel,
# any other -> build/descriptor_in_pixel_<setting> (also built directly by run-descriptor_in_pixel_<setting>).
DESCRIPTOR_IN_PIXEL_DIR := ../../../examples/descriptor_in_pixel
DESCRIPTOR_IN_PIXEL_DEPS := $(DESCRIPTOR_IN_PIXEL_DIR)/main.cpp $(wildcard $(DESCRIPTOR_IN_PIXEL_DIR)/*.hpp) \
	$(FLOW_DIR)/driver.cpp $(FLOW_HEADERS) linux_xilinx_compat.cpp
DESCRIPTOR_IN_PIXEL_BUILD = $(CXX) $(CXXFLAGS) -O3 -DCEREALS_LINUX -DCEREALS_IMEM_WORDS=4096 -DCEREALS_KC_BASE=128 \
	-DDIP_SETTING=$(1) -I. -I$(FLOW_DIR) $(DESCRIPTOR_IN_PIXEL_DIR)/main.cpp $(FLOW_DIR)/driver.cpp linux_xilinx_compat.cpp -o $@
SETTING ?= s10
descriptor-in-pixel: build/descriptor_in_pixel$(if $(filter-out s10,$(SETTING)),_$(SETTING))

build/descriptor_in_pixel: $(DESCRIPTOR_IN_PIXEL_DEPS) | build
	$(call DESCRIPTOR_IN_PIXEL_BUILD,s10)
build/descriptor_in_pixel_%: $(DESCRIPTOR_IN_PIXEL_DEPS) | build
	$(call DESCRIPTOR_IN_PIXEL_BUILD,$*)

# The earlier DIP application: the embedded sequences end to end (needs the generated dip_frames.bin).
DIP_DIR := ../host
DIP_SOURCES := $(DIP_DIR)/main.cpp $(DIP_DIR)/driver.cpp $(DIP_DIR)/dip_data.cpp \
	linux_xilinx_compat.cpp
DIP_HEADERS := ../common/profile.hpp \
 $(wildcard $(DIP_DIR)/*.h) linux_xilinx_compat.hpp cereals_uapi.h

descriptor-in-pixel-old: build/descriptor_in_pixel_old

build/descriptor_in_pixel_old: $(DIP_SOURCES) $(DIP_HEADERS) $(DIP_DIR)/dip_frames.bin | build
	$(CXX) $(CXXFLAGS) -O3 -DCEREALS_LINUX -DCEREALS_IMEM_WORDS=4096 \
		-DCEREALS_KC_BASE=128 -DDIP_FRAMES_BIN='"$(DIP_DIR)/dip_frames.bin"' \
		-I. -I$(DIP_DIR) $(DIP_SOURCES) -o $@

# iob60 (single-BRAM fork with the io-boost changes, private): the io-boost smoke test and the board power probe
# for 60 x 60 frames, and the native testbench. `make iob60` on the board, after `make module-200mhz`.
IOB_ARCH := $(if $(filter aarch64,$(shell uname -m)),-mcpu=cortex-a53,)
IOB_FLAGS := -O3 $(IOB_ARCH) -DCEREALS_LINUX -DCEREALS_NO_MOV_GAPS -DCEREALS_IMEM_WORDS=8192 \
	-DCEREALS_KC_BASE=64 -DCEREALS_PPA=10 -I. -I$(DIP_DIR)
IOB_SOURCES := $(DIP_DIR)/driver.cpp linux_xilinx_compat.cpp
IOB_HEADERS := io_boost.hpp $(DIP_DIR)/driver.h $(DIP_DIR)/encoding.h ../common/profile.hpp \
	linux_xilinx_compat.hpp cereals_uapi.h

.PHONY: iob60
iob60: build/testbench10 build/io_boost_test10 build/iob_power_probe10 build/iob_spill_test10

# SPILL.CHIP test (cereals-v1 spill images, BUILD[7]; prints SKIP on an image without it)
build/iob_spill_test10: iob_spill_test.cpp $(IOB_SOURCES) $(IOB_HEADERS) | build
	$(CXX) $(CXXFLAGS) $(IOB_FLAGS) iob_spill_test.cpp $(IOB_SOURCES) -o $@

build/io_boost_test10: io_boost_test.cpp $(IOB_SOURCES) $(IOB_HEADERS) | build
	$(CXX) $(CXXFLAGS) $(IOB_FLAGS) io_boost_test.cpp $(IOB_SOURCES) -o $@

build/iob_power_probe10: iob_power_probe.cpp $(IOB_SOURCES) $(IOB_HEADERS) | build
	$(CXX) $(CXXFLAGS) $(IOB_FLAGS) iob_power_probe.cpp $(IOB_SOURCES) -o $@

module:
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) modules

# Only for the 2026-09-30 200 MHz release image (see README).
module-200mhz:
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) \
		ccflags-y=-DCEREALS_MAX_PL_HZ=200000000 modules

obj-m += cereals_linux.o

# These tools are available on the development PC; no Vivado run is required.
firmware: | build
	dtc -@ -I dts -O dtb -o build/cereals-control.dtbo cereals-control.dts
	dtc -@ -I dts -O dtb -o build/cereals-linux.dtbo cereals-linux.dts
	dtc -@ -I dts -O dtb -o build/cereals-linux-166mhz.dtbo cereals-linux-166mhz.dts
	cp ../deployment_187p5mhz_2026_09_04/cereals_187p5mhz.bit build/
	bootgen -arch zynqmp -image cereals.bif -process_bitstream bin -w

.PHONY: foveated-encoder-reuse
foveated-encoder-reuse: build/foveated_encoder_reuse
build/foveated_encoder_reuse: $(ENCODER_SOURCES) $(ENCODER_HEADERS) | build
	$(CXX) $(CXXFLAGS) -Wno-comment -Wno-unused-variable \
		-Wno-unused-function -Wno-sign-compare $(FVT_FLAGS) \
		-DCEREALS_LINUX -DCEREALS_NO_DEBUG -DUSE_TYPE2_LINEARS \
		-DFVIT_REUSE_ATTN_OPERANDS -DCEREALS_IMEM_WORDS=8192 \
		-I. -I$(ENCODER_DIR) $(ENCODER_SOURCES) -o $@
