# PyrLK GPU ports: lkpyr_gpu (version 1, AGX Orin) and lkpyr_gpu_v2 (version 2, Jetson Nano).
# Author of the ports: Nicholas Fry (cereals-benchmarks commit 1318bf3).
#   make            build for this machine: sm_53 on a Jetson Nano, sm_87 on an AGX Orin, else the local GPU's
#                   architecture (the measured builds: CUDA 10.2 on the Nano, 12.2 on Orin)
#   make ARCH=sm_87 build for another architecture
#   make check      the ports' correctness checks (verify mode) for both measured variants, on the local GPU
# Inputs: software/common/jetson_harness/inputs.sh assembles build/jetson_inputs (README.md "Inputs").
NVCC   ?= /usr/local/cuda/bin/nvcc
ROOT   := $(abspath ../../..)
MODEL  := $(shell cat /proc/device-tree/model 2>/dev/null | tr -d '\0')
ARCH   ?= $(if $(findstring Nano,$(MODEL)),sm_53,$(if $(findstring Orin,$(MODEL)),sm_87,sm_$(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)))
# The measured builds' flags; the include paths only locate gpu_common.hpp and dip_corpus.hpp (the DIP corpus's
# sequence table and CRC check, byte-identical to the hardware repository's at c0e9c2fb).
FLAGS  := -O3 -std=c++14 -arch=$(ARCH) -Xcompiler -Wall,-Wextra -I../../common/jetson_harness -I$(ROOT)/examples/baselines
LINK   := -Xcompiler -fopenmp -lgomp
OUT    ?= $(ROOT)/build/jetson/pyrlk
INPUTS ?= $(ROOT)/build/jetson_inputs
# The generated DIP corpus table (13 MB of source; frames and CRCs of every sequence): built once, as measured.
DIP_DATA := $(ROOT)/hardware/fpga/host/dip_data.cpp
SHARED := lkpyr_common.cuh lkpyr_level2.cuh lkpyr_level1.cuh lkpyr_fine_solve.cuh lkpyr_checks.hpp \
          ../../common/jetson_harness/gpu_common.hpp Makefile

.PHONY: all check
all: $(OUT)/lkpyr_gpu $(OUT)/lkpyr_gpu_v2

$(OUT)/dip_data.o: $(DIP_DATA)
	mkdir -p $(OUT)
	g++ -O1 -std=c++14 -c $< -o $@

# The CPU reference (the A53 baseline, cpu_lkpyr.hpp), C++17 with OpenMP.
$(OUT)/lkpyr_ref.o: lkpyr_ref.cpp cpu_lkpyr.hpp
	mkdir -p $(OUT)
	g++ -O3 -std=c++17 -fopenmp -c $< -o $@

$(OUT)/lkpyr_gpu: lkpyr_gpu.cu $(SHARED) $(OUT)/dip_data.o $(OUT)/lkpyr_ref.o
	$(NVCC) $(FLAGS) lkpyr_gpu.cu $(OUT)/dip_data.o $(OUT)/lkpyr_ref.o $(LINK) -o $@

$(OUT)/lkpyr_gpu_v2: lkpyr_gpu_v2.cu $(SHARED) $(OUT)/dip_data.o $(OUT)/lkpyr_ref.o
	$(NVCC) $(FLAGS) lkpyr_gpu_v2.cu $(OUT)/dip_data.o $(OUT)/lkpyr_ref.o $(LINK) -o $@

# The two measured variants (README.md): Nano (version 2), then AGX Orin (version 1).
check: all
	$(OUT)/lkpyr_gpu_v2 $(INPUTS)/dip_frames.bin $(OUT)/check-nano verify 30 5 graph small fused
	$(OUT)/lkpyr_gpu $(INPUTS)/dip_frames.bin $(OUT)/check-orin verify 30 5 graph
