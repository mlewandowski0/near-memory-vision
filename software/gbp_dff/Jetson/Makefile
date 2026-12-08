# GBP-DFF GPU port (gbp_gpu, 96 x 96). Author of the port: Nicholas Fry (cereals-benchmarks commit 1318bf3).
#   make            build for this machine: sm_53 on a Jetson Nano, sm_87 on an AGX Orin, else the local GPU's
#                   architecture (the measured builds: CUDA 10.2 on the Nano, 12.2 on Orin)
#   make ARCH=sm_87 build for another architecture
#   make check      the port's correctness check (verify mode) with both measured variants, on the local GPU
# Inputs: software/common/jetson_harness/inputs.sh assembles build/jetson_inputs (README.md "Inputs").
NVCC   ?= /usr/local/cuda/bin/nvcc
ROOT   := $(abspath ../../..)
MODEL  := $(shell cat /proc/device-tree/model 2>/dev/null | tr -d '\0')
ARCH   ?= $(if $(findstring Nano,$(MODEL)),sm_53,$(if $(findstring Orin,$(MODEL)),sm_87,sm_$(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)))
# The measured builds' flags; the include path only locates gpu_common.hpp.
FLAGS  := -O3 -std=c++14 -arch=$(ARCH) -Xcompiler -Wall,-Wextra -I../../common/jetson_harness
OUT    ?= $(ROOT)/build/jetson/gbp_dff
INPUTS ?= $(ROOT)/build/jetson_inputs

.PHONY: all check
all: $(OUT)/gbp_gpu

$(OUT)/gbp_gpu: gbp_gpu.cu gbp_kernels.cuh ../../common/jetson_harness/gpu_common.hpp Makefile
	mkdir -p $(OUT)
	$(NVCC) $(FLAGS) gbp_gpu.cu -o $@

# The two measured variants (README.md): Nano (fused), then AGX Orin (graph).
check: $(OUT)/gbp_gpu
	$< $(INPUTS)/gbp/cases $(INPUTS)/gbp/timing $(OUT)/check-nano verify 30 5 fused
	$< $(INPUTS)/gbp/cases $(INPUTS)/gbp/timing $(OUT)/check-orin verify 30 5 graph
