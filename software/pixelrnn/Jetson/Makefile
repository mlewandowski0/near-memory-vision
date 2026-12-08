# PixelRNN GPU port (pixelrnn_gpu_v2). Author of the port: Nicholas Fry (cereals-benchmarks commit 1318bf3).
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
OUT    ?= $(ROOT)/build/jetson/pixelrnn
INPUTS ?= $(ROOT)/build/jetson_inputs

.PHONY: all check
all: $(OUT)/pixelrnn_gpu_v2

$(OUT)/pixelrnn_gpu_v2: pixelrnn_gpu_v2.cu pixelrnn_kernels.cuh ../../common/jetson_harness/gpu_common.hpp Makefile
	mkdir -p $(OUT)
	$(NVCC) $(FLAGS) pixelrnn_gpu_v2.cu -o $@

# The two measured variants (README.md): Nano, then AGX Orin.
check: $(OUT)/pixelrnn_gpu_v2
	$< $(INPUTS)/pixelrnn-packed $(OUT)/check-nano verify 30 5 graph 16 batched f32x4 loop
	$< $(INPUTS)/pixelrnn-packed $(OUT)/check-orin verify 30 5 graph 8 batched f32 unrolled
