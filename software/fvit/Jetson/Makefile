# fViT GPU port (tinystt_gpu, tinySTT v4 layout A). Author of the port: Nicholas Fry (cereals-benchmarks commit 1318bf3).
#   make            build for this machine: sm_53 on a Jetson Nano, sm_87 on an AGX Orin, else the local GPU's
#                   architecture (the measured builds: CUDA 10.2 on the Nano, 12.2 on Orin)
#   make ARCH=sm_87 build for another architecture
#   make check      the port's correctness check (verify mode) with both measured variants at 6 and 3 passes, on the
#                   local GPU
# Build switch: LIN_G (outputs per thread in the linear layers), default 4 as measured; e.g. make LIN_G_FLAG=-DLIN_G=1.
# Inputs: software/common/jetson_harness/inputs.sh assembles build/jetson_inputs (README.md "Inputs").
NVCC   ?= /usr/local/cuda/bin/nvcc
ROOT   := $(abspath ../../..)
MODEL  := $(shell cat /proc/device-tree/model 2>/dev/null | tr -d '\0')
ARCH   ?= $(if $(findstring Nano,$(MODEL)),sm_53,$(if $(findstring Orin,$(MODEL)),sm_87,sm_$(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)))
# The measured builds' flags; the include path only locates gpu_common.hpp.
FLAGS  := -O3 -std=c++14 -arch=$(ARCH) -Xcompiler -Wall,-Wextra -I../../common/jetson_harness $(LIN_G_FLAG)
OUT    ?= $(ROOT)/build/jetson/fvit
INPUTS ?= $(ROOT)/build/jetson_inputs

.PHONY: all check
all: $(OUT)/tinystt_gpu

$(OUT)/tinystt_gpu: tinystt_gpu.cu tinystt_model.hpp tinystt_kernels.cuh tinystt_reference.hpp ../../common/jetson_harness/gpu_common.hpp Makefile
	mkdir -p $(OUT)
	$(NVCC) $(FLAGS) tinystt_gpu.cu -o $@

# The measured variants (README.md): Nano, then AGX Orin; fViT (6 passes), then fViT-small (3 passes).
check: $(OUT)/tinystt_gpu
	$< $(INPUTS)/tinystt_v4_layoutA.bin $(OUT)/check-nano-p6 verify 30 5 6 single-int
	$< $(INPUTS)/tinystt_v4_layoutA.bin $(OUT)/check-orin-p6 verify 30 5 6 multi-dp4a 2 256 20
	$< $(INPUTS)/tinystt_v4_layoutA.bin $(OUT)/check-nano-p3 verify 30 5 3 single-int
	$< $(INPUTS)/tinystt_v4_layoutA.bin $(OUT)/check-orin-p3 verify 30 5 3 multi-dp4a 2 256 20
