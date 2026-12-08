# PixelRNN on the Arm Cortex-A53 (binary a53-pixelrnn, apps pixelrnn-opt-q[-encoder], pixelrnn-opt[-encoder]).
# Rules: ../../common/a53_harness/a53.mk.
#   make         build/software_a53/$(uname -m)/a53-pixelrnn and build/software_a53/aarch64-static/a53-pixelrnn
#   make check   both forms on the diagnostic bundle at 1 and 4 threads (x86, 32 random sequences), then both under
#                qemu-aarch64 with 8 random sequences (CEREALS_PIXELRNN_RANDOM=8, as the 25 October qemu check)
NAME := a53-pixelrnn
SOURCES := app.cpp
HEADERS := pixelrnn_opt.hpp bitslice.hpp classifier.hpp ../../../examples/baselines/cpu.hpp
CHECKS := pixelrnn-opt-q:build/pixelrnn-packed pixelrnn-opt:build/pixelrnn-packed
QEMU_CHECKS ?= $(CHECKS)
QEMU_CHECK_ENV ?= CEREALS_PIXELRNN_RANDOM=8
include ../../common/a53_harness/a53.mk
