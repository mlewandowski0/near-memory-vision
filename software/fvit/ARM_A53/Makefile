# fViT tinySTT v4 layout A on the Arm Cortex-A53 (binary a53-fvit, app fvit-stt). Rules: ../../common/a53_harness/a53.mk.
#   make         build/software_a53/$(uname -m)/a53-fvit and build/software_a53/aarch64-static/a53-fvit
#   make check   6 and 3 passes at 1 and 4 threads (x86, portable path), then 6 passes under qemu-aarch64 (NEON path)
NAME := a53-fvit
SOURCES := app.cpp
HEADERS := fvit_tinystt.hpp ../reference/tinystt_reference.hpp
CHECKS := fvit-stt:build/baselines-v1/bundles/fvit-stt-p6 fvit-stt:build/baselines-v1/bundles/fvit-stt-p3
include ../../common/a53_harness/a53.mk
