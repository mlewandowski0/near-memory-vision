# PyrLK (lkpyr) on the Arm Cortex-A53 (binary a53-pyrlk, app pyrlk). Rules: ../../common/a53_harness/a53.mk.
#   make         build/software_a53/$(uname -m)/a53-pyrlk and build/software_a53/aarch64-static/a53-pyrlk
#   make check   180 and 144 at 1 and 4 threads (x86), then 180 under qemu-aarch64
NAME := a53-pyrlk
SOURCES := app.cpp
HEADERS := pyrlk.hpp
CHECKS := pyrlk:build/baselines-v1/bundles/pyrlk-180 pyrlk:build/baselines-v1/bundles/pyrlk-144
include ../../common/a53_harness/a53.mk
