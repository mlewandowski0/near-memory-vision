# DIP S10 on the Arm Cortex-A53 (binary a53-dip, app dip-s10). Rules: ../../common/a53_harness/a53.mk.
#   make         build/software_a53/$(uname -m)/a53-dip and build/software_a53/aarch64-static/a53-dip
#   make check   every bundle at 1 and 4 threads (x86), then the 240 drone clip under qemu-aarch64
NAME := a53-dip
SOURCES := app.cpp
HEADERS := dip_s10.hpp
CHECKS := dip-s10:build/baselines-v1/bundles/dip-s10-240-drone dip-s10:build/baselines-v1/bundles/dip-s10-240-synth dip-s10:build/baselines-v1/bundles/dip-s10-144-drone dip-s10:build/baselines-v1/bundles/dip-s10-144-synth
include ../../common/a53_harness/a53.mk
