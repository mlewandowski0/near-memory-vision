# GBP-DFF on the Arm Cortex-A53 (binary a53-gbp_dff, apps gbp-dff-opt, gbp-dff-opt-recip and gbp-dff-opt-neon).
# Rules: ../../common/a53_harness/a53.mk.
#   make         build/software_a53/$(uname -m)/a53-gbp_dff and build/software_a53/aarch64-static/a53-gbp_dff
#   make check   the three apps on 120 and 96 at 1 and 4 threads (x86), then the three on 120 and gbp-dff-opt-neon on
#                96 under qemu-aarch64
NAME := a53-gbp_dff
SOURCES := app.cpp
HEADERS := gbp_dff_opt.hpp ../../../examples/baselines/gbp_dff.hpp
CHECKS := gbp-dff-opt:build/baselines-v1/bundles/gbp-dff-120 gbp-dff-opt:build/baselines-v1/bundles/gbp-dff-96 gbp-dff-opt-recip:build/baselines-v1/bundles/gbp-dff-120 gbp-dff-opt-recip:build/baselines-v1/bundles/gbp-dff-96 \
	gbp-dff-opt-neon:build/baselines-v1/bundles/gbp-dff-120 gbp-dff-opt-neon:build/baselines-v1/bundles/gbp-dff-96
QEMU_CHECKS ?= gbp-dff-opt:build/baselines-v1/bundles/gbp-dff-120 gbp-dff-opt-recip:build/baselines-v1/bundles/gbp-dff-120 \
	gbp-dff-opt-neon:build/baselines-v1/bundles/gbp-dff-120 gbp-dff-opt-neon:build/baselines-v1/bundles/gbp-dff-96
include ../../common/a53_harness/a53.mk
