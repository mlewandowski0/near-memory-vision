# Shared build rules of the Arm Cortex-A53 baselines. Included by software/<workload>/ARM_A53/Makefile, which sets
#   NAME      the binary's name (a53-<workload>)
#   SOURCES   the workload's .cpp files (app.cpp: the registered harness apps)
#   HEADERS   everything they include (for rebuilds)
#   CHECKS    the `make check` runs: one "APP:BUNDLE" per run (bundle relative to the repository root)
# and builds two binaries from main.cpp + harness.cpp + SOURCES:
#   build/software_a53/$(uname -m)/NAME       native, the host compiler (on the KV260 itself: -mcpu=cortex-a53)
#   build/software_a53/aarch64-static/NAME    the KV260 binary: AMD Vitis 2025.2 AArch64 Linux GCC 13.4,
#                                             -mcpu=cortex-a53, fully static (+ NAME.sha256)
# Flags as for every reported A53 number since 24 October 2026: -O3 -std=c++17 -fopenmp, no fast-math.
#
#   make            both binaries          make native / make cross    one of them
#   make check      every CHECKS run at 1 and 4 threads on the native binary, then (if the Vitis qemu-aarch64 is
#                   present) the static aarch64 binary under qemu-user on QEMU_CHECKS (default: the first CHECKS run)
#   make cross-toolchain   fetch libgomp.a / omp.h for the static link (see below)

HARNESS := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(HARNESS)/../../..)
OUT := $(ROOT)/build/software_a53
HOST := $(shell uname -m)

# Include roots: the harness, this folder, software/ (dip/reference/reference.hpp: DIP's C++ reference and the
# SHA-256) and examples/ (baselines/: the superseded baselines that PixelRNN and GBP-DFF use as an independent
# lock-step check).
INCLUDES := -I$(HARNESS) -I. -I$(ROOT)/software -I$(ROOT)/examples
HARNESS_SOURCES := $(HARNESS)/main.cpp $(HARNESS)/harness.cpp
HARNESS_HEADERS := $(HARNESS)/harness.hpp $(ROOT)/software/dip/reference/reference.hpp $(HARNESS)/a53.mk Makefile

CXX ?= g++
FLAGS := -O3 -std=c++17 -fopenmp -Wall -Wextra -Werror -Wno-comment
ifeq ($(HOST),aarch64)
FLAGS += -mcpu=cortex-a53
endif

# ---- Cross build for the KV260 (workstation) ----
# The Vitis sysroot has no libgomp, so libgomp.a and omp.h come from Ubuntu 24.04's libgcc-13-dev 13.3.0 arm64
# package (SHA-256 checked against the Ubuntu Packages index). The binary is fully static, so it does not depend on
# the board's glibc / libgomp.
# VITIS_GXX and QEMU_AARCH64 default to an AMD Vitis 2025.2 install under /opt/AMDTools; on any other
# machine give them on the command line, e.g.
#   make -C software/<workload>/ARM_A53 VITIS_GXX=<Vitis>/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++ \
#        QEMU_AARCH64=<Vitis>/data/emulation/qemu/comp/qemu/sysroots/x86_64-petalinux-linux/usr/bin/qemu-aarch64
# VITIS_GXX: an AArch64 Linux g++ (the reported binaries: Vitis 2025.2's GCC 13.4; another aarch64-linux-gnu-g++
# builds, but not the measured compiler). QEMU_AARCH64: any qemu-aarch64 user-mode emulator (only `make check-qemu`
# uses it, and skips with a message if it is absent). `make native` / `make check-native` need neither.
VITIS_GXX ?= /opt/AMDTools/2025.2/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++
QEMU_AARCH64 ?= /opt/AMDTools/2025.2/data/emulation/qemu/comp/qemu/sysroots/x86_64-petalinux-linux/usr/bin/qemu-aarch64
XTOOL ?= $(ROOT)/build/software_a53/toolchain
GOMP_DEB := libgcc-13-dev_13.3.0-6ubuntu2~24.04.1_arm64.deb
GOMP_SHA256 := 609a9410d9a1f25a1cb7847de92ee9f438336a0a3a82d282c3686f52ddd61526
GOMP := $(XTOOL)/libgcc-13-dev-arm64/root/usr/lib/gcc/aarch64-linux-gnu/13
XFLAGS := -O3 -std=c++17 -fopenmp -mcpu=cortex-a53 -Wall -Wextra -Werror -Wno-comment -isystem $(GOMP)/include
XLINK := -static -B$(XTOOL)/spec -L$(GOMP)

NATIVE_BIN := $(OUT)/$(HOST)/$(NAME)
CROSS_BIN := $(OUT)/aarch64-static/$(NAME)
ALL_SOURCES := $(HARNESS_SOURCES) $(SOURCES)
ALL_HEADERS := $(HARNESS_HEADERS) $(HEADERS)

.PHONY: all native cross cross-toolchain check check-native check-qemu clean
all: native cross
native: $(NATIVE_BIN)
cross: $(CROSS_BIN)

$(NATIVE_BIN): $(ALL_SOURCES) $(ALL_HEADERS)
	mkdir -p $(dir $@)
	$(CXX) $(FLAGS) $(INCLUDES) $(ALL_SOURCES) -o $@

$(CROSS_BIN): $(ALL_SOURCES) $(ALL_HEADERS) $(GOMP)/libgomp.a
	mkdir -p $(dir $@)
	$(VITIS_GXX) $(XFLAGS) $(INCLUDES) $(ALL_SOURCES) $(XLINK) -o $@
	cd $(dir $@) && sha256sum $(NAME) > $(NAME).sha256

cross-toolchain: $(GOMP)/libgomp.a
$(GOMP)/libgomp.a:
	mkdir -p $(XTOOL)/libgcc-13-dev-arm64 $(XTOOL)/spec
	cd $(XTOOL)/libgcc-13-dev-arm64 && (test -f $(GOMP_DEB) || curl -sfO http://ports.ubuntu.com/ubuntu-ports/pool/main/g/gcc-13/$(GOMP_DEB)) && \
		echo "$(GOMP_SHA256)  $(GOMP_DEB)" | sha256sum -c - && dpkg-deb -x $(GOMP_DEB) root
	printf '*link_gomp: -lgomp -lpthread\n' > $(XTOOL)/spec/libgomp.spec

# ---- Correctness on the workstation (`make check`) ----
CHECK_OUT := $(OUT)/check/$(NAME)
QEMU_CHECKS ?= $(firstword $(CHECKS))
check: check-native check-qemu
check-native: $(NATIVE_BIN)
	@set -e; for t in 1 4; do for c in $(CHECKS); do app=$${c%%:*}; b=$${c#*:}; \
		echo "== $(HOST) $$app $$b $${t}t"; \
		OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE $(NATIVE_BIN) $$app $(ROOT)/$$b $(CHECK_OUT)/$(HOST)/$$app-$$(basename $$b)-$${t}t $$t verify; \
	done; done
check-qemu: $(CROSS_BIN)
	@set -e; if [ ! -x "$(QEMU_AARCH64)" ]; then echo "qemu-aarch64 not found ($(QEMU_AARCH64)): aarch64 check skipped"; exit 0; fi; \
	for t in 1 4; do for c in $(QEMU_CHECKS); do app=$${c%%:*}; b=$${c#*:}; \
		echo "== qemu-aarch64 $$app $$b $${t}t"; \
		OMP_DYNAMIC=FALSE $(QEMU_CHECK_ENV) $(QEMU_AARCH64) $(CROSS_BIN) $$app $(ROOT)/$$b $(CHECK_OUT)/qemu-aarch64/$$app-$$(basename $$b)-$${t}t $$t verify; \
	done; done

clean:
	rm -f $(NATIVE_BIN) $(CROSS_BIN) $(CROSS_BIN).sha256
	rm -rf $(CHECK_OUT)
