# fViT (tinySTT v4 layout A) on Cereals v1, the 60 x 60 array: build and check. build.sh does the compiling;
# README.md "Build and run" explains every target.
#   make              build/fvit/fvit_sim_x2 (host simulator) and the KV260 binary of x2: on the board natively
#                     (build/fvit/fvit_x2, how the measured binary was built), on the workstation cross-compiled
#                     (build/fvit/fvit_x2.aarch64, with the board's GCC 11.4 in a container if no cross g++ is on PATH)
#   make check        x2 at 1, 3 and 6 passes in the strict host simulator (reserved encodings fatal, LDG and BCAST
#                     hazards modelled): crop 0 stage by stage and the 16 latents bit-exact against the archive's tv.*,
#                     then list_model.py's cycles; build/fvit/check/x2_p{1,3,6}/
#   make ablation     x2 and the 11 ablation variants, each at 1, 3 and 6 passes (run_all.sh): build/fvit/results/
#   make cross-image  the container of `make cross` (cross.Dockerfile)
ROOT := $(abspath ../../..)
OUT := $(ROOT)/build/fvit
ARCHIVE := $(OUT)/tinystt_v4_layoutA.bin
PY := $(if $(wildcard $(ROOT)/.venv/bin/python),$(ROOT)/.venv/bin/python,python3)
HOSTSIM := $(ROOT)/hardware/fpga/hostsim
DEPS := fvit_iob.cpp build.sh $(ROOT)/hardware/fpga/host/encoding.h $(ROOT)/hardware/fpga/host/driver.h \
        $(ROOT)/hardware/fpga/linux/io_boost.hpp $(ARCHIVE)
CROSS_CXX ?= aarch64-linux-gnu-g++
XC_IMAGE ?= fvit-xc-a64:22.04
ifeq ($(shell uname -m),aarch64)
BOARD_BIN := $(OUT)/fvit_x2
else
BOARD_BIN := $(OUT)/fvit_x2.aarch64
endif

.PHONY: all sim board check ablation cross-image clean
all: sim board
sim: $(OUT)/fvit_sim_x2
board: $(BOARD_BIN)

$(ARCHIVE):
	../reference/fetch_archive.sh

$(OUT)/fvit_sim_x2: $(DEPS) $(HOSTSIM)/sim_backend.cpp
	./build.sh x2 sim

$(OUT)/fvit_x2: $(DEPS) $(ROOT)/hardware/fpga/linux/linux_xilinx_compat.cpp
	./build.sh x2 native

$(OUT)/fvit_x2.aarch64: $(DEPS) $(ROOT)/hardware/fpga/linux/linux_xilinx_compat.cpp
	@if command -v $(CROSS_CXX) >/dev/null; then CROSS_CXX=$(CROSS_CXX) ./build.sh x2 cross; \
	elif docker image inspect $(XC_IMAGE) >/dev/null 2>&1; then \
	  docker run --rm -u $$(id -u):$$(id -g) -v $(ROOT):$(ROOT) -w $(ROOT) $(XC_IMAGE) software/fvit/cereals/build.sh x2 cross; \
	else echo "no $(CROSS_CXX) and no container $(XC_IMAGE) (make cross-image): KV260 binary not built"; exit 1; fi
	cd $(OUT) && sha256sum fvit_x2.aarch64 > fvit_x2.aarch64.sha256 && cat fvit_x2.aarch64.sha256

cross-image:
	docker build -t $(XC_IMAGE) -f cross.Dockerfile .

check: $(OUT)/fvit_sim_x2
	@set -e; for p in 1 3 6; do d=$(OUT)/check/x2_p$$p; mkdir -p $$d; \
	  CEREALS_SIM_STRICT=1 CEREALS_SIM_LDG_HAZARD=1 CEREALS_SIM_BCAST_HAZARD=1 $(OUT)/fvit_sim_x2 $(ARCHIVE) $$p $$d > $$d/log.txt 2>&1 || true; \
	  cd $(ROOT) && PYTHONPATH=simulation $(PY) software/fvit/cereals/list_model.py $$d --json $$d/model.json > $$d/model.txt; cd - >/dev/null; \
	  n=$$(grep -Ec ' 0 / +[0-9]+ mismatches' $$d/log.txt); \
	  printf "x2, %d passes: %s, %d checks with 0 mismatches, list makespan %s ms (model)\n" $$p "$$(tail -1 $$d/log.txt)" $$n \
	    "$$($(PY) -c "import json,sys; print('%.3f' % json.load(open(sys.argv[1]))['makespan_ms'])" $$d/model.json)"; \
	  grep -qx 'FVIT IOB PASS' $$d/log.txt || { echo "FAILED: $$d/log.txt"; exit 1; }; done

ablation:
	./run_all.sh

clean:
	rm -rf $(OUT)/fvit_sim_x2 $(OUT)/fvit_x2 $(OUT)/fvit_x2.aarch64 $(OUT)/fvit_x2.aarch64.sha256 $(OUT)/check
