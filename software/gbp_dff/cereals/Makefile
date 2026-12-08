# GBP-DFF S11 on the 60 x 60 Cereals v1 array (PPA=10, N = 120, the measured size); PPA=8 builds the 48 x 48
# regression (N = 96). Every target goes through export.py and build.sh, so the flags live in one place (build.sh).
#
#   make              export CASE (the Python functional simulator in lock step with focus_fixed + gbp_fixed at every
#                     level; any difference stops it) and build that bundle's host-simulator runner
#   make check        run it: one store DMA + one list + one receive per output, 3 passes, every byte checked
#   make check-all    all 26 NYU cases at N = 120 and at N = 96 (run_cases.sh, 4 jobs; about 3 minutes per size)
#   make native       the KV260 runner for the bundle (on the board, aarch64: -mcpu=cortex-a53 and the final2 switches)
#   make rtl          the whole program and every launch's cycles on the 60 x 60 RTL (Verilator + cocotb), 2 / 2 / 1
#                     iterations, against a frozen copy of hardware/rtl (RTL_ITERS="20 40 5" for the full schedule)
#   make clean        remove $(OUT)
#
# Variables: CASE (default nyu0195, the timed case), PPA, OUT (default build/software_gbp_dff/cereals/n$(N)),
# CASES (the case files: build/gbp-dff-iob60/cases, made by ../reference/gen_cases.py), PY (the repository's .venv).
ROOT := $(abspath ../../..)
PY ?= $(firstword $(wildcard $(ROOT)/.venv/bin/python) python3)
PPA ?= 10
N := $(shell echo $$((12 * $(PPA))))
CASE ?= nyu0195
CASES ?= $(ROOT)/build/gbp-dff-iob60/cases
OUT ?= $(ROOT)/build/software_gbp_dff/cereals/n$(N)
BUNDLE := $(OUT)/$(CASE)
# The host-simulator switches of every reported check (README.md section 6). Never CEREALS_SIM_BCAST_HAZARD=1.
SIMENV := CEREALS_EFFECTIVE_SCRATCH_DEPTH=1024 CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1 \
	CEREALS_SIM_LDG_HAZARD=1 CEREALS_SIM_ISSUE_REG=1
GENERATOR := $(addprefix $(ROOT)/tools/belief_propagation/,gbp_fixed.py focus_fixed.py gbp_cereals_pipeline.py \
	gbp_cereals_fast.py focus_cereals.py export_gbp_pipeline.py)
HOSTSIM := $(ROOT)/hardware/fpga/hostsim/sim_backend.cpp
RUNTIME := $(addprefix $(ROOT)/hardware/fpga/,host/driver.h host/encoding.h linux/io_boost.hpp)
RTL ?= $(ROOT)/build/gbp-dff-iob60/rtl_head/hardware/rtl
RTL_ITERS ?= 2 2 1

.PHONY: all check check-all native rtl clean
all: $(BUNDLE)/gbp_iob60_sim

$(BUNDLE)/manifest.json: export.py list_model.py $(GENERATOR) $(CASES)/n$(N)/$(CASE).npz
	$(PY) export.py --ppa $(PPA) --case $(CASES)/n$(N)/$(CASE).npz --out $(BUNDLE)

$(BUNDLE)/gbp_iob60_sim: $(BUNDLE)/manifest.json gbp_iob60_runner.cpp build.sh $(HOSTSIM) $(RUNTIME)
	./build.sh $(BUNDLE) sim $(PPA)

check: $(BUNDLE)/gbp_iob60_sim
	$(SIMENV) $(BUNDLE)/gbp_iob60_sim $(BUNDLE) 3

check-all:
	PY=$(PY) ./run_cases.sh $(CASES)/n120 $(ROOT)/build/software_gbp_dff/cereals/n120 10
	PY=$(PY) ./run_cases.sh $(CASES)/n96 $(ROOT)/build/software_gbp_dff/cereals/n96 8

native: $(BUNDLE)/manifest.json
	./build.sh $(BUNDLE) native $(PPA)

$(RTL):
	mkdir -p $(ROOT)/build/gbp-dff-iob60/rtl_head
	git -C $(ROOT) archive HEAD hardware/rtl | tar -x -C $(ROOT)/build/gbp-dff-iob60/rtl_head

rtl: | $(RTL)
	$(PY) rtl_replay.py $(RTL) $(CASES)/n$(N)/$(CASE).npz --ppa $(PPA) --iters $(RTL_ITERS)

clean:
	rm -rf $(OUT)
