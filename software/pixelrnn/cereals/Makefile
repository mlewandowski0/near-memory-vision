# PixelRNN M1 on the Cereals v1 array: builds and the host-simulator check (README.md, section 8).
# The compiler flags live in build.sh (the board sessions called it directly); this Makefile only calls it.
#
#   make            OUT/pixelrnn-m1-sim-ppa10 (host simulator of the iob60 / cereals-v1 image) and
#                   OUT/pixelrnn-m1-ppa10 (the KV260 build with the final2 transport switches; on the workstation it
#                   only proves that the board source compiles: run it on the board, see README.md)
#   make check      the host simulator, strict: the bundle step by step and through the timed path, 1,000 random
#                   sequences (seed 20261024) and the 106 TULIPS1 evaluation sequences against the C++ reference, one
#                   timing window of one output; passes on "PIXELRNN M1 PASS" (exit status 0). About 90 s.
#   make cycles     the RTL-calibrated timing.py model of the programs that check emitted (needs the repository .venv)
#   make PPA=8 ...  the same at 48 x 48 (a host-simulator regression only, README.md section 7.2)
#
# OUT = build/software_pixelrnn/cereals. Bundles (software/common/data/README.md has their SHA-256):
#   BUNDLE  the diagnostic bundle, every frame's intermediate maps (../reference/export.py)
#   EVAL    the TULIPS1 evaluation bundle, final outputs: ROOT/build/pixelrnn-evaluation, written there by
#           `python software/pixelrnn/reference/evaluate.py prepare` (its default --out; needs the upstream checkout
#           and the TULIPS1 archive) or a link to an existing copy (e.g. the main repository's build/); skipped with a
#           note if absent. Override with `make check EVAL=<dir>`.
ROOT := $(abspath ../../..)
OUT := $(ROOT)/build/software_pixelrnn/cereals
PPA ?= 10
BUNDLE ?= $(ROOT)/build/pixelrnn-packed
EVAL ?= $(ROOT)/build/pixelrnn-evaluation
PY := $(firstword $(wildcard $(ROOT)/.venv/bin/python) python3)
SIM := $(OUT)/pixelrnn-m1-sim-ppa$(PPA)
NATIVE := $(OUT)/pixelrnn-m1-ppa$(PPA)
HS := $(ROOT)/hardware/fpga/hostsim
DRIVER := $(ROOT)/hardware/fpga/host
LINUX := $(ROOT)/hardware/fpga/linux
DEPS := pixelrnn_m1.cpp m1.hpp pack.hpp build.sh Makefile $(ROOT)/examples/baselines/cpu.hpp \
	$(ROOT)/examples/utilization/hardware/windows.hpp $(DRIVER)/driver.h $(DRIVER)/encoding.h $(LINUX)/io_boost.hpp
# The switches of the reported host-simulator checks: reserved encodings fatal, pipelined WEST.
SIMENV := CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1

.PHONY: all sim native check cycles clean
all: sim native
sim: $(SIM)
native: $(NATIVE)

$(SIM): $(DEPS) $(HS)/sim_backend.cpp
	bash build.sh $(OUT) sim $(PPA)
$(NATIVE): $(DEPS) $(DRIVER)/driver.cpp $(LINUX)/linux_xilinx_compat.cpp
	bash build.sh $(OUT) native $(PPA)

check: $(SIM)
	@test -f $(BUNDLE)/expected.i8 || { echo "missing bundle $(BUNDLE) (see ../reference/README.md)"; exit 1; }
	@eval=""; if [ -f $(EVAL)/expected_final.i8 ]; then eval=$(EVAL); \
		else echo "note: evaluation bundle $(EVAL) absent: random sequences only"; fi; \
	rm -rf $(OUT)/check-ppa$(PPA); \
	echo "$(SIMENV) M1_EMIT=$(OUT)/check-ppa$(PPA)/emit $(SIM) $(BUNDLE) $(OUT)/check-ppa$(PPA) 1e-9 1 1000 20261024 $$eval"; \
	$(SIMENV) M1_EMIT=$(OUT)/check-ppa$(PPA)/emit $(SIM) $(BUNDLE) $(OUT)/check-ppa$(PPA) 1e-9 1 1000 20261024 $$eval \
		> $(OUT)/check-ppa$(PPA).log 2>&1 || { tail -n 20 $(OUT)/check-ppa$(PPA).log; exit 1; }; \
	grep -E "^PixelRNN M1|^update list|^sequence 0:|^  total|^corpus:|PIXELRNN M1" $(OUT)/check-ppa$(PPA).log

cycles:
	@test -f $(OUT)/check-ppa$(PPA)/emit/programs.txt || { echo "run make check first"; exit 1; }
	PYTHONPATH=$(ROOT)/simulation $(PY) model_cycles.py $(OUT)/check-ppa$(PPA)/emit --ppa $(PPA)

clean:
	rm -rf $(OUT)
