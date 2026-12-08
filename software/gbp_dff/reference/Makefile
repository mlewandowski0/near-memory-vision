# GBP-DFF reference checks (the reference modules live in tools/belief_propagation/; README.md says why).
#   make check   the 52 case files and selection.json against cases.sha256, then the reference's own tests:
#                tests/sim/test_focus_fixed.py (focus_fixed) and tests/sim/test_gbp_cpu.py (gbp_cpu.cpp against
#                gbp_fixed, every state of the three levels)
#   make cases   regenerate the cases into $(CASES_OUT) with gen_cases.py (needs h5py, scipy and the NYU files:
#                NYU_PY, CEREALS_NYUV2)
ROOT := $(abspath ../../..)
PY ?= $(firstword $(wildcard $(ROOT)/.venv/bin/python) python3)
CASES ?= $(ROOT)/build/gbp-dff-iob60/cases
CASES_OUT ?= $(ROOT)/build/software_gbp_dff/reference/cases
NYU_PY ?= python3

.PHONY: all check cases
all: check
check:
	cd $(CASES) && sha256sum --quiet -c $(CURDIR)/cases.sha256 && echo "cases: 53 files match cases.sha256"
	cd $(ROOT) && $(PY) -m pytest -q tests/sim/test_focus_fixed.py tests/sim/test_gbp_cpu.py
cases:
	$(NYU_PY) gen_cases.py $(CASES_OUT) 120 96
