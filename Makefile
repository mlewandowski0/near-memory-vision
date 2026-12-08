# Cereals: common development tasks.
#
#   make test-sim     simulator tests (NumPy, fast)
#   make test-docs    documentation checks
#   make docs         build the site under build/docs-site
#   make hygiene      reject generated products tracked by Git
#   make ci           what GitHub Actions runs
#   make test-one T=tests/sim/test_Y.py::test_bar
#   make clean
#
# Extra pytest arguments: PYTEST_ARGS="-s --log-cli-level=DEBUG"
#
# The RTL and the FPGA implementation are not part of this release yet, so there are no RTL targets.

PY        ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PYTEST    ?= $(PY) -m pytest
REPORTS   := tests/reports
PYTEST_HTML_OPTS := --html=$(REPORTS)/pytest_report.html --self-contained-html
PYTEST_CAPTURE_OPTS := -rA

T           ?=
PYTEST_ARGS ?=

export PYTHONPATH := $(CURDIR)/simulation:$(CURDIR):$(PYTHONPATH)

.PHONY: help hygiene docs docs-pdf test-docs test test-sim test-sim-report test-one report ci clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | sed -E 's/:.*##/\t/'

hygiene: ## Reject generated products and local state tracked by Git
	$(PY) tools/repository_hygiene.py

docs: ## Build the documentation site under build/docs-site
	$(PY) -m mkdocs build --strict

docs-pdf: ## Build HTML plus PDF (requires WeasyPrint native libraries)
	$(PY) -m mkdocs build --strict -f mkdocs-pdf.yml

$(REPORTS):
	@mkdir -p $(REPORTS)


test-sim: ## Run the simulator tests
	$(PYTEST) tests/sim -v $(PYTEST_CAPTURE_OPTS) $(PYTEST_ARGS)

test-docs: ## Check the documentation
	$(PYTEST) tests/docs -v $(PYTEST_CAPTURE_OPTS) $(PYTEST_ARGS)

test-sim-report: | $(REPORTS) ## Simulator tests with an HTML report
	$(PYTEST) tests/sim -v $(PYTEST_HTML_OPTS) $(PYTEST_CAPTURE_OPTS) $(PYTEST_ARGS)

test report: | $(REPORTS) ## All tests, one HTML report at $(REPORTS)/pytest_report.html
	$(PYTEST) tests -v $(PYTEST_HTML_OPTS) $(PYTEST_CAPTURE_OPTS) $(PYTEST_ARGS)
	@echo "report: $(REPORTS)/pytest_report.html"

test-one: ## Run one test. Usage: make test-one T=tests/sim/test_Y.py::test_bar
	@if [ -z "$(T)" ]; then echo "error: T= is required, e.g. make test-one T=tests/sim/test_algorithm_framework.py"; exit 2; fi
	$(PYTEST) "$(T)" -v $(PYTEST_CAPTURE_OPTS) $(PYTEST_ARGS)

ci: hygiene test-docs test-sim-report ## What GitHub Actions runs

clean: ## Remove caches and __pycache__
	bash tools/maintenance/clean.sh
