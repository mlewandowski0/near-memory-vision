# The PixelRNN reference: `make check` re-derives the bundles' expected outputs from reference.py (NumPy only) and
# compares them byte for byte (check.py). Regenerating the bundles needs the pinned upstream checkout (README.md).
#   BUNDLE  the diagnostic bundle (export.py): expected.i8, every frame's 23 maps
#   EVAL    the TULIPS1 evaluation bundle: expected_final.i8 in ROOT/build/pixelrnn-evaluation, written there by
#           `python software/pixelrnn/reference/evaluate.py prepare` (its default --out) or a link to an existing copy;
#           skipped with a note if absent. Override with `make check EVAL=<dir>`.
ROOT := $(abspath ../../..)
PY := $(firstword $(wildcard $(ROOT)/.venv/bin/python) python3)
BUNDLE ?= $(ROOT)/build/pixelrnn-packed
EVAL ?= $(ROOT)/build/pixelrnn-evaluation
.PHONY: all check
all: check
check:
	@if [ -f $(EVAL)/expected_final.i8 ]; then $(PY) check.py $(BUNDLE) $(EVAL); \
	else echo "note: evaluation bundle $(EVAL) absent"; $(PY) check.py $(BUNDLE); fi
