# The fViT reference (tinystt_reference.hpp) and its check against the archive's test vectors.
#   make          build/fvit/reference_check (x86, plain C++, -O2)
#   make check    fetch the archive if needed (fetch_archive.sh), then reproduce every tv.* stage of the 16 crops at
#                 1, 3 and 6 passes: build/fvit/reference_check.log
ROOT := $(abspath ../../..)
OUT := $(ROOT)/build/fvit
CXX ?= g++

.PHONY: all check clean
all: $(OUT)/reference_check
$(OUT)/reference_check: check.cpp tinystt_reference.hpp Makefile
	mkdir -p $(OUT)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror check.cpp -o $@
check: $(OUT)/reference_check
	./fetch_archive.sh >/dev/null
	$(OUT)/reference_check $(OUT)/tinystt_v4_layoutA.bin | tee $(OUT)/reference_check.log
clean:
	rm -f $(OUT)/reference_check $(OUT)/reference_check.log
