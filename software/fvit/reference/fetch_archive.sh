#!/usr/bin/env bash
# The data step of fViT: put the tinySTT v4 layout A model archive (weights, exponents and every tv.* test vector;
# README.md "The archive") at build/fvit/tinystt_v4_layoutA.bin and check its SHA-256. Every fViT implementation reads
# it from there: the Cereals program (../cereals/build.sh calls this script), the A53 bundles
# (software/common/a53_harness/cereals_v1.py) and the reference check (make check here).
#
# The archive (22,039,604 B) is not in this repository. It is tracked in N. Fry's cereals-benchmarks at
# cereals/workloads/fvit/build/tinystt_v4_layoutA.bin; commit 1318bf3 is the one the reported runs used. Source, in
# order: $FVIT_ARCHIVE_SRC (a file); else that path at commit 1318bf3 of the cereals-benchmarks clone $LLB
# (default: ../cereals-benchmarks next to this repository), read with `git show`, so its working tree does not matter.
#   software/fvit/reference/fetch_archive.sh            prints the path; does nothing if the file is there and correct
set -euo pipefail
cd "$(dirname "$0")/../../.."
arc=build/fvit/tinystt_v4_layoutA.bin
want=60d26b1b2aa24a8494882f83841723b398ba4116f9bdd59198e949ab772b5930
if [[ ! -f $arc ]]; then
  mkdir -p "$(dirname "$arc")"
  if [[ -n ${FVIT_ARCHIVE_SRC:-} ]]; then
    cp "$FVIT_ARCHIVE_SRC" "$arc.tmp"
  else
    git -C "${LLB:-../cereals-benchmarks}" show 1318bf3:cereals/workloads/fvit/build/tinystt_v4_layoutA.bin > "$arc.tmp"
  fi
  mv "$arc.tmp" "$arc"
fi
echo "$want  $arc" | sha256sum -c --quiet - || { echo "ERROR: $arc does not have SHA-256 $want" >&2; exit 1; }
echo "$arc"
