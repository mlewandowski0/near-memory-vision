#!/usr/bin/env bash
# Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/scripts/clocks.sh).
# Copied unchanged as the record of how the published Jetson numbers were taken; only this note was added.
# Paths are those of the board folder ~/cereals-baselines-20261021, staged by cereals-benchmarks'
# jetson/stage.sh (software/common/jetson_harness/README.md).
#
# Fix or restore Jetson clocks around a measurement. Settings are saved per power mode, because a
# jetson_clocks save file also holds the mode's frequency limits. Without FILE, the first `fix` saves
# the board's own settings and later calls keep that file.
set -euo pipefail
SAVED=${2:-$HOME/cereals-gpu-20261021/l4t_dfs_before.conf}
case ${1:-} in
  fix)     [[ -f $SAVED ]] || sudo -n jetson_clocks --store "$SAVED"; sudo -n jetson_clocks; sleep 2 ;;
  restore) sudo -n jetson_clocks --restore "$SAVED" ;;
  *)       echo "usage: clocks.sh fix|restore [FILE]" >&2; exit 2 ;;
esac
