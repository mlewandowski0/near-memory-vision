#!/usr/bin/env bash
# Run the two C++ examples on the KV260, following docs/board_care.md (workstation side, from any directory):
#   printf '%s\n' "$PW" | examples/hello_cereals/cpp/run_board.sh
# The first line of stdin is the board's sudo password. It is used only for `sudo -S -p ""` on the board (loading
# and unloading the image, running the two programs: /dev/cereals is root-only), piped through ssh's stdin; it is
# never echoed, written to a file or put on a command line. BOARD=user@host overrides ubuntu@10.42.0.96.
#
# Steps: health check (abort on FAIL) -> stage the Cereals v1 image, driver and examples into /tmp/hello-<date>
# (RAM) -> build the driver module and `make board` on the board -> load the image -> run events and life ->
# unload the image (k26-starter-kits again) -> copy the outputs to build/hello_cereals_board/<date>/ and check
# them -> delete the workspace -> health check. On an error after staging it still unloads, copies what exists and
# deletes the workspace.
set -euo pipefail
BOARD=${BOARD:-ubuntu@10.42.0.96}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
RELEASE=$ROOT/hardware/fpga/release_cereals_v1_2026_10_25
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
W=/tmp/hello-$STAMP                                   # board workspace
OUT=$ROOT/build/hello_cereals_board/$STAMP          # workstation copy
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOARD")

IFS= read -rs PW || { echo "pass the board's sudo password on stdin (see the header)" >&2; exit 2; }
mkdir -p "$OUT"
cd "$ROOT"
on_board() { "${SSH[@]}" "$@"; }
as_root() { printf '%s\n' "$PW" | "${SSH[@]}" "sudo -S -p '' $*"; }   # $* is our own command, never the password
health() {   # the read-only health check; FAIL stops the session
  local status=0
  on_board 'bash -s' < tools/fpga/board/health_check.sh > "$OUT/health_$1.txt" || status=$?
  cat "$OUT/health_$1.txt"
  grep '^WARN' "$OUT/health_$1.txt" | sed 's/^/>>> report to the user: /' || true
  return $status
}

echo "== health check (start)"
health start || { echo "health check FAILED: nothing was staged or run"; exit 1; }
[[ $(on_board 'findmnt -no FSTYPE /tmp') == tmpfs ]] || { echo "/tmp on the board is not a RAM tmpfs: stopping"; exit 1; }

staged=0 loaded=0 copied=0
finish() {   # runs on every exit after staging: unload, copy what exists, delete the workspace, health check
  local status=$?
  set +e
  if (( loaded )); then echo "== unloading the image"; as_root bash "$W/tools/fpga/board/cereals_v1/unload.sh" "$W"; fi
  if (( staged )); then
    if (( ! copied )); then
      echo "== copying what exists from $W/out"
      on_board "cd $W/out 2>/dev/null && tar -cf - ." | tar -xf - -C "$OUT"
    fi
    echo "== deleting the board workspace $W"
    on_board "rm -rf $W && test ! -e $W" || echo "!! could not delete $W on the board: remove it by hand"
  fi
  unset PW
  echo "== health check (end)"
  health end || status=1
  echo "outputs in $OUT"
  exit $status
}
trap finish EXIT

echo "== staging into $BOARD:$W"
tools/fpga/board/cereals_v1/stage.sh "$RELEASE" "$OUT/stage.tgz" | tee "$OUT/stage.txt"
on_board "mkdir $W"
staged=1
on_board "tar -xzf - -C $W --strip-components=1" < "$OUT/stage.tgz"
tar -cf - examples/hello_cereals/cpp | on_board "tar -xf - -C $W && mkdir $W/out"
rm "$OUT/stage.tgz"

echo "== building on the board (driver module, then make board)"
on_board "set -e; bash $W/tools/fpga/board/cereals_v1/build.sh $W > $W/out/build.log 2>&1;
  make -C $W/examples/hello_cereals/cpp board >> $W/out/build.log 2>&1;
  cd $W && sha256sum *.bit.bin hardware/fpga/linux/cereals_linux.ko build/hello_cereals/events \
    build/hello_cereals/life > out/identity.txt; tail -1 out/build.log"

echo "== loading the Cereals v1 image"
loaded=1
as_root bash "$W/tools/fpga/board/cereals_v1/load.sh" "$W" | tee "$OUT/load.txt"

for example in events life; do
  echo "== running $example"
  # The redirection is the user's shell, so the log belongs to the user, not to root.
  as_root "$W/build/hello_cereals/$example > $W/out/$example.log 2>&1; echo exit \$? >> $W/out/$example.log" || true
  on_board "cat $W/out/$example.log"
done

echo "== unloading the image"
as_root bash "$W/tools/fpga/board/cereals_v1/unload.sh" "$W"
loaded=0

echo "== copying the outputs to $OUT"
on_board "cd $W/out && sha256sum * > SHA256SUMS.board && tar -cf - ." | tar -xf - -C "$OUT"
(cd "$OUT" && sha256sum -c --quiet SHA256SUMS.board) && copied=1
if grep -qx PASS "$OUT/events.log" && grep -qx PASS "$OUT/life.log"; then echo "BOARD: both examples PASS"
else echo "BOARD: FAIL (see $OUT/events.log, $OUT/life.log)"; exit 1; fi
