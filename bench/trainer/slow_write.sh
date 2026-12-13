#!/usr/bin/env bash
# Slow-disk A/B of checkpoint writer (modes: sync, async, none; 4 row-10 epochs) using a binary built with slow_write.patch.
# Usage: BIN=D:/folo-build/folo-slow-write.exe [ROUNDS=3] [DELAY_MS=1000] [OUT=runs-bench/slow-write] bench/trainer/slow_write.sh
SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)" || exit 1
source "$SCRIPT_DIR/_common.sh" || exit 1
BIN=${BIN:?path of a folo.exe built with bench/trainer/slow_write.patch}
OUT=${OUT:-runs-bench/slow-write}
DELAY=${DELAY_MS:-1000}
mkdir -p -- "$OUT"
one() { # mode round
  local name="$1-$2" delay="" sync="" t0 t1 code
  case $1 in sync) delay=$DELAY sync=1 ;; async) delay=$DELAY ;; esac
  rm -rf -- "${OUT:?}/$name"
  t0=$(date +%s.%N)
  FOLO_TMP_WRITE_DELAY_MS=$delay FOLO_TMP_SYNC=$sync timeout 600 "$BIN" "${ROW10_TRAIN[@]}" --epochs 4 \
    --project "$OUT" --name "$name" --json --json-events epoch >"$OUT/$name.log" 2>&1
  code=$?; t1=$(date +%s.%N)
  echo "$1 round $2: wall $(awk "BEGIN{printf \"%.2f\", $t1 - $t0}") s (exit $code)"
}
for r in $(seq 1 "${ROUNDS:-3}"); do
  for m in sync async none; do one "$m" "$r"; done
done
