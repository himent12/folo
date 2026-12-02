#!/usr/bin/env bash
# Cold starts of one row-10 epoch (folo-n, batch 16, 640 px), alternated per round; run under the GPU lock.
# Usage: BASE=... NEW=... OUT=D:/... [ROUNDS=3] bench/trainer/cold_start.sh "" | "--amp"
set -u
SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)" || exit 1
source "$SCRIPT_DIR/_common.sh" || exit 1
OUT=${OUT:?folder for caches and runs}
amp=$1
mkdir -p "$OUT"
runs=0
one() { # label exe cachedir
  rm -rf -- "$OUT/fe" "$OUT/nv"
  mkdir -p "$OUT/nv"
  runs=$((runs + 1))
  local log="$OUT/log-$runs.txt" t0 t1 code why
  t0=$(date +%s.%N)
  __GL_SHADER_DISK_CACHE_PATH="$OUT/nv" FOLO_CACHE_DIR="$3" FOLO_GPU_TRACE_COMPILE=1 timeout 600 "$2" \
    "${ROW10_TRAIN[@]}" --epochs 1 $amp --project "$OUT/fe" --name r --json --json-events epoch > "$log" 2>&1
  code=$?; t1=$(date +%s.%N)
  parse_compile_log "$log" "$OUT/fe/r/metrics.jsonl"
  why=$(run_failure_reason "$code" 1 "$dur")
  if [ -n "$why" ]; then echo "amp=[$amp] $1: FAILED ($why), log $log"; return 1; fi
  echo "amp=[$amp] $1: epoch1 ${dur}s wall $(wall_diff "$t0" "$t1")s | $trace${first:+ | $first} (log $log)"
}
for r in $(seq 1 "${ROUNDS:-3}"); do
  rm -rf -- "$OUT/cache-main" "$OUT/cache-new"
  one "main first-ever" "${BASE:?main folo.exe}" "$OUT/cache-main"
  one "new first-ever (no list)" "${NEW:?new folo.exe}" "$OUT/cache-new"
  rm -f "$OUT"/cache-new/gpu/*.bin
  one "new, driver + pipeline cache cold, list kept" "$NEW" "$OUT/cache-new"
done
