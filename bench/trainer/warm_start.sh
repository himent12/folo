#!/usr/bin/env bash
# Warm-start A/B of several binaries, alternated run by run; run under the GPU lock.
# Usage: OUT=D:/... [ROUNDS=3] [AMP=--amp] bench/trainer/warm_start.sh train|predict name=path/folo.exe ...
set -u
SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)" || exit 1
source "$SCRIPT_DIR/_common.sh" || exit 1
mode=$1; shift
OUT=${OUT:?folder for caches and runs}
IMG=${IMG:-D:/folo-bench/data/images/val}
WEIGHTS=${WEIGHTS:-D:/folo-weights/folo-n-coco.folo}
mkdir -p "$OUT"
img=$(ls "$IMG" | head -1)
runs=0
one() { # name exe
  local t="$OUT/run-$1" c="$OUT/cache-$1" load t0 t1 code why dur_lbl=""
  runs=$((runs + 1))
  local log="$OUT/log-$1-$runs.txt"
  rm -rf -- "$t"
  load=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average" | tr -d '\r')
  t0=$(date +%s.%N)
  if [ "$mode" = train ]; then
    FOLO_CACHE_DIR="$c" FOLO_GPU_TRACE_COMPILE=1 timeout 600 "$2" "${ROW10_TRAIN[@]}" --epochs 1 ${AMP:-} \
      --project "$t" --name r --json --json-events epoch > "$log" 2>&1
  else
    FOLO_CACHE_DIR="$c" FOLO_GPU_TRACE_COMPILE=1 timeout 600 "$2" predict --model "$WEIGHTS" --device gpu:0 \
      --json "$IMG/$img" > "$log" 2>&1
  fi
  code=$?; t1=$(date +%s.%N)
  parse_compile_log "$log" "$([ "$mode" = train ] && echo "$t/r/metrics.jsonl")"
  why=$(run_failure_reason "$code" "$([ "$mode" = train ] && echo 1 || echo 0)" "$dur")
  [ "$mode" = train ] && dur_lbl="epoch1 ${dur}s "
  if [ -n "$why" ]; then echo "$mode ${AMP:-} $1: FAILED ($why), log $log"; return 1; fi
  echo "$mode ${AMP:-} $1: load ${load}% ${dur_lbl}wall $(wall_diff "$t0" "$t1")s | $trace${first:+ | $first}"
}
for b in "$@"; do one "${b%%=*}" "${b#*=}" > /dev/null || echo "warm-up of ${b%%=*} FAILED, see $OUT"; done
for r in $(seq 1 "${ROUNDS:-3}"); do
  for b in "$@"; do one "${b%%=*}" "${b#*=}"; done
done
