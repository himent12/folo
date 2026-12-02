#!/usr/bin/env bash
# First-epoch A/B on the row-10 set: main ($BASE), $NEW with cold/warm pipeline cache; run under the GPU lock.
# Usage: BASE=... NEW=... [ROUNDS=3] bench/trainer/first_epoch.sh "" | "--amp"
SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)" || exit 1
source "$SCRIPT_DIR/_common.sh" || exit 1
BASE=${BASE:?path of the main folo.exe}
NEW=${NEW:?path of the new folo.exe}
C=${CACHE:-runs-bench/pipeline-cache}
T=${OUT:-runs-bench/first-epoch}
amp=$1
one() { # name bin
  rm -rf -- "$T"
  local out t0 t1
  t0=$(date +%s.%N)
  out=$(FOLO_CACHE_DIR="$C" FOLO_GPU_TRACE_COMPILE=1 timeout 300 "$2" "${ROW10_TRAIN[@]}" --epochs 1 $amp \
    --project "$T" --name r --json --json-events epoch 2>&1)
  t1=$(date +%s.%N)
  parse_compile_text "$out" "$T/r/metrics.jsonl"
  echo "amp=[$amp] $1: epoch1 ${dur}s wall $(wall_diff "$t0" "$t1")s $trace${first:+; $first}"
}
rm -rf -- "$C"
one new-warmup "$NEW"
for r in $(seq 1 ${ROUNDS:-3}); do
  one base "$BASE"
  rm -rf -- "$C"; one new-cold "$NEW"
  one new-warm "$NEW"
done
