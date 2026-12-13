#!/usr/bin/env bash
# Run a test command in an isolated temp dir (FOLO_TEST_TMP/TMPDIR/TMP/TEMP) and fail if any folo-* entries remain.
# Usage: [TEST_TMP=...] bash tools/test-tmp.sh <cmd...>
set -uo pipefail
parent="${TEST_TMP:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}}"
parent="${parent//\\//}"
mkdir -p "$parent" && parent="$(cd "$parent" && pwd)" && dir="$(mktemp -d "$parent/test-tmp.XXXXXX")" || exit 1
native="$dir"
command -v cygpath >/dev/null && native="$(cygpath -w "$dir")"
FOLO_TEST_TMP="$native" TMPDIR="$native" TMP="$native" TEMP="$native" "$@"
rc=$?
shopt -s nullglob dotglob
left=("$dir"/folo-*)
if [ "${#left[@]}" -gt 0 ]; then
  echo "::error::the test run left ${#left[@]} folo-* entries in $dir; tests must remove what they create (folo_test_support::TestDir, docs/CI.md):"
  for p in "${left[@]}"; do echo "  ${p##*/}"; done
  [ "$rc" -eq 0 ] && rc=1
  exit "$rc"
fi
other=("$dir"/*)
if [ "${#other[@]}" -gt 0 ]; then
  echo "note: ${#other[@]} other entries in $dir (not FOLO's):"
  for p in "${other[@]:0:20}"; do echo "  ${p##*/}"; done
fi
echo "test temp dir $dir: no folo-* leftovers"
rm -rf "$dir"
exit "$rc"
