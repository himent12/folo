#!/usr/bin/env bash
# Retry a command on tool crashes (SIGILL/TRAP/BUS/SEGV, 0xc0000005/1d/409, V8 fatal) unless any test/type/compile/QA failure occurred.
# Usage: ATTEMPTS=2 bash tools/ci-retry.sh <cmd...>   (tested by tools/ci-retry-test.sh)
set -uo pipefail
attempts="${ATTEMPTS:-1}"
log="$(mktemp "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/ci-retry.XXXXXX")" || exit 1
trap 'rm -f "$log" "$log.txt"' EXIT
crash="process didn't exit successfully: .*\(exit code: 0xc000(0005|001d|0409)\b|^npm (ERR!|error) signal SIG(ILL|TRAP|BUS|SEGV)\$|^# Fatal error in "
failed='^ *(Test Files|Tests|Errors) +[0-9]+ (failed|errors?)\b|^ *FAIL +[^ ]|error TS[0-9]+:|^test result: FAILED|^failures:$|^error\[E[0-9]+\]|^error: aborting due to|due to [0-9]+ previous error|^[0-9]+ problem\(s\):|^[0-9]+ state\(s\) not shot:'
crashed() {
  sed -E 's/\x1b\[[0-9;?]*[A-Za-z]//g; s/\r$//' "$log" >"$log.txt"
  grep -qE "$failed" "$log.txt" && return 1
  case "$1" in 132 | 133 | 135 | 139) return 0 ;; esac
  grep -qE "$crash" "$log.txt"
}
for i in $(seq 1 "$attempts"); do
  "$@" 2>&1 | tee "$log"; rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] && exit 0
  if [ "$i" -lt "$attempts" ] && crashed "$rc"; then
    echo "::warning::'$*' crashed (attempt $i, exit $rc); retrying once on the unstable self-hosted host (docs/CI.md)"
    continue
  fi
  exit "$rc"
done
exit "$rc"
