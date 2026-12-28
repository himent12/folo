#!/usr/bin/env bash
# Exercise the source-size check from a subdirectory of a disposable worktree.
set -euo pipefail
check="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/file-size.sh"
parent="$(cd "${FOLO_TEST_TMP:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}}" && pwd -P)"
dir="$(mktemp -d "$parent/folo-file-size.XXXXXXXX")"
[[ "$dir" == "$parent"/folo-file-size.???????? && -d "$dir" ]] || exit 1
trap 'cd "$parent" && rm -rf -- "$dir"' EXIT

cd "$dir"
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR
git init -q
mkdir -p sub web/framework/vendor
printf 'a\nb\nc\nd\ne\n' >web/framework/vendor/ignored.ts
printf 'a\nb\n' >unchanged.rs
printf '\n\n\n' >'sub/three blanks.py'
printf 'a\r\nb\r\nc\r\nd' >-leading-dash.sh
git -c core.autocrlf=false add -f -- .
git update-index --assume-unchanged -- unchanged.rs
printf 'c\nd\ne\n' >>unchanged.rs
printf 'a\nb\nc\nd\ne\n' >untracked.rs

expected="$(printf '%7d %s\n' 5 unchanged.rs 4 -leading-dash.sh 3 'sub/three blanks.py')"
check_limits() {
  local status=0
  bash "$check" 3 >actual 2>err || status=$?
  [[ $status == 1 ]]
  diff -u <(printf '%s\n' "$expected") actual
  grep -q '3 lines or more' err
  bash "$check" 6 >/dev/null
}

cd sub
check_limits

# A failed fast path may already have written counts. They must not leak into the retry.
mkdir bin
printf '%s\n' '#!/usr/bin/env bash' 'echo partial.rs:1000' 'exit 2' >bin/rg
chmod +x bin/rg
PATH="$PWD/bin:$PATH" check_limits
echo "source-size checks passed"
