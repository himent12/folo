#!/usr/bin/env bash
# Exercise the source-size check from a subdirectory of a disposable worktree.
set -euo pipefail
check="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/file-size.sh"
parent="${FOLO_TEST_TMP:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}}"
mkdir -p -- "$parent"
parent="$(cd -- "$parent" && pwd -P)"
dir="$(mktemp -d "$parent/folo-file-size.XXXXXXXX")"
[[ "$dir" == "$parent"/folo-file-size.???????? && -d "$dir" ]] || exit 1
trap 'cd "$parent" && rm -rf -- "$dir"' EXIT

cd "$dir"
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR
git init -q
bash "$check" 0 >/dev/null
: >empty.rs
git add empty.rs
bash "$check" 1 >/dev/null
status=0
bash "$check" 0 >actual 2>err || status=$?
[[ $status == 1 && $(cat actual) == "      0 empty.rs" ]]
mkdir -p sub apps/studio/framework/vendor
printf 'a\0b\nc\nd\ne\nf\ng' >bytes.rs
printf 'a\nb\nc\nd\ne\n' >apps/studio/framework/vendor/ignored.ts
printf 'a\nb\n' >unchanged.rs
printf '\n\n\n' >'sub/three blanks.py'
printf 'a\r\nb\r\nc\r\nd' >-leading-dash.sh
git -c core.autocrlf=false add -f -- .
git update-index --assume-unchanged -- unchanged.rs
printf 'c\nd\ne\n' >>unchanged.rs
printf 'a\nb\nc\nd\ne\n' >untracked.rs

expected="$(printf '%7d %s\n' 6 bytes.rs 5 unchanged.rs 4 -leading-dash.sh 3 'sub/three blanks.py')"
check_limits() {
  local status=0
  bash "$check" 3 >actual 2>err || status=$?
  [[ $status == 1 ]]
  diff -u <(printf '%s\n' "$expected") actual
  grep -q '3 lines or more' err
  bash "$check" 7 >/dev/null
}

cd sub
check_limits
if command -v rg >/dev/null; then
  OSTYPE=cygwin check_limits
fi

# Exercise Git Bash's missing-rg path even on a machine that has rg on PATH.
mkdir minimal
for tool in bash git xargs grep awk sort diff; do
  printf '#!%s\nexec %q "$@"\n' "$(type -P bash)" "$(type -P "$tool")" >"minimal/$tool"
done
chmod +x minimal/*
POSIXLY_CORRECT=1 OSTYPE=msys PATH="$PWD/minimal" check_limits

# A failed fast path may already have written counts. They must not leak into the retry.
mkdir bin
printf '%s\n' '#!/usr/bin/env bash' ': >rg-ran' 'echo partial.rs:1000' 'exit 2' >bin/rg
chmod +x bin/rg
POSIXLY_CORRECT=1 OSTYPE=msys PATH="$PWD/bin:$PATH" check_limits
[[ -f ../rg-ran ]]
rm -- ../empty.rs
check_limits
mkdir ../empty.rs
printf 'untracked\ninside\na directory\n' >../empty.rs/nested.ts
check_limits
OSTYPE=cygwin check_limits
OSTYPE=msys PATH="$PWD/minimal" check_limits
rm -- ../empty.rs/nested.ts
rmdir ../empty.rs

# A genuine failure of both tools must not produce a successful check.
printf '%s\n' '#!/usr/bin/env bash' 'exit 2' >bin/grep
chmod +x bin/grep
if OSTYPE=msys PATH="$PWD/bin:$PATH" bash "$check" 7 >actual 2>err; then
  echo "line counter failure was swallowed" >&2
  exit 1
fi
[[ ! -s actual ]]

if [[ $OSTYPE == linux* ]]; then
  ln -s sub ../empty.rs
  check_limits
  OSTYPE=cygwin check_limits
  rm -- ../empty.rs

  # Missing subtrees are fine. Inaccessible ones must fail. Root bypasses mode checks.
  mkdir private
  printf 'a\nb\nc\nd\ne\nf\ng\n' >private/too-long.rs
  git add private/too-long.rs
  (
    trap 'chmod 700 private' EXIT
    chmod 000 private
    status=0
    bash "$check" 7 >actual 2>err || status=$?
    if (( EUID != 0 )); then
      [[ $status != 0 && ! -s actual ]]
    fi
  )
  rm -- private/too-long.rs
  rmdir private
  check_limits
  : >private
  check_limits
  rm -- private

  ln -s loop.rs loop.rs
  git add loop.rs
  if bash "$check" 7 >actual 2>err; then
    echo "unresolvable symlink was skipped" >&2
    exit 1
  fi
  [[ ! -s actual ]]
fi
echo "source-size checks passed"
