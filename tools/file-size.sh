#!/usr/bin/env bash
# Enforce <limit (default 1000) lines on tracked source files (excluding vendored code). Usage: bash tools/file-size.sh [limit]
set -euo pipefail
limit="${1:-1000}"
cd "$(git rev-parse --show-toplevel)"

oversized_sources() {
  git ls-files -z -- '*.rs' '*.ts' '*.tsx' '*.mjs' '*.js' '*.cjs' '*.py' '*.css' '*.wgsl' '*.sh' '*.ps1' '*.html' ':!apps/studio/framework/vendor' |
    xargs -0 "$@" |
    awk -v limit="$limit" '{ i = match($0, /:[0-9]+$/); n = substr($0, i + 1) + 0; if (n >= limit + 0) printf "%7d %s\n", n, substr($0, 1, i - 1) }' |
    sort -rn
}

# Native ripgrep avoids opening thousands of files through MSYS on Windows.
counter=(grep -aHc -e '' --)
if [[ $OSTYPE == msys* || $OSTYPE == cygwin* ]] && command -v rg >/dev/null; then
  counter=(-r rg --no-config --color=never --max-depth=0 --encoding=none --text --with-filename --count --include-zero -e '^' --)
fi

if ! over="$(oversized_sources "${counter[@]}" 2>/dev/null)"; then
  # Discard partial counts and retry the full list. Unstaged deletions are still in the index.
  # Handle grep's no-match status (an empty batch) before xargs combines it with read errors.
  over="$(oversized_sources bash -c '
    files=()
    for path; do
      if [[ -f $path ]]; then
        files+=("$path")
        continue
      fi
      # A tracked file replaced by a directory is deleted from the working tree.
      if [[ -d $path ]]; then continue; fi
      # A failed stat alone does not prove deletion. Walk up to the first existing
      # entry, stopping at broken links. A file in place of a parent removes its subtree.
      entry=$path
      while [[ $entry != . && ! -e $entry && ! -L $entry ]]; do
        if [[ $entry == */* ]]; then entry=${entry%/*}; else entry=.; fi
      done
      if [[ $entry != "$path" && -f $entry ]]; then continue; fi
      if [[ $entry == "$path" || ! -d $entry || ! -x $entry ]]; then
        printf "cannot check source %s\n" "$path" >&2
        exit 2
      fi
    done
    if (( ${#files[@]} )); then
      grep -aHc -e "" -- "${files[@]}" || [[ $? == 1 ]]
    fi
  ' count-lines)"
fi
if [ -n "$over" ]; then
  echo "$over"
  echo "these files have $limit lines or more: split them by responsibility (AGENTS.md, Ground rules)" >&2
  exit 1
fi
echo "every source file is under $limit lines"
