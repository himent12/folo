#!/usr/bin/env bash
# Enforce <limit (default 1000) lines on tracked source files (excluding vendored code). Usage: bash tools/file-size.sh [limit]
set -euo pipefail
limit="${1:-1000}"
cd "$(git rev-parse --show-toplevel)"

tracked_sources() {
  git ls-files -z -- '*.rs' '*.ts' '*.tsx' '*.mjs' '*.js' '*.cjs' '*.py' '*.css' '*.wgsl' '*.sh' '*.ps1' '*.html' ':!web/framework/vendor'
}

count_lines() {
  # Native ripgrep avoids opening thousands of files through MSYS on Windows. Buffer its output
  # so an unsupported option or a failed batch cannot leave a partial set of counts.
  local counts
  if [[ $OSTYPE == msys* || $OSTYPE == cygwin* ]] && command -v rg >/dev/null &&
    counts="$(tracked_sources | xargs -0 -r rg --no-config --color=never --max-depth=0 --encoding=none \
      --text --with-filename --count --include-zero -e '^' -- 2>/dev/null)"; then
    printf '%s\n' "$counts"
  else
    tracked_sources | { xargs -0 grep -ac '' -- /dev/null || true; }
  fi
}

over="$(
  count_lines |
    awk -v limit="$limit" '{ i = match($0, /:[0-9]+$/); n = substr($0, i + 1) + 0; if (n >= limit + 0) printf "%7d %s\n", n, substr($0, 1, i - 1) }' |
    sort -rn
)"
if [ -n "$over" ]; then
  echo "$over"
  echo "these files have $limit lines or more: split them by responsibility (AGENTS.md, Ground rules)" >&2
  exit 1
fi
echo "every source file is under $limit lines"
