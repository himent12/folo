#!/usr/bin/env bash
# Enforce <limit (default 1000) lines on tracked source files (excluding vendored code). Usage: bash tools/file-size.sh [limit]
set -euo pipefail
limit="${1:-1000}"
cd "$(git rev-parse --show-toplevel)"
over="$(
  git ls-files -z -- '*.rs' '*.ts' '*.tsx' '*.mjs' '*.js' '*.cjs' '*.py' '*.css' '*.wgsl' '*.sh' '*.ps1' '*.html' ':!web/framework/vendor' |
    { xargs -0 grep -c '' /dev/null || true; } |
    awk -v limit="$limit" '{ i = match($0, /:[0-9]+$/); n = substr($0, i + 1) + 0; if (n >= limit + 0) printf "%7d %s\n", n, substr($0, 1, i - 1) }' |
    sort -rn
)"
if [ -n "$over" ]; then
  echo "$over"
  echo "these files have $limit lines or more: split them by responsibility (AGENTS.md, Ground rules)" >&2
  exit 1
fi
echo "every source file is under $limit lines"
