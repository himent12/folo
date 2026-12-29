#!/bin/sh
# Builds folo-wasm into apps/studio/public/folo-wasm/ (docs/WASM.md).
# Usage: sh scripts/build-wasm.sh [--out DIR] [--dev] [--locked]
# Needs wasm32-unknown-unknown target and wasm-bindgen-cli matching Cargo.lock; honours CARGO_TARGET_DIR.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/apps/studio/public/folo-wasm"
profile=release
locked=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) out=$2; shift 2 ;;
    --dev) profile=dev; shift ;;
    --locked) locked=--locked; shift ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "build-wasm.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

target=wasm32-unknown-unknown
if command -v rustup >/dev/null 2>&1 && ! rustup target list --installed | grep -qx "$target"; then
  rustup target add "$target"
fi

want=$(sed -n '/^name = "wasm-bindgen"$/{n;s/^version = "\(.*\)"$/\1/p;}' "$root/Cargo.lock")
bindgen=""
for c in wasm-bindgen "${FOLO_TOOLS:-.}/bin/wasm-bindgen"; do
  if command -v "$c" >/dev/null 2>&1; then bindgen=$c; break; fi
done
install_hint="cargo install wasm-bindgen-cli --version $want --locked"
[ -n "$bindgen" ] || { echo "build-wasm.sh: wasm-bindgen not found; install it with: $install_hint" >&2; exit 1; }
have=$("$bindgen" --version | awk '{print $2}')
if [ "$have" != "$want" ]; then
  echo "build-wasm.sh: $bindgen is $have but Cargo.lock has wasm-bindgen $want; install the matching CLI:" >&2
  echo "  $install_hint" >&2
  exit 1
fi

RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128"
export RUSTFLAGS
target_dir=${CARGO_TARGET_DIR:-$root/target}
rel_flag=""; out_profile=debug
[ "$profile" = release ] && { rel_flag=--release; out_profile=release; }
cargo build --manifest-path "$root/Cargo.toml" $locked $rel_flag --target "$target" -p folo-wasm
wasm="$target_dir/$target/$out_profile/folo_wasm.wasm"

mkdir -p "$out"
"$bindgen" --target web --out-dir "$out" "$wasm"
if command -v wasm-opt >/dev/null 2>&1 && [ "$profile" = release ]; then
  wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals -o "$out/folo_wasm_bg.wasm" "$out/folo_wasm_bg.wasm"
fi
echo "folo-wasm ($profile) -> $out"
ls -l "$out"
