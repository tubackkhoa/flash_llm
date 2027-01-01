#!/bin/sh
# Builds the Alpha-Trans engine: alpha_trans.wasm for the browser and libalpha_trans (native) for tests and devices.
#   sh alpha_trans/engine/build.sh [OUT_DIR]        default OUT_DIR: alpha_trans/engine/build
# The browser build needs a clang that can target wasm32 and a WebAssembly linker. Homebrew's llvm has the first; the linker
# is wasm-ld (Homebrew "lld") or the rust-lld that comes with a Rust toolchain. Emscripten is not needed: the engine uses no libc.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=${1:-$HERE/build}; mkdir -p "$OUT"
CLANG=${CLANG:-$(ls /opt/homebrew/opt/llvm/bin/clang /usr/local/opt/llvm/bin/clang 2>/dev/null | head -1)}; CLANG=${CLANG:-clang}
LLD=${WASM_LD:-$(command -v wasm-ld || ls "$HOME"/.rustup/toolchains/*/lib/rustlib/*/bin/rust-lld 2>/dev/null | tail -1)}
[ -n "$LLD" ] || { echo "no WebAssembly linker found (wasm-ld or rust-lld)"; exit 1; }
case "$LLD" in *rust-lld) LLD="$LLD -flavor wasm";; esac
"$CLANG" --target=wasm32 -O3 -msimd128 -mbulk-memory -ffreestanding -fno-builtin -nostdlib -fvisibility=hidden -c "$HERE/alpha_trans.c" -o "$OUT/alpha_trans.o"
$LLD --no-entry --strip-all -z stack-size=262144 -o "$OUT/alpha_trans.wasm" "$OUT/alpha_trans.o"; rm "$OUT/alpha_trans.o"
# -ffp-contract=off: no fused multiply-add, so the native build rounds as WebAssembly does and gives the same translations
cc -O3 -ffp-contract=off -shared -fPIC -fvisibility=hidden -o "$OUT/libalpha_trans.so" "$HERE/alpha_trans.c"
ls -l "$OUT" | awk 'NR>1 {print $5, $9}'
