#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build all open pure-ALU Gaudi2 TPC kernels (kernels/go_*.c -> *.bin) using open tpc-clang.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
KDIR="${1:-$ROOT/kernels}"
OUT="${2:-$ROOT/build/kernels}"
mkdir -p "$OUT"

find_tool() {
    local env_val="$1"
    shift
    if [ -n "$env_val" ] && [ -x "$env_val" ]; then
        echo "$env_val"
        return 0
    fi
    for cand in "$@"; do
        if [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
        local p
        p="$(command -v "$cand" 2>/dev/null || true)"
        if [ -n "$p" ]; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

TPC="$(find_tool "${TPC_CLANG:-}" \
    tpc-clang \
    /usr/local/bin/tpc-clang \
    "$ROOT/../tpc_llvm/bin/tpc-clang" \
    "$ROOT/../gaudi-rt/build/tpc_llvm/bin/tpc-clang" \
    "$ROOT/../gaudi-rt/compiler/build/bin/tpc-clang" \
    /opt/habanalabs/bin/tpc-clang)" || {
    echo "ERROR: tpc-clang not found. Set TPC_CLANG=/path/to/tpc-clang." >&2
    exit 1
}

OBJCOPY="$(find_tool "${LLVM_OBJCOPY:-}" \
    "$(dirname "$TPC")/llvm-objcopy" \
    /usr/bin/llvm-objcopy \
    /usr/bin/objcopy \
    llvm-objcopy \
    objcopy)" || {
    echo "ERROR: llvm-objcopy/objcopy not found." >&2
    exit 1
}

echo "Using TPC compiler: $TPC"
echo "Using objcopy:      $OBJCOPY"

build_one() {
    local src="$1"
    local k
    k="$(basename "$src" .c)"
    "$TPC" -march=gaudi2 -O2 -vlm 80 -Wall -Werror -I"$KDIR" -c "$src" -o "$OUT/$k.o"
    "$OBJCOPY" -O binary -j .text "$OUT/$k.o" "$OUT/$k.bin"
    printf "  OK  %-26s %6d B\n" "$k" "$(stat -c%s "$OUT/$k.bin")"
}

export TPC OBJCOPY KDIR OUT
export -f build_one

shopt -s nullglob
SRCS=("$KDIR"/go_*.c)
if [ ${#SRCS[@]} -eq 0 ]; then
    echo "No go_*.c kernels found in $KDIR" >&2
    exit 1
fi

printf '%s\n' "${SRCS[@]}" | xargs -P "${JOBS:-8}" -I{} bash -c 'build_one "$@"' _ {}
echo "Built ${#SRCS[@]} open TPC kernels into $OUT"
