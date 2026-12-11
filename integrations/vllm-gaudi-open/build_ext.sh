#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build libgaudi_open_vllm.so against an installed or locally built gaudi-open.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT="$SCRIPT_DIR/vllm_gaudi_open/libgaudi_open_vllm.so"

if pkg-config --exists gaudi-open 2>/dev/null; then
    CFLAGS="$(pkg-config --cflags gaudi-open)"
    LIBS="$(pkg-config --libs gaudi-open)"
    LIBDIR="$(pkg-config --variable=libdir gaudi-open)"
else
    INC="${GAUDI_OPEN_INC:-$REPO_ROOT/include}"
    LIBDIR="${GAUDI_OPEN_LIBDIR:-$REPO_ROOT/build}"
    CFLAGS="-I$INC"
    LIBS="-L$LIBDIR -lgaudi_open"
fi

gcc -O3 -Wall -Wextra -shared -fPIC \
    $CFLAGS "$SCRIPT_DIR/csrc/go_vllm_fast.c" \
    $LIBS -Wl,-rpath,"$LIBDIR" -lm \
    -o "$OUT"

echo "Built $OUT"
