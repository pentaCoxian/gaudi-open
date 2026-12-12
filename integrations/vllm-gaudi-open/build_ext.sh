#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build libgaudi_open_vllm.so, libgaudi_open_hybrid.so, and open hybrid TPC kernels.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_VLLM="$SCRIPT_DIR/vllm_gaudi_open/libgaudi_open_vllm.so"
OUT_HYBRID="$SCRIPT_DIR/vllm_gaudi_open/libgaudi_open_hybrid.so"
K_OUT_DIR="$SCRIPT_DIR/vllm_gaudi_open/hybrid_kernels"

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

# 1. Generic dense/MoE fast-path library
gcc -O3 -Wall -Wextra -shared -fPIC \
    $CFLAGS "$SCRIPT_DIR/csrc/go_vllm_fast.c" \
    $LIBS -Wl,-rpath,"$LIBDIR" -lm \
    -o "$OUT_VLLM"
echo "Built $OUT_VLLM"

# 2. Full-silicon compiled AOT .gplan Hybrid Engine (shares gaudi-open/src mme_gen + q4_graph!)
if [ -f "$REPO_ROOT/src/mme_gen.c" ]; then
    BUILD_TMP="$SCRIPT_DIR/build/hybrid_obj"
    mkdir -p "$BUILD_TMP"
    gcc -O3 -fPIC -I"$REPO_ROOT/src" -c "$REPO_ROOT/src/mme_gen.c" -o "$BUILD_TMP/mme_gen.o"
    g++ -O3 -std=c++17 -fPIC -I"$REPO_ROOT/src" -c "$REPO_ROOT/src/q4_graph.cpp" -o "$BUILD_TMP/q4_graph.o"
    g++ -O3 -std=c++17 -fPIC -I"$REPO_ROOT/src" -I"$SCRIPT_DIR/csrc" -c "$SCRIPT_DIR/csrc/q4_loader.cpp" -o "$BUILD_TMP/q4_loader.o"
    g++ -O3 -std=c++17 -fPIC -I"$REPO_ROOT/src" -I"$SCRIPT_DIR/csrc" -c "$SCRIPT_DIR/csrc/q4_model.cpp" -o "$BUILD_TMP/q4_model.o"
    g++ -O3 -shared -fPIC \
        "$BUILD_TMP/mme_gen.o" "$BUILD_TMP/q4_graph.o" \
        "$BUILD_TMP/q4_loader.o" "$BUILD_TMP/q4_model.o" \
        -lpthread -lm -o "$OUT_HYBRID"
    echo "Built $OUT_HYBRID"
fi

# 3. Compile (or copy prebuilt) open pure-ALU hybrid TPC kernels (zero lookup instructions!)
mkdir -p "$K_OUT_DIR"
if [ -n "${GAUDI_OPEN_PREBUILT_HYBRID_KERNELS_DIR:-}" ] && [ -d "$GAUDI_OPEN_PREBUILT_HYBRID_KERNELS_DIR" ]; then
    cp "$GAUDI_OPEN_PREBUILT_HYBRID_KERNELS_DIR"/*.bin "$K_OUT_DIR/"
    echo "Copied prebuilt hybrid kernels from $GAUDI_OPEN_PREBUILT_HYBRID_KERNELS_DIR"
else
    TPC_CLANG="${TPC_CLANG:-$(command -v tpc-clang || true)}"
    if [ -z "$TPC_CLANG" ] && [ -x "$REPO_ROOT/../gaudi-rt/build/tpc_llvm/bin/tpc-clang" ]; then
        TPC_CLANG="$REPO_ROOT/../gaudi-rt/build/tpc_llvm/bin/tpc-clang"
    fi
    if [ -n "$TPC_CLANG" ] && [ -x "$TPC_CLANG" ]; then
        OBJCOPY="$(dirname "$TPC_CLANG")/llvm-objcopy"
        [ -x "$OBJCOPY" ] || OBJCOPY="$(command -v llvm-objcopy || true)"
        OBJDUMP="$(dirname "$TPC_CLANG")/llvm-objdump"
        [ -x "$OBJDUMP" ] || OBJDUMP="$(command -v llvm-objdump || true)"
        K_TMP="$SCRIPT_DIR/build/hybrid_k"
        mkdir -p "$K_TMP"
        N_COMPILED=0
        for src in "$SCRIPT_DIR/kernels"/*.c; do
            base="$(basename "$src" .c)"
            elf="$K_TMP/${base}.o"
            bin="$K_OUT_DIR/${base}.bin"
            if [ ! -f "$bin" ] || [ "$src" -nt "$bin" ] || [ "$SCRIPT_DIR/kernels/q4_math.h" -nt "$bin" ]; then
                "$TPC_CLANG" -march=gaudi2 -O2 -vlm 80 -Wall -Wno-unused-function -Werror \
                    -I"$SCRIPT_DIR/kernels" -c "$src" -o "$elf"
                if [ -n "$OBJDUMP" ] && [ -x "$OBJDUMP" ]; then
                    if "$OBJDUMP" --triple=tpc --mcpu=gaudi2 -d "$elf" | grep -E '\blookup\b' >/dev/null; then
                        echo "ERROR: hardware lookup instruction detected in $base!" >&2
                        exit 1
                    fi
                fi
                "$OBJCOPY" -O binary -j .text "$elf" "$bin"
                N_COMPILED=$((N_COMPILED + 1))
            fi
        done
        echo "Hybrid TPC kernels ready in $K_OUT_DIR (compiled $N_COMPILED, total $(ls "$K_OUT_DIR"/*.bin | wc -l), lookup=0)"
    else
        echo "WARNING: tpc-clang not found and GAUDI_OPEN_PREBUILT_HYBRID_KERNELS_DIR not set; skipping hybrid kernel build." >&2
    fi
fi
