#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Package prebuilt gaudi-open release artifacts (zero SynapseAI):
#   1. gaudi-open-kernels-<VER>-gaudi2.tar.gz       (50 prebuilt pure-ALU .bin kernels + SHA256SUMS)
#   2. gaudi-open-<VER>-linux-x86_64.tar.gz         (libgaudi_open.so, header, CMake/pkg-config, kernels)
#   3. vllm_gaudi_open-<VER>-*.whl                  (with prebuilt libgaudi_open_vllm.so, libgaudi_open_hybrid.so & 39 hybrid_kernels/*.bin)
#   4. torch_gaudi_open-<VER>-*.whl                 (with prebuilt _C.*.so)
#   5. SHA256SUMS.txt
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
DIST_DIR="${DIST_DIR:-$ROOT/dist}"
PYTHON_BIN="${PYTHON:-$(command -v python3)}"

VER="$(grep -E 'project\(gaudi[-_]open VERSION ' "$ROOT/CMakeLists.txt" | sed -E 's/.*VERSION ([0-9]+\.[0-9]+\.[0-9]+).*/\1/')"
if [ -z "$VER" ]; then
    echo "ERROR: Could not parse version from CMakeLists.txt" >&2
    exit 1
fi

echo "=== Packaging gaudi-open v${VER} Release Artifacts ==="
rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"

# 1. Ensure clean Release build of libgaudi_open.so and all open TPC kernels
cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j"$(nproc)"

# 2. Prebuilt pure-ALU Gaudi2 TPC kernel tarball (usable with -DGAUDI_OPEN_PREBUILT_KERNELS_DIR=...)
STAGE_K="$(mktemp -d)"
trap 'rm -rf "$STAGE_K"' EXIT
KROOT="$STAGE_K/gaudi-open-kernels-${VER}-gaudi2"
mkdir -p "$KROOT"
cp "$BUILD_DIR"/kernels/go_*.bin "$KROOT/"
(cd "$KROOT" && sha256sum go_*.bin > SHA256SUMS)
tar -C "$STAGE_K" -czf "$DIST_DIR/gaudi-open-kernels-${VER}-gaudi2.tar.gz" "gaudi-open-kernels-${VER}-gaudi2"
echo "  [OK] gaudi-open-kernels-${VER}-gaudi2.tar.gz ($(ls "$KROOT"/go_*.bin | wc -l) kernels)"

# 3. Staged C/C++ library + header + CMake/pkg-config + kernels tarball
STAGE_LIB="$(mktemp -d)"
trap 'rm -rf "$STAGE_K" "$STAGE_LIB"' EXIT
LROOT="$STAGE_LIB/gaudi-open-${VER}-linux-x86_64"
cmake --install "$BUILD_DIR" --prefix "$LROOT"
tar -C "$STAGE_LIB" -czf "$DIST_DIR/gaudi-open-${VER}-linux-x86_64.tar.gz" "gaudi-open-${VER}-linux-x86_64"
echo "  [OK] gaudi-open-${VER}-linux-x86_64.tar.gz"

# 4. Prebuilt Python wheels (vllm-gaudi-open + torch-gaudi-open)
(
    cd "$ROOT/integrations/vllm-gaudi-open"
    ./build_ext.sh
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PYTHON_BIN" -m pip wheel --no-build-isolation --no-deps -w "$DIST_DIR" .
)
echo "  [OK] vllm-gaudi-open wheel"

if TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PYTHON_BIN" -c "import torch" >/dev/null 2>&1; then
    (
        cd "$ROOT/integrations/torch-gaudi-open"
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHON="$PYTHON_BIN" ./build_ext.sh
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PYTHON_BIN" -m pip wheel --no-build-isolation --no-deps -w "$DIST_DIR" .
    )
    echo "  [OK] torch-gaudi-open wheel"
else
    echo "  [SKIP] torch-gaudi-open wheel (PyTorch not installed in $PYTHON_BIN)"
fi

# 5. Smoke-test building libgaudi_open.so from prebuilt kernels WITHOUT tpc-clang!
SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_K" "$STAGE_LIB" "$SMOKE_DIR"' EXIT
tar -xzf "$DIST_DIR/gaudi-open-kernels-${VER}-gaudi2.tar.gz" -C "$SMOKE_DIR"
cmake -S "$ROOT" -B "$SMOKE_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGAUDI_OPEN_PREBUILT_KERNELS_DIR="$SMOKE_DIR/gaudi-open-kernels-${VER}-gaudi2" \
    -DGAUDI_OPEN_BUILD_TESTS=OFF >/dev/null
cmake --build "$SMOKE_DIR/build" -j"$(nproc)" >/dev/null
echo "  [OK] Smoke-tested -DGAUDI_OPEN_PREBUILT_KERNELS_DIR build (zero tpc-clang needed!)"

# 6. Master SHA256SUMS.txt
(
    cd "$DIST_DIR"
    sha256sum *.tar.gz *.whl > SHA256SUMS.txt
)
echo "=== Release artifacts in $DIST_DIR ==="
ls -lh "$DIST_DIR"
cat "$DIST_DIR/SHA256SUMS.txt"
