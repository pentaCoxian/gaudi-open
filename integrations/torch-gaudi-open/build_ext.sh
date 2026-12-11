#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build _torch_gaudi_open C++ PrivateUse1 extension against PyTorch + libgaudi_open.so (ZERO SynapseAI).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${PYTHON:-python3}"

eval "$("$PYTHON" - << 'EOF'
import os, sysconfig
import torch
from torch.utils import cpp_extension

incs = cpp_extension.include_paths()
libs = cpp_extension.library_paths()
py_inc = sysconfig.get_path("include")
ext_suf = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
print(f'TORCH_INCS="{" ".join("-I" + p for p in incs)} -I{py_inc}"')
print(f'TORCH_LIBDIR="{libs[0]}"')
print(f'CXX11_ABI="{abi}"')
print(f'EXT_SUFFIX="{ext_suf}"')
EOF
)"

if pkg-config --exists gaudi-open 2>/dev/null; then
    GO_CFLAGS="$(pkg-config --cflags gaudi-open)"
    GO_LIBS="$(pkg-config --libs gaudi-open)"
    GO_LIBDIR="$(pkg-config --variable=libdir gaudi-open)"
else
    GO_INC="${GAUDI_OPEN_INC:-$REPO_ROOT/include}"
    GO_LIBDIR="${GAUDI_OPEN_LIBDIR:-$REPO_ROOT/build}"
    GO_CFLAGS="-I$GO_INC"
    GO_LIBS="-L$GO_LIBDIR -lgaudi_open"
fi

OUT="$SCRIPT_DIR/torch_gaudi_open/_C${EXT_SUFFIX}"

g++ -O3 -std=c++17 -shared -fPIC \
    -D_GLIBCXX_USE_CXX11_ABI="$CXX11_ABI" \
    $TORCH_INCS $GO_CFLAGS \
    "$SCRIPT_DIR/csrc/gaudi_open_backend.cpp" \
    -L"$TORCH_LIBDIR" -ltorch -ltorch_cpu -ltorch_python -lc10 \
    $GO_LIBS \
    -Wl,-rpath,"$TORCH_LIBDIR" -Wl,-rpath,"$GO_LIBDIR" \
    -o "$OUT"

echo "Built $OUT"
