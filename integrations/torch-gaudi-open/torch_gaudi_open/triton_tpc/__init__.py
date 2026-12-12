# SPDX-License-Identifier: MIT
"""Open-Source Triton-to-TPC / MLIR Kernel Frontend for Intel Gaudi2 (HL-225).

Supports pure-ALU (`lookup=0`) 24-TPC kernels, `for`-loop tiling, 4-DCORE MME `tl.dot`
hybrid `.gplan` lowering, and hardware `@triton_tpc.autotune`.
"""

from . import language as tl
from .compiler import (
    Autotuner,
    HybridCompileResult,
    JITFunction,
    TPCCompileResult,
    autotune,
    jit,
)
from .ir import TPCFunc, TPCOp, TPCValue
from .language import Config, cdiv, constexpr

__all__ = [
    "jit",
    "autotune",
    "Config",
    "Autotuner",
    "tl",
    "cdiv",
    "constexpr",
    "JITFunction",
    "TPCCompileResult",
    "HybridCompileResult",
    "TPCFunc",
    "TPCOp",
    "TPCValue",
]
