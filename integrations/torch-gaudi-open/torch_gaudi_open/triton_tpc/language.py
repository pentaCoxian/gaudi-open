# SPDX-License-Identifier: MIT
"""Triton-compatible language primitives for the Gaudi2 Triton-to-TPC / MLIR frontend."""

from __future__ import annotations

from typing import Any


class constexpr:
    """Type annotation marking a compile-time constant kernel parameter (Triton-compatible)."""

    def __init__(self, value: Any = None):
        self.value = value


float32 = "f32"
bfloat16 = "bf16"
int32 = "i32"


def cdiv(x: int, div: int) -> int:
    return (x + div - 1) // div


# Symbolic stubs — parsed from AST by the Triton-to-TPC compiler.
def _stub(name: str):
    def fn(*args, **kwargs):
        raise RuntimeError(
            f"tl.{name} is a Triton-to-TPC device primitive and can only be called inside @triton_tpc.jit kernels"
        )
    fn.__name__ = name
    return fn


program_id = _stub("program_id")
num_programs = _stub("num_programs")
arange = _stub("arange")
load = _stub("load")
store = _stub("store")
where = _stub("where")
exp = _stub("exp")
log = _stub("log")
sqrt = _stub("sqrt")
rsqrt = _stub("rsqrt")
sigmoid = _stub("sigmoid")
tanh = _stub("tanh")
abs = _stub("abs")
maximum = _stub("maximum")
minimum = _stub("minimum")
sum = _stub("sum")
max = _stub("max")
min = _stub("min")
