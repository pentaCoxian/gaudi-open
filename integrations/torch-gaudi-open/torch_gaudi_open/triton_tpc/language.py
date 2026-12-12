# SPDX-License-Identifier: MIT
"""Triton-compatible language primitives for the Gaudi2 Triton-to-TPC / MLIR frontend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


class constexpr:
    """Type annotation marking a compile-time constant kernel parameter (Triton-compatible)."""

    def __init__(self, value: Any = None):
        self.value = value


@dataclass
class Config:
    """Triton-compatible autotuning configuration for `@triton_tpc.autotune`."""

    kwargs: Dict[str, Any] = field(default_factory=dict)
    num_warps: int = 4
    num_stages: int = 2
    num_tpcs: int = 24
    mme_geom: str = "auto"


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
range = _stub("range")
zeros = _stub("zeros")
full = _stub("full")
load = _stub("load")
store = _stub("store")
where = _stub("where")
dot = _stub("dot")
trans = _stub("trans")
softmax = _stub("softmax")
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
