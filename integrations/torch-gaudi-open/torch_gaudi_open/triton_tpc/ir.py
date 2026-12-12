# SPDX-License-Identifier: MIT
"""Typed SSA / MLIR-style `tpc` dialect IR for the Gaudi2 Triton-to-TPC compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Tuple


@dataclass
class TPCValue:
    name: str
    ty: str  # "i32", "f32", "v64xf32", "v64xi32", "v64xi1", "tensor<f32>", "tensor<bf16>"
    is_vec: bool = False


@dataclass
class TPCOp:
    opcode: str
    result: TPCValue | None
    operands: List[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    indent: int = 2

    def format_mlir(self) -> str:
        pad = "  " * self.indent
        if self.opcode == "for_begin":
            iv = self.attrs.get("iv", "k")
            lo = self.operands[0]
            hi = self.operands[1]
            st = self.operands[2]
            lo_s = f"%{lo.name}" if isinstance(lo, TPCValue) else str(lo)
            hi_s = f"%{hi.name}" if isinstance(hi, TPCValue) else str(hi)
            st_s = f"%{st.name}" if isinstance(st, TPCValue) else str(st)
            return f"{pad}scf.for %{iv} = {lo_s} to {hi_s} step {st_s} {{"
        if self.opcode == "for_end":
            return f"{pad}}}"
        lhs = f"%{self.result.name} = " if self.result is not None else ""
        ops_str = ", ".join(
            f"%{o.name}" if isinstance(o, TPCValue) else str(o)
            for o in self.operands
        )
        attr_str = ""
        if self.attrs:
            pairs = ", ".join(f"{k} = {repr(v)}" for k, v in self.attrs.items())
            attr_str = f" {{{pairs}}}"
        ty_str = f" : {self.result.ty}" if self.result is not None else ""
        prefix = "mme" if self.opcode.startswith("dot") else "tpc"
        return f"{pad}{lhs}{prefix}.{self.opcode}({ops_str}){attr_str}{ty_str}"


@dataclass
class TPCFunc:
    name: str
    tensor_params: List[Tuple[str, str]]  # [(name, dtype_str)]
    scalar_params: List[Tuple[str, str]]  # [(name, "i32" | "f32")]
    constexprs: dict[str, Any]
    block_size: int
    ops: List[TPCOp] = field(default_factory=list)
    has_mme: bool = False

    def to_mlir(self) -> str:
        sig_parts = [f"%{n}: !tpc.tensor<{dt}>" for n, dt in self.tensor_params]
        sig_parts += [f"%{n}: {ty}" for n, ty in self.scalar_params]
        ce_str = ", ".join(f"{k} = {v}" for k, v in self.constexprs.items())
        mme_str = ", mme_4dcore = true" if self.has_mme else ""
        lines = [
            f"module @triton_tpc {{",
            f'  tpc.func @{self.name}({", ".join(sig_parts)}) '
            f'attributes {{arch = "gaudi2", vlanes = 64, block = {self.block_size}, lookup = 0{mme_str}'
            + (f", {ce_str}" if ce_str else "")
            + "} {",
        ]
        for op in self.ops:
            lines.append(op.format_mlir())
        lines.append("    tpc.return")
        lines.append("  }")
        lines.append("}")
        return "\n".join(lines)
