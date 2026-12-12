# SPDX-License-Identifier: MIT
"""Open-Source Triton-to-TPC / MLIR Kernel Compiler for Intel Gaudi2 (HL-225).

Compiles Python `@triton_tpc.jit` kernels through a 3-stage pipeline:
  1. Python AST -> Typed SSA `tpc` MLIR-dialect IR (`TPCFunc`, inspectable via `.inspect_mlir()`)
  2. `tpc` IR   -> Pure-ALU Gaudi2 TPC-C (`#include "open_math.h"`, zero LUT dependencies)
  3. `tpc-clang -march=gaudi2 -O2 -vlm 80` + `llvm-objcopy` + automatic `llvm-objdump` `lookup=0` audit
     -> Dynamic registration via `go_register_kernel_mem` -> Eager execution OR `.gplan` embedding!
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import shutil
import struct
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .ir import TPCFunc, TPCOp, TPCValue


def _find_tool(env_name: str, candidates: Sequence[str]) -> Optional[str]:
    v = os.environ.get(env_name, "")
    if v and os.access(v, os.X_OK):
        return v
    for c in candidates:
        if os.path.isabs(c):
            if os.access(c, os.X_OK):
                return c
        else:
            p = shutil.which(c)
            if p:
                return p
    return None


def _repo_root() -> Path:
    # .../integrations/torch-gaudi-open/torch_gaudi_open/triton_tpc/compiler.py -> repo root is 4 levels up
    return Path(__file__).resolve().parents[4]


def _find_tpc_toolchain() -> Tuple[str, str, Optional[str], str]:
    root = _repo_root()
    tpc = _find_tool(
        "TPC_CLANG",
        [
            "tpc-clang",
            "/usr/local/bin/tpc-clang",
            str(root.parent / "tpc_llvm" / "bin" / "tpc-clang"),
            str(root.parent / "gaudi-rt" / "build" / "tpc_llvm" / "bin" / "tpc-clang"),
            str(root.parent / "gaudi-rt" / "compiler" / "build" / "bin" / "tpc-clang"),
            "/opt/habanalabs/bin/tpc-clang",
        ],
    )
    if not tpc:
        raise RuntimeError(
            "tpc-clang not found for Triton-to-TPC compilation. Set TPC_CLANG=/path/to/tpc-clang."
        )
    tpc_dir = str(Path(tpc).parent)
    objcopy = _find_tool(
        "LLVM_OBJCOPY",
        [
            os.path.join(tpc_dir, "llvm-objcopy"),
            "llvm-objcopy",
            "/usr/bin/llvm-objcopy",
            "objcopy",
        ],
    )
    if not objcopy:
        raise RuntimeError("llvm-objcopy/objcopy not found.")
    objdump = _find_tool(
        "LLVM_OBJDUMP",
        [
            os.path.join(tpc_dir, "llvm-objdump"),
            "llvm-objdump",
            "/usr/bin/llvm-objdump",
        ],
    )
    # Locate open_math.h include directory
    inc_candidates = [
        os.environ.get("GAUDI_OPEN_KERNELS_SRC", ""),
        str(root / "kernels"),
        "/usr/local/share/gaudi-open/kernels",
    ]
    inc_dir = ""
    for d in inc_candidates:
        if d and os.path.isfile(os.path.join(d, "open_math.h")):
            inc_dir = d
            break
    if not inc_dir:
        raise RuntimeError("open_math.h not found (set GAUDI_OPEN_KERNELS_SRC to kernels/ directory).")
    return tpc, objcopy, objdump, inc_dir


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


@dataclass
class TPCCompileResult:
    name: str
    cache_key: str
    mlir_ir: str
    tpc_c_src: str
    binary: bytes
    kernel_va: int
    lookup_count: int
    tensor_param_names: List[str]
    scalar_param_names: List[str]
    scalar_param_types: List[str]
    tensor_ranks: Dict[str, int]
    block_size: int


@dataclass
class _PtrExpr:
    tensor_name: str
    row_expr: Optional[str]  # C scalar expr for dim1 (None -> 0)
    col_base: str            # C scalar expr for dim0 base (before chunk offset)


class _TritonToTPCParser:
    """Lowers a Triton-style Python AST into typed `tpc` MLIR-SSA IR and pure-ALU Gaudi2 TPC-C."""

    def __init__(
        self,
        fn: Callable,
        tensor_params: List[Tuple[str, str]],
        scalar_params: List[Tuple[str, str]],
        constexprs: Dict[str, Any],
    ):
        self.fn = fn
        self.name = fn.__name__
        self.tensor_params = tensor_params  # [(name, "f32" | "bf16")]
        self.tensor_dtypes = dict(tensor_params)
        self.scalar_params = scalar_params  # [(name, "i32" | "f32")]
        self.scalar_types = dict(scalar_params)
        self.constexprs = dict(constexprs)
        self.tensor_ranks: Dict[str, int] = {n: 1 for n, _ in tensor_params}

        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        fdef = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        self.fdef = fdef

        self.block_size = self._detect_block_size(fdef)
        if self.block_size % 64 != 0:
            raise ValueError(f"Triton-to-TPC BLOCK size must be a multiple of 64 (got {self.block_size})")
        self.nchunks = self.block_size // 64
        self.has_bf16 = any(dt == "bf16" for _, dt in tensor_params)
        if self.has_bf16 and self.block_size % 128 != 0:
            raise ValueError(f"BF16 Triton-to-TPC kernels require BLOCK multiple of 128 (got {self.block_size})")
        self.has_reduction = self._detect_reduction(fdef)
        if self.has_reduction and self.nchunks > 16:
            raise ValueError(
                f"Single-block reduction kernels support BLOCK <= 1024 on Gaudi2 VRF/VLM (got {self.block_size})"
            )

        self.ir_func = TPCFunc(
            name=self.name,
            tensor_params=tensor_params,
            scalar_params=scalar_params,
            constexprs=constexprs,
            block_size=self.block_size,
        )
        self._tmp_id = 0
        # Symbol table mapping python variable name -> info dict
        # kind: "const", "scalar_i32", "scalar_f32", "arange", "vec_f32", "mask", "ptr"
        self.env: Dict[str, Dict[str, Any]] = {}
        for k, v in self.constexprs.items():
            self.env[k] = {"kind": "const", "val": v, "ir": TPCValue(str(v), "i32")}
        for n, dt in self.tensor_params:
            self.env[n] = {"kind": "tensor", "dt": dt, "ir": TPCValue(n, f"tensor<{dt}>")}
        for n, ty in self.scalar_params:
            k = "scalar_f32" if ty == "f32" else "scalar_i32"
            c_name = f"_f_{n}" if ty == "f32" else n
            self.env[n] = {"kind": k, "c": c_name, "ir": TPCValue(n, ty)}

        self.c_pre_lines: List[str] = []   # scalar setup inside pid loop
        self.c_body_lines: List[str] = []  # vector body (either inside chunk loop or unrolled)

    def _new_tmp(self, prefix: str, ty: str, is_vec: bool = False) -> TPCValue:
        self._tmp_id += 1
        return TPCValue(f"{prefix}{self._tmp_id}", ty, is_vec=is_vec)

    def _detect_block_size(self, fdef: ast.FunctionDef) -> int:
        # Look for tl.arange(0, BLOCK)
        for node in ast.walk(fdef):
            if isinstance(node, ast.Call) and self._is_tl_call(node, "arange"):
                if len(node.args) == 2:
                    hi = self._eval_const_ast(node.args[1])
                    if isinstance(hi, int):
                        return hi
        # Fallback to any BLOCK* constexpr
        for k, v in self.constexprs.items():
            if "BLOCK" in k.upper() and isinstance(v, int):
                return v
        return 64

    def _detect_reduction(self, fdef: ast.FunctionDef) -> bool:
        for node in ast.walk(fdef):
            if isinstance(node, ast.Call):
                for rname in ("sum", "max", "min"):
                    if self._is_tl_call(node, rname):
                        return True
        return False

    @staticmethod
    def _is_tl_call(node: ast.Call, fn_name: str) -> bool:
        if isinstance(node.func, ast.Attribute) and node.func.attr == fn_name:
            if isinstance(node.func.value, ast.Name) and node.func.value.id in ("tl", "triton_language"):
                return True
        return False

    def _eval_const_ast(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in self.constexprs:
            return self.constexprs[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self._eval_const_ast(node.operand)
            return -v if v is not None else None
        if isinstance(node, ast.BinOp):
            a = self._eval_const_ast(node.left)
            b = self._eval_const_ast(node.right)
            if a is not None and b is not None:
                if isinstance(node.op, ast.Add): return a + b
                if isinstance(node.op, ast.Sub): return a - b
                if isinstance(node.op, ast.Mult): return a * b
                if isinstance(node.op, ast.FloorDiv): return a // b
                if isinstance(node.op, ast.Div): return a / b
        return None

    def compile(self) -> Tuple[str, str]:
        for stmt in self.fdef.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # docstring
            self._lower_stmt(stmt)

        mlir = self.ir_func.to_mlir()
        c_src = self._emit_tpc_c()
        return mlir, c_src

    def _lower_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise NotImplementedError("Only single-variable assignments are supported in Triton-to-TPC")
            target = stmt.targets[0].id
            info = self._lower_expr(stmt.value, hint=target)
            self.env[target] = info
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and self._is_tl_call(stmt.value, "store"):
            self._lower_store(stmt.value)
        else:
            raise NotImplementedError(f"Unsupported statement in Triton-to-TPC: {ast.dump(stmt)}")

    def _chunk_var(self, base: str, c_idx: Optional[int]) -> str:
        return f"{base}_c{c_idx}" if c_idx is not None else base

    def _chunk_offset_c(self, c_idx: Optional[int]) -> str:
        return str(c_idx * 64) if c_idx is not None else "(_c << 6)"

    def _as_vec_c(self, info: Dict[str, Any], c_idx: Optional[int]) -> str:
        k = info["kind"]
        if k == "vec_f32":
            return self._chunk_var(info["c"], c_idx)
        if k == "scalar_f32":
            return f"(float64)({info['c']})"
        if k == "scalar_i32":
            return f"(float64)((float)({info['c']}))"
        if k == "const":
            return f"(float64)({float(info['val']):.9e}f)"
        if k == "broadcast_f32":
            return info["c"]
        raise ValueError(f"Cannot convert {k} to float64 vector")

    def _as_scalar_i32_c(self, info: Dict[str, Any]) -> str:
        k = info["kind"]
        if k == "scalar_i32":
            return info["c"]
        if k == "const":
            return str(int(info["val"]))
        raise ValueError(f"Expected integer scalar, got {k}")

    def _as_scalar_f32_c(self, info: Dict[str, Any]) -> str:
        k = info["kind"]
        if k == "scalar_f32":
            return info["c"]
        if k == "scalar_i32":
            return f"((float)({info['c']}))"
        if k == "const":
            return f"{float(info['val']):.9e}f"
        raise ValueError(f"Expected float scalar, got {k}")

    def _parse_ptr(self, node: ast.AST) -> _PtrExpr:
        """Parse ptr + row*stride + offs or ptr + offs into 2D/1D TPC coordinates."""
        terms: List[ast.AST] = []

        def collect_adds(n: ast.AST):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                collect_adds(n.left)
                collect_adds(n.right)
            else:
                terms.append(n)

        collect_adds(node)
        tensor_name: Optional[str] = None
        row_expr: Optional[str] = None
        col_bases: List[str] = []

        for t in terms:
            if isinstance(t, ast.Name) and t.id in self.env and self.env[t.id]["kind"] == "tensor":
                tensor_name = t.id
                continue
            # Check if t is an arange expression (e.g., offs = pid*BLOCK + tl.arange(0, BLOCK))
            if isinstance(t, ast.Name) and t.id in self.env and self.env[t.id]["kind"] == "arange":
                col_bases.append(self.env[t.id]["base_c"])
                continue
            # Check if t is `row * stride` (2D addressing!)
            if isinstance(t, ast.BinOp) and isinstance(t.op, ast.Mult):
                li = self._lower_expr(t.left)
                ri = self._lower_expr(t.right)
                # Detect row * stride where one side is pid/row and other is stride scalar
                if li["kind"] == "scalar_i32" and ri["kind"] in ("scalar_i32", "const"):
                    row_expr = li["c"]
                    continue
                if ri["kind"] == "scalar_i32" and li["kind"] in ("scalar_i32", "const"):
                    row_expr = ri["c"]
                    continue
            # Otherwise scalar offset added to col_base
            ti = self._lower_expr(t)
            if ti["kind"] == "arange":
                col_bases.append(ti["base_c"])
            elif ti["kind"] in ("scalar_i32", "const"):
                col_bases.append(self._as_scalar_i32_c(ti))
            else:
                raise NotImplementedError(f"Unsupported pointer offset term: {ast.dump(t)}")

        if tensor_name is None:
            raise ValueError(f"Pointer expression missing base tensor: {ast.dump(node)}")
        if row_expr is not None:
            self.tensor_ranks[tensor_name] = 2
        col_base = " + ".join(b for b in col_bases if b != "0") or "0"
        return _PtrExpr(tensor_name=tensor_name, row_expr=row_expr, col_base=col_base)

    def _lower_expr(self, node: ast.AST, hint: str = "t") -> Dict[str, Any]:
        # Constant
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, (int, float)):
                ty = "f32" if isinstance(v, float) else "i32"
                return {"kind": "const", "val": v, "ir": TPCValue(str(v), ty)}
            raise NotImplementedError(f"Unsupported constant: {v!r}")

        # Variable reference
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise NameError(f"Undefined variable in @triton_tpc.jit kernel: {node.id}")
            return self.env[node.id]

        # UnaryOp
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            cval = self._eval_const_ast(node)
            if cval is not None:
                return {"kind": "const", "val": cval, "ir": TPCValue(str(cval), "f32" if isinstance(cval, float) else "i32")}
            x = self._lower_expr(node.operand)
            if x["kind"] in ("vec_f32", "broadcast_f32"):
                return self._emit_vec_unary("neg", x, lambda s: f"(-({s}))", hint)
            if x["kind"] == "scalar_f32":
                v = self._new_tmp(hint, "f32")
                self.ir_func.ops.append(TPCOp("neg", v, [x["ir"]]))
                self.c_pre_lines.append(f"const float {v.name} = -({x['c']});")
                return {"kind": "scalar_f32", "c": v.name, "ir": v}
            v = self._new_tmp(hint, "i32")
            self.ir_func.ops.append(TPCOp("neg", v, [x["ir"]]))
            self.c_pre_lines.append(f"const int {v.name} = -({x['c']});")
            return {"kind": "scalar_i32", "c": v.name, "ir": v}

        # Compare (used for mask: offs < N)
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise NotImplementedError("Chained comparisons not supported")
            lhs = self._lower_expr(node.left)
            rhs = self._lower_expr(node.comparators[0])
            op = node.ops[0]
            if lhs["kind"] == "arange" and isinstance(op, ast.Lt):
                lim_c = self._as_scalar_i32_c(rhs)
                v = self._new_tmp(hint, "v64xi1", is_vec=True)
                self.ir_func.ops.append(TPCOp("cmp_lt", v, [lhs["ir"], rhs["ir"]]))
                return {"kind": "mask", "base_c": lhs["base_c"], "lim_c": lim_c, "ir": v}
            raise NotImplementedError(f"Unsupported comparison in Triton-to-TPC: {ast.dump(node)}")

        # BinOp
        if isinstance(node, ast.BinOp):
            cval = self._eval_const_ast(node)
            if cval is not None:
                return {"kind": "const", "val": cval, "ir": TPCValue(str(cval), "f32" if isinstance(cval, float) else "i32")}
            lhs = self._lower_expr(node.left)
            rhs = self._lower_expr(node.right)
            # Arange offset shifting: base + tl.arange(0, BLOCK)
            if isinstance(node.op, ast.Add) and (lhs["kind"] == "arange" or rhs["kind"] == "arange"):
                ar, sc = (lhs, rhs) if lhs["kind"] == "arange" else (rhs, lhs)
                sc_c = self._as_scalar_i32_c(sc)
                base_c = f"({ar['base_c']} + {sc_c})" if ar["base_c"] != "0" else sc_c
                v = self._new_tmp(hint, "v64xi32", is_vec=True)
                self.ir_func.ops.append(TPCOp("add", v, [lhs["ir"], rhs["ir"]]))
                return {"kind": "arange", "base_c": base_c, "ir": v}

            # Pure integer scalar ops
            if lhs["kind"] in ("scalar_i32", "const") and rhs["kind"] in ("scalar_i32", "const") and not (
                (lhs["kind"] == "const" and isinstance(lhs["val"], float))
                or (rhs["kind"] == "const" and isinstance(rhs["val"], float))
                or isinstance(node.op, ast.Div)
            ):
                op_sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "/"}.get(type(node.op))
                if op_sym is None:
                    raise NotImplementedError(f"Unsupported int binop: {type(node.op)}")
                v = self._new_tmp(hint, "i32")
                self.ir_func.ops.append(TPCOp(type(node.op).__name__.lower(), v, [lhs["ir"], rhs["ir"]]))
                lc, rc = self._as_scalar_i32_c(lhs), self._as_scalar_i32_c(rhs)
                if op_sym == "/":
                    self.c_pre_lines.append(f"const int {v.name} = go_idiv({lc}, {rc});")
                else:
                    self.c_pre_lines.append(f"const int {v.name} = ({lc}) {op_sym} ({rc});")
                return {"kind": "scalar_i32", "c": v.name, "ir": v}

            # Pure float scalar or broadcast_f32 ops (e.g. ss / N + eps)
            if lhs["kind"] in ("broadcast_f32", "scalar_f32", "scalar_i32", "const") and rhs["kind"] in (
                "broadcast_f32", "scalar_f32", "scalar_i32", "const"
            ):
                if lhs["kind"] == "broadcast_f32" or rhs["kind"] == "broadcast_f32":
                    v = self._new_tmp(hint, "v64xf32", is_vec=True)
                    lv = self._as_vec_c(lhs, None)
                    rv = self._as_vec_c(rhs, None)
                    if isinstance(node.op, ast.Add):
                        expr = f"({lv} + {rv})"; opn = "vadd"
                    elif isinstance(node.op, ast.Sub):
                        expr = f"({lv} - {rv})"; opn = "vsub"
                    elif isinstance(node.op, ast.Mult):
                        expr = f"({lv} * {rv})"; opn = "vmul"
                    elif isinstance(node.op, ast.Div):
                        expr = f"({lv} * go_rcp({rv}))"; opn = "vdiv"
                    else:
                        raise NotImplementedError(f"Unsupported broadcast binop: {type(node.op)}")
                    self.ir_func.ops.append(TPCOp(opn, v, [lhs["ir"], rhs["ir"]]))
                    self.c_body_lines.append(f"const float64 {v.name} = {expr};")
                    return {"kind": "broadcast_f32", "c": v.name, "ir": v}
                else:
                    v = self._new_tmp(hint, "f32")
                    lc, rc = self._as_scalar_f32_c(lhs), self._as_scalar_f32_c(rhs)
                    if isinstance(node.op, ast.Add):
                        expr = f"({lc} + {rc})"; opn = "addf"
                    elif isinstance(node.op, ast.Sub):
                        expr = f"({lc} - {rc})"; opn = "subf"
                    elif isinstance(node.op, ast.Mult):
                        expr = f"({lc} * {rc})"; opn = "mulf"
                    elif isinstance(node.op, ast.Div):
                        expr = f"({lc} * go_rcp_s({rc}))"; opn = "divf"
                    else:
                        raise NotImplementedError(f"Unsupported float binop: {type(node.op)}")
                    self.ir_func.ops.append(TPCOp(opn, v, [lhs["ir"], rhs["ir"]]))
                    self.c_pre_lines.append(f"const float {v.name} = {expr};")
                    return {"kind": "scalar_f32", "c": v.name, "ir": v}

            # Vector float64 BinOp
            if isinstance(node.op, ast.Add):
                return self._emit_vec_binop("vadd", lhs, rhs, lambda a, b: f"({a} + {b})", hint)
            if isinstance(node.op, ast.Sub):
                return self._emit_vec_binop("vsub", lhs, rhs, lambda a, b: f"({a} - {b})", hint)
            if isinstance(node.op, ast.Mult):
                return self._emit_vec_binop("vmul", lhs, rhs, lambda a, b: f"({a} * {b})", hint)
            if isinstance(node.op, ast.Div):
                return self._emit_vec_binop("vdiv", lhs, rhs, lambda a, b: f"({a} * go_rcp({b}))", hint)
            raise NotImplementedError(f"Unsupported vector binop: {type(node.op)}")

        # Calls (tl.*)
        if isinstance(node, ast.Call):
            if self._is_tl_call(node, "program_id"):
                axis = int(self._eval_const_ast(node.args[0]))
                v = self._new_tmp(hint, "i32")
                self.ir_func.ops.append(TPCOp("program_id", v, [axis]))
                return {"kind": "scalar_i32", "c": f"_pid{axis}", "ir": v}

            if self._is_tl_call(node, "arange"):
                v = self._new_tmp(hint, "v64xi32", is_vec=True)
                self.ir_func.ops.append(TPCOp("arange", v, [0, self.block_size]))
                return {"kind": "arange", "base_c": "0", "ir": v}

            if self._is_tl_call(node, "load"):
                return self._lower_load(node, hint)

            if self._is_tl_call(node, "where"):
                cond = self._lower_expr(node.args[0])
                x = self._lower_expr(node.args[1])
                y = self._lower_expr(node.args[2])
                if cond["kind"] != "mask":
                    raise NotImplementedError("tl.where condition must be a mask expression")
                v = self._new_tmp(hint, "v64xf32", is_vec=True)
                self.ir_func.ops.append(TPCOp("vselect", v, [cond["ir"], x["ir"], y["ir"]]))
                for c_idx in self._chunk_iter():
                    cv = self._chunk_var(v.name, c_idx)
                    off = self._chunk_offset_c(c_idx)
                    xv = self._as_vec_c(x, c_idx)
                    yv = self._as_vec_c(y, c_idx)
                    self.c_body_lines.append(
                        f"const float64 {cv} = v_f32_sel_less_i32_b("
                        f"(int64)({cond['base_c']} + {off}) + (int64)V_LANE_ID_32, "
                        f"(int64)({cond['lim_c']}), {xv}, {yv});"
                    )
                return {"kind": "vec_f32", "c": v.name, "ir": v}

            # Pure-ALU unary math
            unary_map = {
                "exp": ("vexp", lambda s: f"go_exp({s})"),
                "log": ("vlog", lambda s: f"go_log({s})"),
                "sqrt": ("vsqrt", lambda s: f"go_sqrt({s})"),
                "rsqrt": ("vrsqrt", lambda s: f"go_rsqrt({s})"),
                "sigmoid": ("vsigmoid", lambda s: f"go_sigmoid({s})"),
                "tanh": ("vtanh", lambda s: f"go_tanh({s})"),
                "abs": ("vabs", lambda s: f"v_f32_abs_b({s})"),
            }
            for fname, (opn, fmt) in unary_map.items():
                if self._is_tl_call(node, fname):
                    x = self._lower_expr(node.args[0])
                    if x["kind"] == "broadcast_f32":
                        v = self._new_tmp(hint, "v64xf32", is_vec=True)
                        self.ir_func.ops.append(TPCOp(opn, v, [x["ir"]]))
                        self.c_body_lines.append(f"const float64 {v.name} = {fmt(x['c'])};")
                        return {"kind": "broadcast_f32", "c": v.name, "ir": v}
                    return self._emit_vec_unary(opn, x, fmt, hint)

            # Binary math
            if self._is_tl_call(node, "maximum"):
                a, b = self._lower_expr(node.args[0]), self._lower_expr(node.args[1])
                return self._emit_vec_binop("vmax", a, b, lambda x, y: f"v_f32_max_b({x}, {y})", hint)
            if self._is_tl_call(node, "minimum"):
                a, b = self._lower_expr(node.args[0]), self._lower_expr(node.args[1])
                return self._emit_vec_binop("vmin", a, b, lambda x, y: f"v_f32_min_b({x}, {y})", hint)

            # Reductions (tl.sum, tl.max, tl.min)
            for rname, (opn, red_fn, comb) in {
                "sum": ("reduce_add", "go_reduce_add", lambda a, b: f"({a} + {b})"),
                "max": ("reduce_max", "go_reduce_max", lambda a, b: f"v_f32_max_b({a}, {b})"),
                "min": ("reduce_min", "go_reduce_min", lambda a, b: f"v_f32_min_b({a}, {b})"),
            }.items():
                if self._is_tl_call(node, rname):
                    x = self._lower_expr(node.args[0])
                    if x["kind"] != "vec_f32":
                        raise ValueError(f"tl.{rname} expects a vector operand")
                    v = self._new_tmp(hint, "v64xf32", is_vec=True)
                    self.ir_func.ops.append(TPCOp(opn, v, [x["ir"]], {"axis": 0}))
                    acc = self._chunk_var(x["c"], 0)
                    for ci in range(1, self.nchunks):
                        acc = comb(acc, self._chunk_var(x["c"], ci))
                    self.c_body_lines.append(f"const float64 {v.name} = {red_fn}({acc});")
                    return {"kind": "broadcast_f32", "c": v.name, "ir": v}

        raise NotImplementedError(f"Unsupported expression in Triton-to-TPC: {ast.dump(node)}")

    def _chunk_iter(self) -> List[Optional[int]]:
        if self.has_reduction:
            return list(range(self.nchunks))
        return [None]

    def _emit_vec_unary(self, opn: str, x: Dict[str, Any], fmt: Callable[[str], str], hint: str) -> Dict[str, Any]:
        v = self._new_tmp(hint, "v64xf32", is_vec=True)
        self.ir_func.ops.append(TPCOp(opn, v, [x["ir"]]))
        for c_idx in self._chunk_iter():
            cv = self._chunk_var(v.name, c_idx)
            xv = self._as_vec_c(x, c_idx)
            self.c_body_lines.append(f"const float64 {cv} = {fmt(xv)};")
        return {"kind": "vec_f32", "c": v.name, "ir": v}

    def _emit_vec_binop(
        self, opn: str, a: Dict[str, Any], b: Dict[str, Any], fmt: Callable[[str, str], str], hint: str
    ) -> Dict[str, Any]:
        v = self._new_tmp(hint, "v64xf32", is_vec=True)
        self.ir_func.ops.append(TPCOp(opn, v, [a["ir"], b["ir"]]))
        for c_idx in self._chunk_iter():
            cv = self._chunk_var(v.name, c_idx)
            av = self._as_vec_c(a, c_idx)
            bv = self._as_vec_c(b, c_idx)
            self.c_body_lines.append(f"const float64 {cv} = {fmt(av, bv)};")
        return {"kind": "vec_f32", "c": v.name, "ir": v}

    def _get_kw(self, call: ast.Call, name: str, pos_idx: int) -> Optional[ast.AST]:
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        if pos_idx < len(call.args):
            return call.args[pos_idx]
        return None

    def _lower_load(self, call: ast.Call, hint: str) -> Dict[str, Any]:
        ptr = self._parse_ptr(call.args[0])
        mask_node = self._get_kw(call, "mask", 1)
        other_node = self._get_kw(call, "other", 2)
        mask = self._lower_expr(mask_node) if mask_node is not None else None
        other_c = "(float64)0.0f"
        if other_node is not None:
            oi = self._lower_expr(other_node)
            other_c = self._as_vec_c(oi, None)
        dt = self.tensor_dtypes[ptr.tensor_name]
        v = self._new_tmp(hint, "v64xf32", is_vec=True)
        attrs = {"tensor": ptr.tensor_name, "dt": dt, "rank": self.tensor_ranks[ptr.tensor_name]}
        self.ir_func.ops.append(TPCOp("vload", v, [self.env[ptr.tensor_name]["ir"]], attrs))
        row_c = ptr.row_expr if ptr.row_expr is not None else "0"

        if dt == "bf16":
            if self.has_reduction:
                for p in range(0, self.nchunks, 2):
                    col_c = f"({ptr.col_base}) + {p * 64}"
                    tmp_eo = f"_{v.name}_eo_{p}"
                    self.c_body_lines.append(
                        f"const float128 {tmp_eo} = go_eo_to_lin128(v_convert_bf16_to_f32_all_b("
                        f"v_bf16_ld_tnsr_b((int5){{{col_c}, {row_c}, 0, 0, 0}}, {ptr.tensor_name})));"
                    )
                    for sub, fld in ((p, "v1"), (p + 1, "v2")):
                        cv = self._chunk_var(v.name, sub)
                        if mask is not None:
                            self.c_body_lines.append(
                                f"const float64 {cv} = v_f32_sel_less_i32_b("
                                f"(int64)({mask['base_c']} + {sub * 64}) + (int64)V_LANE_ID_32, "
                                f"(int64)({mask['lim_c']}), {tmp_eo}.{fld}, {other_c});"
                            )
                        else:
                            self.c_body_lines.append(f"const float64 {cv} = {tmp_eo}.{fld};")
            else:
                # Streaming mode with BF16: use 2-chunk-at-a-time? Even simpler: unpack via scalar/vector pair in 64-lane loop
                # Actually in streaming mode, emit 128-lane pair by checking `_c & 1`? Better: load 128 at `(_c & ~1)*64` and select v1/v2!
                tmp_eo = f"_{v.name}_eo"
                self.c_body_lines.append(
                    f"const float128 {tmp_eo} = go_eo_to_lin128(v_convert_bf16_to_f32_all_b("
                    f"v_bf16_ld_tnsr_b((int5){{({ptr.col_base}) + ((_c & ~1) << 6), {row_c}, 0, 0, 0}}, {ptr.tensor_name})));"
                )
                raw = f"((_c & 1) ? {tmp_eo}.v2 : {tmp_eo}.v1)"
                if mask is not None:
                    self.c_body_lines.append(
                        f"const float64 {v.name} = v_f32_sel_less_i32_b("
                        f"(int64)({mask['base_c']} + (_c << 6)) + (int64)V_LANE_ID_32, "
                        f"(int64)({mask['lim_c']}), {raw}, {other_c});"
                    )
                else:
                    self.c_body_lines.append(f"const float64 {v.name} = {raw};")
        else:
            for c_idx in self._chunk_iter():
                cv = self._chunk_var(v.name, c_idx)
                off = self._chunk_offset_c(c_idx)
                ld = f"v_f32_ld_tnsr_b((int5){{({ptr.col_base}) + {off}, {row_c}, 0, 0, 0}}, {ptr.tensor_name})"
                if mask is not None:
                    self.c_body_lines.append(
                        f"const float64 {cv} = v_f32_sel_less_i32_b("
                        f"(int64)({mask['base_c']} + {off}) + (int64)V_LANE_ID_32, "
                        f"(int64)({mask['lim_c']}), {ld}, {other_c});"
                    )
                else:
                    self.c_body_lines.append(f"const float64 {cv} = {ld};")
        return {"kind": "vec_f32", "c": v.name, "ir": v}

    def _lower_store(self, call: ast.Call) -> None:
        ptr = self._parse_ptr(call.args[0])
        val = self._lower_expr(call.args[1])
        dt = self.tensor_dtypes[ptr.tensor_name]
        self.ir_func.ops.append(
            TPCOp("vstore", None, [self.env[ptr.tensor_name]["ir"], val["ir"]], {"dt": dt})
        )
        row_c = ptr.row_expr if ptr.row_expr is not None else "0"
        if dt == "bf16":
            if self.has_reduction:
                for p in range(0, self.nchunks, 2):
                    col_c = f"({ptr.col_base}) + {p * 64}"
                    v0 = self._as_vec_c(val, p)
                    v1 = self._as_vec_c(val, p + 1)
                    self.c_body_lines.append(
                        f"v_bf16_st_tnsr((int5){{{col_c}, {row_c}, 0, 0, 0}}, {ptr.tensor_name}, "
                        f"v_convert_f32_to_bf16_all_b(go_lin128_to_eo({v0}, {v1})));"
                    )
            else:
                # For streaming BF16 store, pair _c even/odd via a temporary held across loop iterations
                hold = f"_bf_even_{ptr.tensor_name}"
                self.c_pre_lines.append(f"float64 {hold} = (float64)0.0f;")
                vv = self._as_vec_c(val, None)
                self.c_body_lines.append(f"if ((_c & 1) == 0) {{ {hold} = {vv}; }} else {{")
                self.c_body_lines.append(
                    f"    v_bf16_st_tnsr((int5){{({ptr.col_base}) + ((_c - 1) << 6), {row_c}, 0, 0, 0}}, "
                    f"{ptr.tensor_name}, v_convert_f32_to_bf16_all_b(go_lin128_to_eo({hold}, {vv})));"
                )
                self.c_body_lines.append("}")
        else:
            for c_idx in self._chunk_iter():
                off = self._chunk_offset_c(c_idx)
                vv = self._as_vec_c(val, c_idx)
                self.c_body_lines.append(
                    f"v_f32_st_tnsr((int5){{({ptr.col_base}) + {off}, {row_c}, 0, 0, 0}}, {ptr.tensor_name}, {vv});"
                )

    def _emit_tpc_c(self) -> str:
        params = [f"tensor {n}" for n, _ in self.tensor_params]
        params += [f"int {n}" for n, _ in self.scalar_params]
        lines = [
            '#include "open_math.h"',
            f"/* Auto-generated by gaudi-open Triton-to-TPC / MLIR compiler from @{self.name} (lookup=0) */",
            f"void main({', '.join(params)})",
            "{",
            "    const int5 _start = get_index_space_offset();",
            "    const int5 _end   = _start + get_index_space_size();",
        ]
        # Reinterpret float SRF scalars from IEEE-754 int bits
        for n, ty in self.scalar_params:
            if ty == "f32":
                lines.append(f"    const float _f_{n} = go_u32_as_f32((unsigned int){n});")
        lines.append("    for (int _pid1 = _start[1]; _pid1 < _end[1]; ++_pid1) {")
        lines.append("        for (int _pid0 = _start[0]; _pid0 < _end[0]; ++_pid0) {")
        lines.append("            (void)_pid1;")
        for l in self.c_pre_lines:
            lines.append(f"            {l}")
        if self.has_reduction:
            for l in self.c_body_lines:
                lines.append(f"            {l}")
        else:
            lines.append(f"            for (int _c = 0; _c < {self.nchunks}; ++_c) {{")
            for l in self.c_body_lines:
                lines.append(f"                {l}")
            lines.append("            }")
        lines.append("        }")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines) + "\n"


class JITFunction:
    """Compiled `@triton_tpc.jit` kernel handle with Triton `kernel[grid](...)` launch syntax."""

    def __init__(self, fn: Callable):
        self.fn = fn
        self.__name__ = fn.__name__
        self._sig = inspect.signature(fn)
        self._cache: Dict[str, TPCCompileResult] = {}

    def _classify_args(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], Dict[str, Any], List[torch.Tensor], List[int]]:
        bound = self._sig.bind(*args, **kwargs)
        bound.apply_defaults()
        tensor_params: List[Tuple[str, str]] = []
        scalar_params: List[Tuple[str, str]] = []
        constexprs: Dict[str, Any] = {}
        tensor_vals: List[torch.Tensor] = []
        srf_vals: List[int] = []

        ann = self.fn.__annotations__
        for name, val in bound.arguments.items():
            a = ann.get(name, None)
            is_ce = a is not None and ("constexpr" in str(a))
            if isinstance(val, torch.Tensor):
                dt = "bf16" if val.dtype == torch.bfloat16 else "f32"
                tensor_params.append((name, dt))
                tensor_vals.append(val.contiguous())
            elif is_ce:
                constexprs[name] = val
            elif isinstance(val, float):
                scalar_params.append((name, "f32"))
                srf_vals.append(_f32_to_u32(val))
            elif isinstance(val, int):
                scalar_params.append((name, "i32"))
                srf_vals.append(int(val) & 0xFFFFFFFF)
            else:
                constexprs[name] = val
        return tensor_params, scalar_params, constexprs, tensor_vals, srf_vals

    def _compile_for(self, args: Tuple[Any, ...], kwargs: Dict[str, Any], register_hw: bool = True) -> Tuple[TPCCompileResult, List[torch.Tensor], List[int]]:
        from .. import _C

        tensor_params, scalar_params, constexprs, tensor_vals, srf_vals = self._classify_args(args, kwargs)
        src = inspect.getsource(self.fn)
        key_str = repr((self.__name__, src, tensor_params, scalar_params, sorted(constexprs.items())))
        cache_key = hashlib.sha256(key_str.encode()).hexdigest()[:16]

        if cache_key in self._cache:
            res = self._cache[cache_key]
            if register_hw and res.kernel_va == 0:
                res.kernel_va = _C.register_kernel_mem(f"triton_{self.__name__}_{cache_key}", res.binary)
            return res, tensor_vals, srf_vals

        parser = _TritonToTPCParser(self.fn, tensor_params, scalar_params, constexprs)
        mlir_ir, tpc_c_src = parser.compile()

        cache_dir = Path(os.environ.get("GAUDI_OPEN_TRITON_CACHE", Path.home() / ".cache" / "gaudi_open" / "triton_tpc")) / f"{self.__name__}_{cache_key}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / "kernel.bin"
        meta_path = cache_dir / "lookup_count.txt"
        c_path = cache_dir / "kernel.c"
        mlir_path = cache_dir / "kernel.mlir"

        if bin_path.is_file() and meta_path.is_file() and c_path.is_file() and c_path.read_text() == tpc_c_src:
            binary = bin_path.read_bytes()
            lookup_count = int(meta_path.read_text().strip())
        else:
            tpc_clang, objcopy, objdump, inc_dir = _find_tpc_toolchain()
            c_path.write_text(tpc_c_src)
            mlir_path.write_text(mlir_ir)
            obj_path = cache_dir / "kernel.o"
            cmd = [
                tpc_clang,
                "-march=gaudi2",
                "-O2",
                "-vlm", "80",
                f"-I{inc_dir}",
                "-c", str(c_path),
                "-o", str(obj_path),
            ]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(
                    f"tpc-clang compilation failed for @triton_tpc.jit `{self.__name__}`:\n{p.stderr}\n--- Generated TPC-C ---\n{tpc_c_src}"
                )
            subprocess.run([objcopy, "-O", "binary", "-j", ".text", str(obj_path), str(bin_path)], check=True)
            binary = bin_path.read_bytes()

            lookup_count = 0
            if objdump:
                dp = subprocess.run(
                    [objdump, "--triple=tpc", "--mcpu=gaudi2", "-d", str(obj_path)],
                    capture_output=True, text=True,
                )
                if dp.returncode == 0:
                    lookup_count = sum(1 for ln in dp.stdout.splitlines() if "lookup" in ln.lower())
                    if lookup_count > 0:
                        raise RuntimeError(
                            f"Triton-to-TPC audit FAILED: kernel `{self.__name__}` emitted {lookup_count} lookup instructions!"
                        )
            meta_path.write_text(str(lookup_count))

        kernel_va = _C.register_kernel_mem(f"triton_{self.__name__}_{cache_key}", binary) if register_hw else 0
        res = TPCCompileResult(
            name=self.__name__,
            cache_key=cache_key,
            mlir_ir=mlir_ir,
            tpc_c_src=tpc_c_src,
            binary=binary,
            kernel_va=kernel_va,
            lookup_count=lookup_count,
            tensor_param_names=[n for n, _ in tensor_params],
            scalar_param_names=[n for n, _ in scalar_params],
            scalar_param_types=[ty for _, ty in scalar_params],
            tensor_ranks=dict(parser.tensor_ranks),
            block_size=parser.block_size,
        )
        self._cache[cache_key] = res
        return res, tensor_vals, srf_vals

    @staticmethod
    def _build_dims(res: TPCCompileResult, tensor_vals: List[torch.Tensor]) -> List[List[int]]:
        dims: List[List[int]] = []
        for name, t in zip(res.tensor_param_names, tensor_vals):
            rank = res.tensor_ranks.get(name, 1)
            if rank == 2 and t.dim() >= 2:
                cols = int(t.shape[-1])
                rows = int(t.numel() // max(cols, 1))
                dims.append([cols, rows, 1, 1, 1])
            else:
                dims.append([int(t.numel()), 1, 1, 1, 1])
        return dims

    @staticmethod
    def _resolve_grid(grid: Any, constexprs: Dict[str, Any]) -> List[int]:
        if callable(grid):
            g = grid(constexprs)
        else:
            g = grid
        if isinstance(g, int):
            return [g, 1, 1]
        gl = [int(x) for x in g]
        while len(gl) < 3:
            gl.append(1)
        return gl[:3]

    def __getitem__(self, grid: Any) -> Callable[..., float]:
        def launcher(*args: Any, **kwargs: Any) -> float:
            from .. import _C

            res, tensor_vals, srf_vals = self._compile_for(args, kwargs, register_hw=True)
            dims = self._build_dims(res, tensor_vals)
            # Build meta dict for grid lambdas
            _, _, constexprs, _, _ = self._classify_args(args, kwargs)
            g = self._resolve_grid(grid, constexprs)
            return float(_C.launch_custom_tpc(res.kernel_va, tensor_vals, dims, srf_vals, g))

        return launcher

    def emit_to_plan(self, plan_builder: Any, grid: Any, *args: Any, **kwargs: Any) -> TPCCompileResult:
        """Embed this compiled `@triton_tpc.jit` kernel directly into a `.gplan` PlanBuilder."""
        res, tensor_vals, srf_vals = self._compile_for(args, kwargs, register_hw=True)
        dims = self._build_dims(res, tensor_vals)
        _, _, constexprs, _, _ = self._classify_args(args, kwargs)
        g = self._resolve_grid(grid, constexprs)
        plan_builder.emit_custom_tpc(res.kernel_va, tensor_vals, dims, srf_vals, g)
        return res

    def inspect_mlir(self, *args: Any, **kwargs: Any) -> str:
        res, _, _ = self._compile_for(args, kwargs, register_hw=False)
        return res.mlir_ir

    def inspect_tpc_c(self, *args: Any, **kwargs: Any) -> str:
        res, _, _ = self._compile_for(args, kwargs, register_hw=False)
        return res.tpc_c_src


def jit(fn: Callable) -> JITFunction:
    """Compile a Python `@triton_tpc.jit` kernel to pure-ALU (`lookup=0`) Gaudi2 TPC machine code."""
    return JITFunction(fn)
