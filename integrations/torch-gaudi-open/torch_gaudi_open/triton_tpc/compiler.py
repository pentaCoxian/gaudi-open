# SPDX-License-Identifier: MIT
"""Open-Source Triton-to-TPC / MLIR Kernel Compiler for Intel Gaudi2 (HL-225).

Compiles Python `@triton_tpc.jit` kernels through a 3-stage pipeline:
  1. Python AST -> Typed SSA `tpc` MLIR-dialect IR (`TPCFunc`, inspectable via `.inspect_mlir()`)
     - Supports `for` / `tl.range` loop tiling, mutable loop-carried accumulators, `tl.zeros`/`tl.full`,
       vector reductions (`tl.sum`/`max`/`min`), causal masks (`<=`, `<`, `>=`, `>`), and pure-ALU math.
     - Supports `tl.dot` 4-DCORE MME lowering (2D GEMM + 3D/4D BMM) fused with compiled pure-ALU
       24-TPC stages (`tl.softmax`, SwiGLU, bias/residual epilogues) into ONE persistent `.gplan`!
  2. `tpc` IR   -> Pure-ALU Gaudi2 TPC-C (`#include "open_math.h"`, zero LUT dependencies)
  3. `tpc-clang -march=gaudi2 -O2 -vlm 80` + `llvm-objcopy` + automatic `llvm-objdump` `lookup=0` audit
     -> Dynamic registration via `go_register_kernel_mem` -> Eager execution, `.gplan` embedding,
        and `@triton_tpc.autotune` hardware benchmarking on Gaudi2 HL-225!
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import shutil
import statistics
import struct
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

from .ir import TPCFunc, TPCOp, TPCValue
from .language import Config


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


def _compile_tpc_c_cached(name: str, tpc_c_src: str, mlir_ir: str, cache_key: str) -> Tuple[bytes, int]:
    """Compile TPC-C to Gaudi2 binary via tpc-clang, audit lookup=0, and cache on disk."""
    cache_dir = (
        Path(os.environ.get("GAUDI_OPEN_TRITON_CACHE", Path.home() / ".cache" / "gaudi_open" / "triton_tpc"))
        / f"{name}_{cache_key}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "kernel.bin"
    meta_path = cache_dir / "lookup_count.txt"
    c_path = cache_dir / "kernel.c"
    mlir_path = cache_dir / "kernel.mlir"

    if bin_path.is_file() and meta_path.is_file() and c_path.is_file() and c_path.read_text() == tpc_c_src:
        return bin_path.read_bytes(), int(meta_path.read_text().strip())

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
            f"tpc-clang compilation failed for @triton_tpc.jit `{name}`:\n{p.stderr}\n--- Generated TPC-C ---\n{tpc_c_src}"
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
                    f"Triton-to-TPC audit FAILED: kernel `{name}` emitted {lookup_count} lookup instructions!"
                )
    meta_path.write_text(str(lookup_count))
    return binary, lookup_count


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
class HybridCompileResult:
    """Result of compiling a `tl.dot`-containing `@triton_tpc.jit` kernel to a single MME+TPC `.gplan`."""

    name: str
    cache_key: str
    mlir_ir: str
    n_mme_ops: int
    n_tpc_stages: int
    lookup_count: int
    tpc_c_sources: List[str] = field(default_factory=list)
    plan: Any = None
    intermediates: List[torch.Tensor] = field(default_factory=list)


@dataclass
class _PtrExpr:
    tensor_name: str
    row_expr: Optional[str]  # C scalar expr for dim1 (None -> 0)
    col_base: str            # C scalar expr for dim0 base (before chunk offset)


def _is_tl_call_static(node: ast.AST, fn_name: str) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == fn_name:
        if isinstance(node.func.value, ast.Name) and node.func.value.id in ("tl", "triton_language"):
            return True
    return False


def _ast_has_tl_dot(fdef: ast.FunctionDef) -> bool:
    return any(_is_tl_call_static(n, "dot") for n in ast.walk(fdef))


class _TritonToTPCParser:
    """Lowers a Triton-style Python AST (including `for`-loop tiling) into typed `tpc` MLIR IR & Gaudi2 TPC-C."""

    def __init__(
        self,
        fn: Callable,
        tensor_params: List[Tuple[str, str]],
        scalar_params: List[Tuple[str, str]],
        constexprs: Dict[str, Any],
    ):
        self.fn = fn
        self.name = fn.__name__
        self.tensor_params = tensor_params
        self.tensor_dtypes = dict(tensor_params)
        self.scalar_params = scalar_params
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
        self.has_for_loop = any(isinstance(n, ast.For) for n in ast.walk(fdef))
        self.unroll_chunks = self.has_reduction or self.has_for_loop
        if self.unroll_chunks and self.nchunks > 16:
            raise ValueError(
                f"Reduction / tiled-loop kernels support BLOCK <= 1024 on Gaudi2 VRF/VLM (got {self.block_size})"
            )

        self.mutated_vars: Set[str] = self._detect_mutated_vars(fdef)
        self.declared_mut: Set[str] = set()
        self.loop_depth = 0
        self._mlir_indent = 2

        self.ir_func = TPCFunc(
            name=self.name,
            tensor_params=tensor_params,
            scalar_params=scalar_params,
            constexprs=constexprs,
            block_size=self.block_size,
        )
        self._tmp_id = 0
        self.env: Dict[str, Dict[str, Any]] = {}
        for k, v in self.constexprs.items():
            self.env[k] = {"kind": "const", "val": v, "ir": TPCValue(str(v), "i32")}
        for n, dt in self.tensor_params:
            self.env[n] = {"kind": "tensor", "dt": dt, "ir": TPCValue(n, f"tensor<{dt}>")}
        for n, ty in self.scalar_params:
            k = "scalar_f32" if ty == "f32" else "scalar_i32"
            c_name = f"_f_{n}" if ty == "f32" else n
            self.env[n] = {"kind": k, "c": c_name, "ir": TPCValue(n, ty)}

        self.c_pre_lines: List[str] = []
        self.c_body_lines: List[str] = []

    def _emit_scalar_line(self, line: str) -> None:
        if self.unroll_chunks:
            pad = "    " * self.loop_depth
            self.c_body_lines.append(f"{pad}{line}")
        else:
            self.c_pre_lines.append(line)

    def _emit_body_line(self, line: str) -> None:
        pad = "    " * self.loop_depth if self.unroll_chunks else ""
        self.c_body_lines.append(f"{pad}{line}")

    def _emit_op(self, opcode: str, result: Optional[TPCValue], operands: List[Any], attrs: Optional[dict] = None) -> None:
        self.ir_func.ops.append(
            TPCOp(opcode, result, operands, attrs or {}, indent=self._mlir_indent)
        )

    def _new_tmp(self, prefix: str, ty: str, is_vec: bool = False) -> TPCValue:
        self._tmp_id += 1
        return TPCValue(f"{prefix}{self._tmp_id}", ty, is_vec=is_vec)

    def _detect_mutated_vars(self, fdef: ast.FunctionDef) -> Set[str]:
        """Identify variables assigned more than once or mutated inside a `for` loop."""
        counts: Dict[str, int] = {}
        in_for: Set[str] = set()

        def walk_stmts(stmts: List[ast.stmt], inside_for: bool) -> None:
            for s in stmts:
                if isinstance(s, ast.Assign):
                    for tgt in s.targets:
                        if isinstance(tgt, ast.Name):
                            counts[tgt.id] = counts.get(tgt.id, 0) + 1
                            if inside_for:
                                in_for.add(tgt.id)
                elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                    counts[s.target.id] = counts.get(s.target.id, 0) + 2
                    in_for.add(s.target.id)
                elif isinstance(s, ast.For):
                    walk_stmts(s.body, True)

        walk_stmts(fdef.body, False)
        return {k for k, c in counts.items() if c > 1 and k in in_for}

    def _detect_block_size(self, fdef: ast.FunctionDef) -> int:
        for node in ast.walk(fdef):
            if isinstance(node, ast.Call) and self._is_tl_call(node, "arange"):
                if len(node.args) == 2:
                    hi = self._eval_const_ast(node.args[1])
                    if isinstance(hi, int):
                        return hi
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
        return _is_tl_call_static(node, fn_name)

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
                continue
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

            if target in self.mutated_vars:
                # Promote mutable constant/scalar float to mutable broadcast_f32 register so loop-carried
                # online-softmax/reduction accumulators (e.g. m_i = -1e9; m_i = tl.maximum(...)) share 1 type!
                if target not in self.declared_mut:
                    self.declared_mut.add(target)
                    if info["kind"] in ("const", "scalar_f32", "broadcast_f32"):
                        cname = f"_mut_{target}"
                        init_c = self._as_vec_c(info, None)
                        self._emit_body_line(f"float64 {cname} = {init_c};")
                        v = TPCValue(cname, "v64xf32", is_vec=True)
                        self.env[target] = {"kind": "broadcast_f32", "c": cname, "ir": v, "mut": True}
                        return
                    if info["kind"] == "vec_f32":
                        cname = f"_mut_{target}"
                        for c_idx in self._chunk_iter():
                            cv = self._chunk_var(cname, c_idx)
                            iv = self._as_vec_c(info, c_idx)
                            self._emit_body_line(f"float64 {cv} = {iv};")
                        v = TPCValue(cname, "v64xf32", is_vec=True)
                        self.env[target] = {"kind": "vec_f32", "c": cname, "ir": v, "mut": True}
                        return
                else:
                    prev = self.env[target]
                    if prev["kind"] == "broadcast_f32":
                        rhs_c = self._as_vec_c(info, None)
                        self._emit_body_line(f"{prev['c']} = {rhs_c};")
                        return
                    if prev["kind"] == "vec_f32":
                        for c_idx in self._chunk_iter():
                            cv = self._chunk_var(prev["c"], c_idx)
                            rv = self._as_vec_c(info, c_idx)
                            self._emit_body_line(f"{cv} = {rv};")
                        return

            self.env[target] = info
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            target = stmt.target.id
            if target not in self.env:
                raise NameError(f"Augmented assignment to undefined variable: {target}")
            fake_bin = ast.BinOp(left=ast.Name(id=target, ctx=ast.Load()), op=stmt.op, right=stmt.value)
            info = self._lower_expr(fake_bin, hint=f"{target}_upd")
            prev = self.env[target]
            if prev.get("mut") and prev["kind"] == "vec_f32":
                for c_idx in self._chunk_iter():
                    cv = self._chunk_var(prev["c"], c_idx)
                    rv = self._as_vec_c(info, c_idx)
                    self._emit_body_line(f"{cv} = {rv};")
            elif prev.get("mut") and prev["kind"] == "broadcast_f32":
                self._emit_body_line(f"{prev['c']} = {self._as_vec_c(info, None)};")
            else:
                self.env[target] = info
        elif isinstance(stmt, ast.For):
            self._lower_for(stmt)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and self._is_tl_call(stmt.value, "store"):
            self._lower_store(stmt.value)
        else:
            raise NotImplementedError(f"Unsupported statement in Triton-to-TPC: {ast.dump(stmt)}")

    def _lower_for(self, stmt: ast.For) -> None:
        if not isinstance(stmt.target, ast.Name):
            raise NotImplementedError("for-loop target must be a simple variable name")
        iv_name = stmt.target.id
        it = stmt.iter
        is_range = (
            isinstance(it, ast.Call)
            and (
                (isinstance(it.func, ast.Name) and it.func.id == "range")
                or self._is_tl_call(it, "range")
            )
        )
        if not is_range:
            raise NotImplementedError(f"Triton-to-TPC for-loop requires range(...) or tl.range(...), got {ast.dump(it)}")
        if len(it.args) == 1:
            lo_info = {"kind": "const", "val": 0, "ir": TPCValue("0", "i32")}
            hi_info = self._lower_expr(it.args[0])
            st_info = {"kind": "const", "val": 1, "ir": TPCValue("1", "i32")}
        elif len(it.args) == 2:
            lo_info = self._lower_expr(it.args[0])
            hi_info = self._lower_expr(it.args[1])
            st_info = {"kind": "const", "val": 1, "ir": TPCValue("1", "i32")}
        elif len(it.args) == 3:
            lo_info = self._lower_expr(it.args[0])
            hi_info = self._lower_expr(it.args[1])
            st_info = self._lower_expr(it.args[2])
        else:
            raise ValueError("range() expects 1..3 positional arguments")

        lo_c = self._as_scalar_i32_c(lo_info)
        hi_c = self._as_scalar_i32_c(hi_info)
        st_c = self._as_scalar_i32_c(st_info)
        c_iv = f"_iv_{iv_name}_{self._tmp_id}"
        self._tmp_id += 1
        iv_val = TPCValue(iv_name, "i32")

        self._emit_op("for_begin", None, [lo_info["ir"], hi_info["ir"], st_info["ir"]], {"iv": iv_name})
        self._mlir_indent += 1
        self._emit_body_line(f"for (int {c_iv} = ({lo_c}); {c_iv} < ({hi_c}); {c_iv} += ({st_c})) {{")
        self.loop_depth += 1

        saved_iv = self.env.get(iv_name)
        pre_declared_mut = set(self.declared_mut)
        pre_env_keys = set(self.env.keys())
        self.env[iv_name] = {"kind": "scalar_i32", "c": c_iv, "ir": iv_val}
        for bstmt in stmt.body:
            self._lower_stmt(bstmt)
        # Drop loop-local mutable declarations when exiting C block scope so subsequent loops
        # reusing the same Python variable name (e.g. `x = tl.load(...)`) re-declare cleanly.
        for local_mut in list(self.declared_mut - pre_declared_mut):
            self.declared_mut.discard(local_mut)
            if local_mut not in pre_env_keys:
                self.env.pop(local_mut, None)
        if saved_iv is not None:
            self.env[iv_name] = saved_iv
        else:
            self.env.pop(iv_name, None)

        self.loop_depth -= 1
        self._emit_body_line("}")
        self._mlir_indent -= 1
        self._emit_op("for_end", None, [])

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
            if isinstance(t, ast.Name) and t.id in self.env and self.env[t.id]["kind"] == "arange":
                col_bases.append(self.env[t.id]["base_c"])
                continue
            if isinstance(t, ast.BinOp) and isinstance(t.op, ast.Mult):
                li = self._lower_expr(t.left)
                ri = self._lower_expr(t.right)
                if li["kind"] == "scalar_i32" and ri["kind"] in ("scalar_i32", "const"):
                    row_expr = li["c"]
                    continue
                if ri["kind"] == "scalar_i32" and li["kind"] in ("scalar_i32", "const"):
                    row_expr = ri["c"]
                    continue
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

    def _sel_mask_c(self, mask: Dict[str, Any], off: str, xv: str, yv: str) -> str:
        lhs_v = f"(int64)({mask['base_c']} + {off}) + (int64)V_LANE_ID_32"
        rhs_v = f"(int64)({mask['lim_c']})"
        op = mask.get("cmp", "lt")
        if op == "lt":
            return f"v_f32_sel_less_i32_b({lhs_v}, {rhs_v}, {xv}, {yv})"
        if op == "le":
            return f"v_f32_sel_leq_i32_b({lhs_v}, {rhs_v}, {xv}, {yv})"
        if op == "gt":
            return f"v_f32_sel_grt_i32_b({lhs_v}, {rhs_v}, {xv}, {yv})"
        if op == "ge":
            return f"v_f32_sel_geq_i32_b({lhs_v}, {rhs_v}, {xv}, {yv})"
        if op == "eq":
            return f"v_f32_sel_eq_i32_b({lhs_v}, {rhs_v}, {xv}, {yv})"
        if op == "and":
            inner = self._sel_mask_c(mask["right"], off, xv, yv)
            return self._sel_mask_c(mask["left"], off, inner, yv)
        raise NotImplementedError(f"Unsupported mask cmp op: {op}")

    def _lower_expr(self, node: ast.AST, hint: str = "t") -> Dict[str, Any]:
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, (int, float)):
                ty = "f32" if isinstance(v, float) else "i32"
                return {"kind": "const", "val": v, "ir": TPCValue(str(v), ty)}
            raise NotImplementedError(f"Unsupported constant: {v!r}")

        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise NameError(f"Undefined variable in @triton_tpc.jit kernel: {node.id}")
            return self.env[node.id]

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            cval = self._eval_const_ast(node)
            if cval is not None:
                return {"kind": "const", "val": cval, "ir": TPCValue(str(cval), "f32" if isinstance(cval, float) else "i32")}
            x = self._lower_expr(node.operand)
            if x["kind"] == "broadcast_f32":
                v = self._new_tmp(hint, "v64xf32", is_vec=True)
                self._emit_op("neg", v, [x["ir"]])
                self._emit_body_line(f"const float64 {v.name} = -({x['c']});")
                return {"kind": "broadcast_f32", "c": v.name, "ir": v}
            if x["kind"] == "vec_f32":
                return self._emit_vec_unary("neg", x, lambda s: f"(-({s}))", hint)
            if x["kind"] == "scalar_f32":
                v = self._new_tmp(hint, "f32")
                self._emit_op("neg", v, [x["ir"]])
                self._emit_scalar_line(f"const float {v.name} = -({x['c']});")
                return {"kind": "scalar_f32", "c": v.name, "ir": v}
            v = self._new_tmp(hint, "i32")
            self._emit_op("neg", v, [x["ir"]])
            self._emit_scalar_line(f"const int {v.name} = -({x['c']});")
            return {"kind": "scalar_i32", "c": v.name, "ir": v}

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise NotImplementedError("Chained comparisons not supported")
            lhs = self._lower_expr(node.left)
            rhs = self._lower_expr(node.comparators[0])
            op = node.ops[0]
            cmp_map = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq"}
            if lhs["kind"] == "arange" and type(op) in cmp_map:
                cmp_k = cmp_map[type(op)]
                lim_c = self._as_scalar_i32_c(rhs)
                v = self._new_tmp(hint, "v64xi1", is_vec=True)
                self._emit_op(f"cmp_{cmp_k}", v, [lhs["ir"], rhs["ir"]])
                return {"kind": "mask", "cmp": cmp_k, "base_c": lhs["base_c"], "lim_c": lim_c, "ir": v}
            raise NotImplementedError(f"Unsupported comparison in Triton-to-TPC: {ast.dump(node)}")

        if isinstance(node, ast.BinOp):
            cval = self._eval_const_ast(node)
            if cval is not None:
                return {"kind": "const", "val": cval, "ir": TPCValue(str(cval), "f32" if isinstance(cval, float) else "i32")}
            lhs = self._lower_expr(node.left)
            rhs = self._lower_expr(node.right)

            # Bitwise AND of two masks (e.g. (offs < N) & (offs <= row))
            if isinstance(node.op, ast.BitAnd) and lhs["kind"] == "mask" and rhs["kind"] == "mask":
                v = self._new_tmp(hint, "v64xi1", is_vec=True)
                self._emit_op("mask_and", v, [lhs["ir"], rhs["ir"]])
                return {"kind": "mask", "cmp": "and", "left": lhs, "right": rhs, "ir": v}

            if isinstance(node.op, ast.Add) and (lhs["kind"] == "arange" or rhs["kind"] == "arange"):
                ar, sc = (lhs, rhs) if lhs["kind"] == "arange" else (rhs, lhs)
                sc_c = self._as_scalar_i32_c(sc)
                base_c = f"({ar['base_c']} + {sc_c})" if ar["base_c"] != "0" else sc_c
                v = self._new_tmp(hint, "v64xi32", is_vec=True)
                self._emit_op("add", v, [lhs["ir"], rhs["ir"]])
                return {"kind": "arange", "base_c": base_c, "ir": v}

            if lhs["kind"] in ("scalar_i32", "const") and rhs["kind"] in ("scalar_i32", "const") and not (
                (lhs["kind"] == "const" and isinstance(lhs["val"], float))
                or (rhs["kind"] == "const" and isinstance(rhs["val"], float))
                or isinstance(node.op, ast.Div)
            ):
                op_sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "/"}.get(type(node.op))
                if op_sym is None:
                    raise NotImplementedError(f"Unsupported int binop: {type(node.op)}")
                v = self._new_tmp(hint, "i32")
                self._emit_op(type(node.op).__name__.lower(), v, [lhs["ir"], rhs["ir"]])
                lc, rc = self._as_scalar_i32_c(lhs), self._as_scalar_i32_c(rhs)
                if op_sym == "/":
                    self._emit_scalar_line(f"const int {v.name} = go_idiv({lc}, {rc});")
                else:
                    self._emit_scalar_line(f"const int {v.name} = ({lc}) {op_sym} ({rc});")
                return {"kind": "scalar_i32", "c": v.name, "ir": v}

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
                    self._emit_op(opn, v, [lhs["ir"], rhs["ir"]])
                    self._emit_body_line(f"const float64 {v.name} = {expr};")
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
                    self._emit_op(opn, v, [lhs["ir"], rhs["ir"]])
                    self._emit_scalar_line(f"const float {v.name} = {expr};")
                    return {"kind": "scalar_f32", "c": v.name, "ir": v}

            if isinstance(node.op, ast.Add):
                return self._emit_vec_binop("vadd", lhs, rhs, lambda a, b: f"({a} + {b})", hint)
            if isinstance(node.op, ast.Sub):
                return self._emit_vec_binop("vsub", lhs, rhs, lambda a, b: f"({a} - {b})", hint)
            if isinstance(node.op, ast.Mult):
                return self._emit_vec_binop("vmul", lhs, rhs, lambda a, b: f"({a} * {b})", hint)
            if isinstance(node.op, ast.Div):
                return self._emit_vec_binop("vdiv", lhs, rhs, lambda a, b: f"({a} * go_rcp({b}))", hint)
            raise NotImplementedError(f"Unsupported vector binop: {type(node.op)}")

        if isinstance(node, ast.Call):
            if self._is_tl_call(node, "program_id"):
                axis = int(self._eval_const_ast(node.args[0]))
                v = self._new_tmp(hint, "i32")
                self._emit_op("program_id", v, [axis])
                return {"kind": "scalar_i32", "c": f"_pid{axis}", "ir": v}

            if self._is_tl_call(node, "arange"):
                v = self._new_tmp(hint, "v64xi32", is_vec=True)
                self._emit_op("arange", v, [0, self.block_size])
                return {"kind": "arange", "base_c": "0", "ir": v}

            if self._is_tl_call(node, "zeros") or self._is_tl_call(node, "full"):
                fill_val = 0.0
                if self._is_tl_call(node, "full") and len(node.args) >= 2:
                    fv = self._eval_const_ast(node.args[1])
                    fill_val = float(fv) if fv is not None else 0.0
                v = self._new_tmp(hint, "v64xf32", is_vec=True)
                self._emit_op("zeros" if fill_val == 0.0 else "full", v, [fill_val], {"block": self.block_size})
                for c_idx in self._chunk_iter():
                    cv = self._chunk_var(v.name, c_idx)
                    self._emit_body_line(f"const float64 {cv} = (float64)({fill_val:.9e}f);")
                return {"kind": "vec_f32", "c": v.name, "ir": v}

            if self._is_tl_call(node, "load"):
                return self._lower_load(node, hint)

            if self._is_tl_call(node, "where"):
                cond = self._lower_expr(node.args[0])
                x = self._lower_expr(node.args[1])
                y = self._lower_expr(node.args[2])
                if cond["kind"] != "mask":
                    raise NotImplementedError("tl.where condition must be a mask expression")
                v = self._new_tmp(hint, "v64xf32", is_vec=True)
                self._emit_op("vselect", v, [cond["ir"], x["ir"], y["ir"]])
                for c_idx in self._chunk_iter():
                    cv = self._chunk_var(v.name, c_idx)
                    off = self._chunk_offset_c(c_idx)
                    xv = self._as_vec_c(x, c_idx)
                    yv = self._as_vec_c(y, c_idx)
                    self._emit_body_line(f"const float64 {cv} = {self._sel_mask_c(cond, off, xv, yv)};")
                return {"kind": "vec_f32", "c": v.name, "ir": v}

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
                        self._emit_op(opn, v, [x["ir"]])
                        self._emit_body_line(f"const float64 {v.name} = {fmt(x['c'])};")
                        return {"kind": "broadcast_f32", "c": v.name, "ir": v}
                    return self._emit_vec_unary(opn, x, fmt, hint)

            if self._is_tl_call(node, "maximum") or self._is_tl_call(node, "minimum"):
                is_max = self._is_tl_call(node, "maximum")
                opn = "vmax" if is_max else "vmin"
                fn_c = "v_f32_max_b" if is_max else "v_f32_min_b"
                a, b = self._lower_expr(node.args[0]), self._lower_expr(node.args[1])
                if a["kind"] != "vec_f32" and b["kind"] != "vec_f32":
                    v = self._new_tmp(hint, "v64xf32", is_vec=True)
                    self._emit_op(opn, v, [a["ir"], b["ir"]])
                    self._emit_body_line(f"const float64 {v.name} = {fn_c}({self._as_vec_c(a, None)}, {self._as_vec_c(b, None)});")
                    return {"kind": "broadcast_f32", "c": v.name, "ir": v}
                return self._emit_vec_binop(opn, a, b, lambda x, y: f"{fn_c}({x}, {y})", hint)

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
                    self._emit_op(opn, v, [x["ir"]], {"axis": 0})
                    acc = self._chunk_var(x["c"], 0)
                    for ci in range(1, self.nchunks):
                        acc = comb(acc, self._chunk_var(x["c"], ci))
                    self._emit_body_line(f"const float64 {v.name} = {red_fn}({acc});")
                    return {"kind": "broadcast_f32", "c": v.name, "ir": v}

        raise NotImplementedError(f"Unsupported expression in Triton-to-TPC: {ast.dump(node)}")

    def _chunk_iter(self) -> List[Optional[int]]:
        if self.unroll_chunks:
            return list(range(self.nchunks))
        return [None]

    def _emit_vec_unary(self, opn: str, x: Dict[str, Any], fmt: Callable[[str], str], hint: str) -> Dict[str, Any]:
        v = self._new_tmp(hint, "v64xf32", is_vec=True)
        self._emit_op(opn, v, [x["ir"]])
        for c_idx in self._chunk_iter():
            cv = self._chunk_var(v.name, c_idx)
            xv = self._as_vec_c(x, c_idx)
            self._emit_body_line(f"const float64 {cv} = {fmt(xv)};")
        return {"kind": "vec_f32", "c": v.name, "ir": v}

    def _emit_vec_binop(
        self, opn: str, a: Dict[str, Any], b: Dict[str, Any], fmt: Callable[[str, str], str], hint: str
    ) -> Dict[str, Any]:
        v = self._new_tmp(hint, "v64xf32", is_vec=True)
        self._emit_op(opn, v, [a["ir"], b["ir"]])
        for c_idx in self._chunk_iter():
            cv = self._chunk_var(v.name, c_idx)
            av = self._as_vec_c(a, c_idx)
            bv = self._as_vec_c(b, c_idx)
            self._emit_body_line(f"const float64 {cv} = {fmt(av, bv)};")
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
        self._emit_op("vload", v, [self.env[ptr.tensor_name]["ir"]], attrs)
        row_c = ptr.row_expr if ptr.row_expr is not None else "0"

        if dt == "bf16":
            if self.unroll_chunks:
                for p in range(0, self.nchunks, 2):
                    col_c = f"({ptr.col_base}) + {p * 64}"
                    tmp_eo = f"_{v.name}_eo_{p}"
                    self._emit_body_line(
                        f"const float128 {tmp_eo} = go_eo_to_lin128(v_convert_bf16_to_f32_all_b("
                        f"v_bf16_ld_tnsr_b((int5){{{col_c}, {row_c}, 0, 0, 0}}, {ptr.tensor_name})));"
                    )
                    for sub, fld in ((p, "v1"), (p + 1, "v2")):
                        cv = self._chunk_var(v.name, sub)
                        if mask is not None:
                            self._emit_body_line(
                                f"const float64 {cv} = {self._sel_mask_c(mask, str(sub * 64), f'{tmp_eo}.{fld}', other_c)};"
                            )
                        else:
                            self._emit_body_line(f"const float64 {cv} = {tmp_eo}.{fld};")
            else:
                tmp_eo = f"_{v.name}_eo"
                self._emit_body_line(
                    f"const float128 {tmp_eo} = go_eo_to_lin128(v_convert_bf16_to_f32_all_b("
                    f"v_bf16_ld_tnsr_b((int5){{({ptr.col_base}) + ((_c & ~1) << 6), {row_c}, 0, 0, 0}}, {ptr.tensor_name})));"
                )
                raw = f"((_c & 1) ? {tmp_eo}.v2 : {tmp_eo}.v1)"
                if mask is not None:
                    self._emit_body_line(
                        f"const float64 {v.name} = {self._sel_mask_c(mask, '(_c << 6)', raw, other_c)};"
                    )
                else:
                    self._emit_body_line(f"const float64 {v.name} = {raw};")
        else:
            for c_idx in self._chunk_iter():
                cv = self._chunk_var(v.name, c_idx)
                off = self._chunk_offset_c(c_idx)
                ld = f"v_f32_ld_tnsr_b((int5){{({ptr.col_base}) + {off}, {row_c}, 0, 0, 0}}, {ptr.tensor_name})"
                if mask is not None:
                    self._emit_body_line(f"const float64 {cv} = {self._sel_mask_c(mask, off, ld, other_c)};")
                else:
                    self._emit_body_line(f"const float64 {cv} = {ld};")
        return {"kind": "vec_f32", "c": v.name, "ir": v}

    def _lower_store(self, call: ast.Call) -> None:
        ptr = self._parse_ptr(call.args[0])
        val = self._lower_expr(call.args[1])
        dt = self.tensor_dtypes[ptr.tensor_name]
        self._emit_op("vstore", None, [self.env[ptr.tensor_name]["ir"], val["ir"]], {"dt": dt})
        row_c = ptr.row_expr if ptr.row_expr is not None else "0"
        if dt == "bf16":
            if self.unroll_chunks:
                for p in range(0, self.nchunks, 2):
                    col_c = f"({ptr.col_base}) + {p * 64}"
                    v0 = self._as_vec_c(val, p)
                    v1 = self._as_vec_c(val, p + 1)
                    self._emit_body_line(
                        f"v_bf16_st_tnsr((int5){{{col_c}, {row_c}, 0, 0, 0}}, {ptr.tensor_name}, "
                        f"v_convert_f32_to_bf16_all_b(go_lin128_to_eo({v0}, {v1})));"
                    )
            else:
                hold = f"_bf_even_{ptr.tensor_name}"
                self.c_pre_lines.append(f"float64 {hold} = (float64)0.0f;")
                vv = self._as_vec_c(val, None)
                self._emit_body_line(f"if ((_c & 1) == 0) {{ {hold} = {vv}; }} else {{")
                self._emit_body_line(
                    f"    v_bf16_st_tnsr((int5){{({ptr.col_base}) + ((_c - 1) << 6), {row_c}, 0, 0, 0}}, "
                    f"{ptr.tensor_name}, v_convert_f32_to_bf16_all_b(go_lin128_to_eo({hold}, {vv})));"
                )
                self._emit_body_line("}")
        else:
            for c_idx in self._chunk_iter():
                off = self._chunk_offset_c(c_idx)
                vv = self._as_vec_c(val, c_idx)
                self._emit_body_line(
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
        for n, ty in self.scalar_params:
            if ty == "f32":
                lines.append(f"    const float _f_{n} = go_u32_as_f32((unsigned int){n});")
        lines.append("    for (int _pid1 = _start[1]; _pid1 < _end[1]; ++_pid1) {")
        lines.append("        for (int _pid0 = _start[0]; _pid0 < _end[0]; ++_pid0) {")
        lines.append("            (void)_pid1;")
        for l in self.c_pre_lines:
            lines.append(f"            {l}")
        if self.unroll_chunks:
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


# ==============================================================================
# v0.7.0 Hybrid 4-DCORE MME (`tl.dot`) + 24-TPC Single-.gplan Lowering Engine
# ==============================================================================

def _emit_row_softmax_tpc_c(name: str, dt: str, causal: bool, has_scale: bool) -> str:
    """Generate a pure-ALU lookup=0 24-TPC row-wise (optional causal + scaled) online softmax kernel."""
    is_bf16 = dt == "bf16"
    if is_bf16:
        ld_pair = (
            "const float128 _eo = go_eo_to_lin128(v_convert_bf16_to_f32_all_b("
            "v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, src)));"
        )
        return f"""#include "open_math.h"
/* Auto-generated by gaudi-open Triton-to-TPC tl.dot/tl.softmax compiler ({name}, lookup=0) */
void main(tensor src, tensor dst, int N, int seq_len, int scale_u32)
{{
    const int5 _s = get_index_space_offset();
    const int5 _e = _s + get_index_space_size();
    const float _sc = go_u32_as_f32((unsigned int)scale_u32);
    const float64 _scv = (float64)_sc;
    const float64 _neg_inf = (float64)(-1.0e30f);
    for (int row = _s[0]; row < _e[0]; ++row) {{
        const int q_pos = row - go_idiv(row, seq_len) * seq_len;
        const int lim = {"(q_pos + 1 < N ? q_pos + 1 : N)" if causal else "N"};
        float64 vmax = _neg_inf;
        for (int col = 0; col < N; col += 128) {{
            {ld_pair}
            float64 v0 = {("_eo.v1 * _scv" if has_scale else "_eo.v1")};
            float64 v1 = {("_eo.v2 * _scv" if has_scale else "_eo.v2")};
            v0 = v_f32_sel_less_i32_b((int64)col + (int64)V_LANE_ID_32, (int64)lim, v0, _neg_inf);
            v1 = v_f32_sel_less_i32_b((int64)(col + 64) + (int64)V_LANE_ID_32, (int64)lim, v1, _neg_inf);
            vmax = v_f32_max_b(vmax, v_f32_max_b(v0, v1));
        }}
        const float64 rmax = go_reduce_max(vmax);
        float64 vsum = (float64)0.0f;
        for (int col = 0; col < N; col += 128) {{
            {ld_pair}
            float64 v0 = {("_eo.v1 * _scv" if has_scale else "_eo.v1")};
            float64 v1 = {("_eo.v2 * _scv" if has_scale else "_eo.v2")};
            float64 e0 = v_f32_sel_less_i32_b((int64)col + (int64)V_LANE_ID_32, (int64)lim, go_exp(v0 - rmax), (float64)0.0f);
            float64 e1 = v_f32_sel_less_i32_b((int64)(col + 64) + (int64)V_LANE_ID_32, (int64)lim, go_exp(v1 - rmax), (float64)0.0f);
            vsum = vsum + e0 + e1;
        }}
        const float64 inv = go_rcp(go_reduce_add(vsum));
        for (int col = 0; col < N; col += 128) {{
            {ld_pair}
            float64 v0 = {("_eo.v1 * _scv" if has_scale else "_eo.v1")};
            float64 v1 = {("_eo.v2 * _scv" if has_scale else "_eo.v2")};
            float64 p0 = v_f32_sel_less_i32_b((int64)col + (int64)V_LANE_ID_32, (int64)lim, go_exp(v0 - rmax) * inv, (float64)0.0f);
            float64 p1 = v_f32_sel_less_i32_b((int64)(col + 64) + (int64)V_LANE_ID_32, (int64)lim, go_exp(v1 - rmax) * inv, (float64)0.0f);
            v_bf16_st_tnsr((int5){{col, row, 0, 0, 0}}, dst, v_convert_f32_to_bf16_all_b(go_lin128_to_eo(p0, p1)));
        }}
    }}
}}
"""
    return f"""#include "open_math.h"
/* Auto-generated by gaudi-open Triton-to-TPC tl.dot/tl.softmax compiler ({name}, lookup=0) */
void main(tensor src, tensor dst, int N, int seq_len, int scale_u32)
{{
    const int5 _s = get_index_space_offset();
    const int5 _e = _s + get_index_space_size();
    const float _sc = go_u32_as_f32((unsigned int)scale_u32);
    const float64 _scv = (float64)_sc;
    const float64 _neg_inf = (float64)(-1.0e30f);
    for (int row = _s[0]; row < _e[0]; ++row) {{
        const int q_pos = row - go_idiv(row, seq_len) * seq_len;
        const int lim = {"(q_pos + 1 < N ? q_pos + 1 : N)" if causal else "N"};
        float64 vmax = _neg_inf;
        for (int col = 0; col < N; col += 64) {{
            float64 v = v_f32_ld_tnsr_b((int5){{col, row, 0, 0, 0}}, src);
            {"v = v * _scv;" if has_scale else ""}
            v = v_f32_sel_less_i32_b((int64)col + (int64)V_LANE_ID_32, (int64)lim, v, _neg_inf);
            vmax = v_f32_max_b(vmax, v);
        }}
        const float64 rmax = go_reduce_max(vmax);
        float64 vsum = (float64)0.0f;
        for (int col = 0; col < N; col += 64) {{
            float64 v = v_f32_ld_tnsr_b((int5){{col, row, 0, 0, 0}}, src);
            {"v = v * _scv;" if has_scale else ""}
            float64 e = v_f32_sel_less_i32_b((int64)col + (int64)V_LANE_ID_32, (int64)lim, go_exp(v - rmax), (float64)0.0f);
            vsum = vsum + e;
        }}
        const float64 inv = go_rcp(go_reduce_add(vsum));
        for (int col = 0; col < N; col += 64) {{
            float64 v = v_f32_ld_tnsr_b((int5){{col, row, 0, 0, 0}}, src);
            {"v = v * _scv;" if has_scale else ""}
            float64 p = v_f32_sel_less_i32_b((int64)col + (int64)V_LANE_ID_32, (int64)lim, go_exp(v - rmax) * inv, (float64)0.0f);
            v_f32_st_tnsr((int5){{col, row, 0, 0, 0}}, dst, p);
        }}
    }}
}}
"""


def _emit_ewise_stage_tpc_c(
    name: str,
    in_names: List[str],
    in_dts: Dict[str, str],
    in_is_1d_bias: Dict[str, bool],
    out_dt: str,
    scalar_names: List[str],
    expr_builder: Callable[[Dict[str, str], Dict[str, str]], str],
) -> str:
    """Synthesize a pure-ALU lookup=0 24-TPC elementwise stage for fused expressions between `tl.dot` calls."""
    params = [f"tensor {n}" for n in in_names] + ["tensor _out", "int N"] + [f"int {sn}" for sn in scalar_names]
    scalar_defs = [f"    const float64 _sv_{sn} = (float64)go_u32_as_f32((unsigned int){sn});" for sn in scalar_names]
    sc_map = {sn: f"_sv_{sn}" for sn in scalar_names}
    any_bf16 = (out_dt == "bf16") or any(dt == "bf16" for dt in in_dts.values())

    if any_bf16:
        lds_0: Dict[str, str] = {}
        lds_1: Dict[str, str] = {}
        ld_lines: List[str] = []
        for n in in_names:
            row_c = "0" if in_is_1d_bias.get(n, False) else "row"
            if in_dts[n] == "bf16":
                ld_lines.append(
                    f"            const float128 _ld_{n} = go_eo_to_lin128(v_convert_bf16_to_f32_all_b("
                    f"v_bf16_ld_tnsr_b((int5){{col, {row_c}, 0, 0, 0}}, {n})));"
                )
                lds_0[n] = f"_ld_{n}.v1"
                lds_1[n] = f"_ld_{n}.v2"
            else:
                ld_lines.append(f"            const float64 _ld_{n}_0 = v_f32_ld_tnsr_b((int5){{col, {row_c}, 0, 0, 0}}, {n});")
                ld_lines.append(f"            const float64 _ld_{n}_1 = v_f32_ld_tnsr_b((int5){{col + 64, {row_c}, 0, 0, 0}}, {n});")
                lds_0[n] = f"_ld_{n}_0"
                lds_1[n] = f"_ld_{n}_1"
        e0 = expr_builder(lds_0, sc_map)
        e1 = expr_builder(lds_1, sc_map)
        if out_dt == "bf16":
            st_lines = [
                f"            const float64 _r0 = {e0};",
                f"            const float64 _r1 = {e1};",
                "            v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, _out, v_convert_f32_to_bf16_all_b(go_lin128_to_eo(_r0, _r1)));",
            ]
        else:
            st_lines = [
                f"            v_f32_st_tnsr((int5){{col, row, 0, 0, 0}}, _out, {e0});",
                f"            v_f32_st_tnsr((int5){{col + 64, row, 0, 0, 0}}, _out, {e1});",
            ]
        step = 128
    else:
        lds: Dict[str, str] = {}
        ld_lines = []
        for n in in_names:
            row_c = "0" if in_is_1d_bias.get(n, False) else "row"
            ld_lines.append(f"            const float64 _ld_{n} = v_f32_ld_tnsr_b((int5){{col, {row_c}, 0, 0, 0}}, {n});")
            lds[n] = f"_ld_{n}"
        e0 = expr_builder(lds, sc_map)
        st_lines = [f"            v_f32_st_tnsr((int5){{col, row, 0, 0, 0}}, _out, {e0});"]
        step = 64

    return "\n".join(
        [
            '#include "open_math.h"',
            f"/* Auto-generated fused TPC stage ({name}, lookup=0) */",
            f"void main({', '.join(params)})",
            "{",
            "    const int5 _s = get_index_space_offset();",
            "    const int5 _e = _s + get_index_space_size();",
            *scalar_defs,
            "    for (int row = _s[0]; row < _e[0]; ++row) {",
            f"        for (int col = 0; col < N; col += {step}) {{",
            *ld_lines,
            *st_lines,
            "        }",
            "    }",
            "}",
        ]
    ) + "\n"


class _HybridMMEPipelineCompiler:
    """Lowers `@triton_tpc.jit` functions containing `tl.dot` into a unified 4-DCORE MME + 24-TPC `.gplan`."""

    def __init__(
        self,
        fn: Callable,
        bound_tensors: Dict[str, torch.Tensor],
        bound_scalars: Dict[str, Any],
        constexprs: Dict[str, Any],
    ):
        self.fn = fn
        self.name = fn.__name__
        self.bound_tensors = dict(bound_tensors)
        self.bound_scalars = dict(bound_scalars)
        self.constexprs = dict(constexprs)
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        self.fdef = next(n for n in tree.body if isinstance(n, ast.FunctionDef))

    def _eval_const(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.constexprs:
                return self.constexprs[node.id]
            if node.id in self.bound_scalars:
                return self.bound_scalars[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self._eval_const(node.operand)
            return -v if v is not None else None
        return None

    def _unwrap_trans(self, node: ast.AST) -> Tuple[str, bool]:
        if _is_tl_call_static(node, "trans") and isinstance(node, ast.Call) and len(node.args) == 1:
            if isinstance(node.args[0], ast.Name):
                return node.args[0].id, True
        if isinstance(node, ast.Name):
            return node.id, False
        raise NotImplementedError(f"tl.dot operand must be tensor name or tl.trans(name), got {ast.dump(node)}")

    def compile_and_build(self, register_hw: bool = True) -> HybridCompileResult:
        from .. import _C

        tensor_env: Dict[str, torch.Tensor] = dict(self.bound_tensors)
        tensor_params = [
            (n, "bf16" if t.dtype == torch.bfloat16 else "f32") for n, t in self.bound_tensors.items()
        ]
        scalar_params = [
            (n, "f32" if isinstance(v, float) else "i32") for n, v in self.bound_scalars.items()
        ]
        ir_func = TPCFunc(
            name=self.name,
            tensor_params=tensor_params,
            scalar_params=scalar_params,
            constexprs=self.constexprs,
            block_size=int(self.constexprs.get("BLOCK", 64)),
            has_mme=True,
        )

        pb = _C.PlanBuilder() if register_hw else None
        intermediates: List[torch.Tensor] = []
        tpc_sources: List[str] = []
        n_mme = 0
        n_tpc = 0
        total_lookup = 0

        # Pre-check which assignment's result is immediately stored into an output tensor (zero-copy!)
        stmts = [
            s for s in self.fdef.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        ]
        direct_out_for: Dict[int, str] = {}
        if (
            len(stmts) >= 2
            and isinstance(stmts[-1], ast.Expr)
            and _is_tl_call_static(stmts[-1].value, "store")
            and isinstance(stmts[-1].value, ast.Call)
            and isinstance(stmts[-1].value.args[0], ast.Name)
            and isinstance(stmts[-1].value.args[1], ast.Name)
            and isinstance(stmts[-2], ast.Assign)
            and len(stmts[-2].targets) == 1
            and isinstance(stmts[-2].targets[0], ast.Name)
            and stmts[-2].targets[0].id == stmts[-1].value.args[1].id
        ):
            direct_out_for[len(stmts) - 2] = stmts[-1].value.args[0].id

        def _dt_code(dt: torch.dtype) -> int:
            if dt == torch.bfloat16:
                return 1
            if dt == torch.float16:
                return 2
            return 0

        def _dt_str(dt: torch.dtype) -> str:
            return "bf16" if dt == torch.bfloat16 else "f32"

        def _emit_mme_dot(lhs_name: str, call: ast.Call, out_override: Optional[torch.Tensor]) -> torch.Tensor:
            nonlocal n_mme
            a_name, ta = self._unwrap_trans(call.args[0])
            b_name, tb = self._unwrap_trans(call.args[1])
            for kw in call.keywords:
                if kw.arg == "trans_a":
                    ta = bool(self._eval_const(kw.value))
                elif kw.arg == "trans_b":
                    tb = bool(self._eval_const(kw.value))
            A = tensor_env[a_name]
            B = tensor_env[b_name]
            assert A.dtype == B.dtype, f"tl.dot dtype mismatch: {A.dtype} vs {B.dtype}"
            if A.dim() == 2 and B.dim() == 2:
                M = A.shape[1] if ta else A.shape[0]
                K = A.shape[0] if ta else A.shape[1]
                N = B.shape[0] if tb else B.shape[1]
                out_shape = (M, N)
                out = out_override if out_override is not None else torch.empty(out_shape, dtype=A.dtype, device=A.device)
                if out_override is None:
                    intermediates.append(out)
                ir_func.ops.append(
                    TPCOp(
                        "dot_2d",
                        TPCValue(lhs_name, f"tensor<{M}x{N}x{_dt_str(A.dtype)}>"),
                        [TPCValue(a_name, ""), TPCValue(b_name, "")],
                        {"M": M, "N": N, "K": K, "trans_a": ta, "trans_b": tb},
                    )
                )
                if pb is not None:
                    pb.emit_mm(A.data_ptr(), B.data_ptr(), out.data_ptr(), M, N, K, _dt_code(A.dtype), ta, tb)
                n_mme += 1
                return out
            elif A.dim() >= 3 and B.dim() >= 3:
                batch_shape = A.shape[:-2]
                batch = 1
                for d in batch_shape:
                    batch *= int(d)
                M = A.shape[-1] if ta else A.shape[-2]
                K = A.shape[-2] if ta else A.shape[-1]
                N = B.shape[-2] if tb else B.shape[-1]
                out_shape = (*batch_shape, M, N)
                out = out_override if out_override is not None else torch.empty(out_shape, dtype=A.dtype, device=A.device)
                if out_override is None:
                    intermediates.append(out)
                ir_func.ops.append(
                    TPCOp(
                        "dot_batched",
                        TPCValue(lhs_name, f"tensor<{batch}x{M}x{N}x{_dt_str(A.dtype)}>"),
                        [TPCValue(a_name, ""), TPCValue(b_name, "")],
                        {"B": batch, "M": M, "N": N, "K": K, "trans_a": ta, "trans_b": tb},
                    )
                )
                if pb is not None:
                    pb.emit_bmm(A.data_ptr(), B.data_ptr(), out.data_ptr(), batch, M, N, K, _dt_code(A.dtype), ta, tb)
                n_mme += 1
                return out
            raise ValueError(f"tl.dot expects 2D or 3D/4D tensors, got {A.shape} and {B.shape}")

        def _emit_softmax_stage(lhs_name: str, call: ast.Call, out_override: Optional[torch.Tensor]) -> torch.Tensor:
            nonlocal n_tpc, total_lookup
            arg0 = call.args[0]
            scale_val = 1.0
            has_scale = False
            if isinstance(arg0, ast.BinOp) and isinstance(arg0.op, ast.Mult):
                if isinstance(arg0.left, ast.Name) and arg0.left.id in tensor_env:
                    src_name = arg0.left.id
                    scale_val = float(self._eval_const(arg0.right))
                    has_scale = True
                elif isinstance(arg0.right, ast.Name) and arg0.right.id in tensor_env:
                    src_name = arg0.right.id
                    scale_val = float(self._eval_const(arg0.left))
                    has_scale = True
                else:
                    raise NotImplementedError(f"Unsupported tl.softmax input: {ast.dump(arg0)}")
            elif isinstance(arg0, ast.Name) and arg0.id in tensor_env:
                src_name = arg0.id
            else:
                raise NotImplementedError(f"Unsupported tl.softmax input: {ast.dump(arg0)}")

            causal = False
            for kw in call.keywords:
                if kw.arg == "causal":
                    causal = bool(self._eval_const(kw.value))

            src_t = tensor_env[src_name]
            out = out_override if out_override is not None else torch.empty_like(src_t)
            if out_override is None:
                intermediates.append(out)
            N = int(src_t.shape[-1])
            seq_len = int(src_t.shape[-2]) if src_t.dim() >= 2 else 1
            rows = int(src_t.numel() // max(N, 1))
            dt_s = _dt_str(src_t.dtype)

            ir_func.ops.append(
                TPCOp(
                    "softmax_stage",
                    TPCValue(lhs_name, f"tensor<{rows}x{N}x{dt_s}>"),
                    [TPCValue(src_name, "")],
                    {"causal": causal, "scale": scale_val},
                )
            )
            c_src = _emit_row_softmax_tpc_c(f"{self.name}_{lhs_name}", dt_s, causal, has_scale)
            tpc_sources.append(c_src)
            if register_hw:
                ck = hashlib.sha256(c_src.encode()).hexdigest()[:16]
                binary, lk = _compile_tpc_c_cached(f"{self.name}_{lhs_name}", c_src, "", ck)
                total_lookup += lk
                kva = _C.register_kernel_mem(f"triton_hyb_{self.name}_{lhs_name}_{ck}", binary)
                dims = [[N, rows, 1, 1, 1], [N, rows, 1, 1, 1]]
                srf = [N, seq_len, _f32_to_u32(scale_val)]
                pb.emit_custom_tpc(kva, [src_t, out], dims, srf, [rows, 1, 1])
            n_tpc += 1
            return out

        def _emit_ewise_stage(lhs_name: str, expr: ast.AST, out_override: Optional[torch.Tensor]) -> torch.Tensor:
            nonlocal n_tpc, total_lookup
            used_tensors: List[str] = []
            used_scalars: List[str] = []

            def collect_refs(n: ast.AST) -> None:
                if isinstance(n, ast.Name):
                    if n.id in tensor_env and n.id not in used_tensors:
                        used_tensors.append(n.id)
                    elif n.id in self.bound_scalars and n.id not in used_scalars:
                        used_scalars.append(n.id)
                for ch in ast.iter_child_nodes(n):
                    collect_refs(ch)

            collect_refs(expr)
            if not used_tensors:
                raise NotImplementedError(f"Elementwise stage `{lhs_name}` references no tensors")

            # Primary tensor determines output shape & dtype (highest rank)
            ref_t = max((tensor_env[n] for n in used_tensors), key=lambda t: t.dim())
            out = out_override if out_override is not None else torch.empty_like(ref_t)
            if out_override is None:
                intermediates.append(out)
            N = int(ref_t.shape[-1])
            rows = int(ref_t.numel() // max(N, 1))
            in_dts = {n: _dt_str(tensor_env[n].dtype) for n in used_tensors}
            in_is_1d = {n: (tensor_env[n].dim() == 1 and ref_t.dim() >= 2) for n in used_tensors}

            def build_c(tmap: Dict[str, str], smap: Dict[str, str], node: ast.AST = expr) -> str:
                if isinstance(node, ast.Name):
                    if node.id in tmap:
                        return tmap[node.id]
                    if node.id in smap:
                        return smap[node.id]
                    if node.id in self.constexprs:
                        return f"(float64)({float(self.constexprs[node.id]):.9e}f)"
                    raise NameError(f"Undefined symbol in fused TPC stage: {node.id}")
                if isinstance(node, ast.Constant):
                    return f"(float64)({float(node.value):.9e}f)"
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                    return f"(-({build_c(tmap, smap, node.operand)}))"
                if isinstance(node, ast.BinOp):
                    l = build_c(tmap, smap, node.left)
                    r = build_c(tmap, smap, node.right)
                    if isinstance(node.op, ast.Add): return f"({l} + {r})"
                    if isinstance(node.op, ast.Sub): return f"({l} - {r})"
                    if isinstance(node.op, ast.Mult): return f"({l} * {r})"
                    if isinstance(node.op, ast.Div): return f"({l} * go_rcp({r}))"
                if isinstance(node, ast.Call):
                    um = {
                        "sigmoid": "go_sigmoid",
                        "exp": "go_exp",
                        "log": "go_log",
                        "sqrt": "go_sqrt",
                        "rsqrt": "go_rsqrt",
                        "tanh": "go_tanh",
                        "abs": "v_f32_abs_b",
                    }
                    for fn_nm, c_fn in um.items():
                        if _is_tl_call_static(node, fn_nm):
                            return f"{c_fn}({build_c(tmap, smap, node.args[0])})"
                    if _is_tl_call_static(node, "maximum"):
                        return f"v_f32_max_b({build_c(tmap, smap, node.args[0])}, {build_c(tmap, smap, node.args[1])})"
                    if _is_tl_call_static(node, "minimum"):
                        return f"v_f32_min_b({build_c(tmap, smap, node.args[0])}, {build_c(tmap, smap, node.args[1])})"
                raise NotImplementedError(f"Unsupported expr in fused TPC stage: {ast.dump(node)}")

            ir_func.ops.append(
                TPCOp(
                    "fused_tpc_stage",
                    TPCValue(lhs_name, f"tensor<{rows}x{N}x{_dt_str(out.dtype)}>"),
                    [TPCValue(n, "") for n in used_tensors],
                    {"op": ast.unparse(expr)},
                )
            )
            c_src = _emit_ewise_stage_tpc_c(
                f"{self.name}_{lhs_name}",
                used_tensors,
                in_dts,
                in_is_1d,
                _dt_str(out.dtype),
                used_scalars,
                lambda tm, sm: build_c(tm, sm, expr),
            )
            tpc_sources.append(c_src)
            if register_hw:
                ck = hashlib.sha256(c_src.encode()).hexdigest()[:16]
                binary, lk = _compile_tpc_c_cached(f"{self.name}_{lhs_name}", c_src, "", ck)
                total_lookup += lk
                kva = _C.register_kernel_mem(f"triton_hyb_{self.name}_{lhs_name}_{ck}", binary)
                t_list = [tensor_env[n] for n in used_tensors] + [out]
                dims = []
                for n in used_tensors:
                    t = tensor_env[n]
                    if in_is_1d[n]:
                        dims.append([int(t.numel()), 1, 1, 1, 1])
                    else:
                        dims.append([N, rows, 1, 1, 1])
                dims.append([N, rows, 1, 1, 1])
                srf = [N] + [_f32_to_u32(float(self.bound_scalars[sn])) for sn in used_scalars]
                pb.emit_custom_tpc(kva, t_list, dims, srf, [rows, 1, 1])
            n_tpc += 1
            return out

        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Assign):
                tgt = stmt.targets[0].id
                out_ov = tensor_env[direct_out_for[idx]] if idx in direct_out_for else None
                if _is_tl_call_static(stmt.value, "dot"):
                    tensor_env[tgt] = _emit_mme_dot(tgt, stmt.value, out_ov)
                elif _is_tl_call_static(stmt.value, "softmax"):
                    tensor_env[tgt] = _emit_softmax_stage(tgt, stmt.value, out_ov)
                else:
                    tensor_env[tgt] = _emit_ewise_stage(tgt, stmt.value, out_ov)
            elif isinstance(stmt, ast.Expr) and _is_tl_call_static(stmt.value, "store"):
                call = stmt.value
                dst_name = call.args[0].id
                src_node = call.args[1]
                if idx - 1 in direct_out_for and isinstance(src_node, ast.Name) and direct_out_for[idx - 1] == dst_name:
                    ir_func.ops.append(TPCOp("store_zero_copy", None, [TPCValue(dst_name, ""), TPCValue(src_node.id, "")]))
                elif _is_tl_call_static(src_node, "dot"):
                    _emit_mme_dot(dst_name, src_node, tensor_env[dst_name])
                elif _is_tl_call_static(src_node, "softmax"):
                    _emit_softmax_stage(dst_name, src_node, tensor_env[dst_name])
                else:
                    _emit_ewise_stage(dst_name, src_node, tensor_env[dst_name])
            else:
                raise NotImplementedError(f"Unsupported statement in tl.dot hybrid kernel: {ast.dump(stmt)}")

        mlir_ir = ir_func.to_mlir()
        plan = pb.compile() if pb is not None else None
        ck = hashlib.sha256(mlir_ir.encode()).hexdigest()[:16]
        return HybridCompileResult(
            name=self.name,
            cache_key=ck,
            mlir_ir=mlir_ir,
            n_mme_ops=n_mme,
            n_tpc_stages=n_tpc,
            lookup_count=total_lookup,
            tpc_c_sources=tpc_sources,
            plan=plan,
            intermediates=intermediates,
        )


class JITFunction:
    """Compiled `@triton_tpc.jit` kernel handle with Triton `kernel[grid](...)` launch syntax."""

    def __init__(self, fn: Callable):
        self.fn = fn
        self.__name__ = fn.__name__
        self._sig = inspect.signature(fn)
        self._cache: Dict[str, TPCCompileResult] = {}
        self._hybrid_cache: Dict[str, HybridCompileResult] = {}
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        self._fdef = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        self.is_hybrid_mme: bool = _ast_has_tl_dot(self._fdef)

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

    def _classify_hybrid_args(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, Any]]:
        bound = self._sig.bind(*args, **kwargs)
        bound.apply_defaults()
        tensors: Dict[str, torch.Tensor] = {}
        scalars: Dict[str, Any] = {}
        constexprs: Dict[str, Any] = {}
        ann = self.fn.__annotations__
        for name, val in bound.arguments.items():
            a = ann.get(name, None)
            is_ce = a is not None and ("constexpr" in str(a))
            if isinstance(val, torch.Tensor):
                tensors[name] = val.contiguous()
            elif is_ce:
                constexprs[name] = val
            elif isinstance(val, (int, float)):
                scalars[name] = val
            else:
                constexprs[name] = val
        return tensors, scalars, constexprs

    def _compile_hybrid_for(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any], register_hw: bool = True
    ) -> HybridCompileResult:
        tensors, scalars, constexprs = self._classify_hybrid_args(args, kwargs)
        key_tuple = (
            tuple((n, tuple(t.shape), str(t.dtype), t.data_ptr() if register_hw else 0) for n, t in tensors.items()),
            tuple(sorted(scalars.items())),
            tuple(sorted(constexprs.items())),
            register_hw,
        )
        ck = hashlib.sha256(repr(key_tuple).encode()).hexdigest()[:16]
        if ck in self._hybrid_cache:
            return self._hybrid_cache[ck]
        comp = _HybridMMEPipelineCompiler(self.fn, tensors, scalars, constexprs)
        res = comp.compile_and_build(register_hw=register_hw)
        self._hybrid_cache[ck] = res
        return res

    def _compile_for(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any], register_hw: bool = True
    ) -> Tuple[TPCCompileResult, List[torch.Tensor], List[int]]:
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
        binary, lookup_count = _compile_tpc_c_cached(self.__name__, tpc_c_src, mlir_ir, cache_key)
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
        g = grid(constexprs) if callable(grid) else grid
        if isinstance(g, int):
            return [g, 1, 1]
        gl = [int(x) for x in g]
        while len(gl) < 3:
            gl.append(1)
        return gl[:3]

    def __getitem__(self, grid: Any) -> Callable[..., float]:
        def launcher(*args: Any, **kwargs: Any) -> float:
            if self.is_hybrid_mme:
                res = self._compile_hybrid_for(args, kwargs, register_hw=True)
                return float(res.plan.execute())
            from .. import _C

            res, tensor_vals, srf_vals = self._compile_for(args, kwargs, register_hw=True)
            dims = self._build_dims(res, tensor_vals)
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
        if not args and not kwargs:
            if self.is_hybrid_mme and self._hybrid_cache:
                return list(self._hybrid_cache.values())[-1].mlir_ir
            if self._cache:
                return list(self._cache.values())[-1].mlir_ir
        if self.is_hybrid_mme:
            return self._compile_hybrid_for(args, kwargs, register_hw=False).mlir_ir
        res, _, _ = self._compile_for(args, kwargs, register_hw=False)
        return res.mlir_ir

    def inspect_tpc_c(self, *args: Any, **kwargs: Any) -> str:
        if not args and not kwargs:
            if self.is_hybrid_mme and self._hybrid_cache:
                return "\n\n".join(list(self._hybrid_cache.values())[-1].tpc_c_sources)
            if self._cache:
                return list(self._cache.values())[-1].tpc_c_src
        if self.is_hybrid_mme:
            return "\n\n".join(self._compile_hybrid_for(args, kwargs, register_hw=False).tpc_c_sources)
        res, _, _ = self._compile_for(args, kwargs, register_hw=False)
        return res.tpc_c_src


class Autotuner:
    """Hardware autotuner (`@triton_tpc.autotune`) benchmarking candidate Configs on Gaudi2 HL-225."""

    def __init__(
        self,
        fn: JITFunction,
        configs: Sequence[Config],
        key: Sequence[str],
        warmup: int = 2,
        rep: int = 5,
    ):
        self.fn = fn if isinstance(fn, JITFunction) else JITFunction(fn)
        self.configs = list(configs)
        self.key = list(key)
        self.warmup = max(1, int(warmup))
        self.rep = max(1, int(rep))
        self.__name__ = self.fn.__name__
        self.best_configs: Dict[Tuple[Any, ...], Config] = {}
        self.benchmark_results: Dict[Tuple[Any, ...], List[Tuple[Config, float]]] = {}
        self.best_config: Optional[Config] = None

    def _extract_key(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Any, ...]:
        bound = self.fn._sig.bind_partial(*args, **kwargs)
        vals = []
        for k in self.key:
            v = bound.arguments.get(k, None)
            if isinstance(v, torch.Tensor):
                vals.append((tuple(v.shape), str(v.dtype)))
            else:
                vals.append(v)
        return tuple(vals)

    def __getitem__(self, grid: Any) -> Callable[..., float]:
        def launcher(*args: Any, **kwargs: Any) -> float:
            k = self._extract_key(args, kwargs)
            if k not in self.best_configs:
                results: List[Tuple[Config, float]] = []
                for cfg in self.configs:
                    call_kw = dict(kwargs)
                    call_kw.update(cfg.kwargs)
                    for _ in range(self.warmup):
                        self.fn[grid](*args, **call_kw)
                    times = [float(self.fn[grid](*args, **call_kw)) for _ in range(self.rep)]
                    med = statistics.median(times)
                    results.append((cfg, med))
                results.sort(key=lambda item: item[1])
                self.benchmark_results[k] = results
                self.best_configs[k] = results[0][0]
                self.best_config = results[0][0]
                return results[0][1]

            best = self.best_configs[k]
            call_kw = dict(kwargs)
            call_kw.update(best.kwargs)
            return float(self.fn[grid](*args, **call_kw))

        return launcher

    def inspect_mlir(self, *args: Any, **kwargs: Any) -> str:
        cfg = self.best_config or self.configs[0]
        call_kw = dict(kwargs)
        call_kw.update(cfg.kwargs)
        return self.fn.inspect_mlir(*args, **call_kw)


def jit(fn: Callable) -> JITFunction:
    """Compile a Python `@triton_tpc.jit` kernel to pure-ALU (`lookup=0`) Gaudi2 TPC / 4-DCORE MME `.gplan`."""
    return JITFunction(fn)


def autotune(
    configs: Sequence[Config],
    key: Sequence[str],
    warmup: int = 2,
    rep: int = 5,
) -> Callable[[Callable], Autotuner]:
    """Triton-compatible hardware autotuning decorator for Gaudi2 HL-225."""

    def decorator(fn: Callable) -> Autotuner:
        return Autotuner(fn, configs=configs, key=key, warmup=warmup, rep=rep)

    return decorator
