# SPDX-License-Identifier: MIT
"""torch.compile(model, backend="gaudi_open") — FX Graph to Persistent Gaudi2 .gplan Compiler (v0.4).

Features:
- Lowers Linear/mm/addmm/bmm, FlashAttention-2 SDPA (`F.scaled_dot_product_attention`),
  4D Attention permute/transpose (`[B, S, H, D] <-> [B, H, S, D]` via `go_cpy_4d`),
  RMSNorm, Softmax, SiLU/GELU/ReLU/Sigmoid/Tanh/Neg/Abs/Exp/Sqrt, Add/Sub/Mul/Div,
  BF16<->FP32 casts, and views into a SINGLE persistent HBM `.gplan` (`1 HL_IOCTL_CS`).
- Dynamic Shape Specialization Cache: handles `torch.compile(..., dynamic=True)` and varying
  runtime sequence lengths / batch sizes (`S=64, 128, 256`) by specializing & caching one
  persistent `.gplan` per concrete input shape signature.
- Automatic FX Subgraph Partitioning: splits mixed FX graphs containing unsupported ops into
  maximal contiguous `.gplan` segments interleaved with eager execution on Gaudi2 HBM.
"""
from __future__ import annotations

import math
import operator
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _C

_PLAN_COMPILES = 0
_PARTITION_STATS: Dict[str, int] = {
    "full_compiles": 0,
    "partitioned_graphs": 0,
    "compiled_segments": 0,
    "eager_fallback_ops": 0,
    "dynamic_specializations": 0,
}

_BINOP_CODES: Dict[Any, int] = {
    operator.add: 0,
    torch.add: 0,
    operator.sub: 1,
    torch.sub: 1,
    operator.mul: 2,
    torch.mul: 2,
    operator.truediv: 3,
    torch.div: 3,
}

_UNARY_CODES: Dict[Any, int] = {
    F.silu: 1,
    F.gelu: 2,
    F.relu: 3,
    torch.relu: 3,
    torch.sigmoid: 4,
    F.sigmoid: 4,
    torch.tanh: 5,
    F.tanh: 5,
    operator.neg: 6,
    torch.neg: 6,
    torch.abs: 7,
    torch.sqrt: 9,
    torch.exp: 10,
}

_SCALAR_OPS: Dict[Any, Callable[[Any, Any], Any]] = {
    operator.add: operator.add,
    operator.sub: operator.sub,
    operator.mul: operator.mul,
    operator.floordiv: operator.floordiv,
    operator.truediv: operator.truediv,
    operator.mod: operator.mod,
}

_LINEAR_FNS = {F.linear, getattr(torch._C._nn, "linear", F.linear)}
_RMS_NORM_FNS = {F.rms_norm, getattr(torch, "rms_norm", F.rms_norm)}
_SDPA_FNS = {
    F.scaled_dot_product_attention,
    getattr(torch._C._nn, "scaled_dot_product_attention", F.scaled_dot_product_attention),
}


def _dt_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise NotImplementedError(f"Unsupported dtype for .gplan: {dtype}")


def _make_contiguous_in_plan(
    pb: _C.PlanBuilder,
    x: torch.Tensor,
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    if x.is_contiguous():
        return x
    if x.ndim < 1 or x.ndim > 4:
        raise NotImplementedError(f"Non-contiguous {x.ndim}D tensor not supported in .gplan")
    dt = _dt_code(x.dtype)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    keep_alive.append(out)
    # Pad shape/strides on left to 4D, then reverse to TPC innermost-first [d0, d1, d2, d3]
    pad = 4 - x.ndim
    shape4 = (1,) * pad + tuple(int(s) for s in x.shape)
    stride4 = (0,) * pad + tuple(int(s) for s in x.stride())
    d0, d1, d2, d3 = shape4[3], shape4[2], shape4[1], shape4[0]
    s0, s1, s2, s3 = stride4[3], stride4[2], stride4[1], stride4[0]
    pb.emit_permute_4d(x.data_ptr(), out.data_ptr(), dt, d0, d1, d2, d3, s0, s1, s2, s3)
    return out


def _to_f32_in_plan(
    pb: _C.PlanBuilder,
    t: torch.Tensor,
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    tc = _make_contiguous_in_plan(pb, t, keep_alive)
    if tc.dtype == torch.float32:
        return tc
    if tc.dtype != torch.bfloat16:
        raise NotImplementedError(f"Cannot cast {tc.dtype} -> float32 in .gplan")
    out = torch.empty(tc.shape, dtype=torch.float32, device=tc.device)
    keep_alive.append(out)
    ne0 = int(tc.shape[-1]) if tc.ndim >= 1 else int(tc.numel())
    rows = int(tc.numel() // max(1, ne0))
    pb.emit_cast(tc.data_ptr(), out.data_ptr(), ne0, rows, 1, 0)
    return out


def _to_dtype_in_plan(
    pb: _C.PlanBuilder,
    t: torch.Tensor,
    target_dtype: torch.dtype,
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    tc = _make_contiguous_in_plan(pb, t, keep_alive)
    if tc.dtype == target_dtype:
        return tc
    if {tc.dtype, target_dtype} != {torch.float32, torch.bfloat16}:
        raise NotImplementedError(f"Unsupported cast {tc.dtype} -> {target_dtype}")
    out = torch.empty(tc.shape, dtype=target_dtype, device=tc.device)
    keep_alive.append(out)
    ne0 = int(tc.shape[-1]) if tc.ndim >= 1 else int(tc.numel())
    rows = int(tc.numel() // max(1, ne0))
    pb.emit_cast(tc.data_ptr(), out.data_ptr(), ne0, rows, _dt_code(tc.dtype), _dt_code(target_dtype))
    return out


def _emit_linear_in_plan(
    pb: _C.PlanBuilder,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    if weight.ndim != 2 or x.ndim < 2:
        raise NotImplementedError("Linear requires 2D weight and >=2D input")
    x = _make_contiguous_in_plan(pb, x, keep_alive)
    orig_shape = tuple(x.shape)
    K = int(orig_shape[-1])
    N = int(weight.shape[0])
    M = int(x.numel() // K)
    if int(weight.shape[1]) != K:
        raise NotImplementedError(f"Linear shape mismatch: {x.shape} vs {weight.shape}")

    dt = weight.dtype
    if dt not in (torch.float32, torch.bfloat16, torch.float16):
        raise NotImplementedError(f"Unsupported Linear dtype {dt}")
    x_use = _to_dtype_in_plan(pb, x, dt, keep_alive) if x.dtype != dt else x
    w_use = weight if weight.is_contiguous() else weight.contiguous()
    keep_alive.append(w_use)

    out_shape = orig_shape[:-1] + (N,)
    out = torch.empty(out_shape, dtype=dt, device=x.device)
    keep_alive.append(out)
    pb.emit_mm(x_use.data_ptr(), w_use.data_ptr(), out.data_ptr(), M, N, K, _dt_code(dt), False, True)

    if bias is not None:
        out_f32 = _to_f32_in_plan(pb, out, keep_alive)
        b_f32 = _to_f32_in_plan(pb, bias, keep_alive)
        pb.emit_binop(out_f32.data_ptr(), b_f32.data_ptr(), out_f32.data_ptr(), N, M, N, 1, 0)
        out = _to_dtype_in_plan(pb, out_f32, dt, keep_alive)
    return out


def _emit_bmm_in_plan(
    pb: _C.PlanBuilder,
    a: torch.Tensor,
    b: torch.Tensor,
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise NotImplementedError(f"Invalid bmm shapes {a.shape} vs {b.shape}")
    dt = a.dtype
    if dt not in (torch.float32, torch.bfloat16, torch.float16):
        raise NotImplementedError(f"Unsupported bmm dtype {dt}")

    def _layout3d(t: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        t_use = _to_dtype_in_plan(pb, t, dt, keep_alive) if t.dtype != dt else t
        if t_use.is_contiguous():
            return t_use, False
        B_, R_, C_ = int(t_use.shape[0]), int(t_use.shape[1]), int(t_use.shape[2])
        if t_use.stride(1) == 1 and t_use.stride(2) == R_ and (B_ == 1 or t_use.stride(0) == R_ * C_):
            return t_use, True
        return _make_contiguous_in_plan(pb, t_use, keep_alive), False

    a_use, ta = _layout3d(a)
    b_use, tb = _layout3d(b)
    B, M, K = int(a_use.shape[0]), int(a_use.shape[1]), int(a_use.shape[2])
    N = int(b_use.shape[2])
    out = torch.empty((B, M, N), dtype=dt, device=a.device)
    keep_alive.append(out)
    pb.emit_bmm(a_use.data_ptr(), b_use.data_ptr(), out.data_ptr(), B, M, N, K, _dt_code(dt), ta, tb)
    return out


def _emit_sdpa_in_plan(
    pb: _C.PlanBuilder,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: Optional[float],
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise NotImplementedError("SDPA in .gplan requires 4D [B, H, S, D] tensors")
    B, n_q, S_q, D = (int(x) for x in q.shape)
    _, n_kv, S_kv, _ = (int(x) for x in k.shape)
    if n_kv <= 0 or (n_q % n_kv) != 0 or D % 64 != 0:
        raise NotImplementedError(f"Unsupported SDPA head config n_q={n_q}, n_kv={n_kv}, D={D}")

    q_f32 = _to_f32_in_plan(pb, q, keep_alive)
    k_bf16 = _to_dtype_in_plan(pb, k, torch.bfloat16, keep_alive)
    v_bf16 = _to_dtype_in_plan(pb, v, torch.bfloat16, keep_alive)

    mask_mode = 0
    mask_va = 0
    mask_stride1 = 0
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool or attn_mask.ndim != 2 or tuple(attn_mask.shape) != (S_q, S_kv):
            raise NotImplementedError(f"Only 2D float [S_q, S_kv] attn_mask supported in .gplan (got {attn_mask.shape}, {attn_mask.dtype})")
        m_f32 = _to_f32_in_plan(pb, attn_mask, keep_alive)
        mask_mode = 1
        mask_va = m_f32.data_ptr()
        mask_stride1 = S_kv

    out_f32 = torch.empty((B, n_q, S_q, D), dtype=torch.float32, device=q.device)
    keep_alive.append(out_f32)
    use_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    pb.emit_sdpa(
        q_f32.data_ptr(), k_bf16.data_ptr(), v_bf16.data_ptr(), out_f32.data_ptr(),
        B, n_q, n_kv, S_q, S_kv, D, use_scale, bool(is_causal), mask_mode, mask_va, mask_stride1,
    )
    return _to_dtype_in_plan(pb, out_f32, q.dtype, keep_alive)


def _emit_fx_node_into_plan(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    pb: _C.PlanBuilder,
    env: Dict[torch.fx.Node, Any],
    keep_alive: List[torch.Tensor],
) -> Any:
    """Emit one FX node into `pb` using tensors/values in `env`. Raises NotImplementedError if unsupported."""
    def resolve(arg: Any) -> Any:
        if isinstance(arg, torch.fx.Node):
            return env[arg]
        if isinstance(arg, (list, tuple)):
            return type(arg)(resolve(a) for a in arg)
        return arg

    if node.op == "get_attr":
        attr = gm
        for atom in str(node.target).split("."):
            attr = getattr(attr, atom)
        if isinstance(attr, torch.Tensor):
            if attr.device.type != "gaudi_open":
                raise NotImplementedError("CPU attr in gaudi_open graph")
            t = attr.detach().contiguous()
            keep_alive.append(t)
            return t
        return attr

    if node.op == "call_module":
        sub = gm.get_submodule(str(node.target))
        args = [resolve(a) for a in node.args]
        x = args[0]
        if not isinstance(x, torch.Tensor) or x.device.type != "gaudi_open":
            raise NotImplementedError("Non-gaudi_open module input")
        if isinstance(sub, nn.Linear):
            return _emit_linear_in_plan(
                pb, x, sub.weight.detach(),
                sub.bias.detach() if sub.bias is not None else None,
                keep_alive,
            )
        if isinstance(sub, (nn.SiLU, nn.GELU, nn.ReLU)):
            code = 1 if isinstance(sub, nn.SiLU) else (2 if isinstance(sub, nn.GELU) else 3)
            xf = _to_f32_in_plan(pb, x, keep_alive)
            yf = torch.empty_like(xf)
            keep_alive.append(yf)
            ne0 = int(xf.shape[-1])
            pb.emit_unary(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0), code, 0.0, 0.0)
            return _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)
        if hasattr(nn, "RMSNorm") and isinstance(sub, nn.RMSNorm):
            xf = _to_f32_in_plan(pb, x, keep_alive)
            yf = torch.empty_like(xf)
            keep_alive.append(yf)
            w_va = 0
            if sub.weight is not None:
                wf = sub.weight.detach().to(torch.float32).contiguous()
                keep_alive.append(wf)
                w_va = wf.data_ptr()
            ne0 = int(xf.shape[-1])
            eps = float(sub.eps) if sub.eps is not None else 1e-6
            pb.emit_rms_norm(xf.data_ptr(), w_va, yf.data_ptr(), ne0, int(xf.numel() // ne0), eps)
            return _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)
        raise NotImplementedError(f"Unsupported module {type(sub).__name__}")

    if node.op == "call_function":
        fn = node.target
        args = [resolve(a) for a in node.args]
        kwargs = {k: resolve(v) for k, v in node.kwargs.items()}

        # Pure Python scalar/tuple operations (e.g. SymInt shape calculations under dynamic=True)
        if fn is operator.getitem and isinstance(args[0], (tuple, list)):
            return args[0][args[1]]
        if fn in _SCALAR_OPS and len(args) == 2 and isinstance(args[0], (int, float)) and isinstance(args[1], (int, float)):
            return _SCALAR_OPS[fn](args[0], args[1])

        if fn in _LINEAR_FNS:
            w = args[1]
            b = args[2] if len(args) > 2 else kwargs.get("bias", None)
            return _emit_linear_in_plan(pb, args[0], w, b, keep_alive)

        if fn in _SDPA_FNS:
            q, k, v = args[0], args[1], args[2]
            attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask", None)
            dropout_p = float(args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0))
            if dropout_p != 0.0:
                raise NotImplementedError("SDPA dropout_p != 0 not supported in .gplan")
            is_causal = bool(args[5] if len(args) > 5 else kwargs.get("is_causal", False))
            scale = kwargs.get("scale", None)
            return _emit_sdpa_in_plan(pb, q, k, v, attn_mask, is_causal, scale, keep_alive)

        if fn is torch.bmm:
            return _emit_bmm_in_plan(pb, args[0], args[1], keep_alive)

        if fn in (torch.mm, torch.matmul, operator.matmul):
            a, b = args[0], args[1]
            if a.ndim == 3 and b.ndim == 3:
                return _emit_bmm_in_plan(pb, a, b, keep_alive)
            if a.ndim != 2 or b.ndim != 2:
                raise NotImplementedError("Only 2D/3D mm/matmul supported in .gplan")
            a = _make_contiguous_in_plan(pb, a, keep_alive)
            dt = a.dtype
            b_use = _to_dtype_in_plan(pb, b, dt, keep_alive) if b.dtype != dt else b
            M, K = int(a.shape[0]), int(a.shape[1])
            N = int(b_use.shape[1])
            out = torch.empty((M, N), dtype=dt, device=a.device)
            keep_alive.append(out)
            tb = (not b_use.is_contiguous()) and (b_use.stride(0) == 1 and b_use.stride(1) == b_use.size(0))
            if not b_use.is_contiguous() and not tb:
                b_use = _make_contiguous_in_plan(pb, b_use, keep_alive)
                tb = False
            pb.emit_mm(a.data_ptr(), b_use.data_ptr(), out.data_ptr(), M, N, K, _dt_code(dt), False, tb)
            return out

        if fn in _BINOP_CODES:
            code = _BINOP_CODES[fn]
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, (int, float)):
                af = _to_f32_in_plan(pb, a, keep_alive)
                yf = torch.empty_like(af)
                keep_alive.append(yf)
                ne0 = int(af.shape[-1])
                rows = int(af.numel() // ne0)
                if code == 0:
                    pb.emit_unary(af.data_ptr(), yf.data_ptr(), ne0, rows, 0, 1.0, float(b))
                elif code == 1:
                    pb.emit_unary(af.data_ptr(), yf.data_ptr(), ne0, rows, 0, 1.0, -float(b))
                elif code == 2:
                    pb.emit_unary(af.data_ptr(), yf.data_ptr(), ne0, rows, 0, float(b), 0.0)
                else:
                    pb.emit_unary(af.data_ptr(), yf.data_ptr(), ne0, rows, 0, 1.0 / float(b), 0.0)
                return _to_dtype_in_plan(pb, yf, a.dtype, keep_alive)
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                if a.shape != b.shape and not (b.ndim == 1 and b.shape[0] == a.shape[-1]):
                    raise NotImplementedError(f"Broadcast {a.shape} vs {b.shape} not supported in .gplan")
                af = _to_f32_in_plan(pb, a, keep_alive)
                bf = _to_f32_in_plan(pb, b, keep_alive)
                yf = torch.empty_like(af)
                keep_alive.append(yf)
                d0 = int(af.shape[-1])
                d1 = int(af.numel() // d0)
                b0 = int(bf.shape[-1])
                b1 = int(bf.numel() // b0)
                pb.emit_binop(af.data_ptr(), bf.data_ptr(), yf.data_ptr(), d0, d1, b0, b1, code)
                return _to_dtype_in_plan(pb, yf, a.dtype, keep_alive)
            raise NotImplementedError("Unsupported binop operand types")

        if fn in _UNARY_CODES:
            x = args[0]
            xf = _to_f32_in_plan(pb, x, keep_alive)
            yf = torch.empty_like(xf)
            keep_alive.append(yf)
            ne0 = int(xf.shape[-1])
            pb.emit_unary(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0), _UNARY_CODES[fn], 0.0, 0.0)
            return _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)

        if fn in _RMS_NORM_FNS:
            x = args[0]
            weight = args[2] if len(args) > 2 else kwargs.get("weight", None)
            eps = float(args[3] if len(args) > 3 else (kwargs.get("eps", None) or 1e-6))
            xf = _to_f32_in_plan(pb, x, keep_alive)
            yf = torch.empty_like(xf)
            keep_alive.append(yf)
            w_va = 0
            if weight is not None:
                wf = _to_f32_in_plan(pb, weight, keep_alive)
                w_va = wf.data_ptr()
            ne0 = int(xf.shape[-1])
            pb.emit_rms_norm(xf.data_ptr(), w_va, yf.data_ptr(), ne0, int(xf.numel() // ne0), eps)
            return _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)

        if fn in (F.softmax, torch.softmax):
            x = args[0]
            dim = kwargs.get("dim", args[1] if len(args) > 1 else -1)
            if dim not in (-1, x.ndim - 1):
                raise NotImplementedError("Only last-dim softmax supported in .gplan")
            xf = _to_f32_in_plan(pb, x, keep_alive)
            yf = torch.empty_like(xf)
            keep_alive.append(yf)
            ne0 = int(xf.shape[-1])
            pb.emit_softmax(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0))
            return _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)

        if fn is torch.transpose:
            return args[0].transpose(int(args[1]), int(args[2]))
        if fn is torch.permute:
            dims = args[1] if len(args) == 2 and isinstance(args[1], (tuple, list)) else args[1:]
            return args[0].permute(*[int(d) for d in dims])
        if fn is torch.reshape:
            shape = args[1] if isinstance(args[1], (tuple, list)) else args[1:]
            xc = _make_contiguous_in_plan(pb, args[0], keep_alive)
            return xc.view(*[int(s) for s in shape])

        raise NotImplementedError(f"Unsupported function {fn}")

    if node.op == "call_method":
        meth = str(node.target)
        args = [resolve(a) for a in node.args]
        x = args[0]
        if meth == "to":
            dt = args[1] if len(args) > 1 and isinstance(args[1], torch.dtype) else node.kwargs.get("dtype")
            return _to_dtype_in_plan(pb, x, dt, keep_alive) if isinstance(dt, torch.dtype) else x
        if meth == "float":
            return _to_dtype_in_plan(pb, x, torch.float32, keep_alive)
        if meth == "bfloat16":
            return _to_dtype_in_plan(pb, x, torch.bfloat16, keep_alive)
        if meth == "view":
            shape = args[1:] if len(args) > 2 or not isinstance(args[1], (tuple, list)) else args[1]
            xc = _make_contiguous_in_plan(pb, x, keep_alive)
            return xc.view(*[int(s) for s in shape])
        if meth == "reshape":
            shape = args[1:] if len(args) > 2 or not isinstance(args[1], (tuple, list)) else args[1]
            xc = _make_contiguous_in_plan(pb, x, keep_alive)
            return xc.view(*[int(s) for s in shape])
        if meth == "transpose":
            return x.transpose(int(args[1]), int(args[2]))
        if meth == "permute":
            dims = args[1] if len(args) == 2 and isinstance(args[1], (tuple, list)) else args[1:]
            return x.permute(*[int(d) for d in dims])
        if meth == "contiguous":
            return _make_contiguous_in_plan(pb, x, keep_alive)
        if meth == "t":
            return x.t()
        if meth == "size":
            if len(args) == 1:
                return tuple(int(s) for s in x.shape)
            return int(x.size(int(args[1])))
        raise NotImplementedError(f"Unsupported method {meth}")

    raise NotImplementedError(f"Unsupported node op {node.op}")


def _exec_fx_node_eager(gm: torch.fx.GraphModule, node: torch.fx.Node, env: Dict[torch.fx.Node, Any]) -> Any:
    def resolve(arg: Any) -> Any:
        if isinstance(arg, torch.fx.Node):
            return env[arg]
        if isinstance(arg, (list, tuple)):
            return type(arg)(resolve(a) for a in arg)
        return arg

    if node.op == "get_attr":
        attr = gm
        for atom in str(node.target).split("."):
            attr = getattr(attr, atom)
        return attr
    if node.op == "call_module":
        sub = gm.get_submodule(str(node.target))
        args = [resolve(a) for a in node.args]
        kwargs = {k: resolve(v) for k, v in node.kwargs.items()}
        return sub(*args, **kwargs)
    if node.op == "call_function":
        args = [resolve(a) for a in node.args]
        kwargs = {k: resolve(v) for k, v in node.kwargs.items()}
        return node.target(*args, **kwargs)
    if node.op == "call_method":
        args = [resolve(a) for a in node.args]
        kwargs = {k: resolve(v) for k, v in node.kwargs.items()}
        return getattr(args[0], str(node.target))(*args[1:], **kwargs)
    if node.op == "output":
        return resolve(node.args[0])
    raise RuntimeError(f"Unexpected FX node op {node.op}")


def _collect_node_refs(arg: Any, out: List[torch.fx.Node]) -> None:
    if isinstance(arg, torch.fx.Node):
        out.append(arg)
    elif isinstance(arg, (list, tuple)):
        for a in arg:
            _collect_node_refs(a, out)
    elif isinstance(arg, dict):
        for v in arg.values():
            _collect_node_refs(v, out)


def _try_compile_full_graph(
    gm: torch.fx.GraphModule,
    example_inputs: Tuple[Any, ...],
) -> Optional[Callable[..., Any]]:
    global _PLAN_COMPILES
    if not example_inputs:
        return None
    if torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in example_inputs):
        return None
    has_gaudi = False
    for inp in example_inputs:
        if isinstance(inp, torch.Tensor):
            if inp.device.type != "gaudi_open":
                return None
            has_gaudi = True
        elif not isinstance(inp, (int, float, bool)):
            return None
    if not has_gaudi:
        return None

    pb = _C.PlanBuilder()
    keep_alive: List[torch.Tensor] = []
    env: Dict[torch.fx.Node, Any] = {}
    tensor_input_slots: List[Tuple[int, torch.Tensor]] = []
    inp_idx = 0

    try:
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                ex = example_inputs[inp_idx]
                if isinstance(ex, torch.Tensor):
                    if isinstance(ex, nn.Parameter) and ex.is_contiguous():
                        slot = ex.detach()
                    else:
                        slot = torch.empty_like(ex.detach().contiguous())
                    keep_alive.append(slot)
                    tensor_input_slots.append((inp_idx, slot))
                    env[node] = slot
                else:
                    env[node] = int(ex) if isinstance(ex, int) else ex
                inp_idx += 1
            elif node.op == "output":
                def resolve(arg: Any) -> Any:
                    if isinstance(arg, torch.fx.Node):
                        return env[arg]
                    if isinstance(arg, (list, tuple)):
                        return type(arg)(resolve(a) for a in arg)
                    return arg

                out_spec = resolve(node.args[0])
                # Ensure output tensors are contiguous inside the plan
                if isinstance(out_spec, torch.Tensor) and not out_spec.is_contiguous():
                    out_spec = _make_contiguous_in_plan(pb, out_spec, keep_alive)
                elif isinstance(out_spec, (tuple, list)):
                    out_spec = type(out_spec)(
                        _make_contiguous_in_plan(pb, o, keep_alive) if isinstance(o, torch.Tensor) and not o.is_contiguous() else o
                        for o in out_spec
                    )

                plan = pb.compile()
                _PLAN_COMPILES += 1
                _PARTITION_STATS["full_compiles"] += 1
                _PARTITION_STATS["compiled_segments"] += 1

                def run_compiled(*runtime_args: Any) -> Any:
                    for idx, slot in tensor_input_slots:
                        src = runtime_args[idx]
                        sc = src if src.is_contiguous() else src.contiguous()
                        if sc.data_ptr() != slot.data_ptr():
                            slot.copy_(sc)
                    plan.execute()
                    if isinstance(out_spec, torch.Tensor):
                        return out_spec.clone()
                    if isinstance(out_spec, (tuple, list)):
                        return type(out_spec)(o.clone() if isinstance(o, torch.Tensor) else o for o in out_spec)
                    return out_spec

                run_compiled._gaudi_plan = plan  # type: ignore[attr-defined]
                run_compiled._gaudi_keep_alive = keep_alive  # type: ignore[attr-defined]
                return run_compiled
            else:
                env[node] = _emit_fx_node_into_plan(gm, node, pb, env, keep_alive)
    except NotImplementedError:
        return None
    return None


def _compile_partitioned_graph(
    gm: torch.fx.GraphModule,
    example_inputs: Tuple[Any, ...],
) -> Optional[Callable[..., Any]]:
    """Partition an FX graph with unsupported ops into maximal contiguous `.gplan` segments + eager steps."""
    global _PLAN_COMPILES
    if not example_inputs:
        return None
    if torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in example_inputs):
        return None
    if not any(isinstance(t, torch.Tensor) and t.device.type == "gaudi_open" for t in example_inputs):
        return None

    # Pass 1: Trace concrete sample outputs per node under no_grad so every segment has exact shapes/dtypes
    sample_env: Dict[torch.fx.Node, Any] = {}
    placeholders: List[torch.fx.Node] = []
    inp_idx = 0
    nodes_list = list(gm.graph.nodes)
    with torch.no_grad():
        for node in nodes_list:
            if node.op == "placeholder":
                placeholders.append(node)
                ex = example_inputs[inp_idx]
                sample_env[node] = ex.detach() if isinstance(ex, torch.Tensor) else ex
                inp_idx += 1
            elif node.op == "output":
                pass
            else:
                sample_env[node] = _exec_fx_node_eager(gm, node, sample_env)

    # Precompute which nodes are consumed by which later nodes
    users_map: Dict[torch.fx.Node, Set[torch.fx.Node]] = {n: set() for n in nodes_list}
    for n in nodes_list:
        refs: List[torch.fx.Node] = []
        _collect_node_refs(n.args, refs)
        _collect_node_refs(n.kwargs, refs)
        for r in refs:
            if r in users_map:
                users_map[r].add(n)

    # Pass 2: Greedily group maximal contiguous compilable runs into CompiledPlan segments
    exec_steps: List[Tuple[str, Any]] = []
    n_compiled_segs = 0
    n_eager_ops = 0

    body_nodes = [n for n in nodes_list if n.op not in ("placeholder", "output")]
    output_node = [n for n in nodes_list if n.op == "output"][-1]

    i = 0
    while i < len(body_nodes):
        # Try growing a maximal compilable segment starting at i
        pb = _C.PlanBuilder()
        keep_alive: List[torch.Tensor] = []
        seg_env: Dict[torch.fx.Node, Any] = {}
        seg_input_slots: Dict[torch.fx.Node, torch.Tensor] = {}
        seg_nodes: List[torch.fx.Node] = []

        j = i
        while j < len(body_nodes):
            cand = body_nodes[j]
            # Populate external inputs needed by `cand` into seg_env (temporarily check via trial)
            refs: List[torch.fx.Node] = []
            _collect_node_refs(cand.args, refs)
            _collect_node_refs(cand.kwargs, refs)
            added_inputs: List[torch.fx.Node] = []
            can_bind = True
            for r in refs:
                if r not in seg_env:
                    sv = sample_env[r]
                    if isinstance(sv, torch.Tensor):
                        if sv.device.type != "gaudi_open":
                            can_bind = False
                            break
                        slot = torch.empty_like(sv.detach().contiguous())
                        keep_alive.append(slot)
                        seg_input_slots[r] = slot
                        seg_env[r] = slot
                        added_inputs.append(r)
                    else:
                        seg_env[r] = sv
                        added_inputs.append(r)
            if not can_bind:
                break

            try:
                out_val = _emit_fx_node_into_plan(gm, cand, pb, seg_env, keep_alive)
                seg_env[cand] = out_val
                seg_nodes.append(cand)
                j += 1
            except NotImplementedError:
                # Roll back newly added external slots that weren't used
                for r in added_inputs:
                    seg_env.pop(r, None)
                    seg_input_slots.pop(r, None)
                break

        # Determine if this segment actually emitted any Gaudi2 compute ops and has live outputs
        seg_set = set(seg_nodes)
        live_outs = [
            n for n in seg_nodes
            if isinstance(seg_env.get(n), torch.Tensor) and any(u not in seg_set for u in users_map[n])
        ]
        if seg_nodes and live_outs:
            # Make all live outputs contiguous inside the plan
            out_specs: List[Tuple[torch.fx.Node, torch.Tensor]] = []
            try:
                for n in live_outs:
                    t = seg_env[n]
                    if not t.is_contiguous():
                        t = _make_contiguous_in_plan(pb, t, keep_alive)
                    out_specs.append((n, t))
                plan = pb.compile()
                _PLAN_COMPILES += 1
                n_compiled_segs += 1
                in_list = list(seg_input_slots.items())
                exec_steps.append(("plan", (plan, in_list, out_specs, keep_alive)))
                i = j
                continue
            except Exception:
                pass

        # Fallback: emit single node as eager step
        exec_steps.append(("eager", body_nodes[i]))
        n_eager_ops += 1
        i += 1

    if n_compiled_segs == 0:
        return None

    _PARTITION_STATS["partitioned_graphs"] += 1
    _PARTITION_STATS["compiled_segments"] += n_compiled_segs
    _PARTITION_STATS["eager_fallback_ops"] += n_eager_ops

    def run_partitioned(*runtime_args: Any) -> Any:
        rt_env: Dict[torch.fx.Node, Any] = {}
        for ph, val in zip(placeholders, runtime_args):
            rt_env[ph] = val
        for kind, payload in exec_steps:
            if kind == "plan":
                plan, in_list, out_specs, _ka = payload
                for src_node, slot in in_list:
                    src = rt_env[src_node]
                    sc = src if src.is_contiguous() else src.contiguous()
                    if sc.data_ptr() != slot.data_ptr():
                        slot.copy_(sc)
                plan.execute()
                for out_node, out_tensor in out_specs:
                    rt_env[out_node] = out_tensor.clone()
            else:
                node = payload
                rt_env[node] = _exec_fx_node_eager(gm, node, rt_env)
        return _exec_fx_node_eager(gm, output_node, rt_env)

    run_partitioned._gaudi_steps = exec_steps  # type: ignore[attr-defined]
    return run_partitioned


def _inputs_signature(args: Tuple[Any, ...]) -> Tuple[Any, ...]:
    sig = []
    for a in args:
        if isinstance(a, torch.Tensor):
            sig.append(("T", tuple(int(s) for s in a.shape), a.dtype, str(a.device)))
        elif isinstance(a, (int, bool)):
            sig.append(("I", int(a)))
        else:
            sig.append(("O", type(a).__name__))
    return tuple(sig)


class _DynamicGaudiOpenRunner:
    """Caches shape-specialized `.gplan` executables (full or partitioned) per runtime input shape."""

    def __init__(self, gm: torch.fx.GraphModule) -> None:
        self.gm = gm
        self.cache: Dict[Tuple[Any, ...], Callable[..., Any]] = {}

    def _compile_for(self, runtime_args: Tuple[Any, ...]) -> Callable[..., Any]:
        fn = _try_compile_full_graph(self.gm, runtime_args)
        if fn is None:
            fn = _compile_partitioned_graph(self.gm, runtime_args)
        if fn is None:
            fn = self.gm.forward
        return fn

    def __call__(self, *runtime_args: Any) -> Any:
        sig = _inputs_signature(runtime_args)
        fn = self.cache.get(sig)
        if fn is None:
            if len(self.cache) > 0:
                _PARTITION_STATS["dynamic_specializations"] += 1
            fn = self._compile_for(runtime_args)
            self.cache[sig] = fn
        return fn(*runtime_args)


def gaudi_open_compiler_backend(
    gm: torch.fx.GraphModule,
    example_inputs: List[Any],
) -> Callable[..., Any]:
    """TorchDynamo backend compiling FX graphs into persistent Gaudi2 `.gplan`s with dynamic shapes & partitioning."""
    runner = _DynamicGaudiOpenRunner(gm)
    # Eagerly specialize for concrete example_inputs if they don't contain symbolic FakeTensors
    ex_tuple = tuple(example_inputs)
    try:
        is_concrete = all(
            (isinstance(x, torch.Tensor) and type(x) in (torch.Tensor, nn.Parameter) and not x.is_meta)
            or isinstance(x, (int, float, bool))
            for x in ex_tuple
        )
        if is_concrete and any(isinstance(x, torch.Tensor) and x.device.type == "gaudi_open" for x in ex_tuple):
            sig = _inputs_signature(ex_tuple)
            runner.cache[sig] = runner._compile_for(ex_tuple)
    except Exception:
        pass
    return runner


def register_dynamo_backend() -> None:
    try:
        import torch._dynamo as dynamo
        if "gaudi_open" not in dynamo.list_backends():
            dynamo.register_backend(name="gaudi_open", compiler_fn=gaudi_open_compiler_backend)
    except Exception:
        pass


def get_compile_count() -> int:
    return _PLAN_COMPILES


def get_partition_stats() -> Dict[str, int]:
    return dict(_PARTITION_STATS)
