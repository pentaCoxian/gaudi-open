# SPDX-License-Identifier: MIT
"""torch.compile(model, backend="gaudi_open") — FX Graph to Single Persistent Gaudi2 .gplan Compiler.

Captures a TorchDynamo FX GraphModule on `gaudi_open` tensors, allocates static HBM intermediate
buffers, lowers all supported ops (Linear/mm/addmm, RMSNorm, Softmax, SiLU/GELU/ReLU/Sigmoid/Tanh/
Neg/Abs/Exp/Sqrt, Add/Sub/Mul/Div, BF16<->FP32 casts, views) into a SINGLE persistent HBM `.gplan`
via `libgaudi_open.so`, and executes the entire multi-layer subgraph in ONE `HL_IOCTL_CS`!
"""
from __future__ import annotations

import operator
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _C

_PLAN_COMPILES = 0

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


def _dt_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise NotImplementedError(f"Unsupported dtype for .gplan: {dtype}")


def _to_f32_in_plan(
    pb: _C.PlanBuilder,
    t: torch.Tensor,
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t
    if t.dtype != torch.bfloat16:
        raise NotImplementedError(f"Cannot cast {t.dtype} -> float32 in .gplan")
    out = torch.empty(t.shape, dtype=torch.float32, device=t.device)
    keep_alive.append(out)
    ne0 = int(t.shape[-1]) if t.ndim >= 1 else int(t.numel())
    rows = int(t.numel() // max(1, ne0))
    pb.emit_cast(t.data_ptr(), out.data_ptr(), ne0, rows, 1, 0)
    return out


def _to_dtype_in_plan(
    pb: _C.PlanBuilder,
    t: torch.Tensor,
    target_dtype: torch.dtype,
    keep_alive: List[torch.Tensor],
) -> torch.Tensor:
    if t.dtype == target_dtype:
        return t
    if {t.dtype, target_dtype} != {torch.float32, torch.bfloat16}:
        raise NotImplementedError(f"Unsupported cast {t.dtype} -> {target_dtype}")
    out = torch.empty(t.shape, dtype=target_dtype, device=t.device)
    keep_alive.append(out)
    ne0 = int(t.shape[-1]) if t.ndim >= 1 else int(t.numel())
    rows = int(t.numel() // max(1, ne0))
    pb.emit_cast(t.data_ptr(), out.data_ptr(), ne0, rows, _dt_code(t.dtype), _dt_code(target_dtype))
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


def _try_compile_fx_to_gplan(
    gm: torch.fx.GraphModule,
    example_inputs: List[torch.Tensor],
) -> Optional[Callable[..., Any]]:
    global _PLAN_COMPILES
    if not example_inputs:
        return None
    if torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in example_inputs):
        # Autograd graphs fall back cleanly to eager PrivateUse1 native kernels
        return None
    for inp in example_inputs:
        if not isinstance(inp, torch.Tensor) or inp.device.type != "gaudi_open":
            return None

    pb = _C.PlanBuilder()
    keep_alive: List[torch.Tensor] = []
    env: Dict[torch.fx.Node, Any] = {}
    input_slots: List[torch.Tensor] = []
    inp_idx = 0

    def resolve(arg: Any) -> Any:
        if isinstance(arg, torch.fx.Node):
            return env[arg]
        if isinstance(arg, (list, tuple)):
            return type(arg)(resolve(a) for a in arg)
        return arg

    linear_fns = {F.linear, getattr(torch._C._nn, "linear", F.linear)}
    rms_norm_fns = {F.rms_norm, getattr(torch, "rms_norm", F.rms_norm)}

    try:
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                ex = example_inputs[inp_idx]
                inp_idx += 1
                # Reuse parameter/buffer storage directly (zero-copy!), allocate static slot for activations
                if isinstance(ex, nn.Parameter) and ex.is_contiguous():
                    slot = ex.detach()
                else:
                    slot = torch.empty_like(ex.detach().contiguous())
                keep_alive.append(slot)
                input_slots.append(slot)
                env[node] = slot

            elif node.op == "get_attr":
                attr = gm
                for atom in str(node.target).split("."):
                    attr = getattr(attr, atom)
                if isinstance(attr, torch.Tensor):
                    if attr.device.type != "gaudi_open":
                        raise NotImplementedError("CPU attr in gaudi_open graph")
                    t = attr.detach().contiguous()
                    keep_alive.append(t)
                    env[node] = t
                else:
                    env[node] = attr

            elif node.op == "call_module":
                sub = gm.get_submodule(str(node.target))
                args = [resolve(a) for a in node.args]
                x = args[0]
                if isinstance(sub, nn.Linear):
                    env[node] = _emit_linear_in_plan(pb, x, sub.weight.detach(), sub.bias.detach() if sub.bias is not None else None, keep_alive)
                elif isinstance(sub, nn.SiLU):
                    xf = _to_f32_in_plan(pb, x, keep_alive)
                    yf = torch.empty_like(xf)
                    keep_alive.append(yf)
                    ne0 = int(xf.shape[-1])
                    pb.emit_unary(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0), 1, 0.0, 0.0)
                    env[node] = _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)
                elif isinstance(sub, nn.GELU):
                    xf = _to_f32_in_plan(pb, x, keep_alive)
                    yf = torch.empty_like(xf)
                    keep_alive.append(yf)
                    ne0 = int(xf.shape[-1])
                    pb.emit_unary(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0), 2, 0.0, 0.0)
                    env[node] = _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)
                elif isinstance(sub, nn.ReLU):
                    xf = _to_f32_in_plan(pb, x, keep_alive)
                    yf = torch.empty_like(xf)
                    keep_alive.append(yf)
                    ne0 = int(xf.shape[-1])
                    pb.emit_unary(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0), 3, 0.0, 0.0)
                    env[node] = _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)
                elif hasattr(nn, "RMSNorm") and isinstance(sub, nn.RMSNorm):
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
                    env[node] = _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)
                else:
                    raise NotImplementedError(f"Unsupported module {type(sub).__name__}")

            elif node.op == "call_function":
                fn = node.target
                args = [resolve(a) for a in node.args]
                kwargs = {k: resolve(v) for k, v in node.kwargs.items()}

                if fn in linear_fns:
                    w = args[1]
                    b = args[2] if len(args) > 2 else kwargs.get("bias", None)
                    env[node] = _emit_linear_in_plan(pb, args[0], w, b, keep_alive)

                elif fn in (torch.mm, torch.matmul, operator.matmul):
                    a, b = args[0], args[1]
                    if a.ndim != 2 or b.ndim != 2:
                        raise NotImplementedError("Only 2D mm/matmul supported in .gplan")
                    dt = a.dtype
                    b_use = _to_dtype_in_plan(pb, b, dt, keep_alive) if b.dtype != dt else b
                    M, K = int(a.shape[0]), int(a.shape[1])
                    N = int(b_use.shape[1])
                    out = torch.empty((M, N), dtype=dt, device=a.device)
                    keep_alive.append(out)
                    tb = (not b_use.is_contiguous()) and (b_use.stride(0) == 1 and b_use.stride(1) == b_use.size(0))
                    if not b_use.is_contiguous() and not tb:
                        raise NotImplementedError("Strided matmul B not supported in .gplan")
                    pb.emit_mm(a.data_ptr(), b_use.data_ptr(), out.data_ptr(), M, N, K, _dt_code(dt), False, tb)
                    env[node] = out

                elif fn in _BINOP_CODES:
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
                        env[node] = _to_dtype_in_plan(pb, yf, a.dtype, keep_alive)
                    elif isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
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
                        env[node] = _to_dtype_in_plan(pb, yf, a.dtype, keep_alive)
                    else:
                        raise NotImplementedError("Unsupported binop operand types")

                elif fn in _UNARY_CODES:
                    x = args[0]
                    xf = _to_f32_in_plan(pb, x, keep_alive)
                    yf = torch.empty_like(xf)
                    keep_alive.append(yf)
                    ne0 = int(xf.shape[-1])
                    pb.emit_unary(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0), _UNARY_CODES[fn], 0.0, 0.0)
                    env[node] = _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)

                elif fn in rms_norm_fns:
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
                    env[node] = _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)

                elif fn in (F.softmax, torch.softmax):
                    x = args[0]
                    dim = kwargs.get("dim", args[1] if len(args) > 1 else -1)
                    if dim not in (-1, x.ndim - 1):
                        raise NotImplementedError("Only last-dim softmax supported in .gplan")
                    xf = _to_f32_in_plan(pb, x, keep_alive)
                    yf = torch.empty_like(xf)
                    keep_alive.append(yf)
                    ne0 = int(xf.shape[-1])
                    pb.emit_softmax(xf.data_ptr(), yf.data_ptr(), ne0, int(xf.numel() // ne0))
                    env[node] = _to_dtype_in_plan(pb, yf, x.dtype, keep_alive)

                else:
                    raise NotImplementedError(f"Unsupported function {fn}")

            elif node.op == "call_method":
                meth = str(node.target)
                args = [resolve(a) for a in node.args]
                x = args[0]
                if meth == "to":
                    dt = args[1] if len(args) > 1 and isinstance(args[1], torch.dtype) else node.kwargs.get("dtype")
                    env[node] = _to_dtype_in_plan(pb, x, dt, keep_alive) if isinstance(dt, torch.dtype) else x
                elif meth == "float":
                    env[node] = _to_dtype_in_plan(pb, x, torch.float32, keep_alive)
                elif meth == "bfloat16":
                    env[node] = _to_dtype_in_plan(pb, x, torch.bfloat16, keep_alive)
                elif meth in ("view", "reshape"):
                    shape = args[1:] if len(args) > 2 or not isinstance(args[1], (tuple, list)) else args[1]
                    env[node] = x.view(*shape)
                elif meth == "contiguous":
                    env[node] = x
                elif meth == "t":
                    env[node] = x.t()
                else:
                    raise NotImplementedError(f"Unsupported method {meth}")

            elif node.op == "output":
                out_spec = resolve(node.args[0])
                plan = pb.compile()
                _PLAN_COMPILES += 1

                def run_compiled(*runtime_args: torch.Tensor) -> Any:
                    for slot, src in zip(input_slots, runtime_args):
                        sc = src if src.is_contiguous() else src.contiguous()
                        if sc.data_ptr() != slot.data_ptr():
                            slot.copy_(sc)
                    plan.execute()
                    if isinstance(out_spec, torch.Tensor):
                        return out_spec.clone()
                    if isinstance(out_spec, (tuple, list)):
                        return type(out_spec)(o.clone() if isinstance(o, torch.Tensor) else o for o in out_spec)
                    return out_spec

                # Keep references to plan & static HBM buffers alive with the callable
                run_compiled._gaudi_plan = plan  # type: ignore[attr-defined]
                run_compiled._gaudi_keep_alive = keep_alive  # type: ignore[attr-defined]
                return run_compiled
    except NotImplementedError:
        return None
    return None


def gaudi_open_compiler_backend(
    gm: torch.fx.GraphModule,
    example_inputs: List[torch.Tensor],
) -> Callable[..., Any]:
    """TorchDynamo backend compiling FX graphs into a single persistent Gaudi2 .gplan."""
    compiled = _try_compile_fx_to_gplan(gm, example_inputs)
    if compiled is not None:
        return compiled
    return gm.forward


def register_dynamo_backend() -> None:
    try:
        import torch._dynamo as dynamo
        if "gaudi_open" not in dynamo.list_backends():
            dynamo.register_backend(name="gaudi_open", compiler_fn=gaudi_open_compiler_backend)
    except Exception:
        pass


def get_compile_count() -> int:
    return _PLAN_COMPILES
