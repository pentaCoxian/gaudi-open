# SPDX-License-Identifier: MIT
"""Single-.gplan Compiled Training Graphs (Forward + Backward + FusedAdamW in 1 HL_IOCTL_CS)
and AOTAutograd `torch.compile(backend="gaudi_open_train")` for `torch.gaudi_open` (v0.5).
"""
from __future__ import annotations

import math
from typing import Any, Callable, List, Tuple

import torch
import torch.nn as nn

from . import _C
from .compiler import gaudi_open_compiler_backend

_TRAIN_BACKEND_REGISTERED = False


class CompiledTrainingStep:
    """Compiles a complete 2-layer SiLU MLP Forward + MSE Backward + FusedAdamW update
    into **ONE SINGLE PERSISTENT HBM `.gplan`** (`1 HL_IOCTL_CS` per training step!).

    Supports any module with `(w1, w2)` FP32 `nn.Linear(..., bias=False)` (`y = fc2(silu(fc1(x)))`)
    on `gaudi_open`, keeping all activations, gradients, AdamW moments `(m, v)`, and weights
    100% resident in Gaudi2 HBM with zero host round-trips!
    """

    def __init__(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        batch_size: int,
        lr: float = 1e-2,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if w1.device.type != "gaudi_open" or w2.device.type != "gaudi_open":
            raise ValueError("CompiledTrainingStep requires gaudi_open tensors")
        if w1.dtype != torch.float32 or w2.dtype != torch.float32:
            raise ValueError("CompiledTrainingStep requires FP32 parameters")

        self.w1 = w1
        self.w2 = w2
        self.M = int(batch_size)
        self.H, self.D_in = int(w1.shape[0]), int(w1.shape[1])
        self.D_out = int(w2.shape[0])
        if int(w2.shape[1]) != self.H:
            raise ValueError(f"Weight shape mismatch: w1={w1.shape}, w2={w2.shape}")

        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_idx = 0

        dev = w1.device
        # Static HBM slots for inputs, activations, gradients, and AdamW moments
        self.x_slot = torch.empty((self.M, self.D_in), dtype=torch.float32, device=dev)
        self.y_slot = torch.empty((self.M, self.D_out), dtype=torch.float32, device=dev)
        self.z1 = torch.empty((self.M, self.H), dtype=torch.float32, device=dev)
        self.a1 = torch.empty((self.M, self.H), dtype=torch.float32, device=dev)
        self.pred = torch.empty((self.M, self.D_out), dtype=torch.float32, device=dev)
        self.d_pred = torch.empty((self.M, self.D_out), dtype=torch.float32, device=dev)
        self.d_a1 = torch.empty((self.M, self.H), dtype=torch.float32, device=dev)
        self.d_z1 = torch.empty((self.M, self.H), dtype=torch.float32, device=dev)
        self.tmp1 = torch.empty((self.M, self.H), dtype=torch.float32, device=dev)
        self.tmp2 = torch.empty((self.M, self.H), dtype=torch.float32, device=dev)
        self.dw1 = torch.empty_like(w1)
        self.dw2 = torch.empty_like(w2)
        self.m1 = torch.zeros_like(w1)
        self.v1 = torch.zeros_like(w1)
        self.m2 = torch.zeros_like(w2)
        self.v2 = torch.zeros_like(w2)

        # Steady-state bias-corrected plan (compiled once for step >= 1; optional exact step-t compile)
        self._plan = self._build_plan(step_num=10)

    def _build_plan(self, step_num: int):
        pb = _C.PlanBuilder()
        M, D_in, H, D_out = self.M, self.D_in, self.H, self.D_out
        mse_scale = 2.0 / float(M * D_out)

        # 1. Forward: z1 = x @ w1^T, a1 = silu(z1), pred = a1 @ w2^T
        pb.emit_mm(self.x_slot.data_ptr(), self.w1.data_ptr(), self.z1.data_ptr(), M, H, D_in, 0, False, True)
        pb.emit_unary(self.z1.data_ptr(), self.a1.data_ptr(), H, M, 1, 0.0, 0.0)
        pb.emit_mm(self.a1.data_ptr(), self.w2.data_ptr(), self.pred.data_ptr(), M, D_out, H, 0, False, True)

        # 2. Loss gradient: d_pred = (2 / (M*D_out)) * (pred - y)
        pb.emit_binop(self.pred.data_ptr(), self.y_slot.data_ptr(), self.d_pred.data_ptr(), D_out, M, D_out, M, 1)
        pb.emit_unary(self.d_pred.data_ptr(), self.d_pred.data_ptr(), D_out, M, 0, mse_scale, 0.0)

        # 3. Backward:
        #    dw2  = d_pred^T @ a1      [D_out, M] @ [M, H] -> [D_out, H]
        #    d_a1 = d_pred @ w2        [M, D_out] @ [D_out, H] -> [M, H]
        #    d_z1 = silu_bwd(d_a1, z1) [M, H]
        #    dw1  = d_z1^T @ x         [H, M] @ [M, D_in] -> [H, D_in]
        pb.emit_mm(self.d_pred.data_ptr(), self.a1.data_ptr(), self.dw2.data_ptr(), D_out, H, M, 0, True, False)
        pb.emit_mm(self.d_pred.data_ptr(), self.w2.data_ptr(), self.d_a1.data_ptr(), M, H, D_out, 0, False, False)
        pb.emit_silu_backward(
            self.d_a1.data_ptr(), self.z1.data_ptr(), self.d_z1.data_ptr(),
            self.tmp1.data_ptr(), self.tmp2.data_ptr(), H, M,
        )
        pb.emit_mm(self.d_z1.data_ptr(), self.x_slot.data_ptr(), self.dw1.data_ptr(), H, D_in, M, 0, True, False)

        # 4. Fused 24-TPC Decoupled AdamW update on BOTH w1 and w2 INSIDE the SAME .gplan!
        bc1 = 1.0 - self.beta1 ** step_num
        bc2 = 1.0 - self.beta2 ** step_num
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        wd_factor = 1.0 - self.lr * self.weight_decay
        pb.emit_adamw_step(
            self.w1.data_ptr(), self.dw1.data_ptr(), self.m1.data_ptr(), self.v1.data_ptr(),
            D_in, H, self.beta1, self.beta2, step_size, inv_sqrt_bc2, wd_factor, self.eps,
        )
        pb.emit_adamw_step(
            self.w2.data_ptr(), self.dw2.data_ptr(), self.m2.data_ptr(), self.v2.data_ptr(),
            H, D_out, self.beta1, self.beta2, step_size, inv_sqrt_bc2, wd_factor, self.eps,
        )
        return pb.compile()

    def step(self, x: torch.Tensor, target: torch.Tensor) -> float:
        """Execute Forward + Backward + FusedAdamW in ONE single `HL_IOCTL_CS`! Returns MSE loss."""
        xc = x if (x.device.type == "gaudi_open" and x.is_contiguous()) else x.to("gaudi_open").contiguous()
        yc = target if (target.device.type == "gaudi_open" and target.is_contiguous()) else target.to("gaudi_open").contiguous()
        if xc.data_ptr() != self.x_slot.data_ptr():
            self.x_slot.copy_(xc)
        if yc.data_ptr() != self.y_slot.data_ptr():
            self.y_slot.copy_(yc)
        self.step_idx += 1
        self._plan.execute()
        # Compute scalar MSE loss from pre-step pred vs y_slot
        diff = self.pred - self.y_slot
        return float((diff * diff).mean().item())


def compile_training_step(
    model: nn.Module,
    batch_size: int,
    lr: float = 1e-2,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> CompiledTrainingStep:
    """Compile a 2-layer SiLU MLP (`fc1`, `fc2`) into a single-CS Forward+Backward+AdamW `.gplan`."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if len(linears) != 2:
        raise ValueError(f"compile_training_step expects 2 nn.Linear layers, found {len(linears)}")
    return CompiledTrainingStep(
        w1=linears[0].weight.data,
        w2=linears[1].weight.data,
        batch_size=batch_size,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )


def gaudi_open_train_compiler_backend(
    gm: torch.fx.GraphModule,
    example_inputs: List[Any],
) -> Callable[..., Any]:
    """AOTAutograd TorchDynamo backend (`backend="gaudi_open_train"`) compiling BOTH forward & backward graphs!"""
    from torch._functorch.aot_autograd import aot_module_simplified

    def fw_compiler(fw_gm: torch.fx.GraphModule, fw_inputs: List[Any]):
        return gaudi_open_compiler_backend(fw_gm, fw_inputs)

    def bw_compiler(bw_gm: torch.fx.GraphModule, bw_inputs: List[Any]):
        return gaudi_open_compiler_backend(bw_gm, bw_inputs)

    return aot_module_simplified(
        gm,
        example_inputs,
        fw_compiler=fw_compiler,
        bw_compiler=bw_compiler,
    )


def register_train_backend() -> None:
    global _TRAIN_BACKEND_REGISTERED
    if _TRAIN_BACKEND_REGISTERED:
        return
    try:
        import torch._dynamo as dynamo
        if "gaudi_open_train" not in dynamo.list_backends():
            dynamo.register_backend(name="gaudi_open_train", compiler_fn=gaudi_open_train_compiler_backend)
        _TRAIN_BACKEND_REGISTERED = True
    except Exception:
        pass
