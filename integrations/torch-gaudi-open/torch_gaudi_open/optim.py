# SPDX-License-Identifier: MIT
"""Fused 24-TPC AdamW optimizer for `torch.gaudi_open` (zero temporary HBM allocations)."""
from __future__ import annotations

import math
from typing import Any, Iterable, Tuple

import torch
from torch.optim import Optimizer

from . import _C


class FusedAdamW(Optimizer):
    """Decoupled AdamW running in a single fused 24-TPC pass (`go_adamw_step_f32`) on Gaudi2 HBM.

    Matches `torch.optim.AdamW` mathematically:
        p = p * (1 - lr * weight_decay)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        p = p - (lr / (1 - beta1^t)) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps)

    For BF16/FP16 parameters on `gaudi_open`, maintains an FP32 master copy in HBM automatically.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            wd_factor = 1.0 - lr * weight_decay

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("FusedAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if p.device.type == "gaudi_open":
                        state["exp_avg"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                        state["exp_avg_sq"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                        if p.dtype != torch.float32:
                            state["master_fp32"] = p.detach().to(torch.float32).contiguous()
                    else:
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state["step"] += 1
                step = int(state["step"])
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                step_size = lr / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                if p.device.type == "gaudi_open":
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    g_f32 = grad if (grad.dtype == torch.float32 and grad.is_contiguous()) else grad.to(torch.float32).contiguous()

                    if p.dtype == torch.float32 and p.is_contiguous():
                        _C.fused_adamw_step(
                            p.data, g_f32, exp_avg, exp_avg_sq,
                            beta1, beta2, step_size, inv_sqrt_bc2, wd_factor, eps,
                        )
                    else:
                        master = state.get("master_fp32")
                        if master is None:
                            master = p.detach().to(torch.float32).contiguous()
                            state["master_fp32"] = master
                        _C.fused_adamw_step(
                            master, g_f32, exp_avg, exp_avg_sq,
                            beta1, beta2, step_size, inv_sqrt_bc2, wd_factor, eps,
                        )
                        p.data.copy_(master.to(p.dtype))
                else:
                    # Standard decoupled AdamW fallback for CPU/other tensors
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    p.mul_(wd_factor)
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
