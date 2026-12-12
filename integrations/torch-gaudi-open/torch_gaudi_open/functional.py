# SPDX-License-Identifier: MIT
"""FlashAttention-2 Forward + SRAM-Tiled 4-DCORE MME Backward for `torch.gaudi_open`."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from . import _C


class FlashAttention2Function(torch.autograd.Function):
    """Differentiable FlashAttention-2 on Gaudi2 HL-225 (zero SynapseAI).

    - Forward: Native 4-DCORE MME + 48 MiB SRAM tiled FlashAttention-2 (`F.scaled_dot_product_attention`).
    - Backward:
      - Fast path (causal/non-causal + GQA, `D % 64 == 0`, `attn_mask is None`): executes the new
        v0.5 **SRAM-Tiled 4-DCORE MME + `go_fa2_bwd_tile`** backward kernel (`_C.flash_attn_backward_mme`)
        in **1 single `HL_IOCTL_CS`** with automatic MME GQA head reduction!
      - Custom-mask fallback: exact 4-DCORE MME (zero-copy `trans_a`/`trans_b` `bmm`) + 24-TPC backward.
    """

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        scale: Optional[float] = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError("flash_attention expects 4D [B, H, S, D] tensors")
        B, n_q, S_q, D = query.shape
        _, n_kv, S_kv, _ = key.shape
        use_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        use_gqa = bool(enable_gqa or (n_q != n_kv))

        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=use_scale,
            enable_gqa=use_gqa,
        )
        ctx.save_for_backward(
            query,
            key,
            value,
            out,
            attn_mask if attn_mask is not None else torch.empty(0, device=query.device),
        )
        ctx.has_mask = attn_mask is not None
        ctx.is_causal = bool(is_causal)
        ctx.scale = use_scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, saved_mask = ctx.saved_tensors
        attn_mask = saved_mask if ctx.has_mask else None
        is_causal = ctx.is_causal
        scale = ctx.scale

        B, n_q, S_q, D = q.shape
        _, n_kv, S_kv, _ = k.shape

        # v0.5 Fast Path: Native SRAM-Tiled 4-DCORE MME + go_fa2_bwd_tile in ONE HL_IOCTL_CS!
        if (
            attn_mask is None
            and q.device.type == "gaudi_open"
            and (D % 64) == 0
            and (n_q % n_kv) == 0
        ):
            dQ, dK, dV = _C.flash_attn_backward_mme(q, k, v, out, grad_out, is_causal, scale)
            return dQ, dK, dV, None, None, None, None

        # Explicit custom-mask path on Gaudi2 4-DCORE MME + 24-TPC
        gqa = n_q // n_kv
        q_dt, k_dt, v_dt = q.dtype, k.dtype, v.dtype
        dev = q.device

        q_f = q.to(torch.float32).contiguous()
        k_f = k.to(torch.float32).contiguous()
        v_f = v.to(torch.float32).contiguous()
        dO_f = grad_out.to(torch.float32).contiguous()

        if gqa > 1:
            k_exp = k_f.unsqueeze(2).expand(B, n_kv, gqa, S_kv, D).reshape(B * n_q, S_kv, D).contiguous()
            v_exp = v_f.unsqueeze(2).expand(B, n_kv, gqa, S_kv, D).reshape(B * n_q, S_kv, D).contiguous()
        else:
            k_exp = k_f.reshape(B * n_q, S_kv, D)
            v_exp = v_f.reshape(B * n_q, S_kv, D)

        q_3d = q_f.reshape(B * n_q, S_q, D)
        dO_3d = dO_f.reshape(B * n_q, S_q, D)

        scores = torch.bmm(q_3d, k_exp.transpose(-1, -2)) * scale
        if is_causal:
            causal = torch.triu(torch.full((S_q, S_kv), -1e9, dtype=torch.float32), diagonal=1).to(dev)
            scores = scores + causal.unsqueeze(0)
        if attn_mask is not None:
            m = attn_mask
            if m.dtype == torch.bool:
                m = torch.where(m, 0.0, -1e9).to(torch.float32)
            else:
                m = m.to(torch.float32)
            if m.ndim == 2:
                m = m.unsqueeze(0)
            elif m.ndim == 4:
                m = m.expand(B, n_q, S_q, S_kv).reshape(B * n_q, S_q, S_kv)
            scores = scores + m

        P = F.softmax(scores, dim=-1)
        dV_exp = torch.bmm(P.transpose(-1, -2), dO_3d)
        dP = torch.bmm(dO_3d, v_exp.transpose(-1, -2))
        dS = torch._softmax_backward_data(dP, P, -1, torch.float32) * scale
        dQ_3d = torch.bmm(dS, k_exp)
        dK_exp = torch.bmm(dS.transpose(-1, -2), q_3d)

        dQ = dQ_3d.reshape(B, n_q, S_q, D)
        if gqa > 1:
            dK = dK_exp.reshape(B, n_kv, gqa, S_kv, D).sum(dim=2)
            dV = dV_exp.reshape(B, n_kv, gqa, S_kv, D).sum(dim=2)
        else:
            dK = dK_exp.reshape(B, n_kv, S_kv, D)
            dV = dV_exp.reshape(B, n_kv, S_kv, D)

        return dQ.to(q_dt), dK.to(k_dt), dV.to(v_dt), None, None, None, None


def flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Differentiable FlashAttention-2 (SRAM-Tiled MME-FA2 forward + SRAM-Tiled MME-FA2 backward)."""
    return FlashAttention2Function.apply(query, key, value, attn_mask, is_causal, scale, enable_gqa)
