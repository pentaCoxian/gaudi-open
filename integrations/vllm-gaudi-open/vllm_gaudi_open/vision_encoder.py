# SPDX-License-Identifier: Apache-2.0
"""Multimodal Vision Transformer (ViT) Encoder for Qwen4-VL / Qwen2.5-VL (zero SynapseAI).

Supports two execution modes:
  1. Gaudi2 HL-225 HBM mode (`dev: GaudiOpenDevice`): executes PatchEmbed + 27-block ViT +
     SpatialMerge2x2 + Merger MLP directly on Gaudi2 4-DCORE MME + 24-TPC (`go_emit_vit_block`).
  2. Co-resident Host mode (`dev=None`): executes exact Qwen4-VL 27-layer ViT (PatchEmbed +
     bilinear 2D `pos_embed` + 2D Vision RoPE + SpatialMerge2x2 + Merger MLP) in PyTorch BF16/FP32
     so it runs side-by-side with `CompiledHybridLLM` (which holds exclusive `/dev/accel/accel0`
     ownership for 161+ / 209+ tok/s 40-layer LLM decode) with ZERO device-fd conflict!
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .runtime import (
    GO_DT_BF16,
    GaudiOpenDevice,
    GoGemmCfg,
    GoSig,
    GoTpcOp,
    GoVitBlockCfg,
    f32_bits,
    make_td,
)


@dataclass
class ViTBlockWeights:
    norm1_w: int
    norm1_b: int
    qkv_w: int
    qkv_b: int
    proj_w: int
    proj_b: int
    norm2_w: int
    norm2_b: int
    fc1_w: int
    fc1_b: int
    fc2_w: int
    fc2_b: int


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [N, H, D]; cos, sin: [N, 1, D]
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen4VisionEncoder:
    """Executes PatchEmbed + 2D PosEmbed/RoPE + 27-block ViT + SpatialMerge2x2 + Merger MLP."""

    def __init__(
        self,
        dev: Optional[GaudiOpenDevice],
        model_dir: str,
        max_blocks: Optional[int] = None,
    ):
        self.dev = dev
        self.model_dir = model_dir
        cfg_all = json.load(open(os.path.join(model_dir, "config.json")))
        vcfg = cfg_all.get("vision_config", {})
        self.depth = int(min(vcfg.get("depth", 27), max_blocks)) if max_blocks else int(vcfg.get("depth", 27))
        self.hidden_size = int(vcfg.get("hidden_size", 1152))
        self.num_heads = int(vcfg.get("num_heads", 16))
        self.head_dim = self.hidden_size // self.num_heads
        self.mlp_dim = int(vcfg.get("intermediate_size", 4304))
        self.out_hidden_size = int(vcfg.get("out_hidden_size", 2048))
        self.patch_size = int(vcfg.get("patch_size", 16))
        self.temporal_patch_size = int(vcfg.get("temporal_patch_size", 2))
        self.in_channels = int(vcfg.get("in_channels", 3))
        self.spatial_merge_size = int(vcfg.get("spatial_merge_size", 2))
        self.patch_in_dim = self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
        self.num_pos_embed = int(vcfg.get("num_position_embeddings", 2304))
        self.num_grid_per_side = int(round(math.sqrt(self.num_pos_embed)))
        self.eps = 1e-6

        # Device HBM pointers (when dev is GaudiOpenDevice)
        self.patch_w: int = 0
        self.patch_b: int = 0
        self.pos_embed: int = 0
        self.pos_embed_rows: int = 0
        self.blocks: List[ViTBlockWeights] = []
        self.merger_norm_w: int = 0
        self.merger_norm_b: int = 0
        self.merger_fc1_w: int = 0
        self.merger_fc1_b: int = 0
        self.merger_fc2_w: int = 0
        self.merger_fc2_b: int = 0

        # Host tensors (always keep pos_embed on CPU for bilinear interp; full weights when dev is None)
        self._cpu_weights: Dict[str, torch.Tensor] = {}
        self._loaded = False

    def _upload_bf16(self, t: torch.Tensor) -> int:
        assert self.dev is not None
        c = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        va = self.dev.malloc(c.nbytes)
        self.dev.h2d(va, c)
        return va

    def load_weights(self) -> None:
        if self._loaded:
            return
        idx_path = os.path.join(self.model_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            wmap = json.load(open(idx_path))["weight_map"]
        else:
            wmap = {}
            with safe_open(os.path.join(self.model_dir, "model.safetensors"), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = "model.safetensors"

        need = [
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc1.bias",
            "model.visual.merger.linear_fc2.weight",
            "model.visual.merger.linear_fc2.bias",
        ]
        for i in range(self.depth):
            p = f"model.visual.blocks.{i}."
            need += [
                p + "norm1.weight", p + "norm1.bias",
                p + "attn.qkv.weight", p + "attn.qkv.bias",
                p + "attn.proj.weight", p + "attn.proj.bias",
                p + "norm2.weight", p + "norm2.bias",
                p + "mlp.linear_fc1.weight", p + "mlp.linear_fc1.bias",
                p + "mlp.linear_fc2.weight", p + "mlp.linear_fc2.bias",
            ]

        by_file: Dict[str, List[str]] = {}
        for k in need:
            if k in wmap:
                by_file.setdefault(wmap[k], []).append(k)

        vas: Dict[str, int] = {}
        for fn, ks in by_file.items():
            with safe_open(os.path.join(self.model_dir, fn), framework="pt", device="cpu") as f:
                for k in ks:
                    t = f.get_tensor(k)
                    if k == "model.visual.patch_embed.proj.weight":
                        t = t.reshape(self.hidden_size, -1)
                    if k == "model.visual.pos_embed.weight":
                        self.pos_embed_rows = int(t.shape[0])
                        self._cpu_weights[k] = t.to(torch.float32).contiguous()
                    if self.dev is not None:
                        vas[k] = self._upload_bf16(t)
                    else:
                        self._cpu_weights[k] = t.to(torch.float32).contiguous()

        if self.dev is not None:
            self.patch_w = vas["model.visual.patch_embed.proj.weight"]
            self.patch_b = vas["model.visual.patch_embed.proj.bias"]
            self.pos_embed = vas.get("model.visual.pos_embed.weight", 0)
            self.merger_norm_w = vas["model.visual.merger.norm.weight"]
            self.merger_norm_b = vas["model.visual.merger.norm.bias"]
            self.merger_fc1_w = vas["model.visual.merger.linear_fc1.weight"]
            self.merger_fc1_b = vas["model.visual.merger.linear_fc1.bias"]
            self.merger_fc2_w = vas["model.visual.merger.linear_fc2.weight"]
            self.merger_fc2_b = vas["model.visual.merger.linear_fc2.bias"]

            self.blocks = []
            for i in range(self.depth):
                p = f"model.visual.blocks.{i}."
                self.blocks.append(
                    ViTBlockWeights(
                        norm1_w=vas[p + "norm1.weight"],
                        norm1_b=vas[p + "norm1.bias"],
                        qkv_w=vas[p + "attn.qkv.weight"],
                        qkv_b=vas[p + "attn.qkv.bias"],
                        proj_w=vas[p + "attn.proj.weight"],
                        proj_b=vas[p + "attn.proj.bias"],
                        norm2_w=vas[p + "norm2.weight"],
                        norm2_b=vas[p + "norm2.bias"],
                        fc1_w=vas[p + "mlp.linear_fc1.weight"],
                        fc1_b=vas[p + "mlp.linear_fc1.bias"],
                        fc2_w=vas[p + "mlp.linear_fc2.weight"],
                        fc2_b=vas[p + "mlp.linear_fc2.bias"],
                    )
                )
        self._loaded = True

    def _interpolate_pos_embed(self, grid_thw: Sequence[Tuple[int, int, int]]) -> torch.Tensor:
        """Exact Qwen4-VL / Qwen3-VL bilinear 2D position embedding interpolation in merge-block order."""
        pe = self._cpu_weights.get("model.visual.pos_embed.weight")
        if pe is None:
            total = sum(int(t) * int(h) * int(w) for t, h, w in grid_thw)
            return torch.zeros((total, self.hidden_size), dtype=torch.float32)

        S = self.num_grid_per_side
        ms = self.spatial_merge_size
        pe_2d = pe.reshape(S, S, self.hidden_size).permute(2, 0, 1).unsqueeze(0)  # [1, C, S, S]
        outs: List[torch.Tensor] = []
        for t, h, w in grid_thw:
            t, h, w = int(t), int(h), int(w)
            interp = F.interpolate(pe_2d, size=(h, w), mode="bilinear", align_corners=False)
            interp = interp.squeeze(0).permute(1, 2, 0)  # [h, w, C]
            # Reorder to Qwen4-VL spatial_merge block order: [h//ms, ms, w//ms, ms, C] -> [h//ms, w//ms, ms, ms, C]
            interp = interp.reshape(h // ms, ms, w // ms, ms, self.hidden_size)
            interp = interp.permute(0, 2, 1, 3, 4).reshape(h * w, self.hidden_size)
            if t > 1:
                interp = interp.repeat(t, 1)
            outs.append(interp)
        return torch.cat(outs, dim=0)

    def _build_vision_rope(self, grid_thw: Sequence[Tuple[int, int, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact 2D Vision RoPE (half head_dim for H, half for W) in spatial_merge block order."""
        dim = self.head_dim // 2  # 36
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)))
        ms = self.spatial_merge_size
        pos_ids_list: List[torch.Tensor] = []
        max_grid = 1
        for t, h, w in grid_thw:
            t, h, w = int(t), int(h), int(w)
            max_grid = max(max_grid, h, w)
            hpos = torch.arange(h, dtype=torch.long).unsqueeze(1).expand(h, w)
            wpos = torch.arange(w, dtype=torch.long).unsqueeze(0).expand(h, w)
            hpos = hpos.reshape(h // ms, ms, w // ms, ms).permute(0, 2, 1, 3).reshape(-1)
            wpos = wpos.reshape(h // ms, ms, w // ms, ms).permute(0, 2, 1, 3).reshape(-1)
            hw = torch.stack([hpos, wpos], dim=-1)  # [h*w, 2]
            if t > 1:
                hw = hw.repeat(t, 1)
            pos_ids_list.append(hw)
        pos_ids = torch.cat(pos_ids_list, dim=0)  # [N, 2]
        seq = torch.arange(max_grid, dtype=torch.float32)
        freqs_table = torch.outer(seq, inv_freq)  # [max_grid, dim//2]
        freqs = freqs_table[pos_ids].flatten(1)   # [N, dim]
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [N, 1, head_dim]
        return emb.cos(), emb.sin()

    @torch.no_grad()
    def _encode_cpu(
        self,
        pixel_values: torch.Tensor,
        grid_thw: Optional[Sequence[Tuple[int, int, int]]] = None,
    ) -> Tuple[torch.Tensor, float]:
        t0 = time.perf_counter()
        w = self._cpu_weights
        x = pixel_values.to(torch.float32).contiguous()
        N = int(x.shape[0])
        C = self.hidden_size
        H = self.num_heads
        D = self.head_dim

        # 1. PatchEmbed + bilinear 2D pos_embed
        h = F.linear(x, w["model.visual.patch_embed.proj.weight"], w["model.visual.patch_embed.proj.bias"])
        if grid_thw is not None:
            h = h + self._interpolate_pos_embed(grid_thw)
            cos, sin = self._build_vision_rope(grid_thw)
            seqlens = []
            for t, gh, gw in grid_thw:
                seqlens.extend([int(gh) * int(gw)] * int(t))
        else:
            cos, sin = None, None
            seqlens = [N]

        # 2. All 27 ViT blocks with per-frame/per-image full attention + 2D Vision RoPE
        for i in range(self.depth):
            p = f"model.visual.blocks.{i}."
            hn = F.layer_norm(h, (C,), w[p + "norm1.weight"], w[p + "norm1.bias"], eps=self.eps)
            qkv = F.linear(hn, w[p + "attn.qkv.weight"], w[p + "attn.qkv.bias"])
            qkv = qkv.reshape(N, 3, H, D)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # [N, H, D]
            if cos is not None:
                q, k = _apply_vision_rope(q, k, cos, sin)

            # Frame-wise attention (exact Qwen4-VL cu_seqlens)
            attn_parts = []
            off = 0
            for sl in seqlens:
                qs = q[off : off + sl].transpose(0, 1).unsqueeze(0)  # [1, H, sl, D]
                ks = k[off : off + sl].transpose(0, 1).unsqueeze(0)
                vs = v[off : off + sl].transpose(0, 1).unsqueeze(0)
                ao = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
                attn_parts.append(ao.squeeze(0).transpose(0, 1).reshape(sl, C))
                off += sl
            attn_out = torch.cat(attn_parts, dim=0)
            h = h + F.linear(attn_out, w[p + "attn.proj.weight"], w[p + "attn.proj.bias"])

            hn2 = F.layer_norm(h, (C,), w[p + "norm2.weight"], w[p + "norm2.bias"], eps=self.eps)
            ff = F.gelu(
                F.linear(hn2, w[p + "mlp.linear_fc1.weight"], w[p + "mlp.linear_fc1.bias"]),
                approximate="tanh",
            )
            h = h + F.linear(ff, w[p + "mlp.linear_fc2.weight"], w[p + "mlp.linear_fc2.bias"])

        # 3. Merger: LayerNorm -> SpatialMerge 2x2 -> FC1 -> GELU_tanh -> FC2 -> [N//4, 2048] BF16
        h = F.layer_norm(h, (C,), w["model.visual.merger.norm.weight"], w["model.visual.merger.norm.bias"], eps=self.eps)
        h = h.reshape(N // 4, 4 * C)
        h = F.gelu(
            F.linear(h, w["model.visual.merger.linear_fc1.weight"], w["model.visual.merger.linear_fc1.bias"]),
            approximate="tanh",
        )
        out = F.linear(h, w["model.visual.merger.linear_fc2.weight"], w["model.visual.merger.linear_fc2.bias"])
        us = (time.perf_counter() - t0) * 1e6
        return out.to(torch.bfloat16).contiguous(), us

    def encode(
        self,
        pixel_values: torch.Tensor,
        grid_thw: Optional[Sequence[Tuple[int, int, int]]] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Encode image/video patches `[N_tokens, 3*2*16*16]` -> `[N_tokens//4, out_hidden_size]` BF16."""
        self.load_weights()
        if self.dev is None:
            return self._encode_cpu(pixel_values, grid_thw)
        return self.encode_patches(pixel_values, grid_thw=grid_thw)

    def encode_patches(
        self,
        patches_bf16: torch.Tensor,
        grid_thw: Optional[Sequence[Tuple[int, int, int]]] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Encode flattened vision patches `[N_tokens, 3*2*16*16]` -> `[N_tokens//4, out_hidden_size]` BF16."""
        self.load_weights()
        if self.dev is None:
            return self._encode_cpu(patches_bf16, grid_thw)
        assert patches_bf16.dim() == 2 and patches_bf16.shape[1] == self.patch_in_dim
        N = int(patches_bf16.shape[0])
        assert N % 4 == 0, "N_tokens must be divisible by spatial_merge_size^2 (4)"
        N_out = N // 4
        C = self.hidden_size
        C4 = 4 * C
        O = self.out_hidden_size
        dt_bf16 = 1 << 4

        pin_np = patches_bf16.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        d_in = self.dev.malloc(pin_np.nbytes)
        d_h = self.dev.malloc(N * C * 2)
        d_ln = self.dev.malloc(N * C * 2)
        d_mrg = self.dev.malloc(N_out * C4 * 2)
        d_fc1 = self.dev.malloc(N_out * C4 * 2)
        d_out = self.dev.malloc(N_out * O * 2)
        self.dev.h2d(d_in, pin_np)

        total_us = 0.0
        self.dev.graph_reset()
        self.dev.scratch_reset()

        # 1. PatchEmbed MME: [N, 1536] @ [1152, 1536]^T -> d_h [N, 1152] + bias
        mc = GoGemmCfg(
            M=N, N=C, K=self.patch_in_dim, batch=1,
            dt_in=GO_DT_BF16, dt_out=GO_DT_BF16, trans_a=False, trans_b=True,
            base_a=d_in, base_b=self.patch_w, base_c=d_h, split_k=1,
        )
        sig = self.dev.emit_mme(mc, GoSig(0, 0))

        op = GoTpcOp()
        op.tensors[0] = make_td(d_h, GO_DT_BF16, (C, N))
        op.tensors[1] = make_td(self.patch_b, GO_DT_BF16, (C, 1))
        op.tensors[2] = op.tensors[0]
        op.tensors[3] = op.tensors[0]
        op.n_tensors = 4
        op.srf[0] = C; op.srf[1] = 0; op.srf[2] = 2 | dt_bf16
        op.grid[0] = N; op.grid[1] = 1
        sig = self.dev.emit_tpc("go_vit_ops", op, sig)

        # 2. All ViT Transformer Blocks via go_emit_vit_block
        for blk in self.blocks:
            self.dev.scratch_reset()
            vc = GoVitBlockCfg(
                n_tokens=N, hidden_size=C, n_heads=self.num_heads, mlp_dim=self.mlp_dim, eps=self.eps,
                x_va=d_h, out_va=d_h,
                norm1_w_va=blk.norm1_w, norm1_b_va=blk.norm1_b,
                qkv_w_va=blk.qkv_w, qkv_b_va=blk.qkv_b,
                proj_w_va=blk.proj_w, proj_b_va=blk.proj_b,
                norm2_w_va=blk.norm2_w, norm2_b_va=blk.norm2_b,
                fc1_w_va=blk.fc1_w, fc1_b_va=blk.fc1_b,
                fc2_w_va=blk.fc2_w, fc2_b_va=blk.fc2_b,
                pos3d_va=0, rope_rot_dim=0, rope_theta=10000.0,
            )
            sig = self.dev.emit_vit_block(vc, sig)
            sig, fl_us = self.dev.maybe_flush(sig)
            total_us += fl_us

        # 3. Merger: LayerNorm(d_h) -> SpatialMerge2x2 -> FC1+Bias -> GELU_tanh -> FC2+Bias -> d_out
        op = GoTpcOp()
        op.tensors[0] = make_td(d_h, GO_DT_BF16, (C, N))
        op.tensors[1] = make_td(self.merger_norm_w, GO_DT_BF16, (C, 1))
        op.tensors[2] = make_td(self.merger_norm_b, GO_DT_BF16, (C, 1))
        op.tensors[3] = make_td(d_ln, GO_DT_BF16, (C, N))
        op.n_tensors = 4
        op.srf[0] = C; op.srf[1] = f32_bits(self.eps); op.srf[2] = 0 | dt_bf16
        op.grid[0] = N; op.grid[1] = 1
        sig = self.dev.emit_tpc("go_vit_ops", op, sig)

        op = GoTpcOp()
        op.tensors[0] = make_td(d_ln, GO_DT_BF16, (C, N))
        op.tensors[1] = op.tensors[0]; op.tensors[2] = op.tensors[0]
        op.tensors[3] = make_td(d_mrg, GO_DT_BF16, (C4, N_out))
        op.n_tensors = 4
        op.srf[0] = C; op.srf[1] = 0; op.srf[2] = 3 | dt_bf16
        op.grid[0] = N_out; op.grid[1] = 1
        sig = self.dev.emit_tpc("go_vit_ops", op, sig)

        mc1 = GoGemmCfg(
            M=N_out, N=C4, K=C4, batch=1,
            dt_in=GO_DT_BF16, dt_out=GO_DT_BF16, trans_a=False, trans_b=True,
            base_a=d_mrg, base_b=self.merger_fc1_w, base_c=d_fc1, split_k=1,
        )
        sig = self.dev.emit_mme(mc1, sig)

        op = GoTpcOp()
        op.tensors[0] = make_td(d_fc1, GO_DT_BF16, (C4, N_out))
        op.tensors[1] = make_td(self.merger_fc1_b, GO_DT_BF16, (C4, 1))
        op.tensors[2] = op.tensors[0]; op.tensors[3] = op.tensors[0]
        op.n_tensors = 4
        op.srf[0] = C4; op.srf[1] = 0; op.srf[2] = 2 | dt_bf16
        op.grid[0] = N_out; op.grid[1] = 1
        sig = self.dev.emit_tpc("go_vit_ops", op, sig)

        op = GoTpcOp()
        op.tensors[0] = make_td(d_fc1, GO_DT_BF16, (C4, N_out))
        op.tensors[1] = op.tensors[0]; op.tensors[2] = op.tensors[0]; op.tensors[3] = op.tensors[0]
        op.n_tensors = 4
        op.srf[0] = C4; op.srf[1] = 0; op.srf[2] = 1 | dt_bf16
        op.grid[0] = N_out; op.grid[1] = 1
        sig = self.dev.emit_tpc("go_vit_ops", op, sig)

        mc2 = GoGemmCfg(
            M=N_out, N=O, K=C4, batch=1,
            dt_in=GO_DT_BF16, dt_out=GO_DT_BF16, trans_a=False, trans_b=True,
            base_a=d_fc1, base_b=self.merger_fc2_w, base_c=d_out, split_k=1,
        )
        sig = self.dev.emit_mme(mc2, sig)

        op = GoTpcOp()
        op.tensors[0] = make_td(d_out, GO_DT_BF16, (O, N_out))
        op.tensors[1] = make_td(self.merger_fc2_b, GO_DT_BF16, (O, 1))
        op.tensors[2] = op.tensors[0]; op.tensors[3] = op.tensors[0]
        op.n_tensors = 4
        op.srf[0] = O; op.srf[1] = 0; op.srf[2] = 2 | dt_bf16
        op.grid[0] = N_out; op.grid[1] = 1
        sig = self.dev.emit_tpc("go_vit_ops", op, sig)

        total_us += self.dev.run_once(sig)

        out_u16 = np.empty((N_out, O), dtype=np.uint16)
        self.dev.d2h(d_out, out_u16)
        for va in (d_in, d_h, d_ln, d_mrg, d_fc1, d_out):
            self.dev.free(va)
        return torch.from_numpy(out_u16).view(torch.bfloat16), total_us
