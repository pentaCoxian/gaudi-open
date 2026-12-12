# SPDX-License-Identifier: Apache-2.0
"""Multimodal Vision Transformer (ViT) Encoder on standalone libgaudi_open.so (zero SynapseAI).

Supports Qwen4-VL / Qwen4-35B-A3B-FP8 (`model.visual.*`: 27-layer ViT, C=1152, H=16, D=72, M=4304,
PatchEmbed 3D 3×2×16×16, SpatialMerge 2×2, 4608->2048 Merger MLP) and Qwen2.5-VL.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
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


class Qwen4VisionEncoder:
    """Executes PatchEmbed + N-block ViT + SpatialMerge2x2 + Merger MLP on Gaudi2 HL-225."""

    def __init__(self, dev: GaudiOpenDevice, model_dir: str, max_blocks: Optional[int] = None):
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
        self.eps = 1e-6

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

    def _upload_bf16(self, t: torch.Tensor) -> int:
        c = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        va = self.dev.malloc(c.nbytes)
        self.dev.h2d(va, c)
        return va

    def load_weights(self) -> None:
        idx_path = os.path.join(self.model_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            wmap = json.load(open(idx_path))["weight_map"]
        else:
            wmap = {}
            with safe_open(os.path.join(self.model_dir, "model.safetensors"), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = "model.safetensors"

        # Group needed visual keys by safetensors file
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
                    vas[k] = self._upload_bf16(t)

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

    def encode_patches(self, patches_bf16: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Encode flattened vision patches `[N_tokens, 3*2*16*16]` -> `[N_tokens//4, out_hidden_size]` BF16."""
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
