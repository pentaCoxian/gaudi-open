# SPDX-License-Identifier: Apache-2.0
"""Generic Multi-Model Gaudi2 Transformer Engine over standalone libgaudi_open.so.

Features:
  - True Paged KV Cache + Fused O(1)-memory Online-Softmax Paged Causal FlashAttention
    (supports Automatic Prefix Caching, chunked prefill, long context, continuous batching).
  - Persistent compiled HBM .gplan decode bucketing (go_graph_compile + go_plan_exec):
    ZERO graph rebuild / ZERO CB upload per decode token!
  - BF16 4-DCORE MME and Dynamic W8A8 FP8_143 4-DCORE MME (GAUDI_OPEN_QUANT=fp8).
  - Dense GQA/MHA (Qwen2/2.5/3, Llama, Mistral) + Sparse MoE (Mixtral, Qwen2/3-MoE).
  - ZERO SynapseAI, ZERO closed Intel user-mode libraries.
"""
from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open

from .runtime import (
    GO_DT_BF16,
    GO_DT_FP32,
    GO_DT_INT32,
    GO_DT_UINT8,
    GaudiOpenDevice,
    GoGemmCfg,
    GoSig,
    GoTpcOp,
    f32_bits,
    make_td,
)


@dataclass
class TransformerConfig:
    model_type: str
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True


@dataclass
class LayerWeights:
    in_norm_va: int
    post_norm_va: int
    qkv_w_va: int
    qkv_w_sc_va: int     # 0 for BF16; FP32 [n_qkv] channel scale for FP8_143
    qkv_b_va: int        # 0 if no QKV bias
    q_norm_va: int       # 0 if no per-head Q RMSNorm
    k_norm_va: int       # 0 if no per-head K RMSNorm
    o_w_va: int
    o_w_sc_va: int
    gu_w_va: int         # 0 for MoE layers
    gu_w_sc_va: int
    down_w_va: int       # 0 for MoE layers
    down_w_sc_va: int
    # Optional Sparse MoE weights
    router_w_va: int = 0
    expert_gu_va: List[int] = field(default_factory=list)
    expert_down_va: List[int] = field(default_factory=list)


@dataclass
class PagedBatchReqSpec:
    token_ids: Sequence[int]
    start_pos: int
    block_ids: Sequence[int]


class _GoVllmLayer(ctypes.Structure):
    _fields_ = [
        ("in_norm_va", ctypes.c_uint64),
        ("post_norm_va", ctypes.c_uint64),
        ("qkv_w_va", ctypes.c_uint64),
        ("qkv_w_sc_va", ctypes.c_uint64),
        ("qkv_b_va", ctypes.c_uint64),
        ("q_norm_va", ctypes.c_uint64),
        ("k_norm_va", ctypes.c_uint64),
        ("o_w_va", ctypes.c_uint64),
        ("o_w_sc_va", ctypes.c_uint64),
        ("gu_w_va", ctypes.c_uint64),
        ("gu_w_sc_va", ctypes.c_uint64),
        ("down_w_va", ctypes.c_uint64),
        ("down_w_sc_va", ctypes.c_uint64),
        ("k_pool_va", ctypes.c_uint64),
        ("v_pool_va", ctypes.c_uint64),
    ]


class _GoVllmKernels(ctypes.Structure):
    _fields_ = [
        ("cast_f32_bf16", ctypes.c_uint64),
        ("cast_f32_fp8_143", ctypes.c_uint64),
        ("cpy_4d", ctypes.c_uint64),
        ("binop_f32", ctypes.c_uint64),
        ("unary_f32", ctypes.c_uint64),
        ("rms_norm_f32", ctypes.c_uint64),
        ("rope_f32", ctypes.c_uint64),
        ("get_rows", ctypes.c_uint64),
        ("paged_kv_scatter", ctypes.c_uint64),
        ("flash_attn_f32", ctypes.c_uint64),
    ]


class _GoVllmState(ctypes.Structure):
    _fields_ = [
        ("num_layers", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("num_q_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("block_size", ctypes.c_int32),
        ("block_shift", ctypes.c_int32),
        ("num_blocks", ctypes.c_int32),
        ("max_blocks_per_seq", ctypes.c_int32),
        ("max_num_seqs", ctypes.c_int32),
        ("use_fp8", ctypes.c_int32),
        ("rms_norm_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("embed_va", ctypes.c_uint64),
        ("lm_head_va", ctypes.c_uint64),
        ("final_norm_va", ctypes.c_uint64),
        ("tok_ids_va", ctypes.c_uint64),
        ("pos_va", ctypes.c_uint64),
        ("last_idx_va", ctypes.c_uint64),
        ("slot_mapping_va", ctypes.c_uint64),
        ("attn_meta_va", ctypes.c_uint64),
        ("block_tables_va", ctypes.c_uint64),
        ("h_va", ctypes.c_uint64),
        ("h_norm_va", ctypes.c_uint64),
        ("h_act_va", ctypes.c_uint64),
        ("act_sc_va", ctypes.c_uint64),
        ("qkv_va", ctypes.c_uint64),
        ("q_va", ctypes.c_uint64),
        ("k_va", ctypes.c_uint64),
        ("v_va", ctypes.c_uint64),
        ("attn_out_va", ctypes.c_uint64),
        ("o_out_va", ctypes.c_uint64),
        ("gu_va", ctypes.c_uint64),
        ("mlp_mid_va", ctypes.c_uint64),
        ("last_h_va", ctypes.c_uint64),
        ("logits_va", ctypes.c_uint64),
    ]


def _load_fast_c_lib():
    so_path = Path(__file__).resolve().parent / "libgaudi_open_vllm.so"
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    lib.go_vllm_compile_decode_plan.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_GoVllmState),
        ctypes.POINTER(_GoVllmKernels),
        ctypes.POINTER(_GoVllmLayer),
        ctypes.c_int32,
    ]
    lib.go_vllm_compile_decode_plan.restype = ctypes.c_void_p

    lib.go_vllm_execute_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_GoVllmState),
        ctypes.POINTER(_GoVllmKernels),
        ctypes.POINTER(_GoVllmLayer),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.go_vllm_execute_step.restype = ctypes.c_int
    return lib


_FAST_C_LIB = _load_fast_c_lib()


def _resolve_model_dir(model_name_or_path: str) -> Path:
    p = Path(model_name_or_path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model_name_or_path, local_files_only=False))


def load_transformer_config(model_dir: Path) -> TransformerConfig:
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = raw.get("text_config", raw)
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_q))
    hidden = int(cfg["hidden_size"])
    hd = int(cfg.get("head_dim", hidden // n_q))
    rope_theta = float(
        cfg.get("rope_theta")
        or (cfg.get("rope_parameters") or {}).get("rope_theta", 10000.0)
    )
    num_experts = int(cfg.get("num_local_experts", cfg.get("num_experts", 0)) or 0)
    top_k = int(cfg.get("num_experts_per_tok", 0) or 0)
    moe_inter = int(cfg.get("moe_intermediate_size", cfg.get("intermediate_size", 0)) or 0)
    return TransformerConfig(
        model_type=str(cfg.get("model_type", raw.get("model_type", "llama"))),
        num_hidden_layers=int(cfg["num_hidden_layers"]),
        hidden_size=hidden,
        intermediate_size=int(cfg.get("intermediate_size", moe_inter)),
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=hd,
        vocab_size=int(cfg["vocab_size"]),
        rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 32768)),
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
    )


class GaudiOpenTransformerEngine:
    """Model-agnostic PagedAttention Gaudi2 Transformer executor powered by libgaudi_open.so."""

    def __init__(
        self,
        dev: GaudiOpenDevice,
        model_name_or_path: str,
        quant_mode: Optional[str] = None,
    ):
        self.dev = dev
        self.model_dir = _resolve_model_dir(model_name_or_path)
        self.cfg = load_transformer_config(self.model_dir)
        qenv = (quant_mode or os.environ.get("GAUDI_OPEN_QUANT", "")).strip().lower()
        self.use_fp8: bool = (qenv == "fp8")
        self.use_gplan_cache: bool = (os.environ.get("GAUDI_OPEN_GPLAN_CACHE", "1") != "0")
        self.is_moe: bool = (self.cfg.num_experts > 0 and self.cfg.num_experts_per_tok > 0)

        self.layers: List[LayerWeights] = []
        self.embed_va: int = 0
        self.lm_head_va: int = 0
        self.final_norm_va: int = 0
        self.weights_bytes: int = 0

        # Paged BF16 KV cache pools: [num_blocks, n_kv, block_size, hd]
        self.k_pool_va: List[int] = []
        self.v_pool_va: List[int] = []
        self.num_blocks: int = 0
        self.block_size: int = 128
        self.block_shift: int = 7
        self.max_blocks_per_seq: int = 0
        self.max_num_seqs: int = 0
        self.max_batch_tokens: int = 0
        self.kv_cache_bytes: int = 0

        # Runtime activation & dynamic paged-metadata buffers
        self.tok_ids_va: int = 0
        self.pos_va: int = 0
        self.last_idx_va: int = 0
        self.slot_mapping_va: int = 0
        self.attn_meta_va: int = 0
        self.block_tables_va: int = 0

        self.h_va: int = 0
        self.h_norm_va: int = 0
        self.h_act_va: int = 0
        self.act_sc_va: int = 0
        self.qkv_va: int = 0
        self.q_va: int = 0
        self.k_va: int = 0
        self.v_va: int = 0
        self.attn_out_va: int = 0
        self.o_out_va: int = 0
        self.gu_va: int = 0
        self.mlp_mid_va: int = 0
        self.last_h_va: int = 0
        self.logits_va: int = 0
        self.router_logits_va: int = 0

        self.load_sec: float = 0.0
        self.last_exec_us: float = 0.0
        self._c_state: Optional[_GoVllmState] = None
        self._c_kernels: Optional[_GoVllmKernels] = None
        self._c_layers = None
        self._decode_plans: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Weight loading directly into Gaudi2 HBM (BF16 or per-channel FP8_143)
    # ------------------------------------------------------------------
    def _upload_bf16(self, t: torch.Tensor) -> int:
        tb = t.to(torch.bfloat16).contiguous()
        nbytes = tb.numel() * 2
        va = self.dev.malloc(nbytes, 256)
        self.dev.h2d_ptr(va, tb.data_ptr(), nbytes)
        self.weights_bytes += nbytes
        return va

    def _upload_f32(self, t: torch.Tensor) -> int:
        tf = t.to(torch.float32).contiguous()
        nbytes = tf.numel() * 4
        va = self.dev.malloc(nbytes, 256)
        self.dev.h2d_ptr(va, tf.data_ptr(), nbytes)
        self.weights_bytes += nbytes
        return va

    def _upload_linear(self, t: torch.Tensor) -> Tuple[int, int]:
        """Upload linear weight [N, K] as BF16 or per-channel FP8_143 (returning (w_va, w_sc_va))."""
        if not self.use_fp8:
            return self._upload_bf16(t), 0
        # Per-output-channel symmetric quantization into Gaudi2 FP8_143 (bias=7, range [-240, 240])
        wf = t.to(torch.float32)
        sc = wf.abs().amax(dim=1).clamp(min=1e-8) / 240.0
        wq = (wf / sc[:, None]).clamp(-240.0, 240.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        w_va = self.dev.malloc(wq.numel(), 256)
        self.dev.h2d_ptr(w_va, wq.data_ptr(), wq.numel())
        self.weights_bytes += wq.numel()
        sc_va = self._upload_f32(sc)
        return w_va, sc_va

    def load_weights(self) -> None:
        t0 = time.perf_counter()
        st_files = sorted(glob.glob(str(self.model_dir / "*.safetensors")))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")

        key_to_file: Dict[str, str] = {}
        for sf in st_files:
            with safe_open(sf, framework="pt", device="cpu") as f:
                for k in f.keys():
                    key_to_file[k] = sf

        handles: Dict[str, object] = {}

        def get_t(name: str) -> Optional[torch.Tensor]:
            sf = key_to_file.get(name)
            if sf is None:
                return None
            if sf not in handles:
                handles[sf] = safe_open(sf, framework="pt", device="cpu")
            return handles[sf].get_tensor(name)  # type: ignore[attr-defined]

        try:
            emb_w = get_t("model.embed_tokens.weight")
            if emb_w is None:
                emb_w = get_t("model.language_model.embed_tokens.weight")
            assert emb_w is not None, "Missing embed_tokens.weight"
            self.embed_va = self._upload_bf16(emb_w)

            lm_w = get_t("lm_head.weight")
            if lm_w is None or self.cfg.tie_word_embeddings:
                self.lm_head_va = self.embed_va
            else:
                self.lm_head_va = self._upload_bf16(lm_w)

            fn_w = get_t("model.norm.weight")
            if fn_w is None:
                fn_w = get_t("model.language_model.norm.weight")
            assert fn_w is not None, "Missing final norm.weight"
            self.final_norm_va = self._upload_f32(fn_w)

            prefix = "model.layers" if "model.layers.0.input_layernorm.weight" in key_to_file else "model.language_model.layers"

            self.layers.clear()
            for l in range(self.cfg.num_hidden_layers):
                p = f"{prefix}.{l}"
                in_norm = self._upload_f32(get_t(f"{p}.input_layernorm.weight"))  # type: ignore[arg-type]
                post_norm = self._upload_f32(get_t(f"{p}.post_attention_layernorm.weight"))  # type: ignore[arg-type]

                qw = get_t(f"{p}.self_attn.q_proj.weight")
                kw = get_t(f"{p}.self_attn.k_proj.weight")
                vw = get_t(f"{p}.self_attn.v_proj.weight")
                assert qw is not None and kw is not None and vw is not None
                qkv_w_va, qkv_w_sc_va = self._upload_linear(torch.cat([qw, kw, vw], dim=0))

                qb = get_t(f"{p}.self_attn.q_proj.bias")
                kb = get_t(f"{p}.self_attn.k_proj.bias")
                vb = get_t(f"{p}.self_attn.v_proj.bias")
                qkv_b_va = self._upload_f32(torch.cat([qb, kb, vb], dim=0)) if (qb is not None and kb is not None and vb is not None) else 0

                qn = get_t(f"{p}.self_attn.q_norm.weight")
                kn = get_t(f"{p}.self_attn.k_norm.weight")
                q_norm_va = self._upload_f32(qn) if qn is not None else 0
                k_norm_va = self._upload_f32(kn) if kn is not None else 0

                o_w_va, o_w_sc_va = self._upload_linear(get_t(f"{p}.self_attn.o_proj.weight"))  # type: ignore[arg-type]

                # Dense MLP vs Sparse MoE MLP
                gw = get_t(f"{p}.mlp.gate_proj.weight")
                uw = get_t(f"{p}.mlp.up_proj.weight")
                if gw is not None and uw is not None:
                    gu_w_va, gu_w_sc_va = self._upload_linear(torch.cat([gw, uw], dim=0))
                    down_w_va, down_w_sc_va = self._upload_linear(get_t(f"{p}.mlp.down_proj.weight"))  # type: ignore[arg-type]
                    self.layers.append(
                        LayerWeights(
                            in_norm_va=in_norm, post_norm_va=post_norm,
                            qkv_w_va=qkv_w_va, qkv_w_sc_va=qkv_w_sc_va, qkv_b_va=qkv_b_va,
                            q_norm_va=q_norm_va, k_norm_va=k_norm_va,
                            o_w_va=o_w_va, o_w_sc_va=o_w_sc_va,
                            gu_w_va=gu_w_va, gu_w_sc_va=gu_w_sc_va,
                            down_w_va=down_w_va, down_w_sc_va=down_w_sc_va,
                        )
                    )
                else:
                    # Sparse MoE layer (Mixtral / Qwen2-MoE / Qwen3-MoE)
                    self.is_moe = True
                    rw = get_t(f"{p}.mlp.gate.weight")
                    if rw is None:
                        rw = get_t(f"{p}.block_sparse_moe.gate.weight")
                    assert rw is not None, f"Missing MoE router weight in layer {l}"
                    router_w_va = self._upload_bf16(rw)
                    egu_vas: List[int] = []
                    edown_vas: List[int] = []
                    for e in range(self.cfg.num_experts):
                        eg = get_t(f"{p}.mlp.experts.{e}.gate_proj.weight")
                        eu = get_t(f"{p}.mlp.experts.{e}.up_proj.weight")
                        ed = get_t(f"{p}.mlp.experts.{e}.down_proj.weight")
                        if eg is None:
                            eg = get_t(f"{p}.block_sparse_moe.experts.{e}.w1.weight")
                            eu = get_t(f"{p}.block_sparse_moe.experts.{e}.w3.weight")
                            ed = get_t(f"{p}.block_sparse_moe.experts.{e}.w2.weight")
                        assert eg is not None and eu is not None and ed is not None
                        egu_vas.append(self._upload_bf16(torch.cat([eg, eu], dim=0)))
                        edown_vas.append(self._upload_bf16(ed))
                    self.layers.append(
                        LayerWeights(
                            in_norm_va=in_norm, post_norm_va=post_norm,
                            qkv_w_va=qkv_w_va, qkv_w_sc_va=qkv_w_sc_va, qkv_b_va=qkv_b_va,
                            q_norm_va=q_norm_va, k_norm_va=k_norm_va,
                            o_w_va=o_w_va, o_w_sc_va=o_w_sc_va,
                            gu_w_va=0, gu_w_sc_va=0, down_w_va=0, down_w_sc_va=0,
                            router_w_va=router_w_va,
                            expert_gu_va=egu_vas,
                            expert_down_va=edown_vas,
                        )
                    )
        finally:
            handles.clear()

        self.load_sec = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Paged KV Pool + Runtime Workspace Allocation
    # ------------------------------------------------------------------
    def allocate_paged_buffers(
        self,
        num_blocks: int,
        block_size: int,
        max_num_seqs: int,
        max_model_len: int,
        max_batch_tokens: int,
    ) -> None:
        assert block_size > 0 and (block_size & (block_size - 1)) == 0, "block_size must be power of 2"
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.block_shift = int(round(math.log2(block_size)))
        self.max_num_seqs = int(max_num_seqs)
        self.max_blocks_per_seq = max(1, (int(max_model_len) + block_size - 1) // block_size)
        self.max_batch_tokens = int(max_batch_tokens)

        c = self.cfg
        q_dim = c.num_attention_heads * c.head_dim
        kv_dim = c.num_key_value_heads * c.head_dim
        n_qkv = q_dim + 2 * kv_dim
        inter = max(c.intermediate_size, c.moe_intermediate_size)
        T = self.max_batch_tokens
        B = self.max_num_seqs

        # Per-layer Paged BF16 KV pools: [num_blocks, n_kv, block_size, hd]
        pool_layer_bytes = self.num_blocks * c.num_key_value_heads * self.block_size * c.head_dim * 2
        self.k_pool_va = [self.dev.malloc(pool_layer_bytes, 256) for _ in range(c.num_hidden_layers)]
        self.v_pool_va = [self.dev.malloc(pool_layer_bytes, 256) for _ in range(c.num_hidden_layers)]
        self.kv_cache_bytes = 2 * c.num_hidden_layers * pool_layer_bytes

        # Dynamic per-step metadata & activation buffers
        self.tok_ids_va = self.dev.malloc(T * 4, 256)
        self.pos_va = self.dev.malloc(T * 4, 256)
        self.last_idx_va = self.dev.malloc(B * 4, 256)
        self.slot_mapping_va = self.dev.malloc(T * 4, 256)
        self.attn_meta_va = self.dev.malloc(2 * T * 4, 256)
        self.block_tables_va = self.dev.malloc(B * self.max_blocks_per_seq * 4, 256)

        self.h_va = self.dev.malloc(T * c.hidden_size * 4, 256)
        self.h_norm_va = self.dev.malloc(T * c.hidden_size * 4, 256)
        self.h_act_va = self.dev.malloc(T * max(c.hidden_size, q_dim, inter) * 2, 256)
        self.act_sc_va = self.dev.malloc(T * 4, 256)
        self.qkv_va = self.dev.malloc(T * n_qkv * 4, 256)
        self.q_va = self.dev.malloc(T * q_dim * 4, 256)
        self.k_va = self.dev.malloc(T * kv_dim * 4, 256)
        self.v_va = self.dev.malloc(T * kv_dim * 4, 256)
        self.attn_out_va = self.dev.malloc(T * q_dim * 4, 256)
        self.o_out_va = self.dev.malloc(T * c.hidden_size * 4, 256)
        self.gu_va = self.dev.malloc(T * 2 * inter * 4, 256)
        self.mlp_mid_va = self.dev.malloc(T * inter * 4, 256)
        self.last_h_va = self.dev.malloc(B * c.hidden_size * 4, 256)
        self.logits_va = self.dev.malloc(B * c.vocab_size * 4, 256)
        if self.is_moe:
            self.router_logits_va = self.dev.malloc(T * c.num_experts * 4, 256)

        if _FAST_C_LIB is not None and not self.is_moe:
            self._c_state = _GoVllmState(
                num_layers=c.num_hidden_layers,
                hidden_size=c.hidden_size,
                intermediate_size=c.intermediate_size,
                num_q_heads=c.num_attention_heads,
                num_kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim,
                vocab_size=c.vocab_size,
                block_size=self.block_size,
                block_shift=self.block_shift,
                num_blocks=self.num_blocks,
                max_blocks_per_seq=self.max_blocks_per_seq,
                max_num_seqs=self.max_num_seqs,
                use_fp8=1 if self.use_fp8 else 0,
                rms_norm_eps=c.rms_norm_eps,
                rope_theta=c.rope_theta,
                embed_va=self.embed_va,
                lm_head_va=self.lm_head_va,
                final_norm_va=self.final_norm_va,
                tok_ids_va=self.tok_ids_va,
                pos_va=self.pos_va,
                last_idx_va=self.last_idx_va,
                slot_mapping_va=self.slot_mapping_va,
                attn_meta_va=self.attn_meta_va,
                block_tables_va=self.block_tables_va,
                h_va=self.h_va,
                h_norm_va=self.h_norm_va,
                h_act_va=self.h_act_va,
                act_sc_va=self.act_sc_va,
                qkv_va=self.qkv_va,
                q_va=self.q_va,
                k_va=self.k_va,
                v_va=self.v_va,
                attn_out_va=self.attn_out_va,
                o_out_va=self.o_out_va,
                gu_va=self.gu_va,
                mlp_mid_va=self.mlp_mid_va,
                last_h_va=self.last_h_va,
                logits_va=self.logits_va,
            )
            kd = self.dev.kernels
            self._c_kernels = _GoVllmKernels(
                cast_f32_bf16=kd["go_cast_f32_bf16"],
                cast_f32_fp8_143=kd["go_cast_f32_fp8_143"],
                cpy_4d=kd["go_cpy_4d"],
                binop_f32=kd["go_binop_f32"],
                unary_f32=kd["go_unary_f32"],
                rms_norm_f32=kd["go_rms_norm_f32"],
                rope_f32=kd["go_rope_f32"],
                get_rows=kd["go_get_rows"],
                paged_kv_scatter=kd["go_paged_kv_scatter"],
                flash_attn_f32=kd["go_flash_attn_f32"],
            )
            arr_t = _GoVllmLayer * c.num_hidden_layers
            self._c_layers = arr_t(
                *[
                    _GoVllmLayer(
                        in_norm_va=lw.in_norm_va,
                        post_norm_va=lw.post_norm_va,
                        qkv_w_va=lw.qkv_w_va,
                        qkv_w_sc_va=lw.qkv_w_sc_va,
                        qkv_b_va=lw.qkv_b_va,
                        q_norm_va=lw.q_norm_va,
                        k_norm_va=lw.k_norm_va,
                        o_w_va=lw.o_w_va,
                        o_w_sc_va=lw.o_w_sc_va,
                        gu_w_va=lw.gu_w_va,
                        gu_w_sc_va=lw.gu_w_sc_va,
                        down_w_va=lw.down_w_va,
                        down_w_sc_va=lw.down_w_sc_va,
                        k_pool_va=self.k_pool_va[i],
                        v_pool_va=self.v_pool_va[i],
                    )
                    for i, lw in enumerate(self.layers)
                ]
            )

    # ------------------------------------------------------------------
    # Persistent .gplan decode bucketing + ephemeral prefill/mixed + MoE execution
    # ------------------------------------------------------------------
    def _get_or_compile_decode_plan(self, B: int) -> Optional[int]:
        if not self.use_gplan_cache or _FAST_C_LIB is None or self._c_state is None:
            return None
        plan = self._decode_plans.get(B)
        if plan is not None:
            return plan
        p = _FAST_C_LIB.go_vllm_compile_decode_plan(
            self.dev.graph,
            ctypes.byref(self._c_state),
            ctypes.byref(self._c_kernels),
            self._c_layers,
            B,
        )
        if p:
            self.dev.register_plan(int(p))
            self._decode_plans[B] = int(p)
            return int(p)
        return None

    def execute_batch(self, reqs: Sequence[PagedBatchReqSpec]) -> np.ndarray:
        """Execute a paged batch (prefill, prefix-cached prefill, decode, or mixed) on Gaudi2."""
        if not reqs:
            return np.empty((0, self.cfg.vocab_size), dtype=np.float32)

        B = len(reqs)
        bs = self.block_size
        bsh = self.block_shift
        bmask = bs - 1

        tok_list: List[int] = []
        pos_list: List[int] = []
        req_idx_list: List[int] = []
        slot_map_list: List[int] = []
        last_indices: List[int] = []
        block_tables = np.zeros((B, self.max_blocks_per_seq), dtype=np.int32)

        for r_idx, r in enumerate(reqs):
            n_blks = min(len(r.block_ids), self.max_blocks_per_seq)
            for bi in range(n_blks):
                block_tables[r_idx, bi] = int(r.block_ids[bi])
            off = len(tok_list)
            t_r = len(r.token_ids)
            for j in range(t_r):
                pos = r.start_pos + j
                phys_blk = int(r.block_ids[pos >> bsh])
                tok_list.append(int(r.token_ids[j]))
                pos_list.append(pos)
                req_idx_list.append(r_idx)
                slot_map_list.append((phys_blk << bsh) | (pos & bmask))
            last_indices.append(off + t_r - 1)

        T = len(tok_list)
        assert T <= self.max_batch_tokens, f"Batch tokens {T} > max_batch_tokens {self.max_batch_tokens}"

        # H2D small dynamic metadata vectors (< 4 KB for typical decode batches!)
        self.dev.h2d(self.tok_ids_va, np.asarray(tok_list, dtype=np.int32))
        self.dev.h2d(self.pos_va, np.asarray(pos_list, dtype=np.int32))
        self.dev.h2d(self.slot_mapping_va, np.asarray(slot_map_list, dtype=np.int32))
        attn_meta = np.empty((2, T), dtype=np.int32)
        attn_meta[0, :] = pos_list
        attn_meta[1, :] = req_idx_list
        self.dev.h2d(self.attn_meta_va, attn_meta)
        self.dev.h2d(self.block_tables_va, block_tables)
        if T != B:
            self.dev.h2d(self.last_idx_va, np.asarray(last_indices, dtype=np.int32))

        if self.is_moe:
            return self._execute_moe_batch(B, T)

        assert _FAST_C_LIB is not None and self._c_state is not None, "libgaudi_open_vllm.so missing"

        # Fast path: Pure decode (T == B) -> ZERO-REBUILD persistent compiled HBM .gplan!
        if T == B:
            plan = self._get_or_compile_decode_plan(B)
            if plan is not None:
                self.last_exec_us = self.dev.plan_exec(plan)
                logits = np.empty((B, self.cfg.vocab_size), dtype=np.float32)
                self.dev.d2h(self.logits_va, logits)
                return logits

        # Prefill / chunked prefill / mixed batch -> single-CS C builder
        hw_us = ctypes.c_double(0.0)
        rc = _FAST_C_LIB.go_vllm_execute_step(
            self.dev.handle,
            self.dev.graph,
            ctypes.byref(self._c_state),
            ctypes.byref(self._c_kernels),
            self._c_layers,
            B,
            T,
            ctypes.byref(hw_us),
        )
        if rc != 0:
            raise RuntimeError(f"go_vllm_execute_step failed (rc={rc})")
        self.last_exec_us = float(hw_us.value)
        logits = np.empty((B, self.cfg.vocab_size), dtype=np.float32)
        self.dev.d2h(self.logits_va, logits)
        return logits

    # ------------------------------------------------------------------
    # Generic Sparse MoE Executor (Mixtral / Qwen2-MoE / Qwen3-MoE)
    # ------------------------------------------------------------------
    def _emit_cast_bf16(self, src_va: int, dst_va: int, ne0: int, rows: int, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(src_va, GO_DT_FP32, [ne0, rows])
        op.tensors[1] = make_td(dst_va, GO_DT_BF16, [ne0, rows])
        op.n_tensors = 2
        op.srf[0] = ne0
        op.grid[0] = rows
        op.grid[1] = 1
        return self.dev.emit_tpc("go_cast_f32_bf16", op, dep)

    def _emit_mme_bf16(self, a_va: int, b_va: int, c_va: int, M: int, N: int, K: int, dep: GoSig) -> GoSig:
        cfg = GoGemmCfg()
        cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = 1
        cfg.dt_in = GO_DT_BF16; cfg.dt_out = GO_DT_FP32
        cfg.trans_a = False; cfg.trans_b = True
        cfg.base_a = a_va; cfg.base_b = b_va; cfg.base_c = c_va; cfg.split_k = 1
        return self.dev.emit_mme(cfg, dep)

    def _emit_rms_mul(self, x_va: int, w_va: int, out_va: int, ne0: int, rows: int, eps: float, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(x_va, GO_DT_FP32, [ne0, rows])
        op.tensors[1] = make_td(out_va, GO_DT_FP32, [ne0, rows])
        op.n_tensors = 2
        op.srf[0] = ne0; op.srf[1] = f32_bits(eps); op.srf[2] = 0
        op.grid[0] = rows; op.grid[1] = 1
        s = self.dev.emit_tpc("go_rms_norm_f32", op, dep)
        mul = GoTpcOp()
        mul.tensors[0] = make_td(out_va, GO_DT_FP32, [ne0, rows, 1, 1])
        mul.tensors[1] = make_td(w_va, GO_DT_FP32, [ne0, 1, 1, 1])
        mul.tensors[2] = make_td(out_va, GO_DT_FP32, [ne0, rows, 1, 1])
        mul.n_tensors = 3
        mul.srf[0] = ne0; mul.srf[1] = rows; mul.srf[2] = 1; mul.srf[3] = 1
        mul.srf[4] = ne0; mul.srf[5] = 1; mul.srf[6] = 1; mul.srf[7] = 1; mul.srf[8] = 2
        mul.grid[0] = rows; mul.grid[1] = 1
        return self.dev.emit_tpc("go_binop_f32", mul, s)

    def _emit_add(self, a_va: int, b_va: int, out_va: int, d0: int, d1: int, b1: int, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(a_va, GO_DT_FP32, [d0, d1, 1, 1])
        op.tensors[1] = make_td(b_va, GO_DT_FP32, [d0, b1, 1, 1])
        op.tensors[2] = make_td(out_va, GO_DT_FP32, [d0, d1, 1, 1])
        op.n_tensors = 3
        op.srf[0] = d0; op.srf[1] = d1; op.srf[2] = 1; op.srf[3] = 1
        op.srf[4] = d0; op.srf[5] = b1; op.srf[6] = 1; op.srf[7] = 1; op.srf[8] = 0
        op.grid[0] = d1; op.grid[1] = 1
        return self.dev.emit_tpc("go_binop_f32", op, dep)

    def _execute_moe_batch(self, B: int, T: int) -> np.ndarray:
        """Execute Sparse MoE CausalLM layers on Gaudi2 using libgaudi_open.so."""
        c = self.cfg
        H, I_moe = c.hidden_size, c.moe_intermediate_size
        n_q, n_kv, hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        q_dim, kv_dim = n_q * hd, n_kv * hd
        n_qkv = q_dim + 2 * kv_dim
        inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
        self.last_exec_us = 0.0

        # Embedding lookup
        self.dev.graph_reset()
        op = GoTpcOp()
        op.tensors[0] = make_td(self.embed_va, GO_DT_BF16, [H, c.vocab_size, 1, 1])
        op.tensors[1] = make_td(self.tok_ids_va, GO_DT_INT32, [T, 1, 1, 1])
        op.tensors[2] = make_td(self.h_va, GO_DT_FP32, [H, T, 1, 1])
        op.n_tensors = 3
        op.srf[0] = H; op.srf[1] = T; op.srf[2] = 1; op.srf[3] = 1; op.srf[4] = 1
        op.srf[5] = 1; op.srf[6] = H * 2; op.srf[7] = c.vocab_size
        op.grid[0] = T; op.grid[1] = 1
        sig = self.dev.emit_tpc("go_get_rows", op, GoSig(0, 0))

        for l_idx, lw in enumerate(self.layers):
            # Attention + Post-Norm + Router logits in 1 CS
            sig = self._emit_rms_mul(self.h_va, lw.in_norm_va, self.h_norm_va, H, T, c.rms_norm_eps, sig)
            sig = self._emit_cast_bf16(self.h_norm_va, self.h_act_va, H, T, sig)
            sig = self._emit_mme_bf16(self.h_act_va, lw.qkv_w_va, self.qkv_va, T, n_qkv, H, sig)
            if lw.qkv_b_va:
                sig = self._emit_add(self.qkv_va, lw.qkv_b_va, self.qkv_va, n_qkv, T, 1, sig)

            for src_off, dst_va, nh in ((0, self.q_va, n_q), (q_dim * 4, self.k_va, n_kv), ((q_dim + kv_dim) * 4, self.v_va, n_kv)):
                cp = GoTpcOp()
                cp.tensors[0] = make_td(self.qkv_va + src_off, GO_DT_FP32, [hd, nh, T, 1], [1, hd, n_qkv, n_qkv * T])
                cp.tensors[1] = make_td(dst_va, GO_DT_FP32, [hd, nh, T, 1])
                cp.n_tensors = 2
                cp.srf[0] = hd; cp.srf[1] = nh; cp.srf[2] = T; cp.srf[3] = 1
                cp.srf[6] = 1; cp.srf[7] = 1; cp.grid[0] = nh * T; cp.grid[1] = 1
                sig = self.dev.emit_tpc("go_cpy_4d", cp, sig)

            if lw.q_norm_va:
                sig = self._emit_rms_mul(self.q_va, lw.q_norm_va, self.q_va, hd, n_q * T, c.rms_norm_eps, sig)
            if lw.k_norm_va:
                sig = self._emit_rms_mul(self.k_va, lw.k_norm_va, self.k_va, hd, n_kv * T, c.rms_norm_eps, sig)

            for x_va, nh in ((self.q_va, n_q), (self.k_va, n_kv)):
                rp = GoTpcOp()
                rp.tensors[0] = make_td(x_va, GO_DT_FP32, [hd, nh, T, 1])
                rp.tensors[1] = make_td(self.pos_va, GO_DT_INT32, [T, 1, 1, 1])
                rp.tensors[2] = rp.tensors[1]; rp.tensors[3] = rp.tensors[0]
                rp.n_tensors = 4
                rp.srf[0] = hd; rp.srf[1] = nh; rp.srf[2] = T; rp.srf[3] = 1; rp.srf[4] = hd
                rp.srf[5] = 2; rp.srf[6] = f32_bits(c.rope_theta); rp.srf[7] = f32_bits(1.0); rp.srf[9] = f32_bits(1.0)
                rp.grid[0] = nh * T; rp.grid[1] = 1
                sig = self.dev.emit_tpc("go_rope_f32", rp, sig)

            sc = GoTpcOp()
            sc.tensors[0] = make_td(self.k_va, GO_DT_FP32, [hd, n_kv, T, 1])
            sc.tensors[1] = make_td(self.v_va, GO_DT_FP32, [hd, n_kv, T, 1])
            sc.tensors[2] = make_td(self.slot_mapping_va, GO_DT_INT32, [T, 1, 1, 1])
            sc.tensors[3] = make_td(self.k_pool_va[l_idx], GO_DT_BF16, [hd, self.block_size, n_kv, self.num_blocks])
            sc.tensors[4] = make_td(self.v_pool_va[l_idx], GO_DT_BF16, [hd, self.block_size, n_kv, self.num_blocks])
            sc.n_tensors = 5
            sc.srf[0] = hd; sc.srf[1] = n_kv; sc.srf[2] = T; sc.srf[3] = self.block_size; sc.srf[4] = self.block_shift
            sc.grid[0] = n_kv * T; sc.grid[1] = 1
            sig = self.dev.emit_tpc("go_paged_kv_scatter", sc, sig)

            fa = GoTpcOp()
            fa.tensors[0] = make_td(self.q_va, GO_DT_FP32, [hd, n_q, T, 1])
            fa.tensors[1] = make_td(self.k_pool_va[l_idx], GO_DT_BF16, [hd, self.block_size, n_kv, self.num_blocks])
            fa.tensors[2] = make_td(self.v_pool_va[l_idx], GO_DT_BF16, [hd, self.block_size, n_kv, self.num_blocks])
            fa.tensors[3] = make_td(self.attn_meta_va, GO_DT_INT32, [T, 2, 1, 1])
            fa.tensors[4] = make_td(self.block_tables_va, GO_DT_INT32, [self.max_blocks_per_seq, self.max_num_seqs, 1, 1])
            fa.tensors[5] = make_td(self.attn_out_va, GO_DT_FP32, [hd, n_q, T, 1])
            fa.n_tensors = 6
            fa.srf[0] = hd; fa.srf[1] = T; fa.srf[2] = self.block_size
            fa.srf[3] = n_q; fa.srf[4] = n_kv; fa.srf[5] = self.block_shift
            fa.srf[6] = 1; fa.srf[7] = 1; fa.srf[11] = f32_bits(inv_sqrt_hd)
            fa.grid[0] = n_q * T; fa.grid[1] = 1
            sig = self.dev.emit_tpc("go_flash_attn_f32", fa, sig)

            sig = self._emit_cast_bf16(self.attn_out_va, self.h_act_va, q_dim, T, sig)
            sig = self._emit_mme_bf16(self.h_act_va, lw.o_w_va, self.o_out_va, T, H, q_dim, sig)
            sig = self._emit_add(self.h_va, self.o_out_va, self.h_va, H, T, T, sig)

            sig = self._emit_rms_mul(self.h_va, lw.post_norm_va, self.h_norm_va, H, T, c.rms_norm_eps, sig)
            sig = self._emit_cast_bf16(self.h_norm_va, self.h_act_va, H, T, sig)
            sig = self._emit_mme_bf16(self.h_act_va, lw.router_w_va, self.router_logits_va, T, c.num_experts, H, sig)
            self.last_exec_us += self.dev.run_once(sig)

            # Top-k routing + active expert MMEs on Gaudi2
            rlogits = np.empty((T, c.num_experts), dtype=np.float32)
            self.dev.d2h(self.router_logits_va, rlogits)
            rm = rlogits - np.max(rlogits, axis=-1, keepdims=True)
            rprobs = np.exp(rm)
            rprobs /= np.sum(rprobs, axis=-1, keepdims=True)
            k = c.num_experts_per_tok
            topk_idx = np.argsort(-rprobs, axis=-1)[:, :k]
            topk_w = np.take_along_axis(rprobs, topk_idx, axis=-1)
            if c.norm_topk_prob:
                topk_w = topk_w / np.sum(topk_w, axis=-1, keepdims=True)

            # Group tokens by active expert and run each active expert on 4-DCORE MME!
            h_cur = np.empty((T, H), dtype=np.float32)
            self.dev.d2h(self.h_va, h_cur)
            moe_acc = np.zeros((T, H), dtype=np.float32)

            expert_toks: Dict[int, List[Tuple[int, float]]] = {}
            for ti in range(T):
                for ki in range(k):
                    eid = int(topk_idx[ti, ki])
                    expert_toks.setdefault(eid, []).append((ti, float(topk_w[ti, ki])))

            for eid, pairs in expert_toks.items():
                t_indices = [p[0] for p in pairs]
                m_e = len(t_indices)
                idx_va = self.dev.scratch_alloc(m_e * 4, 256)
                self.dev.h2d(idx_va, np.asarray(t_indices, dtype=np.int32))
                self.dev.graph_reset()
                g_op = GoTpcOp()
                g_op.tensors[0] = make_td(self.h_norm_va, GO_DT_FP32, [H, T, 1, 1])
                g_op.tensors[1] = make_td(idx_va, GO_DT_INT32, [m_e, 1, 1, 1])
                g_op.tensors[2] = make_td(self.o_out_va, GO_DT_FP32, [H, m_e, 1, 1])
                g_op.n_tensors = 3
                g_op.srf[0] = H; g_op.srf[1] = m_e; g_op.srf[2] = 1; g_op.srf[3] = 1; g_op.srf[4] = 1
                g_op.srf[5] = 0; g_op.srf[6] = H * 4; g_op.srf[7] = T
                g_op.grid[0] = m_e; g_op.grid[1] = 1
                es = self.dev.emit_tpc("go_get_rows", g_op, GoSig(0, 0))
                es = self._emit_cast_bf16(self.o_out_va, self.h_act_va, H, m_e, es)
                es = self._emit_mme_bf16(self.h_act_va, lw.expert_gu_va[eid], self.gu_va, m_e, 2 * I_moe, H, es)
                glu = GoTpcOp()
                glu.tensors[0] = make_td(self.gu_va, GO_DT_FP32, [2 * I_moe, m_e])
                glu.tensors[1] = make_td(self.mlp_mid_va, GO_DT_FP32, [I_moe, m_e])
                glu.n_tensors = 2; glu.srf[0] = I_moe; glu.srf[1] = 12; glu.grid[0] = m_e; glu.grid[1] = 1
                es = self.dev.emit_tpc("go_unary_f32", glu, es)
                es = self._emit_cast_bf16(self.mlp_mid_va, self.h_act_va, I_moe, m_e, es)
                es = self._emit_mme_bf16(self.h_act_va, lw.expert_down_va[eid], self.o_out_va, m_e, H, I_moe, es)
                self.last_exec_us += self.dev.run_once(es)
                self.dev.scratch_reset()
                e_out = np.empty((m_e, H), dtype=np.float32)
                self.dev.d2h(self.o_out_va, e_out)
                for row_i, (ti, wt) in enumerate(pairs):
                    moe_acc[ti] += wt * e_out[row_i]

            h_cur += moe_acc
            self.dev.h2d(self.h_va, h_cur)
            self.dev.graph_reset()
            sig = GoSig(0, 0)

        # Final norm + LM head
        if T == B:
            sig = self._emit_rms_mul(self.h_va, self.final_norm_va, self.last_h_va, H, B, c.rms_norm_eps, sig)
        else:
            g_op = GoTpcOp()
            g_op.tensors[0] = make_td(self.h_va, GO_DT_FP32, [H, T, 1, 1])
            g_op.tensors[1] = make_td(self.last_idx_va, GO_DT_INT32, [B, 1, 1, 1])
            g_op.tensors[2] = make_td(self.last_h_va, GO_DT_FP32, [H, B, 1, 1])
            g_op.n_tensors = 3
            g_op.srf[0] = H; g_op.srf[1] = B; g_op.srf[2] = 1; g_op.srf[3] = 1; g_op.srf[4] = 1
            g_op.srf[5] = 0; g_op.srf[6] = H * 4; g_op.srf[7] = T
            g_op.grid[0] = B; g_op.grid[1] = 1
            sig = self.dev.emit_tpc("go_get_rows", g_op, sig)
            sig = self._emit_rms_mul(self.last_h_va, self.final_norm_va, self.last_h_va, H, B, c.rms_norm_eps, sig)
        sig = self._emit_cast_bf16(self.last_h_va, self.h_act_va, H, B, sig)
        sig = self._emit_mme_bf16(self.h_act_va, self.lm_head_va, self.logits_va, B, c.vocab_size, H, sig)
        self.last_exec_us += self.dev.run_once(sig)
        logits = np.empty((B, c.vocab_size), dtype=np.float32)
        self.dev.d2h(self.logits_va, logits)
        return logits
