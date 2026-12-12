# SPDX-License-Identifier: Apache-2.0
"""Full End-to-End Hybrid LLM + VLM Model Runner on standalone libgaudi_open.so (zero SynapseAI).

Supports hybrid architectures combining:
  - 4-stream Hyper-Connections (`hc_count=4`, per-stream RMSNorm + low-rank mix + sigmoid inject)
  - Gated-DeltaNet Linear Attention (`go_causal_conv1d_silu_f32` + `go_gated_deltanet_f32` persistent VRF state
    + `go_hybrid_ops` RMSNorm*SiLU(z) output gate)
  - Full GQA Attention with Q/K RMSNorm, 3D Interleaved MRoPE (`go_emit_mrope_3d`), MME-Tiled SRAM
    FlashAttention-2 (`go_emit_flash_attn_prefill_mme`), Paged KV Cache (BF16 or FP8_143), and Sigmoid Output Gate
  - Native 128×128 Block-Scaled FP8 Sparse MoE (`go_moe_topk_softmax` + `go_moe_routed_gemv_fp8_blk` /
    `go_emit_moe_prefill_fp8_blk_mme` + `go_moe_combine_f32`) + Shared Expert — zero dequantization in HBM!
  - Checkpoint-Native MTP (`mtp.*`) 1-Layer Speculative Draft Head
  - Optional 27-Layer Vision Transformer (`Qwen4VisionEncoder`) for Multimodal VLMs (`Qwen4-VL`, `Qwen2.5-VL`)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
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
    GoFa2PrefillCfg,
    GoGemmCfg,
    GoMrope3dCfg,
    GoSig,
    GoTpcOp,
    f32_bits,
    make_td,
)
from .compiled_hybrid import CompiledHybridLLM, DEFAULT_HYBRID_LIB
from .vision_encoder import Qwen4VisionEncoder


@dataclass
class HybridModelConfig:
    model_type: str = "qwen4_moe"
    num_hidden_layers: int = 40
    hidden_size: int = 2048
    vocab_size: int = 248320
    hc_count: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6
    layer_types: List[str] = field(default_factory=list)
    # Full attention
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1e7
    mrope_section: Tuple[int, int, int] = (11, 11, 10)
    mrope_interleaved: bool = True
    # Linear attention (Gated-DeltaNet)
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    # Sparse MoE + Shared Expert
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    has_vision: bool = False
    has_mtp: bool = False

    @classmethod
    def from_model_dir(cls, model_dir: str, max_layers: Optional[int] = None) -> "HybridModelConfig":
        raw = json.load(open(os.path.join(model_dir, "config.json")))
        tc = raw.get("text_config", raw)
        n_layers = int(tc.get("num_hidden_layers", 40))
        if max_layers is not None:
            n_layers = min(n_layers, int(max_layers))
        ltypes = list(tc.get("layer_types", ["full_attention"] * n_layers))[:n_layers]
        rp = tc.get("rope_parameters", {})
        msec = tuple(int(x) for x in rp.get("mrope_section", [11, 11, 10])[:3])
        return cls(
            model_type=str(raw.get("model_type", tc.get("model_type", "qwen4_moe"))),
            num_hidden_layers=n_layers,
            hidden_size=int(tc.get("hidden_size", 2048)),
            vocab_size=int(tc.get("vocab_size", 248320)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            layer_types=ltypes,
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            partial_rotary_factor=float(tc.get("partial_rotary_factor", rp.get("partial_rotary_factor", 0.25))),
            rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 1e7))),
            mrope_section=(msec[0], msec[1], msec[2]),
            mrope_interleaved=bool(rp.get("mrope_interleaved", True)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            has_vision=bool("vision_config" in raw),
            has_mtp=bool(tc.get("mtp_num_hidden_layers", 0) > 0 or "mtp" in tc),
        )


@dataclass
class _HCWeights:
    norm_w1p_f32: int = 0
    down_bf16: int = 0
    up_bf16: int = 0
    inject_bf16: int = 0


@dataclass
class _HybridLayerWeights:
    layer_type: str = "linear_attention"
    hc_attn: _HCWeights = field(default_factory=_HCWeights)
    hc_mlp: _HCWeights = field(default_factory=_HCWeights)
    # Linear attention (Gated-DeltaNet)
    in_proj_qkv: int = 0
    in_proj_z: int = 0
    in_proj_a: int = 0
    in_proj_b: int = 0
    conv1d_w_f32: int = 0     # [K, C] f32
    gdn_params_f32: int = 0   # [2, n_v] f32: row0=A_log, row1=dt_bias
    gdn_norm_w_bf16: int = 0  # [d_v] bf16 (raw weight, NOT 1+w!)
    out_proj: int = 0
    # Full attention
    q_only_w: int = 0
    q_gate_w: int = 0
    k_proj: int = 0
    v_proj: int = 0
    q_norm_w1p_f32: int = 0
    k_norm_w1p_f32: int = 0
    o_proj: int = 0
    # Sparse Block-FP8 MoE + Shared Expert
    router_gate: int = 0
    exp_gate_fp8: int = 0
    exp_gate_sc: int = 0
    exp_up_fp8: int = 0
    exp_up_sc: int = 0
    exp_down_fp8: int = 0
    exp_down_sc: int = 0
    sh_gate_proj: int = 0
    sh_up_proj: int = 0
    sh_down_proj: int = 0
    sh_expert_gate: int = 0


@dataclass
class _MtpWeights:
    loaded: bool = False
    pre_emb_w1p_f32: int = 0
    pre_hid_w1p_f32: int = 0
    fc_emb: int = 0
    fc_hid: int = 0
    layer: _HybridLayerWeights = field(default_factory=_HybridLayerWeights)
    final_hc: _HCWeights = field(default_factory=_HCWeights)


def is_hybrid_model_dir(model_dir: str) -> bool:
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    raw = json.load(open(cfg_path))
    mtype = str(raw.get("model_type", "")).lower()
    tc = raw.get("text_config", raw)
    ltypes = tc.get("layer_types", [])
    return (
        mtype in ("qwen4_moe", "qwen4_moe_text", "qwen3_next")
        or ("linear_attention" in ltypes)
    )


class HybridMoEEngine:
    """Full end-to-end Hybrid Qwen4-35B-A3B-FP8 / Qwen3-Next / VLM runner on libgaudi_open.so."""

    def __init__(
        self,
        model_dir: str,
        device_idx: int = 0,
        max_layers: Optional[int] = None,
        max_seq_len: int = 2048,
        load_vision: bool = False,
        load_mtp: bool = False,
        kv_cache_dtype: str = "bf16",
        use_compiled: bool | str = "auto",
        max_num_seqs: int = 32,
        spec_k: int = 0,
    ):
        self.model_dir = model_dir
        self.cfg = HybridModelConfig.from_model_dir(model_dir, max_layers=max_layers)
        self.max_seq_len = int(max_seq_len)
        self.max_num_seqs = int(max_num_seqs)
        self.load_vision = bool(load_vision and self.cfg.has_vision)
        self.load_mtp = bool(load_mtp and self.cfg.has_mtp)
        self.spec_k = int(spec_k) if spec_k > 0 else (3 if self.load_mtp else 0)
        self.kv_dt = 4 if kv_cache_dtype.lower() in ("fp8", "fp8_143") else 0
        self.kv_scale = 0.05 if self.kv_dt == 4 else 1.0

        # Auto-select full-silicon AOT .gplan CompiledHybridLLM (161+ tok/s plain / 209+ tok/s MTP k=3)
        # for full 40-layer Qwen4-35B-A3B checkpoints when libgaudi_open_hybrid.so is available!
        want_compiled = (
            use_compiled is True
            or (
                use_compiled == "auto"
                and max_layers is None
                and self.cfg.num_hidden_layers == 40
                and self.cfg.hidden_size == 2048
                and os.path.isfile(DEFAULT_HYBRID_LIB)
            )
        )
        self.compiled: Optional[CompiledHybridLLM] = None
        self._use_compiled = bool(want_compiled)

        self.dev: Optional[GaudiOpenDevice] = None if self._use_compiled else GaudiOpenDevice(device_idx)
        self.embed_cpu: Optional[torch.Tensor] = None
        self.lm_head_va: int = 0
        self.final_hc = _HCWeights()
        self.layers: List[_HybridLayerWeights] = []
        self.mtp = _MtpWeights()
        self.vision_encoder: Optional[Qwen4VisionEncoder] = None

        # Persistent states (single active sequence slot for clean end-to-end serving)
        self.conv_states: List[int] = []   # per-layer [K-1, 8192] f32 (0 for full_attn)
        self.rec_states: List[int] = []    # per-layer [n_v, d_v, d_k] f32 (0 for full_attn)
        self.k_caches: List[int] = []      # per-layer [n_kv, max_seq_len, D] bf16/u8 (0 for linear_attn)
        self.v_caches: List[int] = []      # per-layer [n_kv, max_seq_len, D] bf16/u8
        self.mtp_k_cache: int = 0
        self.mtp_v_cache: int = 0
        self.cur_pos: int = 0
        self.mtp_pos: int = 0
        self.prev_tokens: List[int] = []
        self.ple_loaded: bool = False
        self.ple_state: Optional[torch.Tensor] = None
        self.ple_data: Dict[str, object] = {}
        self.last_hs_va: int = 0           # Saved final [4*H] bf16 hidden state for native MTP drafting
        self._bufs: Dict[str, int] = {}
        self._max_t: int = 0
        self._decode_plans: Dict[int, object] = {}  # Persistent .gplan cache for fallback path
        self._last_compiled_tok: int = 0

    def _up_bf16(self, t: torch.Tensor) -> int:
        a = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        va = self.dev.malloc(a.nbytes)
        self.dev.h2d(va, a)
        return va

    def _up_f32(self, t: torch.Tensor) -> int:
        a = t.to(torch.float32).contiguous().numpy()
        va = self.dev.malloc(a.nbytes)
        self.dev.h2d(va, a)
        return va

    def _up_w1p_f32(self, t: torch.Tensor) -> int:
        return self._up_f32(t.float() + 1.0)

    def _up_bytes(self, arr: np.ndarray) -> int:
        a = np.ascontiguousarray(arr)
        va = self.dev.malloc(a.nbytes)
        self.dev.h2d(va, a)
        return va

    def load_weights(self) -> None:
        if self._use_compiled:
            t0 = time.perf_counter()
            self.compiled = CompiledHybridLLM(
                model=self.model_dir,
                max_num_seqs=self.max_num_seqs,
                max_model_len=self.max_seq_len,
                spec_k=self.spec_k,
            )
            if self.load_vision:
                self.vision_encoder = Qwen4VisionEncoder(None, self.model_dir)
                self.vision_encoder.load_weights()
            self.mtp.loaded = bool(self.compiled.has_mtp)
            print(
                f"[HybridMoEEngine] Loaded full-silicon compiled .gplan engine "
                f"(40L, MTP={self.compiled.has_mtp}, vision={self.vision_encoder is not None}) "
                f"in {time.perf_counter() - t0:.2f}s"
            )
            return
        t0 = time.perf_counter()
        idx_path = os.path.join(self.model_dir, "model.safetensors.index.json")
        wmap = json.load(open(idx_path))["weight_map"]
        handles: Dict[str, object] = {}

        def get_t(key: str) -> torch.Tensor:
            fn = wmap[key]
            if fn not in handles:
                handles[fn] = safe_open(os.path.join(self.model_dir, fn), framework="pt", device="cpu")
            return handles[fn].get_tensor(key)

        c = self.cfg
        H, E, MI = c.hidden_size, c.num_experts, c.moe_intermediate_size
        kb_gu, nb_gu = (H + 127) // 128, (MI + 127) // 128
        kb_dn, nb_dn = (MI + 127) // 128, (H + 127) // 128

        # Keep embed_tokens on host CPU (instant row gather, saves 1 GB HBM)
        self.embed_cpu = get_t("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        self.lm_head_va = self._up_bf16(get_t("lm_head.weight"))

        def load_hc(prefix: str, has_inject: bool) -> _HCWeights:
            return _HCWeights(
                norm_w1p_f32=self._up_w1p_f32(get_t(prefix + ".hc_norm.weight")),
                down_bf16=self._up_bf16(get_t(prefix + ".input_mix_weight_down.weight").float() * 0.25),
                up_bf16=self._up_bf16(get_t(prefix + ".input_mix_weight_up.weight")),
                inject_bf16=self._up_bf16(get_t(prefix + ".block_inject_weight.weight")) if has_inject else 0,
            )

        self.final_hc = load_hc("model.language_model.hyper_connection_mixer", False)

        def load_layer(lp: str, ltype: str) -> _HybridLayerWeights:
            lw = _HybridLayerWeights(
                layer_type=ltype,
                hc_attn=load_hc(lp + "attn_hyper_connection", True),
                hc_mlp=load_hc(lp + "mlp_hyper_connection", True),
            )
            if ltype == "linear_attention":
                lw.in_proj_qkv = self._up_bf16(get_t(lp + "linear_attn.in_proj_qkv.weight"))
                lw.in_proj_z = self._up_bf16(get_t(lp + "linear_attn.in_proj_z.weight"))
                lw.in_proj_a = self._up_bf16(get_t(lp + "linear_attn.in_proj_a.weight"))
                lw.in_proj_b = self._up_bf16(get_t(lp + "linear_attn.in_proj_b.weight"))
                # conv1d.weight [C, 1, K] -> transpose to [K, C] f32 for go_causal_conv1d_silu_f32
                cw = get_t(lp + "linear_attn.conv1d.weight").squeeze(1).float().T.contiguous()
                lw.conv1d_w_f32 = self._up_f32(cw)
                al = get_t(lp + "linear_attn.A_log").float()
                db = get_t(lp + "linear_attn.dt_bias").float()
                lw.gdn_params_f32 = self._up_f32(torch.stack([al, db], dim=0))
                lw.gdn_norm_w_bf16 = self._up_bf16(get_t(lp + "linear_attn.norm.weight"))
                lw.out_proj = self._up_bf16(get_t(lp + "linear_attn.out_proj.weight"))
            else:
                # Split q_proj [16, 2, 256, H] into contiguous q_only [4096, H] and q_gate [4096, H]
                qp = get_t(lp + "self_attn.q_proj.weight").view(c.num_attention_heads, 2, c.head_dim, H)
                lw.q_only_w = self._up_bf16(qp[:, 0].reshape(c.num_attention_heads * c.head_dim, H))
                lw.q_gate_w = self._up_bf16(qp[:, 1].reshape(c.num_attention_heads * c.head_dim, H))
                lw.k_proj = self._up_bf16(get_t(lp + "self_attn.k_proj.weight"))
                lw.v_proj = self._up_bf16(get_t(lp + "self_attn.v_proj.weight"))
                lw.q_norm_w1p_f32 = self._up_w1p_f32(get_t(lp + "self_attn.q_norm.weight"))
                lw.k_norm_w1p_f32 = self._up_w1p_f32(get_t(lp + "self_attn.k_norm.weight"))
                lw.o_proj = self._up_bf16(get_t(lp + "self_attn.o_proj.weight"))

            # Router + Shared Expert
            lw.router_gate = self._up_bf16(get_t(lp + "mlp.gate.weight"))
            lw.sh_gate_proj = self._up_bf16(get_t(lp + "mlp.shared_expert.gate_proj.weight"))
            lw.sh_up_proj = self._up_bf16(get_t(lp + "mlp.shared_expert.up_proj.weight"))
            lw.sh_down_proj = self._up_bf16(get_t(lp + "mlp.shared_expert.down_proj.weight"))
            lw.sh_expert_gate = self._up_bf16(get_t(lp + "mlp.shared_expert_gate.weight"))

            # Native 128x128 Block-Scaled FP8 Experts (ZERO dequantization — 1 byte/weight in HBM!)
            g_u8 = np.empty((E, MI, H), dtype=np.uint8)
            g_sc = np.empty((E, nb_gu, kb_gu), dtype=np.float32)
            u_u8 = np.empty((E, MI, H), dtype=np.uint8)
            u_sc = np.empty((E, nb_gu, kb_gu), dtype=np.float32)
            d_u8 = np.empty((E, H, MI), dtype=np.uint8)
            d_sc = np.empty((E, nb_dn, kb_dn), dtype=np.float32)
            for e in range(E):
                ep = f"{lp}mlp.experts.{e}."
                g_u8[e] = get_t(ep + "gate_proj.weight").view(torch.uint8).numpy()
                g_sc[e] = get_t(ep + "gate_proj.weight_scale_inv").float().numpy()
                u_u8[e] = get_t(ep + "up_proj.weight").view(torch.uint8).numpy()
                u_sc[e] = get_t(ep + "up_proj.weight_scale_inv").float().numpy()
                d_u8[e] = get_t(ep + "down_proj.weight").view(torch.uint8).numpy()
                d_sc[e] = get_t(ep + "down_proj.weight_scale_inv").float().numpy()
            lw.exp_gate_fp8 = self._up_bytes(g_u8)
            lw.exp_gate_sc = self._up_bytes(g_sc)
            lw.exp_up_fp8 = self._up_bytes(u_u8)
            lw.exp_up_sc = self._up_bytes(u_sc)
            lw.exp_down_fp8 = self._up_bytes(d_u8)
            lw.exp_down_sc = self._up_bytes(d_sc)
            return lw

        self.layers = []
        for i in range(c.num_hidden_layers):
            self.layers.append(load_layer(f"model.language_model.layers.{i}.", c.layer_types[i]))

        if self.load_mtp and "mtp.fc_embedding.weight" in wmap:
            self.mtp.loaded = True
            self.mtp.pre_emb_w1p_f32 = self._up_w1p_f32(get_t("mtp.pre_fc_norm_embedding.weight"))
            self.mtp.pre_hid_w1p_f32 = self._up_w1p_f32(get_t("mtp.pre_fc_norm_hidden.weight"))
            self.mtp.fc_emb = self._up_bf16(get_t("mtp.fc_embedding.weight"))
            self.mtp.fc_hid = self._up_bf16(get_t("mtp.fc_hidden.weight"))
            self.mtp.layer = load_layer("mtp.layers.0.", "full_attention")
            self.mtp.final_hc = load_hc("mtp.hyper_connection_mixer", False)

        if self.load_vision:
            self.vision_encoder = Qwen4VisionEncoder(self.dev, self.model_dir)
            self.vision_encoder.load_weights()

        # Optional Layer-1 PLE (Per-Layer N-Gram Embedding, ple_layer_ids=[2] -> 0-based layer 1)
        ple_prefix = "model.language_model.layers.1.ple."
        if (ple_prefix + "key_proj.weight") in wmap and len(self.layers) > 1:
            self.ple_loaded = True
            em_p = ple_prefix + "ple_embedding."
            ws_t = get_t(em_p + "ngram_embedding.weight_scale").float().item()
            # Precompute exact 256-entry FP8_143 (E4M3FN) * weight_scale LUT
            lut = np.zeros(256, dtype=np.float32)
            for b_i in range(256):
                sgn = -1.0 if (b_i & 0x80) else 1.0
                e4 = (b_i >> 3) & 0xF
                m3 = b_i & 0x7
                if e4 == 0:
                    val = sgn * (m3 / 512.0)
                else:
                    val = sgn * (1.0 + m3 / 8.0) * (2.0 ** (e4 - 7))
                lut[b_i] = val * ws_t
            shard_keys = [
                f"{em_p}ngram_embedding.shard_{si}.weight"
                for si in range(128)
                if f"{em_p}ngram_embedding.shard_{si}.weight" in wmap
            ]
            s0_sl = handles[wmap[shard_keys[0]]].get_slice(shard_keys[0]) if wmap[shard_keys[0]] in handles else None
            if s0_sl is None:
                handles[wmap[shard_keys[0]]] = safe_open(os.path.join(self.model_dir, wmap[shard_keys[0]]), framework="pt", device="cpu")
                s0_sl = handles[wmap[shard_keys[0]]].get_slice(shard_keys[0])
            rps, pdim = int(s0_sl.get_shape()[0]), int(s0_sl.get_shape()[1])
            self.ple_data = {
                "eos_id": 248044,
                "lut": lut,
                "multipliers": get_t(em_p + "layer_multipliers").to(torch.int64).numpy(),
                "vocab_sizes": get_t(em_p + "ngram_heads_vocab_sizes").to(torch.int64).numpy(),
                "offsets": get_t(em_p + "ngram_heads_offsets").to(torch.int64).numpy(),
                "shard_keys": shard_keys,
                "wmap": wmap,
                "handles": handles,
                "rps": rps,
                "dim": pdim,
                "key_proj": get_t(ple_prefix + "key_proj.weight").float(),
                "value_proj": get_t(ple_prefix + "value_proj.weight").float(),
                "nk_w1p": (get_t(ple_prefix + "norm_key.weight").float() + 1.0).view(c.hc_count, H),
                "nq_w1p": (get_t(ple_prefix + "norm_query.weight").float() + 1.0).view(c.hc_count, H),
                "nc_w1p": (get_t(ple_prefix + "norm_conv.weight").float() + 1.0).view(c.hc_count, H),
                "conv_w": get_t(ple_prefix + "conv1d.weight").squeeze(1).float(),  # [4*H, 4]
            }

        self._alloc_states()
        self._alloc_workbufs(max_t=128)
        dt = time.perf_counter() - t0
        print(
            f"[HybridMoEEngine] Loaded {len(self.layers)} layers "
            f"({sum(1 for l in self.layers if l.layer_type=='linear_attention')} GDN + "
            f"{sum(1 for l in self.layers if l.layer_type!='linear_attention')} FullAttn, "
            f"E={E} native FP8_blk, mtp={self.mtp.loaded}, vision={self.vision_encoder is not None}) "
            f"in {dt:.1f}s",
            flush=True,
        )

    def _alloc_states(self) -> None:
        c = self.cfg
        qkv_dim = (2 * c.linear_num_key_heads + c.linear_num_value_heads) * c.linear_key_head_dim
        kv_elem_bytes = 1 if self.kv_dt == 4 else 2
        self.conv_states, self.rec_states, self.k_caches, self.v_caches = [], [], [], []
        for lw in self.layers:
            if lw.layer_type == "linear_attention":
                cs = self.dev.malloc((c.linear_conv_kernel_dim - 1) * qkv_dim * 4)
                rs = self.dev.malloc(c.linear_num_value_heads * c.linear_value_head_dim * c.linear_key_head_dim * 4)
                self.conv_states.append(cs); self.rec_states.append(rs)
                self.k_caches.append(0); self.v_caches.append(0)
            else:
                kc = self.dev.malloc(c.num_key_value_heads * self.max_seq_len * c.head_dim * kv_elem_bytes)
                vc = self.dev.malloc(c.num_key_value_heads * self.max_seq_len * c.head_dim * kv_elem_bytes)
                self.conv_states.append(0); self.rec_states.append(0)
                self.k_caches.append(kc); self.v_caches.append(vc)
        if self.mtp.loaded:
            self.mtp_k_cache = self.dev.malloc(c.num_key_value_heads * self.max_seq_len * c.head_dim * kv_elem_bytes)
            self.mtp_v_cache = self.dev.malloc(c.num_key_value_heads * self.max_seq_len * c.head_dim * kv_elem_bytes)
        self.last_hs_va = self.dev.malloc(c.hc_count * c.hidden_size * 2)
        self.reset_state()

    def reset_state(self) -> None:
        self.cur_pos = 0
        self.mtp_pos = 0
        self.prev_tokens = []
        if self._use_compiled:
            return
        c = self.cfg
        qkv_dim = (2 * c.linear_num_key_heads + c.linear_num_value_heads) * c.linear_key_head_dim
        for cs, rs in zip(self.conv_states, self.rec_states):
            if cs:
                self.dev.memset(cs, 0, (c.linear_conv_kernel_dim - 1) * qkv_dim * 4)
            if rs:
                self.dev.memset(rs, 0, c.linear_num_value_heads * c.linear_value_head_dim * c.linear_key_head_dim * 4)
        if self.ple_loaded:
            self.ple_state = torch.zeros(9, self.cfg.hc_count * self.cfg.hidden_size, dtype=torch.float32)

    def _apply_layer1_ple(self, token_ids: Sequence[int], hs_va: int) -> None:
        """Exact Layer-1 Per-Layer N-Gram Embedding (PLE) residual update on Hs."""
        pd = self.ple_data
        T = len(token_ids)
        H, HC = self.cfg.hidden_size, self.cfg.hc_count
        H4 = HC * H
        eos = int(pd["eos_id"])
        m0, m1, m2 = (int(x) for x in pd["multipliers"][:3])
        vs_arr = pd["vocab_sizes"]
        off_arr = pd["offsets"]
        hp = len(vs_arr) // 2
        rps, dim = int(pd["rps"]), int(pd["dim"])
        wmap, handles, shard_keys = pd["wmap"], pd["handles"], pd["shard_keys"]

        # Gather n-gram uint8 codes from mmap'd safetensors shards
        codes = np.empty((T, len(vs_arr) * dim), dtype=np.uint8)
        h0 = self.prev_tokens[-2] if len(self.prev_tokens) >= 2 else eos
        h1 = self.prev_tokens[-1] if len(self.prev_tokens) >= 1 else eos
        MASK64 = (1 << 64) - 1
        for t in range(T):
            f_m2 = h0 if t == 0 else (h1 if t == 1 else int(token_ids[t - 2]))
            f_m1 = h1 if t == 0 else int(token_ids[t - 1])
            s0 = int(token_ids[t])
            b1 = (f_m1 == eos)
            s1 = eos if b1 else f_m1
            b2 = b1 or (f_m2 == eos)
            s2 = eos if b2 else f_m2
            x2u = (((s0 * m0) & MASK64) ^ ((s1 * m1) & MASK64)) & MASK64
            x3u = (x2u ^ ((s2 * m2) & MASK64)) & MASK64
            x2 = x2u - (1 << 64) if x2u >= (1 << 63) else x2u
            x3 = x3u - (1 << 64) if x3u >= (1 << 63) else x3u
            for hi in range(hp):
                for grp, xv in ((hi, x2), (hp + hi, x3)):
                    vs = int(vs_arr[grp])
                    # C-style signed remainder + wrap negative to [0, vs)
                    rem = int(abs(xv) % vs)
                    if xv < 0 and rem != 0:
                        rem = vs - rem
                    row = rem + int(off_arr[grp])
                    sk = shard_keys[row // rps]
                    fn = wmap[sk]
                    if fn not in handles:
                        handles[fn] = safe_open(os.path.join(self.model_dir, fn), framework="pt", device="cpu")
                    sl = handles[fn].get_slice(sk)
                    codes[t, grp * dim : (grp + 1) * dim] = sl[row % rps, :].view(torch.uint8).numpy()

        emb = torch.from_numpy(pd["lut"][codes])  # [T, 2048] f32
        key = torch.nn.functional.linear(emb, pd["key_proj"]).view(T, HC, H)
        val = torch.nn.functional.linear(emb, pd["value_proj"])  # [T, H]

        hs_u16 = np.empty((T, H4), dtype=np.uint16)
        self.dev.d2h(hs_va, hs_u16)
        Hs = torch.from_numpy(hs_u16).view(torch.bfloat16).float().view(T, HC, H)

        eps = self.cfg.rms_norm_eps
        kn = key * torch.rsqrt(key.pow(2).mean(-1, keepdim=True) + eps) * pd["nk_w1p"]
        qn = Hs * torch.rsqrt(Hs.pow(2).mean(-1, keepdim=True) + eps) * pd["nq_w1p"]
        g_raw = (kn * qn).sum(-1, keepdim=True) / math.sqrt(float(H))
        g_sig = torch.sigmoid(torch.sign(g_raw) * torch.sqrt(g_raw.abs().clamp_min(eps)))
        gv = g_sig * val.unsqueeze(1)  # [T, 4, H]
        gvn = (gv * torch.rsqrt(gv.pow(2).mean(-1, keepdim=True) + eps) * pd["nc_w1p"]).view(T, H4)

        cw = pd["conv_w"]  # [4*H, 4]
        st = self.ple_state  # [9, 4*H]
        conv_out = torch.empty(T, H4, dtype=torch.float32)
        for t in range(T):
            cur = gvn[t]
            conv_out[t] = st[0] * cw[:, 0] + st[3] * cw[:, 1] + st[6] * cw[:, 2] + cur * cw[:, 3]
            st = torch.cat([st[1:], cur.unsqueeze(0)], dim=0)
        self.ple_state = st

        Hs_new = (Hs.view(T, H4) + gv.view(T, H4) + torch.nn.functional.silu(conv_out)).to(torch.bfloat16)
        self.dev.h2d(hs_va, Hs_new.contiguous().view(torch.uint16).numpy())

    def _alloc_workbufs(self, max_t: int) -> None:
        if max_t <= self._max_t:
            return
        for va in self._bufs.values():
            self.dev.free(va)
        self._bufs.clear()
        self._max_t = max_t
        c = self.cfg
        H, H4, E, K = c.hidden_size, c.hc_count * c.hidden_size, c.num_experts, c.num_experts_per_tok
        MI, SI = c.moe_intermediate_size, c.shared_expert_intermediate_size
        qkv_gdn = (2 * c.linear_num_key_heads + c.linear_num_value_heads) * c.linear_key_head_dim
        q_dim = c.num_attention_heads * c.head_dim
        kv_dim = c.num_key_value_heads * c.head_dim
        sizes = {
            "Hs": max_t * H4 * 2,
            "Hs_f32": max_t * H4 * 4,
            "Hn_f32": max_t * H4 * 4,
            "Hn_bf16": max_t * H4 * 2,
            "hc_down_f32": max_t * c.hc_lowrank * 4,
            "hc_down": max_t * c.hc_lowrank * 2,
            "hc_up": max_t * H4 * 2,
            "hc_ij": max_t * c.hc_count * 2,
            "x_bf16": max_t * H * 2,
            "x_f32": max_t * H * 4,
            "y_bf16": max_t * H * 2,
            "y_f32": max_t * H * 4,
            # GDN buffers
            "qkv_f32": max_t * qkv_gdn * 4,
            "qkv_conv": max_t * qkv_gdn * 4,
            "gdn_q": max_t * 2048 * 4,
            "gdn_k": max_t * 2048 * 4,
            "gdn_v": max_t * 4096 * 4,
            "gdn_z": max_t * 4096 * 2,
            "gdn_a": max_t * c.linear_num_value_heads * 4,
            "gdn_b": max_t * c.linear_num_value_heads * 4,
            "gdn_o_f32": max_t * 4096 * 4,
            "gdn_o_bf16": max_t * 4096 * 2,
            # Full attn buffers
            "fa_q_f32": max_t * q_dim * 4,
            "fa_gate_bf16": max_t * q_dim * 2,
            "fa_k_f32": max_t * kv_dim * 4,
            "fa_v_f32": max_t * kv_dim * 4,
            "fa_o_f32": max_t * q_dim * 4,
            "fa_o_bf16": max_t * q_dim * 2,
            "pos3d": 3 * max_t * 4,
            "pos1d": max_t * 4,
            "block_table": 64 * 4,
            # MoE + Shared Expert buffers
            "router_f32": max_t * E * 4,
            "topk_ids": max_t * K * 4,
            "topk_w": max_t * K * 4,
            "moe_g_f32": max_t * K * MI * 4,
            "moe_u_f32": max_t * K * MI * 4,
            "moe_d_f32": max_t * K * H * 4,
            "sh_g_f32": max_t * SI * 4,
            "sh_u_f32": max_t * SI * 4,
            "sh_act_bf16": max_t * SI * 2,
            "sh_out_f32": max_t * H * 4,
            "sh_gate_f32": max_t * 4,
            "logits_f32": c.vocab_size * 4,  # last token logits
            "mtp_hm": H4 * 2,
            "mtp_e_f32": H * 4,
            "mtp_e_bf16": H * 2,
        }
        for k, sz in sizes.items():
            self._bufs[k] = self.dev.malloc(max(sz, 256))

    # --- Low-level .gplan emitters ---

    def _mme(self, M: int, N: int, K: int, a: int, b: int, c_va: int, dt_out: int, dep: GoSig) -> GoSig:
        mc = GoGemmCfg(
            M=M, N=N, K=K, batch=1,
            dt_in=GO_DT_BF16, dt_out=dt_out, trans_a=False, trans_b=True,
            base_a=a, base_b=b, base_c=c_va, split_k=1,
        )
        return self.dev.emit_mme(mc, dep)

    def _cast_bf16_f32(self, src: int, dst: int, ne0: int, rows: int, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(src, GO_DT_BF16, (ne0, rows))
        op.tensors[1] = make_td(dst, GO_DT_FP32, (ne0, rows))
        op.n_tensors = 2; op.srf[0] = ne0; op.grid[0] = rows; op.grid[1] = 1
        return self.dev.emit_tpc("go_cast_bf16_f32", op, dep)

    def _cast_f32_bf16(self, src: int, dst: int, ne0: int, rows: int, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(src, GO_DT_FP32, (ne0, rows))
        op.tensors[1] = make_td(dst, GO_DT_BF16, (ne0, rows))
        op.n_tensors = 2; op.srf[0] = ne0; op.grid[0] = rows; op.grid[1] = 1
        return self.dev.emit_tpc("go_cast_f32_bf16", op, dep)

    def _rmsnorm_mul_f32(self, src: int, w: int, dst: int, ne0: int, rows: int, w_ne0: int, w_rows: int, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(src, GO_DT_FP32, (ne0, rows))
        op.tensors[1] = make_td(dst, GO_DT_FP32, (ne0, rows))
        op.n_tensors = 2
        op.srf[0] = ne0; op.srf[1] = f32_bits(self.cfg.rms_norm_eps); op.srf[2] = 0
        op.grid[0] = rows; op.grid[1] = 1
        s = self.dev.emit_tpc("go_rms_norm_f32", op, dep)
        return self._binop(dst, w, dst, w_ne0, (ne0 * rows) // w_ne0, w_ne0, w_rows, 2, s)

    def _binop(self, a: int, b: int, dst: int, a0: int, a1: int, b0: int, b1: int, code: int, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(a, GO_DT_FP32, (a0, a1))
        op.tensors[1] = make_td(b, GO_DT_FP32, (b0, b1))
        op.tensors[2] = make_td(dst, GO_DT_FP32, (a0, a1))
        op.n_tensors = 3
        op.srf[0] = a0; op.srf[1] = a1; op.srf[2] = 1; op.srf[3] = 1
        op.srf[4] = b0; op.srf[5] = b1; op.srf[6] = 1; op.srf[7] = 1
        op.srf[8] = code
        op.grid[0] = a1; op.grid[1] = 1
        return self.dev.emit_tpc("go_binop_f32", op, dep)

    def _unary(self, src: int, dst: int, ne0: int, rows: int, code: int, dep: GoSig) -> GoSig:
        op = GoTpcOp()
        op.tensors[0] = make_td(src, GO_DT_FP32, (ne0, rows))
        op.tensors[1] = make_td(dst, GO_DT_FP32, (ne0, rows))
        op.n_tensors = 2; op.srf[0] = ne0; op.srf[1] = code
        op.grid[0] = rows; op.grid[1] = 1
        return self.dev.emit_tpc("go_unary_f32", op, dep)

    def _emit_hc_fwd(self, hc: _HCWeights, hs_va: int, T: int, has_inject: bool, dep: GoSig) -> GoSig:
        c = self.cfg
        H, H4 = c.hidden_size, c.hc_count * c.hidden_size
        B = self._bufs
        s = self._cast_bf16_f32(hs_va, B["Hs_f32"], H4, T, dep)
        # Per-stream RMSNorm over H=2048 (4*T rows) then multiply by norm_w1p[8192]
        s = self._rmsnorm_mul_f32(B["Hs_f32"], hc.norm_w1p_f32, B["Hn_f32"], H, c.hc_count * T, H4, 1, s)
        s = self._cast_f32_bf16(B["Hn_f32"], B["Hn_bf16"], H4, T, s)
        s = self._mme(T, c.hc_lowrank, H4, B["Hn_bf16"], hc.down_bf16, B["hc_down_f32"], GO_DT_FP32, s)
        s = self._unary(B["hc_down_f32"], B["hc_down_f32"], c.hc_lowrank, T, 1, s)  # SiLU(down * 0.25)
        s = self._cast_f32_bf16(B["hc_down_f32"], B["hc_down"], c.hc_lowrank, T, s)
        s = self._mme(T, H4, c.hc_lowrank, B["hc_down"], hc.up_bf16, B["hc_up"], GO_DT_BF16, s)
        op = GoTpcOp()
        op.tensors[0] = make_td(B["hc_up"], GO_DT_BF16, (H4, T))
        op.tensors[1] = make_td(B["Hn_bf16"], GO_DT_BF16, (H4, T))
        op.tensors[2] = make_td(B["x_bf16"], GO_DT_BF16, (H, T))
        op.tensors[3] = op.tensors[2]
        op.n_tensors = 4; op.srf[0] = H; op.srf[1] = c.hc_count; op.srf[2] = 0
        op.grid[0] = T; op.grid[1] = 1
        s = self.dev.emit_tpc("go_hybrid_ops", op, s)
        if has_inject:
            s = self._mme(T, c.hc_count, H4, B["Hn_bf16"], hc.inject_bf16, B["hc_ij"], GO_DT_BF16, s)
        return s

    def _emit_hc_inject(self, hs_va: int, y_bf16: int, T: int, dep: GoSig) -> GoSig:
        c = self.cfg
        H, H4 = c.hidden_size, c.hc_count * c.hidden_size
        B = self._bufs
        op = GoTpcOp()
        op.tensors[0] = make_td(hs_va, GO_DT_BF16, (H4, T))
        op.tensors[1] = make_td(y_bf16, GO_DT_BF16, (H, T))
        op.tensors[2] = make_td(B["hc_ij"], GO_DT_BF16, (c.hc_count, T))
        op.tensors[3] = make_td(hs_va, GO_DT_BF16, (H4, T))
        op.n_tensors = 4; op.srf[0] = H; op.srf[1] = c.hc_count; op.srf[2] = 1
        op.grid[0] = T; op.grid[1] = 1
        return self.dev.emit_tpc("go_hybrid_ops", op, dep)

    def _emit_linear_attn(self, lw: _HybridLayerWeights, li: int, T: int, dep: GoSig) -> GoSig:
        c = self.cfg
        H = c.hidden_size
        nk, nv, dk, dv = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
        qkv_dim = (2 * nk + nv) * dk
        B = self._bufs

        s = self._mme(T, qkv_dim, H, B["x_bf16"], lw.in_proj_qkv, B["qkv_f32"], GO_DT_FP32, dep)
        s = self._mme(T, nv * dv, H, B["x_bf16"], lw.in_proj_z, B["gdn_z"], GO_DT_BF16, s)
        s = self._mme(T, nv, H, B["x_bf16"], lw.in_proj_a, B["gdn_a"], GO_DT_FP32, s)
        s = self._mme(T, nv, H, B["x_bf16"], lw.in_proj_b, B["gdn_b"], GO_DT_FP32, s)

        # Causal Conv1D + SiLU with persistent state
        op = GoTpcOp()
        op.tensors[0] = make_td(B["qkv_f32"], GO_DT_FP32, (qkv_dim, T))
        op.tensors[1] = make_td(lw.conv1d_w_f32, GO_DT_FP32, (qkv_dim, c.linear_conv_kernel_dim))
        op.tensors[2] = op.tensors[1]  # dummy bias
        op.tensors[3] = make_td(self.conv_states[li], GO_DT_FP32, (qkv_dim, c.linear_conv_kernel_dim - 1))
        op.tensors[4] = make_td(B["qkv_conv"], GO_DT_FP32, (qkv_dim, T))
        op.tensors[5] = op.tensors[3]
        op.n_tensors = 6
        op.srf[0] = qkv_dim; op.srf[1] = T; op.srf[2] = c.linear_conv_kernel_dim; op.srf[3] = 0; op.srf[4] = 1
        op.grid[0] = (qkv_dim + 63) // 64; op.grid[1] = 1
        s = self.dev.emit_tpc("go_causal_conv1d_silu_f32", op, s)

        if T == 1:
            q_va = B["qkv_conv"]
            k_va = B["qkv_conv"] + (nk * dk) * 4
            v_va = B["qkv_conv"] + (2 * nk * dk) * 4
        else:
            # Slice [T, 8192] -> contiguous Q [T, 2048], K [T, 2048], V [T, 4096] via go_cpy_4d
            for dst_key, col_off, width in (("gdn_q", 0, nk * dk), ("gdn_k", nk * dk, nk * dk), ("gdn_v", 2 * nk * dk, nv * dv)):
                cp = GoTpcOp()
                cp.tensors[0] = make_td(B["qkv_conv"] + col_off * 4, GO_DT_FP32, (width, T), (1, qkv_dim, qkv_dim * T, 1, 1))
                cp.tensors[1] = make_td(B[dst_key], GO_DT_FP32, (width, T), (1, width, width * T, 1, 1))
                cp.n_tensors = 2
                cp.srf[0] = width; cp.srf[1] = T; cp.srf[2] = 1; cp.srf[3] = 1
                cp.srf[4] = 0; cp.srf[5] = 0; cp.srf[6] = 1
                cp.grid[0] = T; cp.grid[1] = 1
                s = self.dev.emit_tpc("go_cpy_4d", cp, s)
            q_va, k_va, v_va = B["gdn_q"], B["gdn_k"], B["gdn_v"]

        # VRF-resident 24-TPC Gated-DeltaNet Recurrence (with built-in L2 Q/K norm & 1/sqrt(d_k) scale!)
        gdn = GoTpcOp()
        gdn.tensors[0] = make_td(q_va, GO_DT_FP32, (dk, nk, T))
        gdn.tensors[1] = make_td(k_va, GO_DT_FP32, (dk, nk, T))
        gdn.tensors[2] = make_td(v_va, GO_DT_FP32, (dv, nv, T))
        gdn.tensors[3] = make_td(B["gdn_a"], GO_DT_FP32, (nv, T))
        gdn.tensors[4] = make_td(B["gdn_b"], GO_DT_FP32, (nv, T))
        gdn.tensors[5] = make_td(lw.gdn_params_f32, GO_DT_FP32, (nv, 2))
        gdn.tensors[6] = make_td(self.rec_states[li], GO_DT_FP32, (dk, dv, nv))
        gdn.tensors[7] = make_td(B["gdn_o_f32"], GO_DT_FP32, (1, dv, nv, T), (1, 1, dv, nv * dv, 1))
        gdn.n_tensors = 8
        gdn.srf[0] = dk; gdn.srf[1] = dv; gdn.srf[2] = nk; gdn.srf[3] = nv; gdn.srf[4] = T
        gdn.srf[5] = 1  # l2_norm=1
        gdn.srf[6] = f32_bits(1.0 / math.sqrt(float(dk)))
        gdn.srf[7] = f32_bits(1e-6)
        gdn.grid[0] = nv * dv; gdn.grid[1] = 1
        s = self.dev.emit_tpc("go_gated_deltanet_f32", gdn, s)

        # RMSNorm(o, norm_w, eps) * sigmoid(z) (output_gate_type="sigmoid") -> gdn_o_bf16
        nsg = GoTpcOp()
        nsg.tensors[0] = make_td(B["gdn_o_f32"], GO_DT_FP32, (dv, nv, T))
        nsg.tensors[1] = make_td(B["gdn_z"], GO_DT_BF16, (dv, nv, T))
        nsg.tensors[2] = make_td(lw.gdn_norm_w_bf16, GO_DT_BF16, (dv, 1))
        nsg.tensors[3] = make_td(B["gdn_o_bf16"], GO_DT_BF16, (dv, nv, T))
        nsg.n_tensors = 4
        nsg.srf[0] = dv; nsg.srf[1] = f32_bits(c.rms_norm_eps); nsg.srf[2] = 3 | (1 << 5)  # mode=3, in_dt=0, sigmoid gate
        nsg.grid[0] = nv; nsg.grid[1] = T
        s = self.dev.emit_tpc("go_hybrid_ops", nsg, s)

        return self._mme(T, H, nv * dv, B["gdn_o_bf16"], lw.out_proj, B["y_bf16"], GO_DT_BF16, s)

    def _emit_full_attn(
        self, lw: _HybridLayerWeights, kc_va: int, vc_va: int, T: int, pos0: int, dep: GoSig
    ) -> GoSig:
        c = self.cfg
        H, nq, nkv, D = c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim
        rot_dim = int(D * c.partial_rotary_factor)
        B = self._bufs

        s = self._mme(T, nq * D, H, B["x_bf16"], lw.q_only_w, B["fa_q_f32"], GO_DT_FP32, dep)
        s = self._mme(T, nq * D, H, B["x_bf16"], lw.q_gate_w, B["fa_gate_bf16"], GO_DT_BF16, s)
        s = self._mme(T, nkv * D, H, B["x_bf16"], lw.k_proj, B["fa_k_f32"], GO_DT_FP32, s)
        s = self._mme(T, nkv * D, H, B["x_bf16"], lw.v_proj, B["fa_v_f32"], GO_DT_FP32, s)

        # Q/K RMSNorm (w1p)
        s = self._rmsnorm_mul_f32(B["fa_q_f32"], lw.q_norm_w1p_f32, B["fa_q_f32"], D, nq * T, D, 1, s)
        s = self._rmsnorm_mul_f32(B["fa_k_f32"], lw.k_norm_w1p_f32, B["fa_k_f32"], D, nkv * T, D, 1, s)

        # 3D Interleaved MRoPE on Q & K
        mr = GoMrope3dCfg(
            seq_len=T, n_heads=nq, head_dim=D, rot_dim=rot_dim,
            rope_theta=c.rope_theta, section=(c.mrope_section[0], c.mrope_section[1], c.mrope_section[2]),
            interleaved=1 if c.mrope_interleaved else 0,
            dt=GO_DT_FP32, x_va=B["fa_q_f32"], pos3d_va=B["pos3d"], y_va=B["fa_q_f32"],
        )
        s = self.dev.emit_mrope_3d(mr, s)
        mr.n_heads = nkv; mr.x_va = B["fa_k_f32"]; mr.y_va = B["fa_k_f32"]
        s = self.dev.emit_mrope_3d(mr, s)

        # Scatter FP32 K, V into paged KV pool [D, max_seq_len, n_kv, 1] (BF16 or FP8_143!)
        sc_op = GoTpcOp()
        sc_op.tensors[0] = make_td(B["fa_k_f32"], GO_DT_FP32, (D, nkv, T))
        sc_op.tensors[1] = make_td(B["fa_v_f32"], GO_DT_FP32, (D, nkv, T))
        sc_op.tensors[2] = make_td(B["pos1d"], GO_DT_INT32, (T, 1))
        kv_go_dt = GO_DT_UINT8 if self.kv_dt == 4 else GO_DT_BF16
        sc_op.tensors[3] = make_td(kc_va, kv_go_dt, (D, self.max_seq_len, nkv, 1))
        sc_op.tensors[4] = make_td(vc_va, kv_go_dt, (D, self.max_seq_len, nkv, 1))
        sc_op.n_tensors = 5
        bshift = int(round(math.log2(self.max_seq_len)))
        inv_sc = 1.0 / self.kv_scale if self.kv_dt == 4 else 1.0
        sc_op.srf[0] = D; sc_op.srf[1] = nkv; sc_op.srf[2] = T
        sc_op.srf[3] = self.max_seq_len; sc_op.srf[4] = bshift
        sc_op.srf[5] = self.kv_dt
        sc_op.srf[6] = f32_bits(inv_sc); sc_op.srf[7] = f32_bits(inv_sc)
        sc_op.grid[0] = nkv * T; sc_op.grid[1] = 1
        s = self.dev.emit_tpc("go_paged_kv_scatter", sc_op, s)

        kv_len = pos0 + T
        # MME-Tiled SRAM FlashAttention-2 (is_paged=1 with block_size=max_seq_len matches scatter head stride!)
        self.dev.scratch_reset()
        fa = GoFa2PrefillCfg(
            q_len=T, kv_len=kv_len, start_pos=pos0,
            n_q_heads=nq, n_kv_heads=nkv, head_dim=D,
            scale=1.0 / math.sqrt(float(D)), causal=True, is_paged=True,
            block_size=self.max_seq_len, block_shift=bshift,
            num_blocks=1, max_blocks_per_seq=1, req_idx=0,
            q_va=B["fa_q_f32"], k_va=kc_va, v_va=vc_va,
            block_table_va=B["block_table"], o_va=B["fa_o_f32"],
            q_head_major=0, o_head_major=0,
            kv_dt=self.kv_dt, k_scale=self.kv_scale, v_scale=self.kv_scale,
        )
        s = self.dev.emit_fa2_prefill(fa, s)
        s = self._cast_f32_bf16(B["fa_o_f32"], B["fa_o_bf16"], nq * D, T, s)

        # Full-attention sigmoid output gate: o = attn_o * sigmoid(gate)
        ag = GoTpcOp()
        ag.tensors[0] = make_td(B["fa_o_bf16"], GO_DT_BF16, (nq * D, T))
        ag.tensors[1] = make_td(B["fa_gate_bf16"], GO_DT_BF16, (nq * D, T))
        ag.tensors[2] = make_td(B["fa_o_bf16"], GO_DT_BF16, (nq * D, T))
        ag.tensors[3] = ag.tensors[2]
        ag.n_tensors = 4; ag.srf[0] = nq * D; ag.srf[1] = 0; ag.srf[2] = 4
        ag.grid[0] = T; ag.grid[1] = 1
        s = self.dev.emit_tpc("go_hybrid_ops", ag, s)

        return self._mme(T, H, nq * D, B["fa_o_bf16"], lw.o_proj, B["y_bf16"], GO_DT_BF16, s)

    def _emit_moe_and_shared(self, lw: _HybridLayerWeights, T: int, dep: GoSig) -> GoSig:
        c = self.cfg
        H, E, K, MI, SI = c.hidden_size, c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size
        kb_gu, nb_gu = (H + 127) // 128, (MI + 127) // 128
        kb_dn, nb_dn = (MI + 127) // 128, (H + 127) // 128
        B = self._bufs

        # 1. Router logits [T, 256] -> top-8 softmax renorm
        s = self._mme(T, E, H, B["x_bf16"], lw.router_gate, B["router_f32"], GO_DT_FP32, dep)
        rt = GoTpcOp()
        rt.tensors[0] = make_td(B["router_f32"], GO_DT_FP32, (E, T))
        rt.tensors[1] = make_td(B["topk_ids"], GO_DT_INT32, (K, T))
        rt.tensors[2] = make_td(B["topk_w"], GO_DT_FP32, (K, T))
        rt.n_tensors = 3; rt.srf[0] = E; rt.srf[1] = K; rt.srf[2] = 1
        rt.grid[0] = T; rt.grid[1] = 1
        s = self.dev.emit_tpc("go_moe_topk_softmax", rt, s)

        # 2. Native 128x128 Block-Scaled FP8 Routed Experts (zero dequant in HBM!)
        s = self._cast_bf16_f32(B["x_bf16"], B["x_f32"], H, T, s)

        def emit_routed(x_va: int, w_va: int, sc_va: int, y_va: int, kin: int, nout: int, x_per_slot: int, kb: int, nb: int, d: GoSig) -> GoSig:
            op = GoTpcOp()
            op.tensors[0] = make_td(x_va, GO_DT_FP32, (kin, K, T) if x_per_slot else (kin, T))
            op.tensors[1] = make_td(w_va, GO_DT_UINT8, (kin, nout, E))
            op.tensors[2] = make_td(sc_va, GO_DT_FP32, (kb, nb, E))
            op.tensors[3] = make_td(B["topk_ids"], GO_DT_INT32, (K, T))
            op.tensors[4] = make_td(y_va, GO_DT_FP32, (nout, K, T))
            op.n_tensors = 5
            op.srf[0] = kin; op.srf[1] = nout; op.srf[2] = K; op.srf[3] = x_per_slot
            op.grid[0] = (nout + 63) // 64; op.grid[1] = T * K
            return self.dev.emit_tpc("go_moe_routed_gemv_fp8_blk", op, d)

        s = emit_routed(B["x_f32"], lw.exp_gate_fp8, lw.exp_gate_sc, B["moe_g_f32"], H, MI, 0, kb_gu, nb_gu, s)
        s = emit_routed(B["x_f32"], lw.exp_up_fp8, lw.exp_up_sc, B["moe_u_f32"], H, MI, 0, kb_gu, nb_gu, s)
        s = self._unary(B["moe_g_f32"], B["moe_g_f32"], MI, K * T, 1, s)  # SiLU
        s = self._binop(B["moe_g_f32"], B["moe_u_f32"], B["moe_g_f32"], MI, K * T, MI, K * T, 2, s)
        s = emit_routed(B["moe_g_f32"], lw.exp_down_fp8, lw.exp_down_sc, B["moe_d_f32"], MI, H, 1, kb_dn, nb_dn, s)

        # 3. Shared Expert: sigmoid(shared_expert_gate(x)) * shared_mlp(x) -> B["y_f32"]
        s = self._mme(T, SI, H, B["x_bf16"], lw.sh_gate_proj, B["sh_g_f32"], GO_DT_FP32, s)
        s = self._mme(T, SI, H, B["x_bf16"], lw.sh_up_proj, B["sh_u_f32"], GO_DT_FP32, s)
        s = self._unary(B["sh_g_f32"], B["sh_g_f32"], SI, T, 1, s)
        s = self._binop(B["sh_g_f32"], B["sh_u_f32"], B["sh_g_f32"], SI, T, SI, T, 2, s)
        s = self._cast_f32_bf16(B["sh_g_f32"], B["sh_act_bf16"], SI, T, s)
        s = self._mme(T, H, SI, B["sh_act_bf16"], lw.sh_down_proj, B["sh_out_f32"], GO_DT_FP32, s)
        s = self._mme(T, 1, H, B["x_bf16"], lw.sh_expert_gate, B["sh_gate_f32"], GO_DT_FP32, s)
        s = self._unary(B["sh_gate_f32"], B["sh_gate_f32"], 1, T, 4, s)  # sigmoid
        s = self._binop(B["sh_out_f32"], B["sh_gate_f32"], B["y_f32"], H, T, 1, T, 2, s)

        # 4. Combine routed experts onto shared expert output in y_f32, cast -> y_bf16
        cb = GoTpcOp()
        cb.tensors[0] = make_td(B["moe_d_f32"], GO_DT_FP32, (H, K, T))
        cb.tensors[1] = make_td(B["topk_ids"], GO_DT_INT32, (K, T))
        cb.tensors[2] = make_td(B["topk_w"], GO_DT_FP32, (K, T))
        cb.tensors[3] = make_td(B["y_f32"], GO_DT_FP32, (H, T))
        cb.n_tensors = 4; cb.srf[0] = H; cb.srf[1] = K; cb.srf[2] = 1
        cb.grid[0] = T; cb.grid[1] = 1
        s = self.dev.emit_tpc("go_moe_combine_f32", cb, s)
        return self._cast_f32_bf16(B["y_f32"], B["y_bf16"], H, T, s)

    def forward_tokens(
        self,
        token_ids: Sequence[int],
        pos3d: Optional[np.ndarray] = None,
        return_logits: bool = True,
        slot: int = 0,
    ) -> Tuple[np.ndarray, float]:
        """Run prefill (T > 1) or decode (T == 1) through all loaded layers and return last-token logits [vocab]."""
        T = len(token_ids)
        assert T >= 1
        if self._use_compiled:
            assert self.compiled is not None, "Call load_weights() first"
            eos_pad = 248044
            if self.cur_pos == 0:
                nxt = self.compiled.prefill_ids(token_ids, slot=slot)
                us = self.compiled.last_prefill_us
                self._last_compiled_tok = nxt
                self.cur_pos = T
                self.prev_tokens = [int(x) for x in token_ids[-8:]]
            else:
                assert T == 1, "CompiledHybridLLM decode expects 1 token per step after prefill"
                prev0 = self.prev_tokens[-2] if len(self.prev_tokens) >= 2 else eos_pad
                prev1 = self.prev_tokens[-1] if len(self.prev_tokens) >= 1 else eos_pad
                nxt_list, us = self.compiled.step_decode(
                    [int(token_ids[0])], [(prev0, prev1)], [self.cur_pos], [slot]
                )
                self._last_compiled_tok = nxt_list[0]
                self.cur_pos += 1
                self.prev_tokens.append(int(token_ids[0]))
                if len(self.prev_tokens) > 8:
                    self.prev_tokens = self.prev_tokens[-8:]
            if return_logits:
                return self.compiled.get_last_logits_f32(1)[0], us
            # Zero-D2H fast path: synthesize 1-hot logits for greedy argmax
            fake = np.full(self.cfg.vocab_size, -1e9, dtype=np.float32)
            fake[self._last_compiled_tok] = 1.0
            return fake, us

        if T > self._max_t:
            self._alloc_workbufs(max_t=T)
        c = self.cfg
        H, H4 = c.hidden_size, c.hc_count * c.hidden_size
        B = self._bufs
        pos0 = self.cur_pos

        # Embed tokens on CPU and repeat 4x into hyper-connection stream Hs [T, 4*H]
        idx = torch.tensor(list(token_ids), dtype=torch.long)
        emb = self.embed_cpu[idx]  # [T, H] bf16
        return self._forward_embeds_fallback(emb, token_ids, pos3d=pos3d)

    def forward_embeds(
        self,
        embeds_bf16: torch.Tensor | np.ndarray,
        ple_tokens: Sequence[int],
        pos3d: Optional[np.ndarray] = None,
        return_logits: bool = True,
        slot: int = 0,
    ) -> Tuple[np.ndarray, float]:
        """Run prefill directly from pre-merged multimodal `[T, 2048]` BF16 embeddings (text + vision)."""
        T = len(ple_tokens)
        assert T >= 1
        if self._use_compiled:
            assert self.compiled is not None, "Call load_weights() first"
            if isinstance(embeds_bf16, torch.Tensor):
                arr_u16 = embeds_bf16.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()
            else:
                arr_u16 = np.ascontiguousarray(embeds_bf16, dtype=np.uint16)
            nxt, _, us = self.compiled.prefill_embeds(arr_u16, ple_tokens, slot=slot, spec_k=0)
            self._last_compiled_tok = nxt
            self.cur_pos = T
            self.prev_tokens = [int(x) for x in ple_tokens[-8:]]
            if return_logits:
                return self.compiled.get_last_logits_f32(1)[0], us
            fake = np.full(self.cfg.vocab_size, -1e9, dtype=np.float32)
            fake[nxt] = 1.0
            return fake, us

        if isinstance(embeds_bf16, np.ndarray):
            emb = torch.from_numpy(np.ascontiguousarray(embeds_bf16, dtype=np.uint16)).view(torch.bfloat16)
        else:
            emb = embeds_bf16.to(torch.bfloat16).contiguous()
        return self._forward_embeds_fallback(emb, ple_tokens, pos3d=pos3d)

    def _forward_embeds_fallback(
        self,
        emb: torch.Tensor,
        token_ids: Sequence[int],
        pos3d: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        T = int(emb.shape[0])
        if T > self._max_t:
            self._alloc_workbufs(max_t=T)
        c = self.cfg
        H, H4 = c.hidden_size, c.hc_count * c.hidden_size
        B = self._bufs
        pos0 = self.cur_pos

        hs0 = emb.repeat(1, c.hc_count).contiguous().view(torch.uint16).numpy()
        self.dev.h2d(B["Hs"], hs0)

        p1 = np.arange(pos0, pos0 + T, dtype=np.int32)
        p3 = pos3d.astype(np.int32) if pos3d is not None else np.stack([p1, p1, p1], axis=0)
        self.dev.h2d(B["pos1d"], np.ascontiguousarray(p1))
        self.dev.h2d(B["pos3d"], np.ascontiguousarray(p3))
        self.dev.h2d(B["block_table"], np.zeros(1, dtype=np.int32))

        # Persistent single-CS .gplan decode caching for fallback path when graph fits in 1 CS (no PLE flush)
        can_plan = (T == 1) and (not self.ple_loaded) and (len(self.layers) <= 8)
        if can_plan and (pos0 in self._decode_plans):
            plan = self._decode_plans[pos0]
            total_us = self.dev.exec_plan(plan)
            if self.mtp.loaded:
                self.dev.lib.go_memcpy_d2d(self.dev.handle, self.last_hs_va, B["Hs"], H4 * 2)
            logits = np.empty(c.vocab_size, dtype=np.float32)
            self.dev.d2h(B["logits_f32"], logits)
            self.cur_pos += 1
            self.prev_tokens.extend(int(x) for x in token_ids)
            if len(self.prev_tokens) > 8:
                self.prev_tokens = self.prev_tokens[-8:]
            return logits, total_us

        total_us = 0.0
        self.dev.graph_reset()
        sig = GoSig(0, 0)

        flushed = False
        for li, lw in enumerate(self.layers):
            if li == 1 and self.ple_loaded:
                sig, fl_us = self.dev.maybe_flush(sig, force=1)
                total_us += fl_us
                flushed = True
                self._apply_layer1_ple(token_ids, B["Hs"])
            sig = self._emit_hc_fwd(lw.hc_attn, B["Hs"], T, True, sig)
            if lw.layer_type == "linear_attention":
                sig = self._emit_linear_attn(lw, li, T, sig)
            else:
                sig = self._emit_full_attn(lw, self.k_caches[li], self.v_caches[li], T, pos0, sig)
            sig = self._emit_hc_inject(B["Hs"], B["y_bf16"], T, sig)

            sig = self._emit_hc_fwd(lw.hc_mlp, B["Hs"], T, True, sig)
            sig = self._emit_moe_and_shared(lw, T, sig)
            sig = self._emit_hc_inject(B["Hs"], B["y_bf16"], T, sig)

            sig, fl_us = self.dev.maybe_flush(sig)
            if fl_us > 0.0:
                flushed = True
            total_us += fl_us

        last_hs_src = B["Hs"] + (T - 1) * H4 * 2
        sig = self._emit_hc_fwd(self.final_hc, last_hs_src, 1, False, sig)
        sig = self._mme(1, c.vocab_size, H, B["x_bf16"], self.lm_head_va, B["logits_f32"], GO_DT_FP32, sig)
        if can_plan and not flushed and len(self._decode_plans) < 64:
            plan = self.dev.compile_plan(sig)
            self._decode_plans[pos0] = plan
            total_us += self.dev.exec_plan(plan)
        else:
            total_us += self.dev.run_once(sig)

        if self.mtp.loaded:
            self.dev.lib.go_memcpy_d2d(self.dev.handle, self.last_hs_va, last_hs_src, H4 * 2)

        logits = np.empty(c.vocab_size, dtype=np.float32)
        self.dev.d2h(B["logits_f32"], logits)
        self.cur_pos += T
        self.prev_tokens.extend(int(x) for x in token_ids)
        if len(self.prev_tokens) > 8:
            self.prev_tokens = self.prev_tokens[-8:]
        return logits, total_us

    def draft_mtp_token(self, next_token_id: int) -> Tuple[int, np.ndarray, float]:
        """Execute checkpoint-native `mtp.layers.0` + `lm_head` on Gaudi2 to draft the next speculative token."""
        assert self.mtp.loaded, "MTP weights not loaded (pass load_mtp=True)"
        c = self.cfg
        H, H4 = c.hidden_size, c.hc_count * c.hidden_size
        B = self._bufs

        emb = self.embed_cpu[int(next_token_id)].unsqueeze(0).contiguous().view(torch.uint16).numpy()
        self.dev.h2d(B["x_bf16"], emb)
        pos0 = self.mtp_pos
        p1 = np.array([pos0], dtype=np.int32)
        p3 = np.array([[pos0], [pos0], [pos0]], dtype=np.int32)
        self.dev.h2d(B["pos1d"], p1)
        self.dev.h2d(B["pos3d"], p3)
        self.dev.h2d(B["block_table"], np.zeros(1, dtype=np.int32))

        self.dev.graph_reset()
        # 1. pre_fc_norm_embedding -> fc_embedding -> mtp_e_bf16
        s = self._cast_bf16_f32(B["x_bf16"], B["mtp_e_f32"], H, 1, GoSig(0, 0))
        s = self._rmsnorm_mul_f32(B["mtp_e_f32"], self.mtp.pre_emb_w1p_f32, B["mtp_e_f32"], H, 1, H, 1, s)
        s = self._cast_f32_bf16(B["mtp_e_f32"], B["mtp_e_bf16"], H, 1, s)
        s = self._mme(1, H, H, B["mtp_e_bf16"], self.mtp.fc_emb, B["mtp_e_f32"], GO_DT_FP32, s)
        # 2. pre_fc_norm_hidden (per-stream H) -> fc_hidden per stream [4, H] -> + repeat_4(e) -> mtp_hm
        s = self._cast_bf16_f32(self.last_hs_va, B["Hs_f32"], H4, 1, s)
        s = self._rmsnorm_mul_f32(B["Hs_f32"], self.mtp.pre_hid_w1p_f32, B["Hn_f32"], H, c.hc_count, H4, 1, s)
        s = self._cast_f32_bf16(B["Hn_f32"], B["Hn_bf16"], H4, 1, s)
        s = self._mme(c.hc_count, H, H, B["Hn_bf16"], self.mtp.fc_hid, B["Hs_f32"], GO_DT_FP32, s)
        s = self._binop(B["Hs_f32"], B["mtp_e_f32"], B["Hs_f32"], H, c.hc_count, H, 1, 0, s)
        s = self._cast_f32_bf16(B["Hs_f32"], B["mtp_hm"], H4, 1, s)
        # 3. mtp.layers.0 (Full Attention + Native Block-FP8 MoE + Shared Expert)
        lw = self.mtp.layer
        s = self._emit_hc_fwd(lw.hc_attn, B["mtp_hm"], 1, True, s)
        s = self._emit_full_attn(lw, self.mtp_k_cache, self.mtp_v_cache, 1, pos0, s)
        s = self._emit_hc_inject(B["mtp_hm"], B["y_bf16"], 1, s)
        s = self._emit_hc_fwd(lw.hc_mlp, B["mtp_hm"], 1, True, s)
        s = self._emit_moe_and_shared(lw, 1, s)
        s = self._emit_hc_inject(B["mtp_hm"], B["y_bf16"], 1, s)
        # 4. mtp.hyper_connection_mixer + shared lm_head
        s = self._emit_hc_fwd(self.mtp.final_hc, B["mtp_hm"], 1, False, s)
        s = self._mme(1, c.vocab_size, H, B["x_bf16"], self.lm_head_va, B["logits_f32"], GO_DT_FP32, s)
        us = self.dev.run_once(s)

        logits = np.empty(c.vocab_size, dtype=np.float32)
        self.dev.d2h(B["logits_f32"], logits)
        self.mtp_pos += 1
        return int(np.argmax(logits)), logits, us

    def close(self) -> None:
        if self.compiled is not None:
            self.compiled.close()
            self.compiled = None
        for p in self._decode_plans.values():
            if self.dev is not None:
                self.dev.destroy_plan(p)
        self._decode_plans.clear()
        if self.dev is not None:
            self.dev.close()
            self.dev = None
