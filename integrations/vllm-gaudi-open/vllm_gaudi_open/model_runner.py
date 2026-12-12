# SPDX-License-Identifier: Apache-2.0
"""vLLM V1 ModelRunner with True PagedAttention, APC, and persistent .gplan decode caching."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, LogprobsLists, ModelRunnerOutput

from .engine import GaudiOpenTransformerEngine, PagedBatchReqSpec
from .hybrid_engine import HybridMoEEngine, is_hybrid_model_dir
from .multimodal import build_mrope_positions_3d, merge_vision_embeddings
from .runtime import GaudiOpenDevice

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

logger = init_logger(__name__)


@dataclass
class _ReqState:
    req_id: str
    all_token_ids: List[int]
    num_prompt_tokens: int
    num_computed_tokens: int
    block_ids: List[int]
    sampling_params: Optional["SamplingParams"]
    rng: Optional[np.random.Generator] = None
    output_token_counts: Dict[int, int] = field(default_factory=dict)
    last_hidden: Optional[np.ndarray] = None
    mm_pixel_values: Optional[torch.Tensor] = None
    mm_image_grids: List[Tuple[int, int, int]] = field(default_factory=list)
    mm_video_pixels: Optional[torch.Tensor] = None
    mm_video_grids: List[Tuple[int, int, int]] = field(default_factory=list)
    hybrid_slot: int = 0


class _DummyGaudiModule(nn.Module):
    def __init__(self, engine: GaudiOpenTransformerEngine):
        super().__init__()
        self.engine = engine

    def extra_repr(self) -> str:
        c = self.engine.cfg
        return (
            f"backend=libgaudi_open.so, model_type={c.model_type}, "
            f"layers={c.num_hidden_layers}, hidden={c.hidden_size}, "
            f"heads={c.num_attention_heads}/{c.num_key_value_heads}, "
            f"quant={'fp8_143' if self.engine.use_fp8 else 'bf16'}, "
            f"moe={self.engine.is_moe}"
        )


class GaudiOpenModelRunner:
    """Executes vLLM V1 paged batches on Gaudi2 via standalone libgaudi_open.so."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        dev: Optional[GaudiOpenDevice],
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_comm: int = 0,
    ):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.scheduler_config = vllm_config.scheduler_config
        self.dev = dev
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)

        spec_cfg = getattr(vllm_config, "speculative_config", None)
        env_k = int(os.environ.get("GAUDI_OPEN_MTP_K", "0") or "0")
        cfg_k = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0) if spec_cfg is not None else 0
        self.mtp_k: int = max(0, min(4, env_k or cfg_k))

        self.is_hybrid = is_hybrid_model_dir(self.model_config.model)
        if self.is_hybrid:
            kv_dt = os.environ.get("GAUDI_OPEN_KV_CACHE_DTYPE", "bf16")
            load_vis_env = os.environ.get("GAUDI_OPEN_LOAD_VISION", "1").strip().lower()
            self.hybrid_engine = HybridMoEEngine(
                self.model_config.model,
                device_idx=0,
                max_seq_len=max(256, int(self.model_config.max_model_len or 4096)),
                max_num_seqs=max(1, int(self.scheduler_config.max_num_seqs or 32)),
                load_vision=(load_vis_env not in ("0", "false", "no")),
                load_mtp=(self.mtp_k > 0),
                spec_k=min(self.mtp_k, 3),
                kv_cache_dtype=kv_dt,
            )
            self.engine = None
            self.model = nn.Module()
            self._free_hybrid_slots: List[int] = list(range(self.hybrid_engine.max_num_seqs))
        else:
            self.hybrid_engine = None
            assert dev is not None
            self.engine = GaudiOpenTransformerEngine(
                dev,
                self.model_config.model,
                tp_rank=tp_rank,
                tp_size=tp_size,
                tp_comm=tp_comm,
            )
            self.model = _DummyGaudiModule(self.engine)
            self._free_hybrid_slots = []

        self.mtp_total_drafted: int = 0
        self.mtp_total_accepted: int = 0

        self._reqs: Dict[str, _ReqState] = {}
        self._pending_req_ids: List[str] = []
        self._pending_logits: Optional[np.ndarray] = None
        self._pending_sample_mask: List[bool] = []
        self._default_rng = np.random.default_rng(self.model_config.seed or 0)

    def load_model(self) -> None:
        if self.is_hybrid and self.hybrid_engine is not None:
            self.hybrid_engine.load_weights()
            return
        self.engine.load_weights()
        logger.info(
            "GaudiOpenModelRunner loaded %.2f GB weights (%s, quant=%s, moe=%s) into Gaudi2 HBM in %.2fs.",
            self.engine.weights_bytes / 1e9,
            self.engine.cfg.model_type,
            "fp8_143" if self.engine.use_fp8 else "bf16",
            self.engine.is_moe,
            self.engine.load_sec,
        )

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        block_size = int(self.cache_config.block_size)
        if self.is_hybrid and self.hybrid_engine is not None:
            hc = self.hybrid_engine.cfg
            full_layers = [
                i for i, lt in enumerate(hc.layer_types) if lt != "linear_attention"
            ] or [0]
            return {
                f"model.layers.{i}": FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=hc.num_key_value_heads,
                    head_size=hc.head_dim,
                    dtype=torch.bfloat16,
                )
                for i in full_layers
            }
        c = self.engine.cfg
        return {
            f"model.layers.{i}": FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=self.engine.local_num_kv_heads,
                head_size=c.head_dim,
                dtype=torch.bfloat16,
            )
            for i in range(c.num_hidden_layers)
        }

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        if self.is_hybrid and self.hybrid_engine is not None:
            logger.info(
                "GaudiOpenModelRunner hybrid engine KV/GDN/PLE caches ready (max_seqs=%d, max_len=%d, vision=%s).",
                self.hybrid_engine.max_num_seqs,
                self.hybrid_engine.max_seq_len,
                self.hybrid_engine.vision_encoder is not None,
            )
            return
        block_size = int(self.cache_config.block_size)
        num_blocks = int(kv_cache_config.num_blocks)
        max_num_seqs = int(self.scheduler_config.max_num_seqs)
        max_model_len = int(self.model_config.max_model_len)
        max_batch_tokens = max(
            int(self.scheduler_config.max_num_batched_tokens),
            max_num_seqs,
            2048,
        )
        self.engine.allocate_paged_buffers(
            num_blocks=num_blocks,
            block_size=block_size,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            max_batch_tokens=max_batch_tokens,
        )
        logger.info(
            "GaudiOpenModelRunner allocated Paged BF16 KV pool: %.2f GiB (%d blocks x %d toks = %d toks, APC=%s, gplan_cache=%s).",
            self.engine.kv_cache_bytes / (1 << 30),
            num_blocks,
            block_size,
            num_blocks * block_size,
            self.cache_config.enable_prefix_caching,
            self.engine.use_gplan_cache,
        )

    def update_max_model_len(self, max_model_len: int) -> None:
        self.model_config.max_model_len = max_model_len

    # ------------------------------------------------------------------
    # Request state & real vLLM block table synchronization
    # ------------------------------------------------------------------
    def _extract_mm_from_req(self, new_req) -> Tuple[Optional[torch.Tensor], List[Tuple[int, int, int]], Optional[torch.Tensor], List[Tuple[int, int, int]]]:
        """Extract image/video `(pixel_values, grid_thw)` from vLLM V1 `mm_features` or `multi_modal_kwargs`."""
        img_pvs: List[torch.Tensor] = []
        img_grids: List[Tuple[int, int, int]] = []
        vid_pvs: List[torch.Tensor] = []
        vid_grids: List[Tuple[int, int, int]] = []

        mm_feats = getattr(new_req, "mm_features", None) or []
        for feat in mm_feats:
            data = getattr(feat, "data", None)
            if not data:
                continue
            mod = str(getattr(feat, "modality", "image")).lower()
            if isinstance(data, dict):
                pv = data.get("pixel_values")
                if pv is None:
                    pv = data.get("pixel_values_videos")
                gr = data.get("image_grid_thw")
                if gr is None:
                    gr = data.get("video_grid_thw")
            else:
                pv = getattr(data, "pixel_values", None)
                if pv is None:
                    pv = getattr(data, "pixel_values_videos", None)
                gr = getattr(data, "image_grid_thw", None)
                if gr is None:
                    gr = getattr(data, "video_grid_thw", None)
            # Unwrap vLLM MultiModalFieldElem if needed
            if hasattr(pv, "data"):
                pv = pv.data
            if hasattr(gr, "data"):
                gr = gr.data
            if pv is not None:
                pv_t = pv if isinstance(pv, torch.Tensor) else torch.as_tensor(pv)
                if pv_t.dim() == 3:
                    pv_t = pv_t.reshape(-1, pv_t.shape[-1])
                if mod == "video":
                    vid_pvs.append(pv_t.float())
                else:
                    img_pvs.append(pv_t.float())
            if gr is not None:
                gr_t = gr if isinstance(gr, torch.Tensor) else torch.as_tensor(gr)
                gr_t = gr_t.reshape(-1, 3)
                for row in gr_t.tolist():
                    tup = (int(row[0]), int(row[1]), int(row[2]))
                    if mod == "video":
                        vid_grids.append(tup)
                    else:
                        img_grids.append(tup)

        mm_kw = getattr(new_req, "multi_modal_kwargs", None) or {}
        if isinstance(mm_kw, dict) and not img_pvs and not vid_pvs:
            if "pixel_values" in mm_kw and mm_kw["pixel_values"] is not None:
                pv = torch.as_tensor(mm_kw["pixel_values"]).float()
                img_pvs.append(pv.reshape(-1, pv.shape[-1]))
            if "image_grid_thw" in mm_kw and mm_kw["image_grid_thw"] is not None:
                for row in torch.as_tensor(mm_kw["image_grid_thw"]).reshape(-1, 3).tolist():
                    img_grids.append((int(row[0]), int(row[1]), int(row[2])))
            if "pixel_values_videos" in mm_kw and mm_kw["pixel_values_videos"] is not None:
                pv = torch.as_tensor(mm_kw["pixel_values_videos"]).float()
                vid_pvs.append(pv.reshape(-1, pv.shape[-1]))
            if "video_grid_thw" in mm_kw and mm_kw["video_grid_thw"] is not None:
                for row in torch.as_tensor(mm_kw["video_grid_thw"]).reshape(-1, 3).tolist():
                    vid_grids.append((int(row[0]), int(row[1]), int(row[2])))

        img_pv = torch.cat(img_pvs, dim=0) if img_pvs else None
        vid_pv = torch.cat(vid_pvs, dim=0) if vid_pvs else None
        return img_pv, img_grids, vid_pv, vid_grids

    def _update_states(self, scheduler_output: "SchedulerOutput") -> None:
        for req_id in scheduler_output.finished_req_ids:
            old = self._reqs.pop(req_id, None)
            if old is not None and self.is_hybrid:
                self._free_hybrid_slots.append(old.hybrid_slot)

        for new_req in scheduler_output.scheduled_new_reqs:
            prompt_ids = list(new_req.prompt_token_ids or [])
            sp = new_req.sampling_params
            rng = (
                np.random.default_rng(sp.seed)
                if (sp is not None and sp.seed is not None)
                else None
            )
            blk_ids = list(new_req.block_ids[0]) if (new_req.block_ids and new_req.block_ids[0]) else []
            img_pv, img_grids, vid_pv, vid_grids = self._extract_mm_from_req(new_req)
            h_slot = self._free_hybrid_slots.pop(0) if (self.is_hybrid and self._free_hybrid_slots) else 0
            self._reqs[new_req.req_id] = _ReqState(
                req_id=new_req.req_id,
                all_token_ids=prompt_ids,
                num_prompt_tokens=len(prompt_ids),
                num_computed_tokens=int(new_req.num_computed_tokens),
                block_ids=blk_ids,
                sampling_params=sp,
                rng=rng,
                mm_pixel_values=img_pv,
                mm_image_grids=img_grids,
                mm_video_pixels=vid_pv,
                mm_video_grids=vid_grids,
                hybrid_slot=h_slot,
            )

        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            st = self._reqs.get(req_id)
            if st is None:
                continue
            if req_id in cached.all_token_ids:
                st.all_token_ids = list(cached.all_token_ids[req_id])
            if i < len(cached.new_token_ids) and cached.new_token_ids[i]:
                expected_len = int(cached.num_computed_tokens[i]) + len(cached.new_token_ids[i])
                if len(st.all_token_ids) < expected_len:
                    st.all_token_ids.extend(int(t) for t in cached.new_token_ids[i])
            st.num_computed_tokens = int(cached.num_computed_tokens[i])

            # Synchronize physical KV block IDs (replace on resumed_req_ids, append otherwise)
            if i < len(cached.new_block_ids):
                nb = cached.new_block_ids[i]
                if nb is not None and len(nb) > 0:
                    if req_id in cached.resumed_req_ids:
                        st.block_ids = list(nb[0])
                    else:
                        st.block_ids.extend(int(b) for b in nb[0])

    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> Optional[ModelRunnerOutput]:
        self._update_states(scheduler_output)

        if scheduler_output.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT

        ordered_req_ids: List[str] = []
        seen = set()
        for new_req in scheduler_output.scheduled_new_reqs:
            if scheduler_output.num_scheduled_tokens.get(new_req.req_id, 0) > 0:
                ordered_req_ids.append(new_req.req_id)
                seen.add(new_req.req_id)
        for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
            if req_id not in seen and scheduler_output.num_scheduled_tokens.get(req_id, 0) > 0:
                ordered_req_ids.append(req_id)
                seen.add(req_id)

        if not ordered_req_ids:
            return EMPTY_MODEL_RUNNER_OUTPUT

        # v0.7 Hybrid + Multimodal VLM execution path (Qwen4-35B-A3B-FP8 compiled .gplan + Qwen4VisionEncoder)
        if self.is_hybrid and self.hybrid_engine is not None:
            return self._execute_hybrid_batch(ordered_req_ids, scheduler_output)

        # v0.2 MTP k-token lossless speculative decode path (pure decode batch with compiled .gplan verifier!)
        if (
            self.mtp_k > 0
            and not scheduler_output.has_structured_output_requests
            and all(int(scheduler_output.num_scheduled_tokens[rid]) == 1 for rid in ordered_req_ids)
            and all(self._reqs[rid].num_computed_tokens >= self._reqs[rid].num_prompt_tokens for rid in ordered_req_ids)
        ):
            out = self._execute_mtp_decode_batch(ordered_req_ids)
            if out is not None:
                return out

        batch_specs: List[PagedBatchReqSpec] = []
        sample_mask: List[bool] = []
        for req_id in ordered_req_ids:
            st = self._reqs[req_id]
            n_sched = int(scheduler_output.num_scheduled_tokens[req_id])
            start_pos = st.num_computed_tokens
            toks = st.all_token_ids[start_pos : start_pos + n_sched]
            if len(toks) != n_sched:
                raise RuntimeError(
                    f"Token length mismatch for req {req_id}: need {n_sched} at pos {start_pos}, have {len(st.all_token_ids)}"
                )
            batch_specs.append(
                PagedBatchReqSpec(
                    token_ids=toks,
                    start_pos=start_pos,
                    block_ids=st.block_ids,
                )
            )
            st.num_computed_tokens += n_sched
            sample_mask.append(st.num_computed_tokens >= st.num_prompt_tokens)

        logits = self.engine.execute_batch(batch_specs)
        if self.engine.has_native_mtp and self.engine.last_raw_h is not None:
            for i, req_id in enumerate(ordered_req_ids):
                if i < self.engine.last_raw_h.shape[0]:
                    self._reqs[req_id].last_hidden = self.engine.last_raw_h[i].copy()

        if scheduler_output.has_structured_output_requests:
            self._pending_req_ids = ordered_req_ids
            self._pending_logits = logits
            self._pending_sample_mask = sample_mask
            return None

        return self._finish_sampling(ordered_req_ids, logits, sample_mask, grammar_output=None)

    # ------------------------------------------------------------------
    # v0.2 MTP Multi-Token Speculative Verification (lossless k=1..4 in 1 .gplan CS)
    # ------------------------------------------------------------------
    def _draft_mtp_tokens(self, st: _ReqState, k: int) -> List[int]:
        """Draft up to k speculative tokens via Checkpoint-Native Gaudi2 MTP Head (when loaded) or prompt-lookup."""
        if self.engine.has_native_mtp and st.last_hidden is not None and st.all_token_ids:
            drafts, _ = self.engine.draft_mtp_native(
                seed_token_id=st.all_token_ids[st.num_computed_tokens],
                seed_hidden_f32=st.last_hidden,
                start_pos=st.num_computed_tokens,
                block_ids=st.block_ids,
                k=k,
            )
            return drafts
        seq = st.all_token_ids
        n = len(seq)
        if n < 2:
            return []
        for ng in (4, 3, 2, 1):
            if n < ng + 1:
                continue
            pat = seq[n - ng : n]
            for pos in range(n - ng - 1, -1, -1):
                if seq[pos : pos + ng] == pat:
                    avail = min(k, n - (pos + ng))
                    if avail > 0:
                        return list(seq[pos + ng : pos + ng + avail])
        return []

    def _execute_mtp_decode_batch(self, ordered_req_ids: List[str]) -> Optional[ModelRunnerOutput]:
        """Verify [t_0, d_1, ..., d_k] per request in ONE compiled .gplan forward pass (exact lossless)."""
        k = self.mtp_k
        bs = self.engine.block_size
        bsh = self.engine.block_shift
        max_len = int(self.model_config.max_model_len)

        drafts: List[List[int]] = []
        batch_specs: List[PagedBatchReqSpec] = []
        any_draft = False
        for rid in ordered_req_ids:
            st = self._reqs[rid]
            start_pos = st.num_computed_tokens
            # Only draft tokens that fit inside already-allocated KV blocks and max_model_len
            max_cap = min(max_len, len(st.block_ids) * bs) - start_pos - 1
            allow_k = min(k, max(0, max_cap))
            sp = st.sampling_params
            is_greedy = (sp is None or float(getattr(sp, "temperature", 0.0)) <= 1e-6)
            if allow_k > 0 and is_greedy and (sp is None or sp.logprobs is None):
                cand = self._draft_mtp_tokens(st, allow_k)
                if cand:
                    any_draft = True
            else:
                cand = []
            drafts.append(cand)
            toks = [st.all_token_ids[start_pos]] + cand
            batch_specs.append(
                PagedBatchReqSpec(
                    token_ids=toks,
                    start_pos=start_pos,
                    block_ids=st.block_ids,
                )
            )

        if not any_draft:
            return None

        all_logits = self.engine.execute_batch(batch_specs, return_all_logits=True)
        sampled_token_ids: List[List[int]] = []
        row_off = 0
        for i, rid in enumerate(ordered_req_ids):
            st = self._reqs[rid]
            cand = drafts[i]
            n_toks = 1 + len(cand)
            self.mtp_total_drafted += len(cand)

            accepted: List[int] = []
            for j in range(n_toks):
                pred_tok, _ = self._sample_one(all_logits[row_off + j], st)
                accepted.append(pred_tok)
                if j < len(cand):
                    if pred_tok == cand[j]:
                        self.mtp_total_accepted += 1
                    else:
                        break
            if self.engine.has_native_mtp and self.engine.last_raw_h is not None:
                last_acc_row = row_off + len(accepted) - 1
                if last_acc_row < self.engine.last_raw_h.shape[0]:
                    st.last_hidden = self.engine.last_raw_h[last_acc_row].copy()
            row_off += n_toks

            # Advance num_computed_tokens by exact accepted count (rejected tail KV slots are overwritten next step)
            st.num_computed_tokens += len(accepted)
            for tok in accepted:
                st.all_token_ids.append(tok)
                st.output_token_counts[tok] = st.output_token_counts.get(tok, 0) + 1
            sampled_token_ids.append(accepted)

        return ModelRunnerOutput(
            req_ids=ordered_req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(ordered_req_ids)},
            sampled_token_ids=sampled_token_ids,
            logprobs=None,
        )

    def sample_tokens(self, grammar_output: Optional["GrammarOutput"]) -> ModelRunnerOutput:
        assert self._pending_logits is not None
        req_ids = self._pending_req_ids
        logits = self._pending_logits
        sample_mask = self._pending_sample_mask
        self._pending_req_ids = []
        self._pending_logits = None
        self._pending_sample_mask = []
        return self._finish_sampling(req_ids, logits, sample_mask, grammar_output=grammar_output)

    # ------------------------------------------------------------------
    # Sampling (greedy + temperature / top_k / top_p / min_p / penalties / logprobs)
    # ------------------------------------------------------------------
    def _sample_one(self, row_logits: np.ndarray, st: _ReqState) -> tuple[int, np.ndarray]:
        sp = st.sampling_params
        x = row_logits.astype(np.float32, copy=True)

        if sp is not None:
            rep_pen = float(getattr(sp, "repetition_penalty", 1.0))
            if rep_pen != 1.0 and st.all_token_ids:
                seen_ids = np.fromiter(set(st.all_token_ids), dtype=np.int64)
                seen_ids = seen_ids[(seen_ids >= 0) & (seen_ids < x.shape[0])]
                vals = x[seen_ids]
                x[seen_ids] = np.where(vals > 0.0, vals / rep_pen, vals * rep_pen)

            freq_pen = float(getattr(sp, "frequency_penalty", 0.0))
            pres_pen = float(getattr(sp, "presence_penalty", 0.0))
            if (freq_pen != 0.0 or pres_pen != 0.0) and st.output_token_counts:
                for tid, cnt in st.output_token_counts.items():
                    if 0 <= tid < x.shape[0]:
                        x[tid] -= freq_pen * cnt + pres_pen

            min_tokens = int(getattr(sp, "min_tokens", 0))
            n_out = len(st.all_token_ids) - st.num_prompt_tokens
            if min_tokens > 0 and n_out < min_tokens:
                stop_ids = getattr(sp, "all_stop_token_ids", None) or ()
                for sid in stop_ids:
                    if 0 <= sid < x.shape[0]:
                        x[sid] = -np.inf

            temp = float(getattr(sp, "temperature", 0.0))
        else:
            temp = 0.0

        if temp <= 1e-6:
            return int(np.argmax(x)), x

        scaled = x / temp
        top_k = int(getattr(sp, "top_k", -1)) if sp is not None else -1
        if 0 < top_k < scaled.shape[0]:
            kth = np.argpartition(scaled, -top_k)[-top_k]
            scaled[scaled < scaled[kth]] = -np.inf

        m = np.max(scaled)
        probs = np.exp((scaled - m).astype(np.float64))
        probs_sum = probs.sum()
        if not np.isfinite(probs_sum) or probs_sum <= 0.0:
            return int(np.argmax(x)), x
        probs /= probs_sum

        top_p = float(getattr(sp, "top_p", 1.0)) if sp is not None else 1.0
        min_p = float(getattr(sp, "min_p", 0.0)) if sp is not None else 0.0
        if top_p < 1.0 or min_p > 0.0:
            order = np.argsort(probs)[::-1]
            sorted_p = probs[order]
            keep = np.ones_like(sorted_p, dtype=bool)
            if min_p > 0.0:
                keep &= sorted_p >= (min_p * sorted_p[0])
            if top_p < 1.0:
                csum = np.cumsum(sorted_p)
                keep &= (csum - sorted_p) < top_p
            keep[0] = True
            filtered_idx = order[keep]
            filtered_p = sorted_p[keep]
            filtered_p /= filtered_p.sum()
            rng = st.rng if st.rng is not None else self._default_rng
            return int(rng.choice(filtered_idx, p=filtered_p)), x

        rng = st.rng if st.rng is not None else self._default_rng
        return int(rng.choice(probs.shape[0], p=probs)), x

    def _finish_sampling(
        self,
        req_ids: List[str],
        logits: np.ndarray,
        sample_mask: List[bool],
        grammar_output: Optional["GrammarOutput"],
    ) -> ModelRunnerOutput:
        if grammar_output is not None and grammar_output.structured_output_request_ids:
            req_to_pos = {rid: idx for idx, rid in enumerate(req_ids)}
            bitmask = grammar_output.grammar_bitmask
            bitmask_np = bitmask.cpu().numpy() if isinstance(bitmask, torch.Tensor) else np.asarray(bitmask)
            for bm_idx, rid in enumerate(grammar_output.structured_output_request_ids):
                pos = req_to_pos.get(rid)
                if pos is None:
                    continue
                row_mask = np.unpackbits(
                    bitmask_np[bm_idx].view(np.uint8), bitorder="little"
                )[: logits.shape[1]]
                logits[pos, row_mask == 0] = -np.inf

        max_num_logprobs = 0
        for rid in req_ids:
            sp = self._reqs[rid].sampling_params
            if sp is not None and sp.logprobs is not None:
                max_num_logprobs = max(max_num_logprobs, int(sp.logprobs))

        sampled_token_ids: List[List[int]] = []
        lp_tok_rows: List[np.ndarray] = []
        lp_val_rows: List[np.ndarray] = []
        lp_ranks: List[int] = []

        for i, rid in enumerate(req_ids):
            st = self._reqs[rid]
            if not sample_mask[i]:
                sampled_token_ids.append([])
                if max_num_logprobs > 0:
                    lp_tok_rows.append(np.full(max_num_logprobs + 1, -1, dtype=np.int32))
                    lp_val_rows.append(np.zeros(max_num_logprobs + 1, dtype=np.float32))
                    lp_ranks.append(1)
                continue

            tok, adj_logits = self._sample_one(logits[i], st)
            st.all_token_ids.append(tok)
            st.output_token_counts[tok] = st.output_token_counts.get(tok, 0) + 1
            sampled_token_ids.append([tok])

            if max_num_logprobs > 0:
                m = float(np.max(adj_logits))
                lse = m + float(np.log(np.sum(np.exp((adj_logits - m).astype(np.float64)))))
                logp = adj_logits - np.float32(lse)
                k = max_num_logprobs
                top_idx = np.argpartition(logp, -k)[-k:]
                top_idx = top_idx[np.argsort(logp[top_idx])[::-1]]
                tok_row = np.empty(k + 1, dtype=np.int32)
                val_row = np.empty(k + 1, dtype=np.float32)
                tok_row[0] = tok
                val_row[0] = logp[tok]
                tok_row[1:] = top_idx
                val_row[1:] = logp[top_idx]
                rank = int(np.sum(logp > logp[tok])) + 1
                lp_tok_rows.append(tok_row)
                lp_val_rows.append(val_row)
                lp_ranks.append(rank)

        logprobs_lists = None
        if max_num_logprobs > 0:
            logprobs_lists = LogprobsLists(
                logprob_token_ids=np.stack(lp_tok_rows, axis=0),
                logprobs=np.stack(lp_val_rows, axis=0),
                sampled_token_ranks=np.asarray(lp_ranks, dtype=np.int32),
            )

        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs_lists,
        )

    # ------------------------------------------------------------------
    # v0.7 Hybrid + Multimodal VLM Execution (Qwen4-35B-A3B-FP8 .gplan + ViT)
    # ------------------------------------------------------------------
    def _needs_full_logits(self, st: _ReqState, has_grammar: bool) -> bool:
        if has_grammar:
            return True
        sp = st.sampling_params
        if sp is None:
            return False
        if float(getattr(sp, "temperature", 0.0) or 0.0) > 1e-6:
            return True
        if int(getattr(sp, "logprobs", 0) or 0) > 0:
            return True
        if float(getattr(sp, "repetition_penalty", 1.0) or 1.0) != 1.0:
            return True
        if float(getattr(sp, "frequency_penalty", 0.0) or 0.0) != 0.0:
            return True
        if float(getattr(sp, "presence_penalty", 0.0) or 0.0) != 0.0:
            return True
        return False

    def _encode_req_vision(self, st: _ReqState) -> Optional[torch.Tensor]:
        he = self.hybrid_engine
        assert he is not None
        parts: List[torch.Tensor] = []
        if st.mm_pixel_values is not None:
            if he.vision_encoder is None:
                from .vision_encoder import Qwen4VisionEncoder
                he.vision_encoder = Qwen4VisionEncoder(he.dev, he.model_dir)
                he.vision_encoder.load_weights()
            ve, _ = he.vision_encoder.encode(st.mm_pixel_values, st.mm_image_grids or None)
            parts.append(ve)
        if st.mm_video_pixels is not None:
            if he.vision_encoder is None:
                from .vision_encoder import Qwen4VisionEncoder
                he.vision_encoder = Qwen4VisionEncoder(he.dev, he.model_dir)
                he.vision_encoder.load_weights()
            ve, _ = he.vision_encoder.encode(st.mm_video_pixels, st.mm_video_grids or None)
            parts.append(ve)
        if not parts:
            return None
        return torch.cat(parts, dim=0)

    def _execute_hybrid_batch(
        self,
        ordered_req_ids: List[str],
        scheduler_output: "SchedulerOutput",
    ) -> Optional[ModelRunnerOutput]:
        he = self.hybrid_engine
        assert he is not None
        has_grammar = bool(scheduler_output.has_structured_output_requests)
        V = he.cfg.vocab_size
        eos_pad = 248044

        # Fast batched 1-CS .gplan decode when all requests are in decode phase with compiled engine
        if (
            he.compiled is not None
            and all(int(scheduler_output.num_scheduled_tokens[rid]) == 1 for rid in ordered_req_ids)
            and all(self._reqs[rid].num_computed_tokens >= self._reqs[rid].num_prompt_tokens for rid in ordered_req_ids)
        ):
            toks, prevs, poss, slots = [], [], [], []
            for rid in ordered_req_ids:
                st = self._reqs[rid]
                pos = st.num_computed_tokens
                tok = st.all_token_ids[pos]
                p0 = st.all_token_ids[pos - 2] if pos >= 2 else eos_pad
                p1 = st.all_token_ids[pos - 1] if pos >= 1 else eos_pad
                toks.append(tok)
                prevs.append((p0, p1))
                poss.append(pos)
                slots.append(st.hybrid_slot)
                st.num_computed_tokens += 1

            greedy_ids, _ = he.compiled.step_decode(toks, prevs, poss, slots)
            need_logits = any(self._needs_full_logits(self._reqs[rid], has_grammar) for rid in ordered_req_ids)
            if not need_logits:
                sampled = []
                for rid, tid in zip(ordered_req_ids, greedy_ids):
                    st = self._reqs[rid]
                    st.all_token_ids.append(tid)
                    st.output_token_counts[tid] = st.output_token_counts.get(tid, 0) + 1
                    sampled.append([tid])
                return ModelRunnerOutput(
                    req_ids=ordered_req_ids,
                    req_id_to_index={rid: i for i, rid in enumerate(ordered_req_ids)},
                    sampled_token_ids=sampled,
                    logprobs=None,
                )
            logits = he.compiled.get_last_logits_f32(len(ordered_req_ids))
            sample_mask = [True] * len(ordered_req_ids)
            if has_grammar:
                self._pending_req_ids = ordered_req_ids
                self._pending_logits = logits
                self._pending_sample_mask = sample_mask
                return None
            return self._finish_sampling(ordered_req_ids, logits, sample_mask, grammar_output=None)

        # Prefill (text or multimodal image/video) or mixed batch
        logits_rows = np.empty((len(ordered_req_ids), V), dtype=np.float32)
        sample_mask: List[bool] = []
        fast_greedy_tokens: List[Optional[int]] = []

        for i, rid in enumerate(ordered_req_ids):
            st = self._reqs[rid]
            n_sched = int(scheduler_output.num_scheduled_tokens[rid])
            start_pos = st.num_computed_tokens
            toks = st.all_token_ids[start_pos : start_pos + n_sched]
            need_full = self._needs_full_logits(st, has_grammar)

            if start_pos == 0 and (st.mm_pixel_values is not None or st.mm_video_pixels is not None):
                vis_embeds = self._encode_req_vision(st)
                assert vis_embeds is not None
                if he.compiled is not None:
                    text_u16 = he.compiled.get_embed_rows(toks)
                else:
                    idx_t = torch.tensor(toks, dtype=torch.long)
                    text_u16 = he.embed_cpu[idx_t].contiguous().view(torch.uint16).numpy()
                merged_u16 = merge_vision_embeddings(text_u16, toks, vis_embeds)
                pos3d = build_mrope_positions_3d(toks, st.mm_image_grids, st.mm_video_grids)
                he.cur_pos = 0
                row_logits, _ = he.forward_embeds(
                    merged_u16, toks, pos3d=pos3d, return_logits=need_full, slot=st.hybrid_slot
                )
                # Clear consumed pixel buffers after prefill
                st.mm_pixel_values = None
                st.mm_video_pixels = None
            else:
                if start_pos == 0:
                    he.cur_pos = 0
                row_logits, _ = he.forward_tokens(
                    toks, return_logits=need_full, slot=st.hybrid_slot
                )

            st.num_computed_tokens += n_sched
            done_prefill = st.num_computed_tokens >= st.num_prompt_tokens
            sample_mask.append(done_prefill)
            logits_rows[i] = row_logits
            fast_greedy_tokens.append(
                None if need_full else (he._last_compiled_tok if he.compiled is not None else int(np.argmax(row_logits)))
            )

        if has_grammar:
            self._pending_req_ids = ordered_req_ids
            self._pending_logits = logits_rows
            self._pending_sample_mask = sample_mask
            return None

        if all(t is not None for t in fast_greedy_tokens):
            sampled = []
            for rid, tid, do_s in zip(ordered_req_ids, fast_greedy_tokens, sample_mask):
                if not do_s:
                    sampled.append([])
                    continue
                st = self._reqs[rid]
                assert tid is not None
                st.all_token_ids.append(tid)
                st.output_token_counts[tid] = st.output_token_counts.get(tid, 0) + 1
                sampled.append([tid])
            return ModelRunnerOutput(
                req_ids=ordered_req_ids,
                req_id_to_index={rid: i for i, rid in enumerate(ordered_req_ids)},
                sampled_token_ids=sampled,
                logprobs=None,
            )

        return self._finish_sampling(ordered_req_ids, logits_rows, sample_mask, grammar_output=None)
