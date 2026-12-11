# SPDX-License-Identifier: Apache-2.0
"""vLLM V1 Platform plugin for Intel Gaudi2 powered directly by libgaudi_open.so.

Features: PagedAttention, Automatic Prefix Caching (APC), persistent .gplan decode
bucketing, Dynamic W8A8 FP8_143 MME, and Sparse MoE — ZERO SynapseAI.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms.interface import Platform, PlatformEnum
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig

logger = init_logger(__name__)

_DEFAULT_GAUDI2_HBM_BYTES = 82 * GiB_bytes


class GaudiOpenPlatform(Platform):
    """Out-of-tree vLLM V1 Platform backed by standalone libgaudi_open.so."""

    _enum = PlatformEnum.OOT
    device_name: str = "cpu"
    device_type: str = "cpu"
    dispatch_key: str = "CPU"
    dist_backend: str = "gloo"
    device_control_env_var: str = "GAUDI_OPEN_VISIBLE_DEVICES"

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return f"Intel Gaudi2 HL-225 (gaudi-open:{device_id})"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return _DEFAULT_GAUDI2_HBM_BYTES

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        return

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.manual_seed(seed)

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        return 0.0

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return False

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return False

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        return AttentionBackendEnum.CPU_ATTN.get_path()

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        from vllm.config import CompilationMode

        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        scheduler_config = vllm_config.scheduler_config
        parallel_config = vllm_config.parallel_config
        compilation_config = vllm_config.compilation_config

        if model_config is not None:
            model_config.disable_cascade_attn = True
            model_config.enforce_eager = True

        # Default to power-of-2 block_size=128 for paged FlashAttention + APC
        if not cache_config.user_specified_block_size:
            cache_config.block_size = 128
        elif cache_config.block_size & (cache_config.block_size - 1) != 0:
            logger.warning(
                "GaudiOpenPlatform requires power-of-2 block_size; overriding %d -> 128.",
                cache_config.block_size,
            )
            cache_config.block_size = 128

        # True Paged KV Cache + Fused Paged FlashAttention supports Automatic Prefix Caching!
        scheduler_config.async_scheduling = False

        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm_gaudi_open.worker.GaudiOpenWorker"

        if parallel_config.world_size == 1:
            parallel_config.distributed_executor_backend = "uni"
        elif parallel_config.distributed_executor_backend in ("auto", None):
            parallel_config.distributed_executor_backend = "mp"

        if parallel_config.enable_dbo:
            parallel_config.enable_dbo = False

        compilation_config.mode = CompilationMode.NONE
        compilation_config.cudagraph_capture_sizes = []
        compilation_config.ir_enable_torch_wrap = False

        logger.info(
            "GaudiOpenPlatform active: worker=%s, block_size=%d, prefix_caching=%s, max_num_seqs=%d (ZERO SynapseAI)",
            parallel_config.worker_cls,
            cache_config.block_size,
            cache_config.enable_prefix_caching,
            scheduler_config.max_num_seqs,
        )
