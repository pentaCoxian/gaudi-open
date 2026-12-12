# SPDX-License-Identifier: Apache-2.0
"""vLLM V1 Worker powered directly by standalone libgaudi_open.so (ZERO SynapseAI)."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from .hybrid_engine import is_hybrid_model_dir
from .model_runner import GaudiOpenModelRunner
from .runtime import (
    GO_COMM_AUTO,
    GO_COMM_ROCE,
    GO_COMM_SHM,
    GO_COMM_TCP,
    GaudiOpenDevice,
    audit_loaded_libs,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput

logger = init_logger(__name__)


class GaudiOpenWorker(WorkerBase):
    """vLLM V1 Worker executing models on Gaudi2 via standalone libgaudi_open.so."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        self.dev: Optional[GaudiOpenDevice] = None
        self.tp_comm: int = 0
        self.model_runner: Optional[GaudiOpenModelRunner] = None  # type: ignore[assignment]

    def init_device(self) -> None:
        self.device = torch.device("cpu")
        set_random_seed(self.model_config.seed)

        if hasattr(torch, "accelerator") and not torch.accelerator.is_available():
            torch.accelerator.empty_cache = lambda: None  # type: ignore[assignment]

        from vllm.distributed import (
            ensure_model_parallel_initialized,
            init_distributed_environment,
        )

        init_distributed_environment(
            world_size=self.parallel_config.world_size,
            rank=self.rank,
            distributed_init_method=self.distributed_init_method,
            local_rank=self.local_rank,
            backend="gloo",
        )
        ensure_model_parallel_initialized(
            self.parallel_config.tensor_parallel_size,
            self.parallel_config.pipeline_parallel_size,
        )

        tp_size = int(self.parallel_config.tensor_parallel_size)
        tp_rank = int(self.rank % tp_size) if tp_size > 1 else 0

        # Hybrid models (e.g. Qwen4-35B-A3B-FP8) own /dev/accel/accelN directly inside
        # HybridMoEEngine / CompiledHybridLLM so we avoid double-opening the exclusive accel fd!
        if is_hybrid_model_dir(self.model_config.model):
            clean, forbidden = audit_loaded_libs()
            if not clean:
                raise RuntimeError(
                    f"Forbidden closed Intel libraries detected in process maps: {forbidden}"
                )
            self.dev = None
            logger.info(
                "GaudiOpenWorker initialized hybrid full-silicon .gplan mode for %s — ZERO SynapseAI.",
                self.model_config.model,
            )
            self.model_runner = GaudiOpenModelRunner(
                self.vllm_config,
                None,
                tp_rank=tp_rank,
                tp_size=tp_size,
                tp_comm=0,
            )
            return

        self.dev = GaudiOpenDevice(self.local_rank)
        info = self.dev.get_info()
        tel = self.dev.get_telemetry()
        roce = self.dev.get_roce_info()
        clean, forbidden = audit_loaded_libs()
        if not clean:
            raise RuntimeError(
                f"Forbidden closed Intel libraries detected in process maps: {forbidden}"
            )

        if tp_size > 1:
            tr_env = os.environ.get("GAUDI_OPEN_COMM_TRANSPORT", "auto").strip().lower()
            tr_map = {"auto": GO_COMM_AUTO, "shm": GO_COMM_SHM, "tcp": GO_COMM_TCP, "roce": GO_COMM_ROCE}
            tr_mode = tr_map.get(tr_env, GO_COMM_AUTO)
            group = os.environ.get("GAUDI_OPEN_COMM_GROUP", f"vllm_go_tp{tp_size}")
            maddr = os.environ.get("MASTER_ADDR", "127.0.0.1")
            mport = int(os.environ.get("GAUDI_OPEN_COMM_PORT", "29540"))
            self.tp_comm = self.dev.create_comm(
                group_name=group,
                rank=tp_rank,
                world_size=tp_size,
                max_bytes=64 * 1024 * 1024,
                transport=tr_mode,
                master_addr=maddr,
                master_port=mport,
            )

        roce_str = (
            f"{roce.dev_name.decode()}:{roce.active_ports}/{roce.num_ports}x{roce.link_speed_gbps}G"
            if roce is not None
            else "none"
        )
        logger.info(
            "GaudiOpenWorker initialized dev=%d rank=%d/%d (%s, %.1f GiB HBM, %d mW, %d C, RoCE=%s, comm=%s) — ZERO SynapseAI.",
            info.dev_idx,
            tp_rank,
            tp_size,
            info.name.decode("utf-8", errors="ignore"),
            info.hbm_total_bytes / GiB_bytes,
            tel.power_mw,
            tel.temp_c,
            roce_str,
            self.dev.comm_transport_name(self.tp_comm) if self.tp_comm else "single",
        )

        self.model_runner = GaudiOpenModelRunner(
            self.vllm_config,
            self.dev,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_comm=self.tp_comm,
        )

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        assert self.model_runner is not None
        self.model_runner.load_model()

    def get_model(self) -> nn.Module:
        assert self.model_runner is not None
        return self.model_runner.model

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        assert self.model_runner is not None
        return self.model_runner.get_kv_cache_spec()

    def determine_available_memory(self) -> int:
        assert self.model_runner is not None
        if self.dev is None:
            # Hybrid compiled .gplan engine manages its own KV/SSM/PLE HBM arenas (~20 GiB free)
            avail = int(16 * GiB_bytes)
            logger.info("GaudiOpenWorker hybrid engine reporting %.2f GiB virtual KV budget.", avail / GiB_bytes)
            return avail
        info = self.dev.get_info()
        # Reserve 6 GiB headroom for activation workspaces, persistent .gplan decode buckets, and scratch
        headroom = 6 * GiB_bytes
        usable = max(1 * GiB_bytes, int(info.hbm_free_bytes) - headroom)
        util = float(self.cache_config.gpu_memory_utilization)
        avail = int(usable * min(max(util, 0.1), 0.90))
        # Cap to 40 GiB by default if util*usable is huge so KV allocation stays fast & leaves generous .gplan headroom
        avail = min(avail, int(40 * GiB_bytes))
        logger.info(
            "GaudiOpenWorker HBM available for Paged KV cache: %.2f GiB (free=%.2f GiB, util=%.2f).",
            avail / GiB_bytes,
            info.hbm_free_bytes / GiB_bytes,
            util,
        )
        return avail

    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        assert self.model_runner is not None
        kv_cfg = kv_cache_configs[self.rank] if isinstance(kv_cache_configs, list) else kv_cache_configs
        self.model_runner.initialize_kv_cache(kv_cfg)

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> Optional["ModelRunnerOutput"]:
        assert self.model_runner is not None
        return self.model_runner.execute_model(scheduler_output)

    def sample_tokens(
        self, grammar_output: Optional["GrammarOutput"]
    ) -> "ModelRunnerOutput":
        assert self.model_runner is not None
        return self.model_runner.sample_tokens(grammar_output)

    def take_draft_token_ids(self) -> Any:
        return None

    def execute_dummy_batch(self) -> None:
        return

    def get_kv_connector_handshake_metadata(self) -> Any:
        return None

    def update_max_model_len(self, max_model_len: int) -> None:
        if self.model_runner is not None:
            self.model_runner.update_max_model_len(max_model_len)

    def sleep(self, level: int = 1) -> None:
        return

    def wake_up(self, tags: list[str] | None = None) -> None:
        return

    def profile(self, is_start: bool = True, profile_prefix: Optional[str] = None) -> None:
        return

    def shutdown(self) -> None:
        if self.model_runner is not None and getattr(self.model_runner, "hybrid_engine", None) is not None:
            self.model_runner.hybrid_engine.close()
        if self.dev is not None:
            if self.tp_comm:
                self.dev.destroy_comm(self.tp_comm)
                self.tp_comm = 0
            self.dev.close()
            self.dev = None
            logger.info("GaudiOpenWorker closed libgaudi_open.so device cleanly.")
