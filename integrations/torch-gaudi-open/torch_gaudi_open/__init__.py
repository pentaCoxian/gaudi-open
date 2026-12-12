# SPDX-License-Identifier: MIT
"""Experimental PyTorch PrivateUse1 (`torch.gaudi_open`) backend over standalone libgaudi_open.so.

Usage:
    import torch
    import torch_gaudi_open  # registers device type "gaudi_open"

    x = torch.randn(256, 512, dtype=torch.bfloat16, device="gaudi_open")
    w = torch.randn(512, 1024, dtype=torch.bfloat16, device="gaudi_open")
    y = torch.nn.functional.silu(x @ w)
    print(y.device, y.cpu().shape)
"""
from __future__ import annotations

import types
import torch

from . import _C  # noqa: F401  (registers PrivateUse1 allocator, guard, and ATen kernels)
from .compiler import (
    gaudi_open_compiler_backend,
    get_compile_count,
    get_partition_stats,
    register_dynamo_backend,
)
from .functional import FlashAttention2Function, flash_attention
from .optim import FusedAdamW
from .distributed import ProcessGroupGaudiOpen, create_tp_ep_mesh, register_distributed_backend
from .train_graph import (
    CompiledTrainingStep,
    compile_training_step,
    gaudi_open_train_compiler_backend,
    register_train_backend,
)
from . import triton_tpc
from .fsdp2 import GaudiOpenLoRALinear, apply_fsdp2, init_device_mesh_gaudi_open, inject_lora

_REGISTERED = False


class Stream:
    """PyTorch-compatible device stream wrapper for FSDP2/DTensor."""

    def __init__(self, device=None, priority: int = 0):
        self.device = torch.device("gaudi_open", 0) if device is None else torch.device(device)
        self.priority = priority

    def wait_stream(self, other: "Stream") -> None:
        return

    def wait_event(self, event: "Event") -> None:
        return

    def record_event(self, event: "Event | None" = None) -> "Event":
        return event if event is not None else Event()

    def synchronize(self) -> None:
        _C.synchronize()

    def query(self) -> bool:
        return True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


class Event:
    """PyTorch-compatible device event wrapper for FSDP2/DTensor."""

    def __init__(self, enable_timing: bool = False):
        self.enable_timing = enable_timing

    def record(self, stream: "Stream | None" = None) -> None:
        return

    def wait(self, stream: "Stream | None" = None) -> None:
        return

    def synchronize(self) -> None:
        _C.synchronize()

    def query(self) -> bool:
        return True

    def elapsed_time(self, end_event: "Event") -> float:
        return 0.0


class _StreamContext:
    def __init__(self, s: Stream | None):
        self.s = s

    def __enter__(self):
        return self.s

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


_DEFAULT_STREAM: Stream | None = None


def _current_stream(device=None) -> Stream:
    global _DEFAULT_STREAM
    if _DEFAULT_STREAM is None:
        _DEFAULT_STREAM = Stream(device)
    return _DEFAULT_STREAM


def _register_backend() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        torch.utils.rename_privateuse1_backend("gaudi_open")
    except RuntimeError:
        pass

    mod = types.ModuleType("torch.gaudi_open")
    mod.is_available = is_available
    mod.is_initialized = lambda: True
    mod.device_count = device_count
    mod.current_device = current_device
    mod.set_device = set_device
    mod.synchronize = synchronize
    mod.empty_cache = empty_cache
    mod.memory_allocated = memory_allocated
    mod.max_memory_allocated = memory_allocated
    mod.reset_peak_memory_stats = lambda device=None: None
    mod.get_device_name = get_device_name
    mod.get_telemetry = get_telemetry
    mod.get_roce_info = get_roce_info
    mod.roce_probe_verbs = roce_probe_verbs
    mod.audit_zero_synapse = audit_zero_synapse
    mod.flash_attention = flash_attention
    mod.FusedAdamW = FusedAdamW
    mod.get_compile_count = get_compile_count
    mod.get_partition_stats = get_partition_stats
    mod.ProcessGroupGaudiOpen = ProcessGroupGaudiOpen
    mod.create_tp_ep_mesh = create_tp_ep_mesh
    mod.compile_training_step = compile_training_step
    mod.triton_tpc = triton_tpc
    mod.init_device_mesh = init_device_mesh_gaudi_open
    mod.apply_fsdp2 = apply_fsdp2
    mod.inject_lora = inject_lora
    mod.GaudiOpenLoRALinear = GaudiOpenLoRALinear
    mod.gemm_fp8_mme = _C.gemm_fp8_mme
    mod.gemm_nvfp4_mme = _C.gemm_nvfp4_mme
    mod.mrope_3d = _C.mrope_3d
    mod.CommGroup = _C.CommGroup
    mod.AsyncStream = _C.AsyncStream
    mod.AsyncEvent = _C.AsyncEvent
    mod.Stream = Stream
    mod.Event = Event
    mod.current_stream = _current_stream
    mod.default_stream = _current_stream
    mod.set_stream = lambda s: None
    mod.stream = lambda s: _StreamContext(s)
    mod._is_in_bad_fork = lambda: False
    mod.manual_seed = lambda seed: None
    mod.manual_seed_all = lambda seed: None
    mod.get_rng_state = lambda device=None: torch.get_rng_state()
    mod.set_rng_state = lambda state, device=None: torch.set_rng_state(state)

    try:
        torch._register_device_module("gaudi_open", mod)
    except RuntimeError:
        pass
    try:
        torch.utils.generate_methods_for_privateuse1_backend(
            for_tensor=True, for_module=True, for_storage=True
        )
    except RuntimeError:
        pass
    register_dynamo_backend()
    register_train_backend()
    register_distributed_backend()
    _REGISTERED = True


def is_available() -> bool:
    return bool(_C.device_count() > 0)


def device_count() -> int:
    return int(_C.device_count())


def current_device() -> int:
    return int(_C.current_device())


def set_device(device: int | torch.device) -> None:
    idx = device.index if isinstance(device, torch.device) else int(device)
    _C.set_device(0 if idx is None else int(idx))


def synchronize(device: int | torch.device | None = None) -> None:
    _C.synchronize()


def empty_cache() -> None:
    return


def memory_allocated(device: int | torch.device | None = None) -> int:
    return int(_C.memory_allocated())


def get_device_name(device: int | torch.device | None = None) -> str:
    return str(_C.get_device_name())


def get_telemetry(device: int | torch.device | None = None) -> dict:
    return dict(_C.get_telemetry())


def get_roce_info(device: int | torch.device | None = None) -> dict:
    return dict(_C.get_roce_info())


def roce_probe_verbs(device: int | torch.device | None = None) -> dict:
    return dict(_C.roce_probe_verbs())


def audit_zero_synapse() -> tuple[bool, list[str]]:
    bad = list(_C.audit_zero_synapse())
    return (len(bad) == 0), bad


_register_backend()
