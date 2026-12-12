# SPDX-License-Identifier: MIT
"""PyTorch FSDP2 (`fully_shard`), DTensor, DeviceMesh & LoRA helpers for `torch.gaudi_open`."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple, Type

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


def init_device_mesh_gaudi_open(
    mesh_shape: Sequence[int],
    mesh_dim_names: Optional[Tuple[str, ...]] = None,
) -> DeviceMesh:
    """Create a native PyTorch `DeviceMesh` on `device="gaudi_open"`.

    Works around PyTorch's `init_device_mesh` `device_type.isalpha()` check (which rejects
    underscored PrivateUse1 names like `"gaudi_open"`) by constructing `DeviceMesh` directly.
    """
    shape = tuple(int(x) for x in mesh_shape)
    total = 1
    for s in shape:
        total *= s
    mesh_tensor = torch.arange(total, dtype=torch.int).reshape(shape)
    return DeviceMesh("gaudi_open", mesh_tensor, mesh_dim_names=mesh_dim_names)


def apply_fsdp2(
    model: nn.Module,
    mesh: Optional[DeviceMesh] = None,
    layer_cls: Optional[Type[nn.Module] | Tuple[Type[nn.Module], ...]] = None,
    reshard_after_forward: bool = True,
    mp_policy: Optional[MixedPrecisionPolicy] = None,
) -> nn.Module:
    """Apply PyTorch native FSDP2 (`fully_shard`) to `model` on `torch.gaudi_open`."""
    if mesh is None:
        ws = dist.get_world_size() if dist.is_initialized() else 1
        mesh = init_device_mesh_gaudi_open((ws,), mesh_dim_names=("dp",))

    kwargs = {"mesh": mesh, "reshard_after_forward": reshard_after_forward}
    if mp_policy is not None:
        kwargs["mp_policy"] = mp_policy

    if layer_cls is not None:
        for mod in model.modules():
            if mod is not model and isinstance(mod, layer_cls):
                fully_shard(mod, **kwargs)
    fully_shard(model, **kwargs)
    return model


class GaudiOpenLoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) wrapper compatible with FSDP2 (`fully_shard`) and MME GEMM."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(self.r, base.in_features, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return out + lora


def inject_lora(
    model: nn.Module,
    target_names: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down"),
    r: int = 8,
    alpha: float = 16.0,
) -> nn.Module:
    """Replace matching `nn.Linear` submodules with `GaudiOpenLoRALinear` adapters."""
    targets = set(target_names)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, GaudiOpenLoRALinear(child, r=r, alpha=alpha))
    return model
