# SPDX-License-Identifier: Apache-2.0
"""vllm_gaudi_open — Generic Open-Source Gaudi2 vLLM Platform Plugin backed by libgaudi_open.so."""
from __future__ import annotations

import ctypes.util
import os
from pathlib import Path


def find_gaudi_open_lib() -> str | None:
    """Locate libgaudi_open.so without hardcoded user-specific paths."""
    env_p = os.environ.get("GAUDI_OPEN_LIB")
    if env_p and os.path.exists(env_p):
        return env_p

    # Check relative to repository layout: integrations/vllm-gaudi-open/vllm_gaudi_open/ -> ../../../build/
    here = Path(__file__).resolve().parent
    candidates = [
        here / "libgaudi_open.so",
        here.parent.parent.parent / "build" / "libgaudi_open.so",
        Path("/usr/local/lib/libgaudi_open.so"),
        Path("/usr/lib/libgaudi_open.so"),
        Path("/usr/lib/x86_64-linux-gnu/libgaudi_open.so"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)

    found = ctypes.util.find_library("gaudi_open")
    return found


def register() -> str | None:
    """vLLM platform plugin entry point (zero SynapseAI / zero habana_frameworks)."""
    if not os.path.exists("/dev/accel/accel0"):
        return None
    if not find_gaudi_open_lib():
        return None
    return "vllm_gaudi_open.platform.GaudiOpenPlatform"


from .compiled_hybrid import (  # noqa: E402
    CompiledHybridLLM,
    CompletionOutput,
    HybridEngineStats,
    OpenTokenizer,
    RequestOutput,
    SamplingParams,
    audit_loaded_libs,
    chat_wrap,
)
from .multimodal import (  # noqa: E402
    build_mrope_positions_3d,
    build_multimodal_prompt_ids,
    merge_vision_embeddings,
    preprocess_image,
    preprocess_video,
)
from .serve import MultimodalServingEngine  # noqa: E402

__all__ = [
    "find_gaudi_open_lib",
    "register",
    "CompiledHybridLLM",
    "CompletionOutput",
    "HybridEngineStats",
    "MultimodalServingEngine",
    "OpenTokenizer",
    "RequestOutput",
    "SamplingParams",
    "audit_loaded_libs",
    "build_mrope_positions_3d",
    "build_multimodal_prompt_ids",
    "chat_wrap",
    "merge_vision_embeddings",
    "preprocess_image",
    "preprocess_video",
]
