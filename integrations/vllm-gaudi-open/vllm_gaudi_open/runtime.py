# SPDX-License-Identifier: Apache-2.0
"""Python ctypes bindings to the standalone libgaudi_open.so driver & 26-queue .gplan runtime."""
from __future__ import annotations

import ctypes
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import find_gaudi_open_lib

FORBIDDEN_LIBS = (
    "libsynapse",
    "libscal",
    "libtpcfuser",
    "libcomplexguid",
    "libtpc_kernels",
    "habana_frameworks",
    "libhabanalabs",
    "libhlml",
    "libhcl",
)

# enum go_dtype (matches gaudi_open.h)
GO_DT_FP16 = 0
GO_DT_BF16 = 1
GO_DT_FP32 = 2
GO_DT_FP8_143 = 3
GO_DT_FP8_152 = 4
GO_DT_INT32 = 5
GO_DT_UINT32 = 6
GO_DT_INT16 = 7
GO_DT_UINT16 = 8
GO_DT_INT8 = 9
GO_DT_UINT8 = 10


class GoDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("dev_idx", ctypes.c_int),
        ("name", ctypes.c_char * 128),
        ("hbm_total_bytes", ctypes.c_uint64),
        ("hbm_free_bytes", ctypes.c_uint64),
        ("sram_va", ctypes.c_uint64),
        ("sram_size_bytes", ctypes.c_uint64),
        ("num_tpcs", ctypes.c_uint32),
        ("num_mme_pairs", ctypes.c_uint32),
    ]


class GoTelemetry(ctypes.Structure):
    _fields_ = [
        ("power_mw", ctypes.c_uint32),
        ("max_power_mw", ctypes.c_uint32),
        ("temp_c", ctypes.c_int32),
        ("clk_cur_mhz", ctypes.c_uint32),
        ("clk_max_mhz", ctypes.c_uint32),
        ("hbm_used_bytes", ctypes.c_uint64),
        ("hbm_total_bytes", ctypes.c_uint64),
        ("pci_addr", ctypes.c_char * 32),
        ("driver_ver", ctypes.c_char * 64),
    ]


class GoRoceInfo(ctypes.Structure):
    _fields_ = [
        ("dev_name", ctypes.c_char * 32),
        ("fw_ver", ctypes.c_char * 64),
        ("node_guid", ctypes.c_char * 32),
        ("num_ports", ctypes.c_uint32),
        ("active_ports", ctypes.c_uint32),
        ("ports_mask", ctypes.c_uint32),
        ("ext_ports_mask", ctypes.c_uint32),
        ("link_speed_gbps", ctypes.c_uint32),
        ("verbs_available", ctypes.c_int),
    ]


GO_COMM_AUTO = 0
GO_COMM_SHM = 1
GO_COMM_TCP = 2
GO_COMM_ROCE = 3


class GoCommCfg(ctypes.Structure):
    _fields_ = [
        ("group_name", ctypes.c_char_p),
        ("rank", ctypes.c_int),
        ("world_size", ctypes.c_int),
        ("max_bytes", ctypes.c_size_t),
        ("transport", ctypes.c_int),
        ("master_addr", ctypes.c_char_p),
        ("master_port", ctypes.c_int),
        ("roce_port", ctypes.c_int),
    ]


class GoSig(ctypes.Structure):
    _fields_ = [
        ("sob", ctypes.c_uint32),
        ("target", ctypes.c_uint32),
    ]


class GoTensorDesc(ctypes.Structure):
    _fields_ = [
        ("va", ctypes.c_uint64),
        ("dt", ctypes.c_int),
        ("dims", ctypes.c_uint32 * 5),
        ("strides", ctypes.c_uint64 * 5),
    ]


class GoGemmCfg(ctypes.Structure):
    _fields_ = [
        ("M", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("batch", ctypes.c_uint32),
        ("dt_in", ctypes.c_int),
        ("dt_out", ctypes.c_int),
        ("trans_a", ctypes.c_bool),
        ("trans_b", ctypes.c_bool),
        ("base_a", ctypes.c_uint64),
        ("base_b", ctypes.c_uint64),
        ("base_c", ctypes.c_uint64),
        ("split_k", ctypes.c_int),
    ]


class GoFa2PrefillCfg(ctypes.Structure):
    _fields_ = [
        ("q_len", ctypes.c_uint32),
        ("kv_len", ctypes.c_uint32),
        ("start_pos", ctypes.c_uint32),
        ("n_q_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("causal", ctypes.c_bool),
        ("is_paged", ctypes.c_bool),
        ("block_size", ctypes.c_uint32),
        ("block_shift", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("max_blocks_per_seq", ctypes.c_uint32),
        ("req_idx", ctypes.c_uint32),
        ("q_va", ctypes.c_uint64),
        ("k_va", ctypes.c_uint64),
        ("v_va", ctypes.c_uint64),
        ("block_table_va", ctypes.c_uint64),
        ("o_va", ctypes.c_uint64),
        ("tile_q", ctypes.c_uint32),
        ("tile_kv", ctypes.c_uint32),
        ("q_head_major", ctypes.c_int),
        ("o_head_major", ctypes.c_int),
        ("mask_mode", ctypes.c_int),
        ("mask_va", ctypes.c_uint64),
        ("mask_stride1", ctypes.c_uint32),
        ("kv_dt", ctypes.c_int),
        ("k_scale", ctypes.c_float),
        ("v_scale", ctypes.c_float),
    ]


class GoMoePrefillFp8BlkCfg(ctypes.Structure):
    _fields_ = [
        ("M", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("expert_idx", ctypes.c_uint32),
        ("dt_out", ctypes.c_int),
        ("x_bf16_va", ctypes.c_uint64),
        ("w_fp8_va", ctypes.c_uint64),
        ("w_sc_va", ctypes.c_uint64),
        ("out_va", ctypes.c_uint64),
    ]


class GoMrope3dCfg(ctypes.Structure):
    _fields_ = [
        ("seq_len", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("rot_dim", ctypes.c_uint32),
        ("rope_theta", ctypes.c_float),
        ("section", ctypes.c_uint8 * 3),
        ("interleaved", ctypes.c_int),
        ("dt", ctypes.c_int),
        ("x_va", ctypes.c_uint64),
        ("pos3d_va", ctypes.c_uint64),
        ("y_va", ctypes.c_uint64),
    ]


class GoVitBlockCfg(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("mlp_dim", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("x_va", ctypes.c_uint64),
        ("out_va", ctypes.c_uint64),
        ("norm1_w_va", ctypes.c_uint64),
        ("norm1_b_va", ctypes.c_uint64),
        ("qkv_w_va", ctypes.c_uint64),
        ("qkv_b_va", ctypes.c_uint64),
        ("proj_w_va", ctypes.c_uint64),
        ("proj_b_va", ctypes.c_uint64),
        ("norm2_w_va", ctypes.c_uint64),
        ("norm2_b_va", ctypes.c_uint64),
        ("fc1_w_va", ctypes.c_uint64),
        ("fc1_b_va", ctypes.c_uint64),
        ("fc2_w_va", ctypes.c_uint64),
        ("fc2_b_va", ctypes.c_uint64),
        ("pos3d_va", ctypes.c_uint64),
        ("rope_rot_dim", ctypes.c_uint32),
        ("rope_theta", ctypes.c_float),
        ("rope_section", ctypes.c_uint8 * 3),
    ]


class GoTpcOp(ctypes.Structure):
    _fields_ = [
        ("tensors", GoTensorDesc * 16),
        ("n_tensors", ctypes.c_int),
        ("srf", ctypes.c_uint32 * 32),
        ("grid", ctypes.c_uint32 * 2),
        ("split_dim", ctypes.c_int),
        ("core_start", ctypes.c_int),
        ("max_cores", ctypes.c_int),
    ]


def f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def make_td(
    va: int,
    dt: int,
    dims: Sequence[int],
    strides: Optional[Sequence[int]] = None,
) -> GoTensorDesc:
    td = GoTensorDesc()
    td.va = int(va)
    td.dt = int(dt)
    for i in range(5):
        td.dims[i] = int(dims[i]) if i < len(dims) else 1
    if strides is not None:
        for i in range(min(5, len(strides))):
            td.strides[i] = int(strides[i])
    return td


def audit_loaded_libs() -> Tuple[bool, List[str]]:
    """Inspect /proc/self/maps to verify ZERO closed Intel/SynapseAI libraries are loaded."""
    found = set()
    with open("/proc/self/maps", "r", encoding="utf-8") as f:
        for line in f:
            low = line.lower()
            for pat in FORBIDDEN_LIBS:
                if pat in low:
                    parts = line.strip().split()
                    found.add(parts[-1] if len(parts) >= 6 else pat)
    return (len(found) == 0), sorted(found)


def _bind_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)

    lib.go_version_string.argtypes = []
    lib.go_version_string.restype = ctypes.c_char_p

    lib.go_last_error.argtypes = []
    lib.go_last_error.restype = ctypes.c_char_p

    lib.go_device_count.argtypes = []
    lib.go_device_count.restype = ctypes.c_int

    lib.go_open.argtypes = [ctypes.c_int, ctypes.c_char_p]
    lib.go_open.restype = ctypes.c_void_p

    lib.go_close.argtypes = [ctypes.c_void_p]
    lib.go_close.restype = None

    lib.go_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(GoDeviceInfo)]
    lib.go_get_info.restype = None

    lib.go_get_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(GoTelemetry)]
    lib.go_get_telemetry.restype = ctypes.c_int

    lib.go_get_roce_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(GoRoceInfo)]
    lib.go_get_roce_info.restype = ctypes.c_int

    lib.go_comm_create_ex.argtypes = [ctypes.POINTER(GoCommCfg)]
    lib.go_comm_create_ex.restype = ctypes.c_void_p

    lib.go_comm_transport_name.argtypes = [ctypes.c_void_p]
    lib.go_comm_transport_name.restype = ctypes.c_char_p

    lib.go_comm_barrier.argtypes = [ctypes.c_void_p]
    lib.go_comm_barrier.restype = ctypes.c_int

    lib.go_comm_allreduce_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t
    ]
    lib.go_comm_allreduce_f32.restype = ctypes.c_int

    lib.go_comm_allgather.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t
    ]
    lib.go_comm_allgather.restype = ctypes.c_int

    lib.go_comm_alltoall.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t
    ]
    lib.go_comm_alltoall.restype = ctypes.c_int

    lib.go_comm_reg_dmabuf.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
    ]
    lib.go_comm_reg_dmabuf.restype = ctypes.c_int

    lib.go_comm_destroy.argtypes = [ctypes.c_void_p]
    lib.go_comm_destroy.restype = None

    lib.go_malloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.go_malloc.restype = ctypes.c_uint64

    lib.go_free.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.go_free.restype = None

    lib.go_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    lib.go_memcpy_h2d.restype = ctypes.c_int

    lib.go_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    lib.go_memcpy_d2h.restype = ctypes.c_int

    lib.go_memcpy_d2d.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
    lib.go_memcpy_d2d.restype = ctypes.c_int

    lib.go_memset.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_size_t]
    lib.go_memset.restype = ctypes.c_int

    lib.go_scratch_reset.argtypes = [ctypes.c_void_p]
    lib.go_scratch_reset.restype = None

    lib.go_scratch_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.go_scratch_alloc.restype = ctypes.c_uint64

    lib.go_load_kernel.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.go_load_kernel.restype = ctypes.c_uint64

    lib.go_graph_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.go_graph_create.restype = ctypes.c_void_p

    lib.go_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.go_graph_destroy.restype = None

    lib.go_graph_reset.argtypes = [ctypes.c_void_p]
    lib.go_graph_reset.restype = None

    lib.go_emit_mme.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(GoGemmCfg),
        ctypes.POINTER(GoSig),
        ctypes.c_int,
    ]
    lib.go_emit_mme.restype = GoSig

    lib.go_emit_mme_grouped.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(GoGemmCfg),
        ctypes.c_int,
        ctypes.POINTER(GoSig),
        ctypes.c_int,
    ]
    lib.go_emit_mme_grouped.restype = GoSig

    lib.go_emit_tpc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(GoTpcOp),
        ctypes.POINTER(GoSig),
        ctypes.c_int,
    ]
    lib.go_emit_tpc.restype = GoSig

    lib.go_graph_compile.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(GoSig),
        ctypes.c_int,
    ]
    lib.go_graph_compile.restype = ctypes.c_void_p

    lib.go_plan_exec.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.go_plan_exec.restype = ctypes.c_int

    lib.go_plan_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.go_plan_destroy.restype = None

    lib.go_graph_run_once.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(GoSig),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.go_graph_run_once.restype = ctypes.c_int

    lib.go_graph_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.go_graph_stats.restype = None

    lib.go_graph_maybe_flush.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(GoSig),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.go_graph_maybe_flush.restype = ctypes.c_int

    lib.go_emit_flash_attn_prefill_mme.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(GoFa2PrefillCfg),
        ctypes.POINTER(GoSig),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.go_emit_flash_attn_prefill_mme.restype = GoSig

    lib.go_emit_moe_prefill_fp8_blk_mme.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(GoMoePrefillFp8BlkCfg),
        ctypes.POINTER(GoSig),
        ctypes.c_int,
    ]
    lib.go_emit_moe_prefill_fp8_blk_mme.restype = GoSig

    lib.go_emit_mrope_3d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(GoMrope3dCfg),
        ctypes.POINTER(GoSig),
        ctypes.c_int,
    ]
    lib.go_emit_mrope_3d.restype = GoSig

    lib.go_emit_vit_block.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(GoVitBlockCfg),
        ctypes.POINTER(GoSig),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.go_emit_vit_block.restype = GoSig

    return lib


_OPEN_KERNEL_NAMES = (
    "go_cast_f32_bf16",
    "go_cast_bf16_f32",
    "go_cast_f32_fp8_143",
    "go_cpy_4d",
    "go_binop_f32",
    "go_unary_f32",
    "go_rms_norm_f32",
    "go_softmax_f32",
    "go_rope_f32",
    "go_get_rows",
    "go_paged_kv_scatter",
    "go_flash_attn_f32",
    "go_moe_topk_softmax",
    "go_moe_routed_gemv_bf16",
    "go_moe_routed_gemv_fp8",
    "go_moe_routed_gemv_fp8_blk",
    "go_moe_routed_gemv_w4a8",
    "go_moe_combine_f32",
)


class GaudiOpenDevice:
    """High-level wrapper over a single Gaudi2 device opened via standalone libgaudi_open.so."""

    def __init__(
        self,
        dev_idx: int = 0,
        lib_path: Optional[str] = None,
        kernels_dir: Optional[str] = None,
    ):
        resolved = lib_path or find_gaudi_open_lib()
        if not resolved:
            raise FileNotFoundError(
                "libgaudi_open.so not found. Build gaudi-open or set GAUDI_OPEN_LIB=/path/to/libgaudi_open.so."
            )
        self.lib_path = resolved
        self.lib = _bind_lib(resolved)
        self.dev_idx = dev_idx
        self.kernels_dir = kernels_dir or os.environ.get("GAUDI_OPEN_KERNELS_DIR")
        kdir_arg = self.kernels_dir.encode("utf-8") if self.kernels_dir else None

        self.handle = self.lib.go_open(dev_idx, kdir_arg)
        if not self.handle:
            err = (self.lib.go_last_error() or b"").decode("utf-8", errors="ignore")
            raise RuntimeError(f"go_open({dev_idx}) failed: {err}")

        self.graph = self.lib.go_graph_create(self.handle, 0)
        if not self.graph:
            self.lib.go_close(self.handle)
            self.handle = None
            raise RuntimeError("go_graph_create failed")

        self.kernels: Dict[str, int] = {}
        for name in _OPEN_KERNEL_NAMES:
            va = int(self.lib.go_load_kernel(self.handle, name.encode("utf-8")))
            if va == 0:
                err = (self.lib.go_last_error() or b"").decode("utf-8", errors="ignore")
                raise RuntimeError(f"Failed to load open TPC kernel '{name}': {err}")
            self.kernels[name] = va

        self._allocs: List[int] = []
        self._plans: List[int] = []

    def get_info(self) -> GoDeviceInfo:
        info = GoDeviceInfo()
        self.lib.go_get_info(self.handle, ctypes.byref(info))
        return info

    def get_telemetry(self) -> GoTelemetry:
        tel = GoTelemetry()
        self.lib.go_get_telemetry(self.handle, ctypes.byref(tel))
        return tel

    def get_roce_info(self) -> Optional[GoRoceInfo]:
        ri = GoRoceInfo()
        if self.lib.go_get_roce_info(self.handle, ctypes.byref(ri)) == 0:
            return ri
        return None

    def create_comm(
        self,
        group_name: str,
        rank: int,
        world_size: int,
        max_bytes: int = 32 * 1024 * 1024,
        transport: int = GO_COMM_AUTO,
        master_addr: str = "127.0.0.1",
        master_port: int = 29510,
    ) -> int:
        cfg = GoCommCfg(
            group_name=group_name.encode("utf-8"),
            rank=int(rank),
            world_size=int(world_size),
            max_bytes=int(max_bytes),
            transport=int(transport),
            master_addr=master_addr.encode("utf-8"),
            master_port=int(master_port),
            roce_port=0,
        )
        comm = self.lib.go_comm_create_ex(ctypes.byref(cfg))
        if not comm:
            err = (self.lib.go_last_error() or b"").decode("utf-8", errors="ignore")
            raise RuntimeError(f"go_comm_create_ex failed: {err}")
        return int(comm)

    def comm_transport_name(self, comm_ptr: int) -> str:
        raw = self.lib.go_comm_transport_name(ctypes.c_void_p(comm_ptr))
        return (raw or b"unknown").decode("utf-8", errors="ignore")

    def destroy_comm(self, comm_ptr: int) -> None:
        if comm_ptr:
            self.lib.go_comm_destroy(ctypes.c_void_p(comm_ptr))

    def malloc(self, nbytes: int, align: int = 256) -> int:
        va = int(self.lib.go_malloc(self.handle, int(nbytes), int(align)))
        if va == 0:
            raise MemoryError(f"Gaudi2 HBM OOM allocating {nbytes / (1 << 20):.1f} MiB")
        self._allocs.append(va)
        return va

    def free(self, va: int) -> None:
        if va:
            self.lib.go_free(self.handle, int(va))
            if va in self._allocs:
                self._allocs.remove(va)

    def h2d(self, dst_va: int, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr)
        rc = self.lib.go_memcpy_h2d(self.handle, int(dst_va), a.ctypes.data, int(a.nbytes))
        if rc != 0:
            raise RuntimeError(f"go_memcpy_h2d failed (rc={rc}, bytes={a.nbytes})")

    def h2d_ptr(self, dst_va: int, ptr: int, nbytes: int) -> None:
        rc = self.lib.go_memcpy_h2d(self.handle, int(dst_va), ctypes.c_void_p(ptr), int(nbytes))
        if rc != 0:
            raise RuntimeError(f"go_memcpy_h2d failed (rc={rc}, bytes={nbytes})")

    def d2h(self, src_va: int, out: np.ndarray) -> np.ndarray:
        assert out.flags["C_CONTIGUOUS"]
        rc = self.lib.go_memcpy_d2h(self.handle, out.ctypes.data, int(src_va), int(out.nbytes))
        if rc != 0:
            raise RuntimeError(f"go_memcpy_d2h failed (rc={rc}, bytes={out.nbytes})")
        return out

    def memset(self, dst_va: int, val: int, nbytes: int) -> None:
        rc = self.lib.go_memset(self.handle, int(dst_va), int(val), int(nbytes))
        if rc != 0:
            raise RuntimeError(f"go_memset failed (rc={rc})")

    def scratch_reset(self) -> None:
        self.lib.go_scratch_reset(self.handle)

    def scratch_alloc(self, nbytes: int, align: int = 256) -> int:
        va = int(self.lib.go_scratch_alloc(self.handle, int(nbytes), int(align)))
        if va == 0:
            raise MemoryError(f"Gaudi2 scratch OOM allocating {nbytes / (1 << 20):.1f} MiB")
        return va

    def graph_reset(self) -> None:
        self.lib.go_graph_reset(self.graph)

    def emit_mme(self, cfg: GoGemmCfg, dep: GoSig) -> GoSig:
        if dep.target:
            return self.lib.go_emit_mme(self.graph, ctypes.byref(cfg), ctypes.byref(dep), 1)
        return self.lib.go_emit_mme(self.graph, ctypes.byref(cfg), None, 0)

    def emit_mme_grouped(self, cfgs: Sequence[GoGemmCfg], dep: GoSig) -> GoSig:
        arr = (GoGemmCfg * len(cfgs))(*cfgs)
        if dep.target:
            return self.lib.go_emit_mme_grouped(self.graph, arr, len(cfgs), ctypes.byref(dep), 1)
        return self.lib.go_emit_mme_grouped(self.graph, arr, len(cfgs), None, 0)

    def emit_tpc(self, kernel_name: str, op: GoTpcOp, dep: GoSig) -> GoSig:
        if kernel_name not in self.kernels:
            va = int(self.lib.go_load_kernel(self.handle, kernel_name.encode("utf-8")))
            if va == 0:
                raise RuntimeError(f"go_load_kernel({kernel_name!r}) failed")
            self.kernels[kernel_name] = va
        kva = self.kernels[kernel_name]
        if dep.target:
            return self.lib.go_emit_tpc(self.graph, kva, ctypes.byref(op), ctypes.byref(dep), 1)
        return self.lib.go_emit_tpc(self.graph, kva, ctypes.byref(op), None, 0)

    def emit_fa2_prefill(self, cfg: GoFa2PrefillCfg, dep: GoSig) -> GoSig:
        fl = ctypes.c_double(0.0)
        if dep.target:
            return self.lib.go_emit_flash_attn_prefill_mme(
                self.handle, self.graph, ctypes.byref(cfg), ctypes.byref(dep), 1, ctypes.byref(fl)
            )
        return self.lib.go_emit_flash_attn_prefill_mme(
            self.handle, self.graph, ctypes.byref(cfg), None, 0, ctypes.byref(fl)
        )

    def emit_moe_prefill_fp8_blk(self, cfg: GoMoePrefillFp8BlkCfg, dep: GoSig) -> GoSig:
        if dep.target:
            return self.lib.go_emit_moe_prefill_fp8_blk_mme(
                self.handle, self.graph, ctypes.byref(cfg), ctypes.byref(dep), 1
            )
        return self.lib.go_emit_moe_prefill_fp8_blk_mme(
            self.handle, self.graph, ctypes.byref(cfg), None, 0
        )

    def emit_mrope_3d(self, cfg: GoMrope3dCfg, dep: GoSig) -> GoSig:
        if dep.target:
            return self.lib.go_emit_mrope_3d(self.handle, self.graph, ctypes.byref(cfg), ctypes.byref(dep), 1)
        return self.lib.go_emit_mrope_3d(self.handle, self.graph, ctypes.byref(cfg), None, 0)

    def emit_vit_block(self, cfg: GoVitBlockCfg, dep: GoSig) -> GoSig:
        fl = ctypes.c_double(0.0)
        if dep.target:
            return self.lib.go_emit_vit_block(
                self.handle, self.graph, ctypes.byref(cfg), ctypes.byref(dep), 1, ctypes.byref(fl)
            )
        return self.lib.go_emit_vit_block(
            self.handle, self.graph, ctypes.byref(cfg), None, 0, ctypes.byref(fl)
        )

    def maybe_flush(
        self,
        sig: GoSig,
        sob_limit: int = 900,
        mon_gap_limit: int = 768,
        force: int = 0,
        timeout_sec: int = 60,
    ) -> Tuple[GoSig, float]:
        us = ctypes.c_double(0.0)
        rc = self.lib.go_graph_maybe_flush(
            self.handle,
            self.graph,
            ctypes.byref(sig),
            int(sob_limit),
            int(mon_gap_limit),
            int(force),
            int(timeout_sec),
            ctypes.byref(us),
        )
        if rc < 0:
            raise RuntimeError(f"go_graph_maybe_flush failed (rc={rc})")
        return sig, float(us.value)

    def plan_exec(self, plan_ptr: int, timeout_sec: int = 60) -> float:
        us = ctypes.c_double(0.0)
        rc = self.lib.go_plan_exec(self.handle, ctypes.c_void_p(plan_ptr), timeout_sec, ctypes.byref(us))
        if rc != 0:
            err = (self.lib.go_last_error() or b"").decode("utf-8", errors="ignore")
            raise RuntimeError(f"go_plan_exec failed (rc={rc}): {err}")
        return float(us.value)

    def register_plan(self, plan_ptr: int) -> int:
        self._plans.append(plan_ptr)
        return plan_ptr

    def run_once(self, wait_sig: GoSig, timeout_sec: int = 60) -> float:
        us = ctypes.c_double(0.0)
        if not wait_sig.target:
            return 0.0
        rc = self.lib.go_graph_run_once(
            self.handle, self.graph, ctypes.byref(wait_sig), 1, timeout_sec, ctypes.byref(us)
        )
        if rc != 0:
            err = (self.lib.go_last_error() or b"").decode("utf-8", errors="ignore")
            raise RuntimeError(f"go_graph_run_once failed (rc={rc}): {err}")
        return float(us.value)

    def close(self) -> None:
        if self.handle:
            for p in list(self._plans):
                self.lib.go_plan_destroy(self.handle, ctypes.c_void_p(p))
            self._plans.clear()
            if self.graph:
                self.lib.go_graph_destroy(self.graph)
                self.graph = None
            for va in list(self._allocs):
                self.lib.go_free(self.handle, va)
            self._allocs.clear()
            self.lib.go_close(self.handle)
            self.handle = None

    def __enter__(self) -> "GaudiOpenDevice":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
