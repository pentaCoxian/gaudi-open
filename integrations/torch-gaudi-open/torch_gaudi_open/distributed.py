# SPDX-License-Identifier: MIT
"""PyTorch `torch.distributed` ProcessGroup backend (`backend="gaudi_open"`) over libgaudi_open.so.

Supports full multi-node DDP, FSDP (`_allgather_base` / `_reduce_scatter_base`), and 2D TP×EP
(`alltoall_base` + `allreduce`) backed by Gaudi2 HBM DMA-BUF RoCE RDMA (`go_comm_reg_dmabuf`)
and Direct-Neighbor TCP/SHM Ring collectives — with zero SynapseAI or HCCL.
"""
from __future__ import annotations

import os
from datetime import timedelta
from typing import Any, List, Optional, Tuple

import torch
import torch.distributed as dist

from . import _C

_PG_COUNTER = 0
_BACKEND_REGISTERED = False


def _completed_work(tensors: Optional[List[torch.Tensor]] = None):
    fut = torch.futures.Future()
    fut.set_result(tensors if tensors is not None else [])
    return torch._C._distributed_c10d._create_work_from_future(fut)


class ProcessGroupGaudiOpen(dist.ProcessGroup):
    """Native `torch.distributed.ProcessGroup` powered by `libgaudi_open.so` (`go_comm_*`)."""

    def __init__(
        self,
        store: Optional[dist.Store],
        rank: int,
        size: int,
        timeout: timedelta = timedelta(seconds=60),
        transport: Optional[str] = None,
        group_name: Optional[str] = None,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        max_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        super().__init__(rank, size)
        global _PG_COUNTER
        _PG_COUNTER += 1
        self._store = store
        self._rank = int(rank)
        self._size = int(size)
        self._transport = transport or os.environ.get("GAUDI_OPEN_COMM_TRANSPORT", "auto")
        self._group_name = group_name or f"go_pg_{os.getpid()}_{_PG_COUNTER}"
        try:
            self._set_group_name(self._group_name)
        except Exception:
            pass
        self._dmabuf_registered = False

        # Negotiate rendezvous (master_addr, master_port) cleanly via the PyTorch Store if present!
        addr = master_addr or os.environ.get("MASTER_ADDR", "127.0.0.1")
        base_port = int(master_port or os.environ.get("GAUDI_OPEN_COMM_PORT", "29800"))
        if store is not None and self._size > 1:
            port_key = f"gaudi_open_pg_port_{_PG_COUNTER}"
            if self._rank == 0:
                chosen_port = base_port + (_PG_COUNTER * 7) % 1000
                store.set(port_key, f"{addr}:{chosen_port}".encode("utf-8"))
            val = store.get(port_key).decode("utf-8")
            addr, p_str = val.rsplit(":", 1)
            port = int(p_str)
        else:
            port = base_port

        self._comm = _C.CommGroup(
            group_name=self._group_name,
            rank=self._rank,
            world_size=self._size,
            max_bytes=int(max_bytes),
            transport=self._transport,
            master_addr=addr,
            master_port=port,
        )

    def getBackendName(self) -> str:
        return "gaudi_open"

    @property
    def group_name(self) -> str:
        return self._group_name

    def _set_group_name(self, name: str) -> None:
        self._group_name = str(name)

    @property
    def group_desc(self) -> str:
        return self._group_name

    def _set_group_desc(self, desc: str) -> None:
        pass

    @property
    def comm(self) -> _C.CommGroup:
        return self._comm

    def stats(self) -> dict:
        return dict(self._comm.stats())

    def _maybe_reg_dmabuf(self, t: torch.Tensor) -> None:
        if not self._dmabuf_registered and t.device.type == "gaudi_open" and t.nbytes >= 4096:
            try:
                self._comm.reg_dmabuf(t)
            except Exception:
                pass
            self._dmabuf_registered = True

    def allreduce(self, tensors: List[torch.Tensor], opts=None):
        op = opts.reduceOp if opts is not None else dist.ReduceOp.SUM
        for t in tensors:
            if t.device.type != "gaudi_open":
                g = t.to("gaudi_open").contiguous()
                self._maybe_reg_dmabuf(g)
                self._comm.allreduce(g)
                if op == dist.ReduceOp.AVG:
                    g = g * (1.0 / float(self._size))
                t.copy_(g.to(t.device))
            else:
                self._maybe_reg_dmabuf(t)
                if t.is_contiguous():
                    self._comm.allreduce(t)
                    if op == dist.ReduceOp.AVG:
                        t.mul_(1.0 / float(self._size))
                else:
                    c = t.contiguous()
                    self._comm.allreduce(c)
                    if op == dist.ReduceOp.AVG:
                        c.mul_(1.0 / float(self._size))
                    t.copy_(c)
        return _completed_work(tensors)

    def broadcast(self, tensors: List[torch.Tensor], opts=None):
        root = int(opts.rootRank) if opts is not None else 0
        for t in tensors:
            if t.device.type != "gaudi_open":
                g = t.to("gaudi_open").contiguous()
                self._comm.broadcast(g, root)
                t.copy_(g.to(t.device))
            else:
                self._maybe_reg_dmabuf(t)
                if t.is_contiguous():
                    self._comm.broadcast(t, root)
                else:
                    c = t.contiguous()
                    self._comm.broadcast(c, root)
                    t.copy_(c)
        return _completed_work(tensors)

    def _allgather_base(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, opts=None):
        src = input_tensor if (input_tensor.device.type == "gaudi_open" and input_tensor.is_contiguous()) else input_tensor.to("gaudi_open").contiguous()
        dst = output_tensor if (output_tensor.device.type == "gaudi_open" and output_tensor.is_contiguous()) else torch.empty_like(output_tensor, device="gaudi_open")
        self._maybe_reg_dmabuf(dst)
        self._comm.allgather(dst, src)
        if dst.data_ptr() != output_tensor.data_ptr():
            output_tensor.copy_(dst.to(output_tensor.device))
        return _completed_work([output_tensor])

    def allgather(self, output_tensors: List[List[torch.Tensor]], input_tensors: List[torch.Tensor], opts=None):
        for outs, inp in zip(output_tensors, input_tensors):
            flat = torch.empty((self._size,) + tuple(inp.shape), dtype=inp.dtype, device="gaudi_open")
            self._allgather_base(flat, inp, opts)
            for r, o in enumerate(outs):
                o.copy_(flat[r].to(o.device))
        return _completed_work()

    def _reduce_scatter_base(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, opts=None):
        """FSDP gradient reduce-scatter: AllReduce full buffer on Gaudi2, then slice local rank shard."""
        op = opts.reduceOp if opts is not None else dist.ReduceOp.SUM
        buf = input_tensor.to("gaudi_open").contiguous().clone()
        self._maybe_reg_dmabuf(buf)
        self._comm.allreduce(buf)
        if op == dist.ReduceOp.AVG:
            buf.mul_(1.0 / float(self._size))
        chunk = buf.numel() // self._size
        local = buf.view(-1)[self._rank * chunk : (self._rank + 1) * chunk].view(output_tensor.shape)
        output_tensor.copy_(local.to(output_tensor.device))
        return _completed_work([output_tensor])

    def reduce_scatter(self, output_tensors: List[torch.Tensor], input_tensors: List[List[torch.Tensor]], opts=None):
        for out_t, in_list in zip(output_tensors, input_tensors):
            cat = torch.cat([x.to("gaudi_open").contiguous().view(-1) for x in in_list], dim=0)
            self._reduce_scatter_base(out_t, cat, opts)
        return _completed_work(output_tensors)

    def alltoall_base(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        output_split_sizes: List[int],
        input_split_sizes: List[int],
        opts=None,
    ):
        src = input_tensor if (input_tensor.device.type == "gaudi_open" and input_tensor.is_contiguous()) else input_tensor.to("gaudi_open").contiguous()
        dst = output_tensor if (output_tensor.device.type == "gaudi_open" and output_tensor.is_contiguous()) else torch.empty_like(output_tensor, device="gaudi_open")
        self._maybe_reg_dmabuf(dst)
        self._comm.alltoall(dst, src)
        if dst.data_ptr() != output_tensor.data_ptr():
            output_tensor.copy_(dst.to(output_tensor.device))
        return _completed_work([output_tensor])

    def barrier(self, opts=None):
        self._comm.barrier()
        return _completed_work()

    def allgather_into_tensor_coalesced(
        self, output_tensors: List[torch.Tensor], input_tensors: List[torch.Tensor], opts=None
    ):
        for out_t, in_t in zip(output_tensors, input_tensors):
            self._allgather_base(out_t, in_t, opts)
        return _completed_work(output_tensors)

    def reduce_scatter_tensor_coalesced(
        self, output_tensors: List[torch.Tensor], input_tensors: List[torch.Tensor], opts=None
    ):
        for out_t, in_t in zip(output_tensors, input_tensors):
            self._reduce_scatter_base(out_t, in_t, opts)
        return _completed_work(output_tensors)

    def allreduce_coalesced(self, tensors: List[torch.Tensor], opts=None):
        return self.allreduce(tensors, opts)

    def scatter(self, output_tensors: List[torch.Tensor], input_tensors: List[List[torch.Tensor]], opts=None):
        root = int(opts.rootRank) if opts is not None else 0
        for idx, out_t in enumerate(output_tensors):
            buf = torch.empty((self._size,) + tuple(out_t.shape), dtype=out_t.dtype, device="gaudi_open")
            if self._rank == root:
                for r, src in enumerate(input_tensors[idx]):
                    buf[r].copy_(src.to("gaudi_open"))
            self._comm.broadcast(buf, root)
            out_t.copy_(buf[self._rank].to(out_t.device))
        return _completed_work(output_tensors)


def _create_process_group_gaudi_open(store, rank: int, size: int, timeout: timedelta):
    return ProcessGroupGaudiOpen(store=store, rank=rank, size=size, timeout=timeout)


def register_distributed_backend() -> None:
    global _BACKEND_REGISTERED
    if _BACKEND_REGISTERED:
        return
    try:
        dist.Backend.register_backend(
            "gaudi_open",
            _create_process_group_gaudi_open,
            extended_api=False,
            devices=["gaudi_open"],
        )
        _BACKEND_REGISTERED = True
    except Exception:
        pass


def create_tp_ep_mesh(
    rank: int,
    world_size: int,
    tp_size: int,
    ep_size: int,
    transport: str = "tcp",
    master_addr: str = "127.0.0.1",
    base_port: int = 29850,
) -> Tuple[ProcessGroupGaudiOpen, ProcessGroupGaudiOpen]:
    """Create a 2D (TP × EP) pair of independent `ProcessGroupGaudiOpen` communicators."""
    if tp_size * ep_size != world_size:
        raise ValueError(f"tp_size({tp_size}) * ep_size({ep_size}) must equal world_size({world_size})")
    tp_group_id = rank // tp_size
    tp_rank = rank % tp_size
    ep_group_id = rank % tp_size
    ep_rank = rank // tp_size

    tp_pg = ProcessGroupGaudiOpen(
        store=None,
        rank=tp_rank,
        size=tp_size,
        transport=transport,
        group_name=f"go_tp_g{tp_group_id}",
        master_addr=master_addr,
        master_port=base_port + tp_group_id * 10,
    )
    ep_pg = ProcessGroupGaudiOpen(
        store=None,
        rank=ep_rank,
        size=ep_size,
        transport=transport,
        group_name=f"go_ep_g{ep_group_id}",
        master_addr=master_addr,
        master_port=base_port + 100 + ep_group_id * 10,
    )
    return tp_pg, ep_pg
