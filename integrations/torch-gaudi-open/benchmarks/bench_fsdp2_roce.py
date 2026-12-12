#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PyTorch FSDP2 / DTensor & Multi-Rank RoCE DMA-BUF Benchmark for Intel Gaudi2 (HL-225)."""

from __future__ import annotations

import os
import threading
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

import torch_gaudi_open
from torch_gaudi_open import _C
from torch_gaudi_open.distributed import ProcessGroupGaudiOpen
from torch_gaudi_open.fsdp2 import apply_fsdp2, init_device_mesh_gaudi_open, inject_lora


class LlamaBlock(nn.Module):
    def __init__(self, hidden: int = 512, inter: int = 1024):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.w_gate = nn.Linear(hidden, inter, bias=False)
        self.w_up = nn.Linear(hidden, inter, bias=False)
        self.w_down = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.o_proj(F.silu(self.q_proj(x)) * self.v_proj(x))
        return h + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


def bench_fsdp2_and_dtensor() -> None:
    print("=== [1] PyTorch Native DeviceMesh + DTensor + FSDP2 (fully_shard) on Gaudi2 ===")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29640"
    os.environ["GAUDI_OPEN_COMM_TRANSPORT"] = "tcp"
    dist.init_process_group(backend="gaudi_open", rank=0, world_size=1)
    try:
        mesh = init_device_mesh_gaudi_open((1,), mesh_dim_names=("dp",))
        x = torch.randn(16, 256, device="gaudi_open")
        dt = distribute_tensor(x, mesh, [Shard(0)])
        dt_rep = dt.redistribute(mesh, [Replicate()])
        assert isinstance(dt, DTensor) and isinstance(dt_rep, DTensor)
        print(f"  DTensor Shard->Replicate PASS: local_shape={tuple(dt.to_local().shape)}")

        torch.manual_seed(42)
        model = nn.Sequential(LlamaBlock(256, 512), LlamaBlock(256, 512)).to("gaudi_open")
        inject_lora(model, r=8, alpha=16.0)
        apply_fsdp2(model, mesh=mesh, layer_cls=LlamaBlock, reshard_after_forward=True)

        # Verify parameters are FSDP2 DTensors
        n_dt = sum(1 for p in model.parameters() if isinstance(p, DTensor))
        print(f"  FSDP2 wrapped {n_dt} DTensor parameters (LlamaBlock x2 + LoRA r=8)")
        assert n_dt > 0

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
        target = torch.randn(16, 256, device="gaudi_open")
        losses = []
        t0 = time.perf_counter()
        for _ in range(10):
            opt.zero_grad()
            y = model(x)
            loss = ((y - target) ** 2).mean()
            loss.backward()
            opt.step()
            losses.append(float(loss.cpu().item()))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        print(f"  FSDP2 LoRA Training PASS: loss {losses[0]:.4f} -> {losses[-1]:.4f} ({dt_ms:.2f} ms/step)")
        assert losses[-1] < losses[0]
    finally:
        dist.destroy_process_group()


def bench_multirank_collectives_and_roce() -> None:
    print("\n=== [2] Gaudi2 RoCE Verbs GPUDirect Stack & Multi-Rank Ring Collective Benchmark ===")
    ri = _C.roce_info()
    vi = _C.roce_probe_verbs()
    print(
        f"  RoCE NIC: dev={ri['dev_name']} ports={ri['active_ports']}/{ri['num_ports']} "
        f"@ {ri['link_speed_gbps']} Gbps (aggregate={ri['active_ports'] * ri['link_speed_gbps']} Gbps) "
        f"verbs_opened={vi['verbs_opened']} routable_gid={vi['routable_gid']} "
        f"dmabuf_mr={vi['dmabuf_mr_active']} transport={vi['transport']}"
    )

    for world_size, base_port in [(2, 29660), (8, 29680)]:
        sizes_kb = [64, 512, 4096] if world_size == 8 else [64, 512, 4096, 16384]
        results = {}

        def worker(rank: int):
            pg = ProcessGroupGaudiOpen(
                store=None,
                rank=rank,
                size=world_size,
                transport="roce",
                group_name=f"bench_roce_ring_{world_size}",
                master_addr="127.0.0.1",
                master_port=base_port,
                max_bytes=32 * 1024 * 1024,
            )
            for kb in sizes_kb:
                n = (kb * 1024) // 4
                t = torch.full((n,), float(rank + 1), dtype=torch.float32, device="gaudi_open")
                pg.allreduce([t])  # warmup + DMA-BUF registration
                pg.barrier()
                iters = 6 if (world_size == 8 or kb >= 4096) else 10
                t0 = time.perf_counter()
                for _ in range(iters):
                    pg.allreduce([t])
                el = (time.perf_counter() - t0) / iters
                if rank == 0:
                    algbw = (kb * 1024) / el / 1e9
                    busbw = algbw * 2.0 * (world_size - 1) / world_size
                    results[kb] = (el * 1000.0, algbw, busbw, pg.stats())
            pg.barrier()

        ths = [threading.Thread(target=worker, args=(r,)) for r in range(world_size)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()

        for kb in sizes_kb:
            ms, algbw, busbw, st = results[kb]
            print(
                f"  AllReduce {kb:5d} KiB ({world_size}-rank {st['transport']}, dmabuf_fd={st['dmabuf_fd']}): "
                f"{ms:6.2f} ms | algbw={algbw:.2f} GB/s | busbw={busbw:.2f} GB/s"
            )
    ok, bad = torch_gaudi_open.audit_zero_synapse()
    assert ok, f"Forbidden SynapseAI libs loaded: {bad}"
    print("  Zero-SynapseAI audit: 0 closed Intel libraries loaded")


if __name__ == "__main__":
    bench_fsdp2_and_dtensor()
    bench_multirank_collectives_and_roce()
