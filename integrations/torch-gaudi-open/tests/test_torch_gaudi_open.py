# SPDX-License-Identifier: MIT
"""Silicon verification suite for experimental PyTorch PrivateUse1 (torch.gaudi_open) backend."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_gaudi_open


def main() -> None:
    print("=== torch.gaudi_open PrivateUse1 Hardware Self-Test ===")
    assert torch.gaudi_open.is_available(), "gaudi_open device not available"
    assert torch.gaudi_open.device_count() >= 1
    name = torch.gaudi_open.get_device_name(0)
    tel = torch.gaudi_open.get_telemetry(0)
    roce = torch.gaudi_open.get_roce_info(0)
    print(f"[INFO] Device: {name} | {tel['power_mw']} mW | {tel['temp_c']} C | RoCE={roce.get('dev_name')}:{roce.get('active_ports')}/{roce.get('num_ports')}")

    # 1. HBM allocation + PDMA H2D / D2D / D2H
    torch.manual_seed(0)
    a_cpu = torch.randn(128, 256, dtype=torch.bfloat16)
    b_cpu = torch.randn(256, 512, dtype=torch.bfloat16)
    a_go = a_cpu.to("gaudi_open")
    b_go = b_cpu.to("gaudi_open")
    assert str(a_go.device) == "gaudi_open:0"
    assert torch.equal(a_go.cpu(), a_cpu)
    assert torch.equal(a_go.clone().cpu(), a_cpu)
    print(f"[PASS] 1. HBM Allocator + PDMA H2D/D2D/D2H (allocated={torch.gaudi_open.memory_allocated()} B)")

    # 2. 4-DCORE MME GEMM (BF16, FP16, FP32, and Batched BMM)
    c_bf16 = torch.mm(a_go, b_go)
    ref_bf16 = torch.mm(a_cpu.float(), b_cpu.float()).bfloat16()
    err_bf16 = (c_bf16.cpu().float() - ref_bf16.float()).abs().max().item()
    assert err_bf16 < 0.25, f"BF16 mm err={err_bf16}"

    c_f32 = torch.mm(a_cpu.float().to("gaudi_open"), b_cpu.float().to("gaudi_open"))
    err_f32 = (c_f32.cpu() - torch.mm(a_cpu.float(), b_cpu.float())).abs().max().item()
    assert err_f32 < 1e-3, f"FP32 mm err={err_f32}"

    ba_cpu = torch.randn(4, 64, 128, dtype=torch.bfloat16)
    bb_cpu = torch.randn(4, 128, 64, dtype=torch.bfloat16)
    bc_go = torch.bmm(ba_cpu.to("gaudi_open"), bb_cpu.to("gaudi_open"))
    err_bmm = (bc_go.cpu().float() - torch.bmm(ba_cpu.float(), bb_cpu.float())).abs().max().item()
    assert err_bmm < 0.25, f"BMM err={err_bmm}"
    print(f"[PASS] 2. 4-DCORE MME GEMM (BF16 err={err_bf16:.4f}, FP32 err={err_f32:.6f}, BMM err={err_bmm:.4f})")

    # 3. 24-TPC Pure-ALU Ops (binops, unary, softmax, embedding, rms_norm)
    x_cpu = torch.randn(16, 256, dtype=torch.float32)
    y_cpu = torch.randn(16, 256, dtype=torch.float32)
    x_go, y_go = x_cpu.to("gaudi_open"), y_cpu.to("gaudi_open")
    assert ( (x_go + y_go).cpu() - (x_cpu + y_cpu) ).abs().max().item() < 1e-5
    assert ( (x_go * y_go).cpu() - (x_cpu * y_cpu) ).abs().max().item() < 1e-5
    assert ( F.silu(x_go).cpu() - F.silu(x_cpu) ).abs().max().item() < 1e-4
    assert ( F.gelu(x_go, approximate="tanh").cpu() - F.gelu(x_cpu, approximate="tanh") ).abs().max().item() < 1e-3
    assert ( F.relu(x_go).cpu() - F.relu(x_cpu) ).abs().max().item() < 1e-5
    assert ( F.softmax(x_go, dim=-1).cpu() - F.softmax(x_cpu, dim=-1) ).abs().max().item() < 1e-4

    w_rms = torch.randn(256, dtype=torch.float32)
    rms_go = F.rms_norm(x_go, (256,), w_rms.to("gaudi_open"), 1e-6)
    rms_ref = F.rms_norm(x_cpu, (256,), w_rms, 1e-6)
    assert (rms_go.cpu() - rms_ref).abs().max().item() < 1e-4

    emb = nn.Embedding(1024, 256).to(torch.bfloat16)
    ids = torch.tensor([3, 17, 511, 1000], dtype=torch.long)
    emb_ref = emb(ids).float()
    emb_go = emb.to("gaudi_open")(ids.to("gaudi_open")).cpu().float()
    assert (emb_go - emb_ref).abs().max().item() < 1e-3
    print("[PASS] 3. 24-TPC Pure-ALU Ops (add, mul, silu, gelu, relu, softmax, rms_norm, embedding)")

    # 4. End-to-End PyTorch nn.Module SwiGLU MLP Block on Gaudi2!
    class SwiGLUBlock(nn.Module):
        def __init__(self, d=256, h=512):
            super().__init__()
            self.norm_w = nn.Parameter(torch.ones(d))
            self.w_gate = nn.Linear(d, h, bias=False)
            self.w_up = nn.Linear(d, h, bias=False)
            self.w_down = nn.Linear(h, d, bias=True)

        def forward(self, x):
            xn = F.rms_norm(x, (x.shape[-1],), self.norm_w, 1e-6)
            return x + self.w_down(F.silu(self.w_gate(xn)) * self.w_up(xn))

    torch.manual_seed(7)
    blk_cpu = SwiGLUBlock(256, 512).to(torch.bfloat16)
    inp_cpu = torch.randn(32, 256, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_out = blk_cpu(inp_cpu).float()
        blk_go = blk_cpu.to("gaudi_open")
        got_out = blk_go(inp_cpu.to("gaudi_open")).cpu().float()
    cos = F.cosine_similarity(ref_out.flatten(), got_out.flatten(), dim=0).item()
    max_d = (ref_out - got_out).abs().max().item()
    assert cos > 0.9995, f"SwiGLUBlock cos={cos}"

    stats = torch_gaudi_open._C.get_stats()
    assert stats["mme_calls"] >= 5 and stats["tpc_calls"] >= 10
    clean, bad = torch.gaudi_open.audit_zero_synapse()
    assert clean, f"Forbidden closed libs loaded: {bad}"
    print(f"[PASS] 4. nn.Module SwiGLUBlock on torch.gaudi_open (cos={cos:.6f}, max_diff={max_d:.4f} | mme={stats['mme_calls']}, tpc={stats['tpc_calls']}, pdma={stats['pdma_calls']}, 0 SynapseAI libs!)")
    print("=== ALL torch.gaudi_open PRIVATEUSE1 TESTS PASSED! ===")


if __name__ == "__main__":
    main()
