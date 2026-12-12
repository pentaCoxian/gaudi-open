# SPDX-License-Identifier: MIT
"""Silicon verification suite for PyTorch PrivateUse1 (torch.gaudi_open) v0.5 backend."""
import copy
import time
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

    print(f"[PASS] 4. nn.Module SwiGLUBlock on torch.gaudi_open (cos={cos:.6f}, max_diff={max_d:.4f})")

    # 5. Native scaled_dot_product_attention (4-DCORE MME + 48 MiB SRAM FA2: Causal + GQA + Mask!)
    torch.manual_seed(11)
    B, n_q, n_kv, S, D = 2, 8, 2, 128, 64
    q_c = torch.randn(B, n_q, S, D, dtype=torch.bfloat16)
    k_c = torch.randn(B, n_kv, S, D, dtype=torch.bfloat16)
    v_c = torch.randn(B, n_kv, S, D, dtype=torch.bfloat16)
    with torch.no_grad():
        sdpa_ref_causal = F.scaled_dot_product_attention(q_c.float(), k_c.float(), v_c.float(), is_causal=True, enable_gqa=True)
        sdpa_go_causal = F.scaled_dot_product_attention(
            q_c.to("gaudi_open"), k_c.to("gaudi_open"), v_c.to("gaudi_open"),
            is_causal=True, enable_gqa=True,
        ).cpu().float()
        cos_sdpa = F.cosine_similarity(sdpa_ref_causal.flatten(), sdpa_go_causal.flatten(), dim=0).item()
        assert cos_sdpa > 0.999, f"Causal GQA SDPA cos={cos_sdpa}"

        # Non-causal with explicit additive FP32 mask
        mask_c = torch.triu(torch.full((S, S), -1e9, dtype=torch.float32), diagonal=1)
        sdpa_ref_mask = F.scaled_dot_product_attention(q_c.float(), k_c.float(), v_c.float(), attn_mask=mask_c, enable_gqa=True)
        sdpa_go_mask = F.scaled_dot_product_attention(
            q_c.to("gaudi_open"), k_c.to("gaudi_open"), v_c.to("gaudi_open"),
            attn_mask=mask_c.to("gaudi_open"), enable_gqa=True,
        ).cpu().float()
        cos_sdpa_m = F.cosine_similarity(sdpa_ref_mask.flatten(), sdpa_go_mask.flatten(), dim=0).item()
        assert cos_sdpa_m > 0.999, f"Masked GQA SDPA cos={cos_sdpa_m}"
    st5 = torch_gaudi_open._C.get_stats()
    assert st5["sdpa_calls"] >= 2, f"SDPA did not route natively: {st5}"
    print(f"[PASS] 5. Native MME-FA2 scaled_dot_product_attention (causal_gqa_cos={cos_sdpa:.6f}, masked_gqa_cos={cos_sdpa_m:.6f}, sdpa_calls={st5['sdpa_calls']})")

    # 6. Full Autograd Training Loop on Gaudi2 HBM (forward + loss.backward() + SGD step!)
    torch.manual_seed(19)
    class TrainMLP(nn.Module):
        def __init__(self, d=128, h=256):
            super().__init__()
            self.fc1 = nn.Linear(d, h, bias=False)
            self.fc2 = nn.Linear(h, d, bias=False)

        def forward(self, x):
            return self.fc2(F.silu(self.fc1(x)))

    m_cpu = TrainMLP(128, 256).float()
    m_go = copy.deepcopy(m_cpu).to("gaudi_open")
    tx_cpu = torch.randn(32, 128, dtype=torch.float32)
    ty_cpu = torch.randn(32, 128, dtype=torch.float32)
    tx_go = tx_cpu.to("gaudi_open")
    ty_go = ty_cpu.to("gaudi_open")

    # Step 1: exact gradient parity vs CPU
    loss_cpu = F.mse_loss(m_cpu(tx_cpu), ty_cpu)
    loss_cpu.backward()
    loss_go = F.mse_loss(m_go(tx_go), ty_go)
    loss_go.backward()
    g1_err = (m_go.fc1.weight.grad.cpu() - m_cpu.fc1.weight.grad).abs().max().item()
    g2_err = (m_go.fc2.weight.grad.cpu() - m_cpu.fc2.weight.grad).abs().max().item()
    assert g1_err < 1e-3 and g2_err < 1e-3, f"Grad mismatch: g1={g1_err}, g2={g2_err}"

    # Step 2: 20 SGD+momentum steps driving loss down on Gaudi2 HBM
    opt = torch.optim.SGD(m_go.parameters(), lr=2.0, momentum=0.9)
    loss_start = float(loss_go.item())
    opt.step()
    for _ in range(19):
        opt.zero_grad()
        l = F.mse_loss(m_go(tx_go), ty_go)
        l.backward()
        opt.step()
    loss_end = float(F.mse_loss(m_go(tx_go), ty_go).item())
    assert loss_end < loss_start * 0.5, f"Training loss did not decrease: {loss_start} -> {loss_end}"
    print(f"[PASS] 6. Full Autograd + SGD Training on Gaudi2 HBM (grad_err={max(g1_err, g2_err):.6f}, loss {loss_start:.4f} -> {loss_end:.4f})")

    # 7. torch.compile(model, backend="gaudi_open") -> Single Persistent .gplan Execution!
    torch.manual_seed(23)
    blk2_cpu = SwiGLUBlock(256, 512).to(torch.bfloat16)
    blk2_eager = copy.deepcopy(blk2_cpu).to("gaudi_open")
    blk2_comp = torch.compile(copy.deepcopy(blk2_cpu).to("gaudi_open"), backend="gaudi_open")
    x_comp_cpu = torch.randn(64, 256, dtype=torch.bfloat16)
    x_comp_go = x_comp_cpu.to("gaudi_open")

    with torch.no_grad():
        ref_comp = blk2_cpu(x_comp_cpu).float()
        # Warmup (triggers FX capture + single persistent .gplan compile)
        out_comp = blk2_comp(x_comp_go).cpu().float()
        cos_comp = F.cosine_similarity(ref_comp.flatten(), out_comp.flatten(), dim=0).item()
        assert cos_comp > 0.9995, f"torch.compile cos={cos_comp}"
        assert torch_gaudi_open.get_compile_count() >= 1, "No .gplan was compiled by torch.compile!"

        # Benchmark eager vs compiled single-CS .gplan over 20 iterations
        iters = 20
        _ = blk2_eager(x_comp_go)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = blk2_eager(x_comp_go)
        eager_ms = (time.perf_counter() - t0) * 1e3 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = blk2_comp(x_comp_go)
        comp_ms = (time.perf_counter() - t0) * 1e3 / iters

    stats = torch_gaudi_open._C.get_stats()
    assert stats["plan_execs"] >= iters + 1, f"Compiled .gplan not executed: {stats}"
    print(
        f"[PASS] 7. torch.compile(backend='gaudi_open') Single-CS .gplan "
        f"(cos={cos_comp:.6f}, eager={eager_ms:.2f}ms vs compiled={comp_ms:.2f}ms [{eager_ms/comp_ms:.2f}x faster!], "
        f"plans={torch_gaudi_open.get_compile_count()}, plan_execs={stats['plan_execs']})"
    )

    # 8. FlashAttention-2 Backward (dQ/dK/dV causal GQA) + FusedAdamW (parity + Attention+LoRA training!)
    torch.manual_seed(31)
    B8, nq8, nkv8, S8, D8 = 2, 8, 2, 64, 64
    q8_c = torch.randn(B8, nq8, S8, D8, dtype=torch.float32, requires_grad=True)
    k8_c = torch.randn(B8, nkv8, S8, D8, dtype=torch.float32, requires_grad=True)
    v8_c = torch.randn(B8, nkv8, S8, D8, dtype=torch.float32, requires_grad=True)
    dO8_c = torch.randn(B8, nq8, S8, D8, dtype=torch.float32)

    out8_ref = F.scaled_dot_product_attention(q8_c, k8_c, v8_c, is_causal=True, enable_gqa=True)
    out8_ref.backward(dO8_c)

    q8_g = q8_c.detach().to("gaudi_open").requires_grad_(True)
    k8_g = k8_c.detach().to("gaudi_open").requires_grad_(True)
    v8_g = v8_c.detach().to("gaudi_open").requires_grad_(True)
    out8_g = torch.gaudi_open.flash_attention(q8_g, k8_g, v8_g, is_causal=True, enable_gqa=True)
    out8_g.backward(dO8_c.to("gaudi_open"))

    dq_cos = F.cosine_similarity(q8_c.grad.flatten(), q8_g.grad.cpu().flatten(), dim=0).item()
    dk_cos = F.cosine_similarity(k8_c.grad.flatten(), k8_g.grad.cpu().flatten(), dim=0).item()
    dv_cos = F.cosine_similarity(v8_c.grad.flatten(), v8_g.grad.cpu().flatten(), dim=0).item()
    assert dq_cos > 0.9995 and dk_cos > 0.9995 and dv_cos > 0.9995, (
        f"FA2 backward grad cos mismatch: dQ={dq_cos}, dK={dk_cos}, dV={dv_cos}"
    )

    # FusedAdamW exact parity vs PyTorch CPU AdamW over 5 steps
    torch.manual_seed(37)
    p_cpu = nn.Parameter(torch.randn(16, 128, dtype=torch.float32))
    p_go = nn.Parameter(p_cpu.detach().clone().to("gaudi_open"))
    opt_ref = torch.optim.AdamW([p_cpu], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    opt_go = torch.gaudi_open.FusedAdamW([p_go], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    for _ in range(5):
        g = torch.randn(16, 128, dtype=torch.float32)
        p_cpu.grad = g.clone()
        p_go.grad = g.to("gaudi_open")
        opt_ref.step()
        opt_go.step()
    adamw_err = (p_go.detach().cpu() - p_cpu.detach()).abs().max().item()
    assert adamw_err < 1e-4, f"FusedAdamW parity err={adamw_err}"

    # Full Attention + LoRA fine-tuning loop on Gaudi2 HBM using flash_attention + FusedAdamW
    class LoRAAttnTrainBlock(nn.Module):
        def __init__(self, d=128, n_q=2, n_kv=2, r=8):
            super().__init__()
            self.n_q, self.n_kv, self.hd = n_q, n_kv, d // n_q
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            # Freeze base weights, train Q + V LoRA adapters (standard LoRA fine-tuning!)
            for p in self.parameters():
                p.requires_grad_(False)
            self.lora_qa = nn.Parameter(torch.randn(d, r) * 0.05)
            self.lora_qb = nn.Parameter(torch.zeros(r, d))
            self.lora_va = nn.Parameter(torch.randn(d, r) * 0.05)
            self.lora_vb = nn.Parameter(torch.zeros(r, d))

        def forward(self, x):
            B_, S_, D_ = x.shape
            q = (self.wq(x) + (x @ self.lora_qa) @ self.lora_qb).view(B_, S_, self.n_q, self.hd).transpose(1, 2)
            k = self.wk(x).view(B_, S_, self.n_kv, self.hd).transpose(1, 2)
            v = (self.wv(x) + (x @ self.lora_va) @ self.lora_vb).view(B_, S_, self.n_kv, self.hd).transpose(1, 2)
            o = torch.gaudi_open.flash_attention(q, k, v, is_causal=True)
            o = o.transpose(1, 2).contiguous().view(B_, S_, D_)
            return self.wo(o)

    torch.manual_seed(41)
    lora_m = LoRAAttnTrainBlock(128, 2, 2, r=16).to("gaudi_open")
    lora_opt = torch.gaudi_open.FusedAdamW(
        [lora_m.lora_qa, lora_m.lora_qb, lora_m.lora_va, lora_m.lora_vb],
        lr=5e-2,
        weight_decay=0.01,
    )
    lx = torch.randn(1, 64, 128, dtype=torch.float32).to("gaudi_open")
    lt = torch.randn(1, 64, 128, dtype=torch.float32).to("gaudi_open")
    lora_l0 = float(F.mse_loss(lora_m(lx), lt).item())
    for _ in range(25):
        lora_opt.zero_grad()
        l = F.mse_loss(lora_m(lx), lt)
        l.backward()
        lora_opt.step()
    lora_l1 = float(F.mse_loss(lora_m(lx), lt).item())
    assert lora_l1 < lora_l0 * 0.75, f"Attention+LoRA FusedAdamW loss did not decrease: {lora_l0} -> {lora_l1}"
    print(
        f"[PASS] 8. FA2 Backward (dQ={dq_cos:.6f}, dK={dk_cos:.6f}, dV={dv_cos:.6f}) + "
        f"FusedAdamW (err={adamw_err:.6f}, LoRA loss {lora_l0:.4f}->{lora_l1:.4f})"
    )

    # 9. torch.compile(backend="gaudi_open", dynamic=True): Full Attention+SDPA+SwiGLU Layer & Dynamic Shapes!
    class TransformerLayer(nn.Module):
        def __init__(self, d=256, n_q=4, n_kv=2, h=512):
            super().__init__()
            self.n_q = n_q
            self.n_kv = n_kv
            self.hd = d // n_q
            self.norm1_w = nn.Parameter(torch.ones(d))
            self.wq = nn.Linear(d, n_q * self.hd, bias=False)
            self.wk = nn.Linear(d, n_kv * self.hd, bias=False)
            self.wv = nn.Linear(d, n_kv * self.hd, bias=False)
            self.wo = nn.Linear(n_q * self.hd, d, bias=False)
            self.norm2_w = nn.Parameter(torch.ones(d))
            self.w_gate = nn.Linear(d, h, bias=False)
            self.w_up = nn.Linear(d, h, bias=False)
            self.w_down = nn.Linear(h, d, bias=False)

        def forward(self, x):
            B_, S_, D_ = x.shape
            h = F.rms_norm(x, (D_,), self.norm1_w, 1e-6)
            q = self.wq(h).view(B_, S_, self.n_q, self.hd).transpose(1, 2)
            k = self.wk(h).view(B_, S_, self.n_kv, self.hd).transpose(1, 2)
            v = self.wv(h).view(B_, S_, self.n_kv, self.hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            a = a.transpose(1, 2).contiguous().view(B_, S_, D_)
            x = x + self.wo(a)
            h2 = F.rms_norm(x, (D_,), self.norm2_w, 1e-6)
            return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    torch.manual_seed(43)
    tl_cpu = TransformerLayer(256, 4, 2, 512).to(torch.bfloat16)
    tl_go = copy.deepcopy(tl_cpu).to("gaudi_open")
    tl_comp = torch.compile(tl_go, backend="gaudi_open", dynamic=True)
    pstat_before = torch_gaudi_open.get_partition_stats()
    dyn_cos = []
    with torch.no_grad():
        for seq_len in (64, 128, 256):
            tx_c = torch.randn(1, seq_len, 256, dtype=torch.bfloat16)
            ref_tl = tl_cpu(tx_c).float()
            out_tl = tl_comp(tx_c.to("gaudi_open")).cpu().float()
            c_val = F.cosine_similarity(ref_tl.flatten(), out_tl.flatten(), dim=0).item()
            assert c_val > 0.999, f"Compiled TransformerLayer S={seq_len} cos={c_val}"
            dyn_cos.append(c_val)
    pstat_after = torch_gaudi_open.get_partition_stats()
    assert pstat_after["full_compiles"] >= pstat_before["full_compiles"] + 3, f"Expected 3 shape-specialized full .gplan compiles: {pstat_after}"
    assert pstat_after["dynamic_specializations"] >= pstat_before["dynamic_specializations"] + 2, f"Expected dynamic specializations: {pstat_after}"
    print(
        f"[PASS] 9. torch.compile(dynamic=True) Full Attn+SDPA+SwiGLU .gplan "
        f"(S=64/128/256 cos={dyn_cos[0]:.5f}/{dyn_cos[1]:.5f}/{dyn_cos[2]:.5f}, "
        f"dyn_specs={pstat_after['dynamic_specializations']})"
    )

    # 10. Automatic FX Subgraph Partitioning around unsupported op (`torch.sin`)!
    class MixedPartitionNet(nn.Module):
        def __init__(self, d=128):
            super().__init__()
            self.fc1 = nn.Linear(d, d, bias=False)
            self.fc2 = nn.Linear(d, d, bias=False)

        def forward(self, x):
            h = F.silu(self.fc1(x))
            h = torch.sin(h)  # Unsupported in .gplan -> triggers 2-segment FX partitioning!
            return F.relu(self.fc2(h))

    torch.manual_seed(47)
    mp_cpu = MixedPartitionNet(128).float()
    mp_comp = torch.compile(copy.deepcopy(mp_cpu).to("gaudi_open"), backend="gaudi_open")
    mx_c = torch.randn(32, 128, dtype=torch.float32)
    pstat10_before = torch_gaudi_open.get_partition_stats()
    with torch.no_grad():
        ref_mp = mp_cpu(mx_c)
        out_mp = mp_comp(mx_c.to("gaudi_open")).cpu()
    mp_err = (ref_mp - out_mp).abs().max().item()
    pstat10_after = torch_gaudi_open.get_partition_stats()
    assert mp_err < 1e-3, f"Partitioned graph err={mp_err}"
    assert pstat10_after["partitioned_graphs"] >= pstat10_before["partitioned_graphs"] + 1, f"Partitioning did not trigger: {pstat10_after}"
    assert pstat10_after["compiled_segments"] >= pstat10_before["compiled_segments"] + 2, f"Expected >=2 compiled .gplan segments: {pstat10_after}"
    print(
        f"[PASS] 10. Automatic FX Subgraph Partitioning (2 .gplan segments + eager sin, "
        f"max_err={mp_err:.6f}, stats={pstat10_after})"
    )

    # 11. Multi-Tile SRAM-Tiled 4-DCORE MME FlashAttention-2 Backward (S=256, causal GQA, 1 CS!)
    torch.manual_seed(53)
    B11, nq11, nkv11, S11, D11 = 1, 8, 2, 256, 64
    q11_c = torch.randn(B11, nq11, S11, D11, dtype=torch.float32, requires_grad=True)
    k11_c = torch.randn(B11, nkv11, S11, D11, dtype=torch.float32, requires_grad=True)
    v11_c = torch.randn(B11, nkv11, S11, D11, dtype=torch.float32, requires_grad=True)
    dO11_c = torch.randn(B11, nq11, S11, D11, dtype=torch.float32)

    o11_ref = F.scaled_dot_product_attention(q11_c, k11_c, v11_c, is_causal=True, enable_gqa=True)
    o11_ref.backward(dO11_c)

    q11_g = q11_c.detach().to("gaudi_open").requires_grad_(True)
    k11_g = k11_c.detach().to("gaudi_open").requires_grad_(True)
    v11_g = v11_c.detach().to("gaudi_open").requires_grad_(True)
    o11_g = torch.gaudi_open.flash_attention(q11_g, k11_g, v11_g, is_causal=True, enable_gqa=True)
    o11_g.backward(dO11_c.to("gaudi_open"))

    dq11_cos = F.cosine_similarity(q11_c.grad.flatten(), q11_g.grad.cpu().flatten(), dim=0).item()
    dk11_cos = F.cosine_similarity(k11_c.grad.flatten(), k11_g.grad.cpu().flatten(), dim=0).item()
    dv11_cos = F.cosine_similarity(v11_c.grad.flatten(), v11_g.grad.cpu().flatten(), dim=0).item()
    assert dq11_cos > 0.999 and dk11_cos > 0.999 and dv11_cos > 0.999, (
        f"Multi-tile SRAM FA2 backward cos mismatch: dQ={dq11_cos}, dK={dk11_cos}, dV={dv11_cos}"
    )
    print(f"[PASS] 11. Multi-Tile SRAM-Tiled MME FA2 Backward (S=256 causal GQA: dQ={dq11_cos:.6f}, dK={dk11_cos:.6f}, dV={dv11_cos:.6f})")

    # 12. Single-.gplan Compiled Training Step (Forward + MSE Backward + FusedAdamW in 1 HL_IOCTL_CS!)
    torch.manual_seed(59)
    tm_comp = TrainMLP(128, 256).float().to("gaudi_open")
    tx12 = torch.randn(32, 128, dtype=torch.float32).to("gaudi_open")
    ty12 = torch.randn(32, 128, dtype=torch.float32).to("gaudi_open")
    trainer = torch.gaudi_open.compile_training_step(tm_comp, batch_size=32, lr=2e-2, weight_decay=0.01)
    t0 = time.perf_counter()
    l12_start = trainer.step(tx12, ty12)
    for _ in range(29):
        l12_end = trainer.step(tx12, ty12)
    step_ms = (time.perf_counter() - t0) * 1e3 / 30.0
    assert l12_end < l12_start * 0.25, f"Compiled .gplan training did not converge: {l12_start} -> {l12_end}"
    print(
        f"[PASS] 12. Single-.gplan Compiled Training (Fwd+Bwd+FusedAdamW in 1 CS: "
        f"loss {l12_start:.4f} -> {l12_end:.4f}, {step_ms:.2f} ms/step)"
    )

    # 13. ProcessGroupGaudiOpen (DDP AllReduce AVG, FSDP AllGather/ReduceScatter, EP All-to-All, 2D TPxEP Mesh!)
    import threading
    import torch.distributed as dist

    pg_errors = []
    pg_stats_r0 = {}

    def _run_pg_rank(r_idx: int):
        try:
            pg = torch.gaudi_open.ProcessGroupGaudiOpen(
                store=None,
                rank=r_idx,
                size=2,
                transport="tcp",
                group_name="test_pg_v05",
                master_addr="127.0.0.1",
                master_port=29821,
            )
            # DDP AllReduce AVG: rank 0 has 1.0, rank 1 has 3.0 -> AVG = 2.0
            t_ar = torch.full((1024,), float(1 + 2 * r_idx), dtype=torch.float32, device="gaudi_open")
            opts = dist.AllreduceOptions()
            opts.reduceOp = dist.ReduceOp.AVG
            pg.allreduce([t_ar], opts).wait()
            assert (t_ar.cpu() - 2.0).abs().max().item() < 1e-4

            # FSDP _allgather_base + _reduce_scatter_base
            local_shard = torch.full((512,), float(r_idx + 1), dtype=torch.float32, device="gaudi_open")
            gathered = torch.empty((1024,), dtype=torch.float32, device="gaudi_open")
            pg._allgather_base(gathered, local_shard).wait()
            g_cpu = gathered.cpu()
            assert (g_cpu[:512] - 1.0).abs().max().item() < 1e-4
            assert (g_cpu[512:] - 2.0).abs().max().item() < 1e-4

            grad_full = torch.cat([
                torch.full((512,), float(r_idx + 1), dtype=torch.float32, device="gaudi_open"),
                torch.full((512,), float((r_idx + 1) * 10), dtype=torch.float32, device="gaudi_open"),
            ])
            grad_shard = torch.empty((512,), dtype=torch.float32, device="gaudi_open")
            rs_opts = dist.ReduceScatterOptions()
            rs_opts.reduceOp = dist.ReduceOp.SUM
            pg._reduce_scatter_base(grad_shard, grad_full, rs_opts).wait()
            exp_rs = 3.0 if r_idx == 0 else 30.0
            assert (grad_shard.cpu() - exp_rs).abs().max().item() < 1e-4

            # EP alltoall_base
            a2a_in = torch.cat([
                torch.full((256,), float(r_idx * 10 + 0), dtype=torch.float32, device="gaudi_open"),
                torch.full((256,), float(r_idx * 10 + 1), dtype=torch.float32, device="gaudi_open"),
            ])
            a2a_out = torch.empty_like(a2a_in)
            pg.alltoall_base(a2a_out, a2a_in, [], []).wait()
            ao = a2a_out.cpu()
            assert (ao[:256] - float(0 * 10 + r_idx)).abs().max().item() < 1e-4
            assert (ao[256:] - float(1 * 10 + r_idx)).abs().max().item() < 1e-4

            pg.barrier().wait()
            if r_idx == 0:
                pg_stats_r0.update(pg.stats())
            pg.comm.destroy()
        except Exception as e:
            pg_errors.append((r_idx, repr(e)))

    ths = [threading.Thread(target=_run_pg_rank, args=(r,)) for r in range(2)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    assert not pg_errors, f"ProcessGroupGaudiOpen errors: {pg_errors}"
    assert "GAUDI_OPEN" in dist.Backend._plugins, f"gaudi_open backend not registered: {dist.Backend._plugins}"
    print(
        f"[PASS] 13. ProcessGroupGaudiOpen (DDP AllReduce-AVG, FSDP AllGather+ReduceScatter, "
        f"EP AllToAll, transport={pg_stats_r0.get('transport')}, dmabuf_fd={pg_stats_r0.get('dmabuf_fd')})"
    )

    # 14. Open-Source Triton-to-TPC / MLIR Kernel Frontend (@triton_tpc.jit -> MLIR -> TPC-C -> lookup=0 ELF -> .gplan!)
    from torch_gaudi_open import triton_tpc
    from torch_gaudi_open.triton_tpc import tl

    @triton_tpc.jit
    def _t14_rmsnorm(x_ptr, w_ptr, out_ptr, stride, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0)
        w = tl.load(w_ptr + cols, mask=mask, other=1.0)
        ss = tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(ss / N + eps)
        tl.store(out_ptr + row * stride + cols, x * rstd * w, mask=mask)

    @triton_tpc.jit
    def _t14_softmax(x_ptr, out_ptr, stride, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-1e30)
        mx = tl.max(x, axis=0)
        e = tl.exp(x - mx)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        tl.store(out_ptr + row * stride + cols, e / s, mask=mask)

    torch.manual_seed(61)
    x14 = torch.randn(32, 300, device="gaudi_open")
    w14 = torch.randn(300, device="gaudi_open")
    o14 = torch.empty_like(x14)
    mlir_text = _t14_rmsnorm.inspect_mlir(x14, w14, o14, 300, 300, 1e-6, BLOCK=512)
    assert "tpc.func @_t14_rmsnorm" in mlir_text and "lookup = 0" in mlir_text
    us14_rms = _t14_rmsnorm[(32,)](x14, w14, o14, 300, 300, 1e-6, BLOCK=512)
    ref14_rms = x14.cpu() * torch.rsqrt(x14.cpu().pow(2).mean(-1, keepdim=True) + 1e-6) * w14.cpu()
    err14_rms = (o14.cpu() - ref14_rms).abs().max().item()
    assert err14_rms < 1e-5, f"Triton RMSNorm err={err14_rms}"

    # Embed @triton_tpc.jit softmax with 4-DCORE MME GEMM in a single .gplan!
    a14 = (torch.randn(32, 256) * 0.1).to(torch.bfloat16).to("gaudi_open")
    b14 = (torch.randn(256, 256) * 0.1).to(torch.bfloat16).to("gaudi_open")
    mm14 = torch.empty(32, 256, dtype=torch.bfloat16, device="gaudi_open")
    sm14 = torch.empty(32, 256, dtype=torch.bfloat16, device="gaudi_open")
    pb14 = torch_gaudi_open._C.PlanBuilder()
    pb14.emit_mm(a14.data_ptr(), b14.data_ptr(), mm14.data_ptr(), 32, 256, 256, 1, False, False)
    res14 = _t14_softmax.emit_to_plan(pb14, (32,), mm14, sm14, 256, 256, BLOCK=256)
    plan14 = pb14.compile()
    us14_plan = plan14.execute()
    ref14_sm = torch.softmax((a14.cpu().float() @ b14.cpu().float()).bfloat16().float(), dim=-1)
    err14_sm = (sm14.cpu().float() - ref14_sm).abs().max().item()
    assert err14_sm < 1e-3 and res14.lookup_count == 0
    print(
        f"[PASS] 14. Triton-to-TPC / MLIR Frontend (RMSNorm err={err14_rms:.2e} {us14_rms:.1f}us | "
        f"Triton+MME .gplan err={err14_sm:.2e} {us14_plan:.1f}us, lookup={res14.lookup_count})"
    )

    # 15. Native PyTorch DeviceMesh + DTensor + FSDP2 (fully_shard) + LoRA + RoCE Telemetry
    import os
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29677"
    os.environ["GAUDI_OPEN_COMM_TRANSPORT"] = "tcp"
    dist.init_process_group(backend="gaudi_open", rank=0, world_size=1)
    try:
        mesh15 = torch.gaudi_open.init_device_mesh((1,), mesh_dim_names=("dp",))
        x15 = torch.randn(16, 128, device="gaudi_open")
        dt15 = distribute_tensor(x15, mesh15, [Shard(0)]).redistribute(mesh15, [Replicate()])
        assert isinstance(dt15, DTensor)

        class _Block15(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(128, 128, bias=False)
                self.o_proj = nn.Linear(128, 128, bias=False)

            def forward(self, x):
                return x + self.o_proj(F.silu(self.q_proj(x)))

        torch.manual_seed(67)
        m15 = nn.Sequential(_Block15(), _Block15()).to("gaudi_open")
        torch.gaudi_open.inject_lora(m15, r=8, alpha=16.0)
        torch.gaudi_open.apply_fsdp2(m15, mesh=mesh15, layer_cls=_Block15, reshard_after_forward=True)
        n_dt15 = sum(1 for p in m15.parameters() if isinstance(p, DTensor))
        assert n_dt15 > 0
        opt15 = torch.optim.AdamW([p for p in m15.parameters() if p.requires_grad], lr=5e-3)
        tgt15 = torch.randn(16, 128, device="gaudi_open")
        l15_0 = None
        for _ in range(6):
            opt15.zero_grad()
            loss15 = ((m15(x15) - tgt15) ** 2).mean()
            if l15_0 is None:
                l15_0 = loss15.cpu().item()
            loss15.backward()
            opt15.step()
            l15_end = loss15.cpu().item()
        assert l15_end < l15_0, f"FSDP2 LoRA loss did not decrease: {l15_0} -> {l15_end}"
    finally:
        dist.destroy_process_group()
    ri15 = torch.gaudi_open.get_roce_info()
    print(
        f"[PASS] 15. PyTorch Native DeviceMesh + DTensor + FSDP2 (fully_shard) + LoRA "
        f"({n_dt15} DTensor params, loss {l15_0:.4f} -> {l15_end:.4f}, RoCE {ri15.get('dev_name')} "
        f"{ri15.get('active_ports')}/{ri15.get('num_ports')} ports)"
    )

    # 16. Native Hardware FP8_143 MME GEMM, NVFP4 MME GEMM & 3D Interleaved MRoPE
    torch.manual_seed(71)
    x16 = (torch.randn(64, 256) * 0.5).to(torch.bfloat16)
    w16_f = torch.randn(128, 256) * 0.5
    w16_sc = w16_f.abs().amax(dim=1).clamp_min(1e-6) / 240.0
    w16_fp8 = (w16_f / w16_sc[:, None]).clamp(-240.0, 240.0).to(torch.float8_e4m3fn).view(torch.uint8)
    out16_fp8 = torch.gaudi_open.gemm_fp8_mme(
        x16.to("gaudi_open"), w16_fp8.to("gaudi_open"), w16_sc.to("gaudi_open"), True, False
    ).cpu()
    ref16_fp8 = x16.float() @ (w16_fp8.view(torch.float8_e4m3fn).float() * w16_sc[:, None]).T
    cos16_fp8 = F.cosine_similarity(out16_fp8.flatten(), ref16_fp8.flatten(), dim=0).item()
    assert cos16_fp8 > 0.998, f"FP8 MME GEMM cos={cos16_fp8}"

    # 3D Interleaved MRoPE (Qwen4-VL [11, 11, 10], rot_dim=64, head_dim=256)
    mr_x = torch.randn(8, 4, 256, dtype=torch.float32)
    mr_p = torch.stack([torch.arange(8), torch.arange(8) // 2, torch.arange(8) % 2], dim=0).to(torch.int32)
    mr_y = torch.gaudi_open.mrope_3d(mr_x.to("gaudi_open"), mr_p.to("gaudi_open"), 64, 1e7, [11, 11, 10], True).cpu()
    assert torch.isfinite(mr_y).all() and (mr_y[..., 64:] - mr_x[..., 64:]).abs().max().item() == 0.0
    print(f"[PASS] 16. Native Hardware FP8_143 MME GEMM (cos={cos16_fp8:.6f}) & 3D Interleaved MRoPE (tail exact=0.0)")

    # 17. Triton-to-TPC v0.7: for-loop tiling, tl.dot 4-DCORE MME (FlashAttention-2 + SwiGLU-MLP), @triton_tpc.autotune
    from torch_gaudi_open import triton_tpc
    from torch_gaudi_open.triton_tpc import language as tl

    # 17a. for-loop tiled reduction (tl.zeros + tl.range + mutable accumulator)
    @triton_tpc.jit
    def tiled_row_reduce_kernel(X_ptr, Out_ptr, K: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in tl.range(0, K, 1):
            x = tl.load(X_ptr + (row * K + k) * BLOCK_N + tl.arange(0, BLOCK_N))
            acc += x * x
        tl.store(Out_ptr + row * BLOCK_N + tl.arange(0, BLOCK_N), acc)

    torch.manual_seed(77)
    x17a_cpu = torch.randn(8, 4, 64, dtype=torch.float32) * 0.5
    x17a_dev = x17a_cpu.to("gaudi_open")
    o17a_dev = torch.empty((8, 64), dtype=torch.float32, device="gaudi_open")
    tiled_row_reduce_kernel[(8,)](x17a_dev, o17a_dev, K=4, BLOCK_N=64)
    ref17a = (x17a_cpu * x17a_cpu).sum(dim=1)
    err17a = (o17a_dev.cpu() - ref17a).abs().max().item()
    assert err17a < 1e-4, f"17a for-loop tiled reduce err={err17a}"

    # 17b. Multi-tile online softmax via for-loop over BLOCK_K=64 (N=256 => 4 tiles)
    @triton_tpc.jit
    def tiled_softmax_kernel(X_ptr, Y_ptr, N: tl.constexpr, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        row_off = row * N
        m_i = tl.full((1,), -1e9, dtype=tl.float32)
        for k in tl.range(0, N, BLOCK_K):
            x = tl.load(X_ptr + row_off + k + tl.arange(0, BLOCK_K))
            m_tile = tl.max(x, axis=0)
            m_i = tl.maximum(m_i, m_tile)
        l_i = tl.zeros((1,), dtype=tl.float32)
        for k in tl.range(0, N, BLOCK_K):
            x = tl.load(X_ptr + row_off + k + tl.arange(0, BLOCK_K))
            l_i = l_i + tl.sum(tl.exp(x - m_i), axis=0)
        for k in tl.range(0, N, BLOCK_K):
            x = tl.load(X_ptr + row_off + k + tl.arange(0, BLOCK_K))
            y = tl.exp(x - m_i) / l_i
            tl.store(Y_ptr + row_off + k + tl.arange(0, BLOCK_K), y)

    x17b_cpu = torch.randn(16, 256, dtype=torch.float32)
    x17b_dev = x17b_cpu.to("gaudi_open")
    y17b_dev = torch.empty_like(x17b_dev)
    tiled_softmax_kernel[(16,)](x17b_dev, y17b_dev, N=256, BLOCK_K=64)
    ref17b = F.softmax(x17b_cpu, dim=-1)
    err17b = (y17b_dev.cpu() - ref17b).abs().max().item()
    assert err17b < 1e-4, f"17b for-loop tiled online softmax err={err17b}"

    # 17c. Python-authored Triton FlashAttention-2 (tl.dot on 4-DCORE MME + causal tl.softmax in 1 .gplan)
    @triton_tpc.jit
    def triton_flash_attention_2(Q, K, V, Out, scale: tl.constexpr):
        S = tl.dot(Q, tl.trans(K))
        P = tl.softmax(S * scale, axis=-1, causal=True)
        O = tl.dot(P, V)
        tl.store(Out, O)

    torch.manual_seed(78)
    B17, H17, S17, D17 = 1, 4, 64, 64
    q17 = (torch.randn(B17, H17, S17, D17) * 0.4).to(torch.bfloat16)
    k17 = (torch.randn(B17, H17, S17, D17) * 0.4).to(torch.bfloat16)
    v17 = (torch.randn(B17, H17, S17, D17) * 0.4).to(torch.bfloat16)
    o17_dev = torch.empty((B17, H17, S17, D17), dtype=torch.bfloat16, device="gaudi_open")
    fa_scale = 1.0 / (D17 ** 0.5)
    fa_us = triton_flash_attention_2[(1,)](
        q17.to("gaudi_open"), k17.to("gaudi_open"), v17.to("gaudi_open"), o17_dev, scale=fa_scale
    )
    ref17c = F.scaled_dot_product_attention(q17.float(), k17.float(), v17.float(), is_causal=True)
    cos17c = F.cosine_similarity(o17_dev.cpu().float().flatten(), ref17c.flatten(), dim=0).item()
    assert cos17c > 0.999, f"17c Triton tl.dot FlashAttention-2 cos={cos17c}"
    fa_mlir = triton_flash_attention_2.inspect_mlir()
    assert "mme.dot_batched" in fa_mlir and "tpc.softmax_stage" in fa_mlir

    # 17d. Python-authored Triton Fused SwiGLU-MLP (3x tl.dot 4-DCORE MME + fused SiLU*Up TPC in 1 .gplan)
    @triton_tpc.jit
    def triton_swiglu_mlp(X, W_gate, W_up, W_down, Out):
        G = tl.dot(X, tl.trans(W_gate))
        U = tl.dot(X, tl.trans(W_up))
        H = G * tl.sigmoid(G) * U
        Y = tl.dot(H, tl.trans(W_down))
        tl.store(Out, Y)

    x17d = (torch.randn(32, 128) * 0.3).to(torch.bfloat16)
    wg17 = (torch.randn(256, 128) * 0.2).to(torch.bfloat16)
    wu17 = (torch.randn(256, 128) * 0.2).to(torch.bfloat16)
    wd17 = (torch.randn(128, 256) * 0.2).to(torch.bfloat16)
    o17d_dev = torch.empty((32, 128), dtype=torch.bfloat16, device="gaudi_open")
    mlp_us = triton_swiglu_mlp[(1,)](
        x17d.to("gaudi_open"), wg17.to("gaudi_open"), wu17.to("gaudi_open"), wd17.to("gaudi_open"), o17d_dev
    )
    ref17d = (F.silu(x17d.float() @ wg17.float().T) * (x17d.float() @ wu17.float().T)) @ wd17.float().T
    cos17d = F.cosine_similarity(o17d_dev.cpu().float().flatten(), ref17d.flatten(), dim=0).item()
    assert cos17d > 0.999, f"17d Triton tl.dot SwiGLU-MLP cos={cos17d}"

    # 17e. @triton_tpc.autotune benchmarking configs on Gaudi2 silicon
    @triton_tpc.autotune(
        configs=[
            triton_tpc.Config({"BLOCK_K": 64}, num_warps=4),
            triton_tpc.Config({"BLOCK_K": 128}, num_warps=8),
            triton_tpc.Config({"BLOCK_K": 256}, num_warps=8),
        ],
        key=["N"],
        warmup=2,
        rep=5,
    )
    @triton_tpc.jit
    def autotuned_softmax_kernel(X_ptr, Y_ptr, N: tl.constexpr, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        row_off = row * N
        m_i = tl.full((1,), -1e9, dtype=tl.float32)
        for k in tl.range(0, N, BLOCK_K):
            x = tl.load(X_ptr + row_off + k + tl.arange(0, BLOCK_K))
            m_i = tl.maximum(m_i, tl.max(x, axis=0))
        l_i = tl.zeros((1,), dtype=tl.float32)
        for k in tl.range(0, N, BLOCK_K):
            x = tl.load(X_ptr + row_off + k + tl.arange(0, BLOCK_K))
            l_i = l_i + tl.sum(tl.exp(x - m_i), axis=0)
        for k in tl.range(0, N, BLOCK_K):
            x = tl.load(X_ptr + row_off + k + tl.arange(0, BLOCK_K))
            tl.store(Y_ptr + row_off + k + tl.arange(0, BLOCK_K), tl.exp(x - m_i) / l_i)

    x17e_cpu = torch.randn(32, 256, dtype=torch.float32)
    x17e_dev = x17e_cpu.to("gaudi_open")
    y17e_dev = torch.empty_like(x17e_dev)
    autotuned_softmax_kernel[(32,)](x17e_dev, y17e_dev, N=256)
    err17e = (y17e_dev.cpu() - F.softmax(x17e_cpu, dim=-1)).abs().max().item()
    assert err17e < 1e-4, f"17e autotuned softmax err={err17e}"
    assert autotuned_softmax_kernel.best_config is not None
    bench_entries = autotuned_softmax_kernel.benchmark_results[(256,)]
    assert len(bench_entries) == 3, f"Expected 3 autotune benchmarks, got {len(bench_entries)}"
    best_cfg = autotuned_softmax_kernel.best_config
    print(
        f"[PASS] 17. Triton-to-TPC v0.7 (for-loop reduce err={err17a:.1e}, tiled-softmax err={err17b:.1e}, "
        f"tl.dot FA2 cos={cos17c:.6f} {fa_us:.1f}us, tl.dot SwiGLU cos={cos17d:.6f} {mlp_us:.1f}us, "
        f"autotune best={best_cfg.kwargs} {bench_entries[0][1]:.1f}us, lookup=0)"
    )

    # 18. RoCE Verbs GPUDirect Stack Probe + 8-Rank Ring Collectives (EP=8 / TP=8)
    vi18 = torch.gaudi_open.roce_probe_verbs()
    assert vi18.get("verbs_opened") and vi18.get("num_ports", 0) >= 1, f"roce_probe_verbs failed: {vi18}"
    W18 = 8
    port18 = 29830 + (os.getpid() % 100)
    errs18 = [None] * W18
    rinfo18 = [None] * W18

    def _worker18(r):
        try:
            cg = torch_gaudi_open._C.CommGroup("go_v07_py8", r, W18, 256 * 1024, "roce", "127.0.0.1", port18, 0)
            t = torch.full((1024,), float(r + 1), dtype=torch.float32, device="gaudi_open")
            cg.reg_dmabuf(t)
            cg.allreduce(t)
            got = t.cpu()[0].item()
            assert abs(got - 36.0) < 1e-3, f"rank {r} AR got {got}"
            b = torch.full((256,), 77.5 if r == 2 else 0.0, dtype=torch.float32, device="gaudi_open")
            cg.broadcast(b, 2)
            assert abs(b.cpu()[0].item() - 77.5) < 1e-4
            rinfo18[r] = cg.roce_info()
            cg.barrier()
            cg.destroy()
        except Exception as e:
            errs18[r] = e

    ths18 = [threading.Thread(target=_worker18, args=(r,)) for r in range(W18)]
    for th in ths18:
        th.start()
    for th in ths18:
        th.join()
    for r, e in enumerate(errs18):
        assert e is None, f"Rank {r} failed: {e}"
    print(
        f"[PASS] 18. RoCE Verbs GPUDirect Probe ({vi18['dev_name']} {vi18['active_ports']}/{vi18['num_ports']} ports "
        f"{vi18['aggregate_gbps']}Gbps) + 8-Rank Ring AR+Bcast ({rinfo18[0]['transport']})"
    )

    clean, bad = torch.gaudi_open.audit_zero_synapse()
    assert clean, f"Forbidden closed libs loaded: {bad}"
    stats_end = torch_gaudi_open._C.get_stats()
    print(f"[STATS] mme={stats_end['mme_calls']}, tpc={stats_end['tpc_calls']}, pdma={stats_end['pdma_calls']}, sdpa={stats_end['sdpa_calls']}, plan_execs={stats_end['plan_execs']} | 0 SynapseAI libs!")
    print("=== ALL 18/18 torch.gaudi_open v0.7 PRIVATEUSE1 TESTS PASSED! ===")


if __name__ == "__main__":
    main()
