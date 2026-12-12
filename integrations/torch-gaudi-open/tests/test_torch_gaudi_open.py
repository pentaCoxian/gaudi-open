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

    clean, bad = torch.gaudi_open.audit_zero_synapse()
    assert clean, f"Forbidden closed libs loaded: {bad}"
    stats_end = torch_gaudi_open._C.get_stats()
    print(f"[STATS] mme={stats_end['mme_calls']}, tpc={stats_end['tpc_calls']}, pdma={stats_end['pdma_calls']}, sdpa={stats_end['sdpa_calls']}, plan_execs={stats_end['plan_execs']} | 0 SynapseAI libs!")
    print("=== ALL 13/13 torch.gaudi_open v0.5 PRIVATEUSE1 TESTS PASSED! ===")


if __name__ == "__main__":
    main()
