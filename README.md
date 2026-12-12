# gaudi-open

**Generic Open-Source User-Space Driver, 4-DCORE MME Compiler & 26-Queue `.gplan` Graph Runtime for Intel Gaudi2 (HL-225).**

`gaudi-open` talks directly to the mainline Linux `habanalabs` kernel driver (`/dev/accel/accelN`) with **zero SynapseAI, zero SCAL, zero `habana_frameworks`, zero `libhlml`, and zero closed Intel user-mode libraries**.

`libgaudi_open.so` links only `libc`, `libm`, `libstdc++`, `libpthread`, and `librt`, and ships with **50 compiled-in pure-ALU open TPC kernels** (`lookup=0`, zero special-function LUT dependencies) so downstream engines (`llama.cpp`, `vLLM`, PyTorch `PrivateUse1`, custom C/C++/Python runtimes) run out-of-the-box.

---

## Highlights (v0.7.0)

- **Full-Silicon Core Driver & Runtime (`libgaudi_open.so`, ABI `0x000700`, MIT)**:
  - **96.9% BF16 MME peak (`418.8 TFLOPS`), 96.7% FP8_143 MME peak (`836.6 TFLOPS`), and 93.9% HBM2E peak (`2,300.5 GB/s`)** via K-chunked 2D dual A+B SB reuse, SRAM-resident FP8 transients, and LPT shared-expert-splitting grouped MME (`benchmarks/bench_silicon_peak.cpp`).
  - **Zero-Copy Multi-Node RoCE Verbs GPUDirect `ibv_post_send` Data Path (`go_roce_probe_verbs`, `go_comm_get_roce_info`, `go_ring_exchange_hbm`)**: opens Gaudi2 `hbl_0` (`24/24` active 100 Gbps ports = **`2,400 Gbps` / `2.4 Tbps`**) via open-source `rdma-core` `libibverbshl.so.1` + `libhbl.so.1` (`hbldv_open_device` sharing the active `/dev/accel/accelN` fd, zero SynapseAI), with multi-port RC-QP striping (`GAUDI_OPEN_ROCE_PORTS`), batched `IBV_WR_RDMA_WRITE_WITH_IMM`, RDMA-capable broadcast, and zero-copy HBM DMA-BUF peer RKey exchange + on-chip 24-TPC reduction.
  - Clean-room 4-DCORE MME descriptor generator (`BF16`, `FP16`, `FP32`, `FP8_143`, `FP8_152`, `split_k`, batched & grouped GEMM).
  - **Native Hardware FP8_143 (`go_emit_gemm_fp8_mme`) & NVFP4 (`E2M1` + per-16 `E4M3` micro-scales, `go_emit_gemm_nvfp4_mme`) MME GEMM**: dynamic per-row activation quantization + 2× MAC FP8 MME (`cos=0.999696`, `65.4 us`) and 4× smaller SRAM-tiled NVFP4 MME (`cos=1.000000`, `84.7 us`).
  - **Vision-Encoder (ViT / PatchEmbed / 3D MRoPE) Primitives (`go_emit_mrope_3d`, `go_emit_vit_block`)**: supports both `Qwen4-VL` interleaved `[11, 11, 10]` and `Qwen2.5-VL` contiguous 3D MRoPE plus full Vision Transformer blocks (LayerNorm, QKV+Bias, 2D RoPE, Bidirectional MME-FA2, Proj+Res, `GELU_tanh` MLP, SpatialMerge2×2).
  - **Native Asynchronous Dual-Stream Compute/Comm/DMA Overlap** (`go_stream_t`, `go_event_t`), **SRAM-Tiled MME FA2 Forward & Backward**, and **Grouped MME Block-FP8 Prefill MoE** (`go_emit_moe_prefill_fp8_blk_mme`).
  - 26-queue Upper-CP `.gplan` DAG compiler, 82 GiB coalescing HBM allocator, 48 MiB SRAM bump allocator, zero-`libhlml` telemetry, zero-`libhcl` RoCE discovery (`hbl_0`, 24×100 Gbps), and `/proc/self/maps` zero-SynapseAI self-audit.
- **50 Embedded Pure-ALU Open TPC Kernels (`kernels/`, MIT, `lookup=0`, `897.5 KiB`)**:
  - Casts, 4D strided copy/permute, binary/unary/SwiGLU/GeGLU/ReGLU, RMSNorm/LayerNorm, Softmax, RoPE, **3D MRoPE (`go_mrope_3d`)**, `GET_ROWS`/`SET_ROWS`, batched GQA GEMM, and fused 24-TPC decoupled AdamW (`go_adamw_step_f32`).
  - Quantized GGUF dequant & native 24-TPC GEMV (`Q8_0` 2D + 4D, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) + **NVFP4 (`go_dequant_nvfp4_bf16`)** & **Dynamic FP8_143 (`go_quant_fp8_143_row`)**.
  - **MME-Tiled SRAM FlashAttention-2 Forward & Backward** (`go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc`, `go_fa2_bwd_tile`) + **FP8_143 Paged KV Scatter & Decode** (`go_paged_kv_scatter`, `go_flash_attn_f32`).
  - **Vision-Encoder & Hybrid Linear-Attention / Hyper-Connection Kernels** (**`go_vit_ops`**, **`go_hybrid_ops`**, `go_causal_conv1d_silu_f32`, `go_gated_deltanet_f32`).
  - **Device-Side Fused Sparse MoE** (`go_moe_topk_softmax`, `go_moe_routed_gemv_{bf16,fp8,fp8_blk,w4a8}`, `go_dequant_fp8_blk_bf16`, `go_moe_combine_f32`).
- **Drop-In `llama.cpp` / `ggml` Backend (`integrations/ggml-gaudi/`, MIT)**:
  - **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` passing on Gaudi2 silicon; vectorized 4D `Q8_0` KV dequant + MME-FA2 (`198.82 t/s` `pp512`, `194.17 t/s` `pp2048` on `Q4_K_M`, `11.6×` speedup).
- **Out-of-Tree `vLLM` V1 Platform Plugin & Multimodal Vision Server (`integrations/vllm-gaudi-open/`, Apache-2.0)**:
  - Works with standard unmodified `vllm.LLM`, `vllm serve`, and `python -m vllm_gaudi_open.serve` (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open`).
  - **Compiled AOT `.gplan` Hybrid `Qwen4-35B-A3B-FP8` Engine (`CompiledHybridLLM` + `HybridMoEEngine`, `libgaudi_open_hybrid.so` + 39 pure-ALU `lookup=0` TPC kernels)**: runs all 40 layers (30× Chunked WY-GDN + 10× FullAttn + 10,240 native FP8 experts + Layer-1 PLE + Single-CS Fused Lossless MTP `k=3`) at **`161.4–163.3 tok/s` (`B=1` plain, `1.71×` vs SynapseAI)**, **`209.3–296.2 tok/s` (`B=1` lossless MTP `k=3`)**, **`1,153.9 tok/s` (`B=32` plain, `1.34×` vs SynapseAI)**, and **`6,029 tok/s` sustained `Prefill-1024` at `192.4 W` (`+42.3%` tok/J vs SynapseAI)** with **`0` SynapseAI libs**!
  - **Multimodal OpenAI Vision & Video Serving (`multimodal.py`, `vision_encoder.py`, `serve.py`, `model_runner.py`, `q4_engine_prefill_embeds_mtp`)**: end-to-end OpenAI `/v1/chat/completions` serving for base64/file/URL `image_url` and multi-frame `video_url` inputs wired through 27-layer `Qwen4VisionEncoder` + 3D MRoPE + compiled 40-layer `.gplan` prefill & lossless MTP `k=3` decode (`216.9 tok/s` on 4-frame video, exact `'A red circle.'` recognition on real `Qwen4-35B-A3B-FP8` weights!).
  - **FP8_143 KV Cache (`GAUDI_OPEN_KV_CACHE_DTYPE=fp8`, 2× smaller KV HBM)** + **Chunked Prefill (`GAUDI_OPEN_CHUNK_SIZE`)** + Block-FP8 & W4A8 MoE + Multi-Card `TP=2/4/8` & `EP=2/4/8` + Checkpoint-Native MTP + MME-FA2 + PagedAttention + APC.
- **PyTorch `PrivateUse1` Backend (`integrations/torch-gaudi-open/`, MIT)**:
  - Native `device="gaudi_open"` (`torch.gaudi_open`), **Triton-to-TPC `tl.dot` (4-DCORE MME Lowering), `for`-Loop Tiling & `@triton_tpc.autotune`** (Python-authored Triton FlashAttention-2 `cos=0.999999` & SwiGLU-MLP `cos=0.999995` in 1 `.gplan`, `lookup=0`), **Native PyTorch `FSDP2` (`fully_shard`) / `DTensor` / `DeviceMesh` + LoRA**, **`ProcessGroupGaudiOpen`** (2-rank & 8-rank RoCE Verbs GPUDirect probe), **SRAM-Tiled MME FA2 Backward**, **`FusedAdamW`**, **Single-`.gplan` Compiled Training**, and **`torch.compile(backend="gaudi_open", dynamic=True)`**.
- **Prebuilt GitHub Release Artifacts (`scripts/package_release.sh`)**:
  - Prebuilt `.bin` kernel tarball (`-DGAUDI_OPEN_PREBUILT_KERNELS_DIR=...`, zero `tpc-clang` required), staged `libgaudi_open.so.0.7.0` tarball, prebuilt Python wheels (`vllm_gaudi_open` with `libgaudi_open_hybrid.so` + 39 hybrid kernels, `torch_gaudi_open`), and `SHA256SUMS.txt`.

---

## Silicon Verification & Benchmarks (Intel Gaudi2 HL-225)

### Hardware Self-Tests (`ctest`: `go_test_core` + `go_test_kernels` + `go_test_v02`..`go_test_v07` — `8 / 8` PASS in `3.31 s`)
- `go_test_core` (`9 / 9` PASS): telemetry, HBM, 48 MiB SRAM MME GEMM (`max_err=0.00000`, `22.9 us`), FP16/FP32/FP8_143 MME, 45 embedded kernels, async fences (`21.3 us`), 4800-monitor auto-flush stress (`0.76 ms`), non-aborting errors, 2-rank SHM AllReduce + AllGather, `0` forbidden libs.
- `go_test_kernels` (`4 / 4` PASS): `Q4_K` dequant `0.00000` / GEMV `0.00020`, `Q6_K` dequant `0.00000` / GEMV `0.00024`, Paged Causal FlashAttention `0.00098`, Dynamic FP8_143 MME `cos=0.998985`.
- `go_test_v02` (`3 / 3` PASS): MME-FA2 `S=2048` **`70–82×` faster** than pure-TPC; RoCE NIC `hbl_0` `24/24` active 100 Gbps ports; `tcp-ring` collectives PASS.
- `go_test_v03` (`5 / 5` PASS): 4-rank Ring Collectives (`ring_steps=6`), 4D `Q8_0` Dequant + Masked MME-FA2 (`cos=0.999999`), FP8_143 Sparse MoE (`cos=0.999938`).
- `go_test_v04` (`7 / 7` PASS): `2 MiB` HBM DMA-BUF export (`DRM_IOCTL_HL_MEMORY`) + `ibv_reg_dmabuf_mr` probe, 4-rank SHM & TCP-Ring All-to-All, `128×128` Block-Scaled FP8 MoE (`cos=0.999984`), W4A8 MoE (`cos=0.999856`), Fused 24-TPC AdamW (`max_err=5.96e-08`, `29.3 us/step`).
- `go_test_v05` (`6 / 6` PASS):
  - **SRAM-Tiled MME FA2 Backward (`S=256` causal GQA)**: **`dQ=0.999965, dK=0.999978, dV=0.999996`** (`239.3 us`).
  - **Grouped MME Block-FP8 Prefill MoE (`128×512×2048`)**: **`cos=0.999745`** (`75.0 us`), and **`cos=1.0000029` (`72.3 us`, `3.7 TFLOPS`)** on real `Qwen4-35B-A3B-FP8` expert safetensors weights!
  - **Hybrid Linear-Attention (`Qwen4-35B-A3B-FP8`)**: CausalConv1D+SiLU (`err=7.45e-08`, `28.0 us`) + VRF-resident Gated-DeltaNet (`T=64+1`: **`cos=1.000000`, `err=1.21e-08`**; real `Qwen4-35B-A3B-FP8` Layer-0 weights `32×128×128`: **`cos=1.0000043`, `max_err=4.28e-08`**).
  - **Dual-Stream Async Compute/Comm/DMA Overlap**: `1.30 ms` serial → **`1.03 ms` overlapped (`1.26×`)**.
  - **FP8_143 Paged KV Cache (`1 B/elem`, 2× smaller)**: MME-FA2 prefill `cos=0.998279` | FP8 paged decode `cos=0.998340`.
  - **Zero-SynapseAI audit**: `0` closed Intel libraries loaded.
- `go_test_v06` (`6 / 6` PASS):
  - **Native 4-DCORE Hardware FP8_143 MME GEMM (`go_emit_gemm_fp8_mme`, `128×512×1024`)**: **`cos=0.999696`** (`65.4 us`).
  - **NVFP4 (`E2M1` + `E4M3` micro-scales) SRAM-Tiled MME GEMM (`go_emit_gemm_nvfp4_mme`)**: **`cos=1.000000`** (4× smaller HBM, `84.7 us`).
  - **3D Multimodal RoPE (`go_emit_mrope_3d`)**: `Qwen4-VL` interleaved `[11, 11, 10]` **`max_err=2.68e-06` (`cos=1.000000`)** | `Qwen2.5-VL` contiguous **`max_err=2.31e-06` (`cos=1.000000`)**.
  - **Vision-Encoder ViT Block (`C=1152, H=16, D=72, M=4304`) + SpatialMerge2×2**: **`cos=0.999989`**, `merge_diffs=0` (`418.6 us`).
  - **Hybrid Qwen4 Helpers (`go_hybrid_ops`)**: `hc_mix=0.999999`, `hc_inject=0.999999`, `gdn_l2=1.000000`, `gdn_norm_silu=0.999999` (`44.1 us`).
  - **Version / ABI (`>= 0x000600`) + 50 Embedded Kernels + Zero-SynapseAI**: `0` closed Intel libraries loaded.
- `go_test_v07` (`3 / 3` PASS):
  - **Version / ABI (`0.7.0` / `0x000700`) + Zero-SynapseAI**: `0` closed Intel libraries loaded.
  - **Live RoCE Verbs Stack Probe (`go_roce_probe_verbs`)**: opens `hbl_0` via open `libibverbshl.so.1` + `libhbl.so.1` (`hbldv_open_device`), verifies **`24/24` active 100 Gbps ports (`2,400 Gbps`)** + PD allocation + HBM DMA-BUF export.
  - **8-Rank (`W=8`) Multi-Transport Ring Collectives (`go_comm_*` + `go_comm_get_roce_info`)**: `AllReduce-FP32`, `AllReduce-BF16`, `AllGather`, `EP=8 AllToAll`, RDMA-capable `Broadcast`, and HBM DMA-BUF registration PASS.

### Silicon Roofline Peak (`benchmarks/bench_silicon_peak.cpp`, Gaudi2 HL-225, `0` SynapseAI libs)

| Kernel / Workload | Time (`us`) | Compute | HBM2E BW | % Silicon Peak |
|---|---:|---:|---:|---:|
| BF16 4-DCORE MME (`4096×4096×4096 NT`) | `328.2` | **`418.8 TFLOPS`** | `306.7 GB/s` | **`96.9%`** of 432 TF |
| FP8_143 4-DCORE MME (`8192×8192×4096 NT`) | `657.1` | **`836.6 TFLOPS`** | `306.4 GB/s` | **`96.7%`** of 865 TF |
| FP8_143 4-DCORE MME (`4096×4096×4096 NN`) | `167.5` | **`820.8 TFLOPS`** | `400.8 GB/s` | **`94.9%`** of 865 TF |
| FP8 Prefill Proj (`1024×12352×2048`) | `68.9` | **`751.8 TFLOPS`** | `764.6 GB/s` | **`86.9%`** of 865 TF |
| HBM2E Decode BF16 (`1×248320×2048`) | `442.4` | `2.3 TFLOPS` | **`2,300.5 GB/s`** | **`93.9%`** of 2.45 TB/s |
| HBM2E Decode FP8 (`1×248320×2048`) | `222.8` | `4.6 TFLOPS` | **`2,285.1 GB/s`** | **`93.3%`** of 2.45 TB/s |

### Head-to-Head vs Official SynapseAI `vllm-gaudi` (`Qwen4-35B-A3B-FP8`, `benchmarks/bench_vllm_vs_synapse.py`)
Fresh back-to-back runs on the exact same HL-225 card, same model, same prompts, and synchronized 20 Hz dual-rail (`54V + 12V`) `hwmon` board power (idle `95.0 W`):

| Workload (`Qwen4-35B-A3B-FP8`) | `gaudi-open v0.6.1` (0 SynapseAI) | Official SynapseAI `vllm-gaudi` | Speedup / Efficiency |
|---|---:|---:|---:|
| Engine Startup (Plain / MTP `k=3`) | **`29.93 s`** / **`29.66 s`** | `87.98 s` / `66.87 s` | **`2.94×`** / **`2.25×` faster** |
| Graph Compile (`B=1..32` / MTP `B=1..8`) | **`29.4 ms`** / **`20.1 ms`** (AOT) | `> 9 min` (JIT buckets) | **`> 18,000×` faster** |
| Prefill-1024 (Single / Sustained) | `171.5 ms` (`5,971` / `6,029 tok/s`) | `162.1 ms` (`6,318` / `6,247 tok/s`) | `96.5%` sustained throughput |
| Prefill-1024 Board Power & Energy | **`192.4 W`**, **`0.0319 J/tok`** (`31.33 tok/J`) | `283.7 W`, `0.0454 J/tok` (`22.02 tok/J`) | **`-91.3 W` (`+42.3%` tok/J)** |
| Prefill-4096 | `638.0 ms` (`6,420 tok/s`) | `590.1 ms` (`6,942 tok/s`) | `92.5%` of closed compiler |
| Decode Plain `B=1` (Steady / E2E) | **`161.4`** / **`152.4 tok/s`** (`6.20 ms/step`) | `94.5` / `91.6 tok/s` (`10.58 ms/step`) | **`1.71×` faster steady** |
| Decode Plain `B=1` Power & Energy | **`184.5 W`**, **`1.212 J/tok`** (`0.83 tok/J`) | `161.1 W`, `1.753 J/tok` (`0.57 tok/J`) | **`-30.9%` J/tok (`+44.6%` tok/J)** |
| Decode Plain `B=4` (Steady / E2E) | **`444.4`** / **`420.2 tok/s`** (`9.00 ms/step`) | `282.1` / `262.0 tok/s` (`14.18 ms/step`) | **`1.58×` faster steady** |
| Decode Plain `B=8` (Steady / E2E) | **`627.0`** / **`586.9 tok/s`** (`12.76 ms/step`) | `429.4` / `403.2 tok/s` (`18.63 ms/step`) | **`1.46×` faster steady** |
| Decode Plain `B=8` Power & Energy | **`224.8 W`**, **`0.383 J/tok`** (`2.61 tok/J`) | `212.9 W`, `0.528 J/tok` (`1.89 tok/J`) | **`-27.5%` J/tok (`+37.9%` tok/J)** |
| Decode Plain `B=16` (Steady / E2E) | **`797.5`** / **`734.0 tok/s`** (`20.06 ms/step`) | — | — |
| Decode Plain `B=32` (Steady / E2E) | **`1,153.9`** / **`1,037.1 tok/s`** (`27.73 ms/step`) | `864.1` / `814.4 tok/s` (`37.03 ms/step`) | **`1.34×` faster steady** |
| Decode MTP `k=3` `B=1` (Steady / E2E) | **`209.3`** / **`193.8 tok/s`** (`10.11 ms/step`) | `177.4` / `152.7 tok/s` | **`1.18×` steady / `1.27×` E2E** |
| Decode MTP `k=3` `B=1` Power & Energy | **`216.4 W`**, **`1.117 J/tok`** (`0.90 tok/J`) | `194.7 W`, `1.273 J/tok` (`0.79 tok/J`) | **`-12.3%` J/tok (`+14.0%` tok/J)** |
| Decode MTP `k=3` `B=4` (E2E / Power) | **`385.7 tok/s`**, **`0.630 J/tok`** (`1.59 tok/J`) | `312.8 tok/s`, `0.675 J/tok` (`1.48 tok/J`) | **`1.23×` E2E (`+7.1%` tok/J)** |
| Decode MTP `k=3` `B=8` (Steady / E2E) | **`477.7`** / **`452.4 tok/s`** (`36.67 ms/step`) | — | — |
| Validation (`math`, `code`, `needle-1024/4096`, `k=0==k=3`) | **100% PASS** (`5/5` bit-exact `k=0 == k=3`) | PASS | **Lossless & 0 SynapseAI libs** |

### `vLLM` V1 (`vllm-gaudi-open`: MME FA2 + PagedAttention + APC + TP + Fused MoE `.gplan` + MTP)
64 output tokens per request (`ignore_eos=True`), zero SynapseAI verified via `/proc/*/maps`:

| Model | Precision | `B=1` | `B=4` | `B=8` | `B=16` |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | `BF16` | `166.9 tok/s` | `515.0 tok/s` | `756.3 tok/s` | **`942.3 tok/s`** |
| `Qwen3-1.7B` (16/16 exact parity vs CPU) | `BF16` | `155.8 tok/s` | `401.0 tok/s` | `558.3 tok/s` | **`694.9 tok/s`** |
| `Qwen3-1.7B` (`GAUDI_OPEN_QUANT=fp8`) | `W8A8 FP8` | `141.9 tok/s` | — | `534.5 tok/s` | **`673.3 tok/s`** |

- **MME-Tiled SRAM Prefill FlashAttention-2** (`Qwen3-1.7B`, `2,048`-token prompt): `10.519 s` (pure-TPC) → **`1.650 s` (`6.38×` faster end-to-end, `cos=1.000000`, `top1_match=True`)**.
- **Automatic Prefix Caching (APC)** (~420-token shared prefix across 3×128-token KV pages): `1,055.2 ms` cold → **`309.1 ms` warm (`3.41×` faster)**.
- **Multi-Card Tensor Parallelism (`TP=2` vs `TP=1` on `Qwen3-1.7B`)**: **`cos = 0.999991`**, `rank0_vs_rank1_diff = 0.000000`, `top1_match = True`.
- **Device-Side Fused Sparse MoE Persistent `.gplan`** (8 experts, top-2 vs PyTorch CPU):
  - **BF16 MoE**: **`cos = 0.999992`**, `298.6 us` persistent `.gplan` (`14.43 MB`, zero host round-trips).
  - **FP8_143 MoE (`GAUDI_OPEN_QUANT=fp8`)**: **`cos = 0.997866`**, `414.8 us` persistent `.gplan`.
  - **Block-Scaled FP8 MoE (`GAUDI_OPEN_QUANT=fp8_block`)**: **`cos = 0.999743`** (`8.14 MB`, `568.1 us`), and **`cos = 0.9999999`** (`max_err = 0.000002`, `377.9 us`) directly on real `Qwen4-35B-A3B-FP8` `128×128` `weight_scale_inv` safetensors weights with zero dequantization!
  - **W4A8 Packed INT4 MoE (`GAUDI_OPEN_QUANT=w4a8`)**: **`cos = 0.994742`** (`5.19 MB`, `2.8×` smaller HBM vs BF16, `565.8 us`).
- **Chunked Prefill Scheduling (`GAUDI_OPEN_CHUNK_SIZE=256`, `512`-token prompt on `Qwen3-1.7B`)**: **`cos = 1.0000005`**, `top1_match = True` (`390.0 ms` vs `385.7 ms` unchunked — ~1% overhead with bounded activation scratch!).
- **FP8_143 KV Cache (`GAUDI_OPEN_KV_CACHE_DTYPE=fp8`, `Qwen3-1.7B` chunked prefill + decode)**: **`cos = 0.999452`**, **2.0× smaller KV HBM** (`117.4 MB` vs `234.9 MB`), enabling `128K+` context on 96 GB HL-225 cards.
- **Multi-Card Expert Parallelism (`EP=2` vs `EP=1`, sharded 4+4 experts + TCP-Ring `go_comm_alltoall`)**: **`cos = 1.0000000`**, `rank0_vs_rank1_diff = 0.000000`, `5.00 MB/rank` vs `8.14 MB` `EP=1`.
- **Checkpoint-Native MTP Draft Head (`mtp.*` Transformer layer + `eh_proj` on Gaudi2)**: **`cos = 0.999990`** (BF16) / **`cos = 0.997060`** (FP8) vs PyTorch CPU, matching all 3 chained draft tokens bit-for-bit; falls back seamlessly to prompt-lookup drafting on models without `mtp.*` weights (`151.0` → `189.9 tok/s`, `1.26×` lossless on `Qwen3-1.7B`).
- **Full End-to-End Hybrid `Qwen4-35B-A3B-FP8` + 27-Layer Multimodal Vision Encoder (`HybridMoEEngine` + `Qwen4VisionEncoder`)**:
  - **27-Layer Real `Qwen4-VL` Vision Encoder** (`PatchEmbed -> 27× ViT Block -> SpatialMerge2×2 -> Merger MLP` vs CPU FP32): **`cos = 0.999829`**.
  - **4-Layer Hybrid Prefix** (3× Gated-DeltaNet + 1× FullAttn + 1,024 native Block-FP8 experts vs CPU FP32): **`cos = 0.999961`** (prefill) / **`cos = 0.999499`** (stateful decode), exact top-1 token match on both.
  - **Full 40-Layer Compiled `.gplan` & Multimodal OpenAI Vision Serving on a Single 96 GB HL-225 Card** (`tests/test_v07_multimodal.py` — **`7 / 7` PASS**):
    - Compiled Text (`HybridMoEEngine` / `CompiledHybridLLM`): **`163.3 tok/s`** plain / **`296.2 tok/s`** lossless MTP `k=3` (bit-exact `k=0 == k=3`).
    - OpenAI `/v1/chat/completions` Base64 PNG Image (`image_url`, red circle): `vision=501.2 ms`, `prefill=55.5 ms`, lossless `plain == MTP k=3` → **`'A red circle.'`**.
    - OpenAI `/v1/chat/completions` 4-Frame RGB Video (`video_url.frames`): `vision=563.6 ms`, **`216.9 tok/s` MTP `k=3`**.
    - Exact FP32 Logits Readback (`q4_engine_get_last_logits_f32`): `argmax == on-device argmax` + vLLM V1 `mm_features` & 3D MRoPE PASS + **`0` SynapseAI libs**.

### `llama.cpp` (`ggml-gaudi`)
- **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS (`1,343 / 1,343` `FLASH_ATTN_EXT` including `F16`/`BF16`/`Q8_0` KV caches up to `kv=16384`).
- `Qwen2.5-1.5B-Instruct` with **Vectorized 4D `Q8_0` KV Dequant + MME-Tiled SRAM FA2** (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`):
  - `Q4_K_M`: **`198.82 t/s`** (`pp512`, **`11.6×` faster** than `v0.2.0`'s `17.1 t/s`!) and **`194.17 t/s`** (`pp2048` — virtually flat scaling at 4× context!).
  - `Q5_K_M`: **`106.91 t/s`** (`pp512`, **`6.25×` faster**), `18.28 t/s` (`tg64`).
  - `IQ4_XS`: **`111.87 t/s`** (`pp512`, **`6.54×` faster**), `21.79 t/s` (`tg64`).

### PyTorch `PrivateUse1` (`torch.gaudi_open`)
- **`18 / 18`** hardware self-tests PASS (`0` SynapseAI libs):
  - HBM + PDMA, 4-DCORE MME (`BF16`/`FP32`/`BMM`), 24-TPC pure-ALU ops, eager `SwiGLUBlock` (`cos=1.000001`), native MME-FA2 SDPA (`cos=0.999996`), full Autograd + SGD training (`grad_err=0.000000`, loss `1.0127 → 0.0431`).
  - **`torch.compile(backend="gaudi_open")` Single-CS `.gplan`**: **`7.22×` faster** (`0.19 ms` vs `1.38 ms`); **`dynamic=True` Full Attention+SDPA+SwiGLU Layer** (`S=64/128/256`, `cos=1.00000`); **Automatic FX Subgraph Partitioning** (`max_err=0.000000`).
  - **Multi-Tile SRAM-Tiled MME FA2 Backward (`torch.gaudi_open.flash_attention`) + `FusedAdamW`**: `S=256` causal GQA **`dQ=0.999992, dK=0.999992, dV=0.999996`**, `FusedAdamW` `err=0.000001`, Attention+LoRA loss `1.0026 → 0.6730`.
  - **Single-`.gplan` Compiled Training (`compile_training_step`)**: Forward + Backward + `FusedAdamW` in **1 `HL_IOCTL_CS`** (`loss 1.0675 → 0.0066`, **`0.37 ms/step`**).
  - **`torch.distributed` `ProcessGroupGaudiOpen` (`dist.Backend.GAUDI_OPEN`)**: DDP `AllReduce(AVG)`, FSDP `_allgather_base` + `_reduce_scatter_base`, EP `alltoall_base`, HBM DMA-BUF export (`dmabuf_fd=5`).
  - **Open-Source Triton-to-TPC / MLIR Frontend (`@triton_tpc.jit`)**: compiles Python Triton kernels through typed MLIR `tpc` dialect IR → pure-ALU `lookup=0` Gaudi2 ELF → `.gplan`: RMSNorm (`err=9.54e-07`, `24.3 us`), Softmax (`err=7.45e-09`, `31.7 us`), Triton+MME single-`.gplan` (`err=1.53e-05`, `37.0 us`, `lookup=0`).
  - **Native PyTorch `DeviceMesh` + `DTensor` + `FSDP2` (`fully_shard`) + LoRA & RoCE Benchmark**: `36` FSDP2 DTensor params (`LlamaBlock ×2 + LoRA r=8`, loss `2.0536 → 1.5353`), `hbl_0` `24/24` × 100 Gbps RoCE ports (`dmabuf_mr=True`, `1.10 GB/s` 2-rank TCP-ring busbw).
  - **Native Hardware FP8_143 MME GEMM & 3D Interleaved MRoPE**: `torch.gaudi_open.gemm_fp8_mme` (`cos=0.999673`) & `torch.gaudi_open.mrope_3d` (exact pass-through tail `0.0`).
  - **Triton-to-TPC v0.7 (`tl.dot` 4-DCORE MME, `for`-Loop Tiling & `@triton_tpc.autotune`, `lookup=0`)**: `for`-loop tiled reduce (`err=0.0e+00`), tiled online-softmax (`err=7.5e-09`), Python-authored Triton FlashAttention-2 (`tl.dot` + causal `tl.softmax` + `tl.dot` in 1 `.gplan`, **`cos=0.999999`**, `132.1 us`), Triton Fused SwiGLU-MLP (3× `tl.dot` + SiLU*Up in 1 `.gplan`, **`cos=0.999995`**, `40.8 us`), and `@triton_tpc.autotune` (`best={'BLOCK_K': 256}`, `27.9 us`).
  - **RoCE Verbs GPUDirect Probe & 8-Rank Scaling**: `torch.gaudi_open.roce_probe_verbs()` (`hbl_0` `24/24` active ports, `2,400 Gbps`), 8-rank Ring `AllReduce` + `Broadcast`, and `benchmarks/bench_fsdp2_roce.py` (2-rank & 8-rank + FSDP2 LoRA).

---

## Building & Installing

### Prerequisites
- Linux kernel with open `habanalabs` driver (`/dev/accel/accel0` + `<drm/habanalabs_accel.h>`).
- CMake ≥ 3.16, GCC/Clang (C11/C++17), Python 3.
- Open-source `tpc-clang` (`HabanaAI/habana_tpc_llvm`) to compile TPC kernels from source, **or** pass `-DGAUDI_OPEN_PREBUILT_KERNELS_DIR=/path/to/kernels` to embed prebuilt `.bin` files without LLVM.

### Build & Test Core Library
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/go_test_core
./build/go_test_kernels
sudo cmake --install build --prefix /usr/local
```

### Build `llama.cpp` with `ggml-gaudi`
Copy `integrations/ggml-gaudi/` into `llama.cpp/ggml/src/ggml-gaudi` (and `ggml-gaudi.h` into `ggml/include/`), then:
```bash
cmake -S llama.cpp -B llama.cpp/build -DGGML_GAUDI=ON -DGGML_GAUDI_OPEN_DIR=/path/to/gaudi-open
cmake --build llama.cpp/build -j$(nproc)
./llama.cpp/build/bin/llama-completion -m model-q4_k_m.gguf -ngl 99 -fa 1 -p "The capital of France is"
```

### Install & Run `vllm-gaudi-open`
```bash
cd integrations/vllm-gaudi-open
./build_ext.sh
pip install --no-build-isolation --no-deps -e .

# Run standard vLLM OpenAI API server (zero SynapseAI!)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open \
  vllm serve /path/to/Qwen3-1.7B --max-model-len 2048 --enable-prefix-caching

# Or run the full-silicon Multimodal Vision & Text OpenAI server for Qwen4-35B-A3B-FP8 (MTP k=3, 0 SynapseAI!)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m vllm_gaudi_open.serve \
  --model /path/to/Qwen4-35B-A3B-FP8 --port 8000 --spec-k 3
```

### Install & Test PyTorch `PrivateUse1` (`torch.gaudi_open`)
```bash
cd integrations/torch-gaudi-open
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ./build_ext.sh
pip install --no-build-isolation --no-deps -e .
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 tests/test_torch_gaudi_open.py
```

### Environment Variables
- `GAUDI_OPEN_LIB`: Override path to `libgaudi_open.so`.
- `GAUDI_OPEN_KERNELS_DIR`: Override directory for `.bin` TPC kernels (by default uses compiled-in embedded kernels).
- `GAUDI_OPEN_QUANT`: Set `fp8`, `fp8_block` (native `128×128` `weight_scale_inv`), or `w4a8` (`0.5 B/wt` packed INT4) in `vllm-gaudi-open`.
- `GAUDI_OPEN_KV_CACHE_DTYPE`: Set `fp8` for 1-byte/element FP8_143 paged KV cache (`2×` capacity for `128K+` context; default `bf16`).
- `GAUDI_OPEN_CHUNK_SIZE`: Set chunked prefill token budget (e.g. `512` or `1024`; default `0` = unchunked).
- `GAUDI_OPEN_MME_FA2`: Set `0` to disable MME-tiled SRAM prefill FlashAttention-2 (default `1`).
- `GAUDI_OPEN_GPLAN_CACHE`: Set `0` to disable persistent `.gplan` decode/MTP bucketing (default `1`).
- `GAUDI_OPEN_MTP_K`: Set `1`–`4` to enable lossless MTP speculative verification in `vllm-gaudi-open` (default `0`).
- `GAUDI_OPEN_COMM_TRANSPORT`: Select multi-card collective transport (`auto`, `shm`, `tcp`, `roce`).
- `GAUDI_OPEN_ROCE_PORTS`: Number of active `hbl_0` RoCE ports to stripe RC QPs across (`1`–`24`, default `8`).

---

## Roadmap (`v0.8.0` — Intel Gaudi2 HL-225 Focus)

> **Scope Note:** `gaudi-open` targets **Intel Gaudi2 (HL-225)** exclusively; Gaudi3 (HL-325) is out of scope.

1. **Multi-Node 8× HL-225 Cluster Validation & Scale-Out RoCEv2 Tuning**: end-to-end multi-node `FSDP2` / `EP=8` / `TP=8` benchmarks over externally routed 24×100 Gbps `hbl_0` switches with zero-copy GPUDirect HBM DMA-BUF `IBV_WR_RDMA_WRITE_WITH_IMM`.
2. **Paged Continuous-Batching Multimodal Vision Scheduling**: concurrent multi-request mixed image/video/text batching inside `vllm-gaudi-open` with on-device HBM `Qwen4VisionEncoder` sharing the compiled `.gplan` engine's `/dev/accel/accelN` handle.
3. **Triton-to-TPC Persistent SRAM Double-Buffering & Multi-Head FlashAttention Backward**: extend `@triton_tpc.jit` `tl.dot` lowering with explicit SRAM ping-pong pipelines and FP8 `tl.dot` emission.
4. **Speculative Tree / EAGLE & Quantized W4A8/NVFP4 Full-Model Serving**: extend single-CS `.gplan` engines with NVFP4 (`E2M1` + `E4M3`) weights for 70B+ single-card serving on 96 GB HL-225.

---

## License
- Core library, open TPC kernels, and `ggml-gaudi`: **MIT License** (see `LICENSE`).
- `integrations/vllm-gaudi-open/`: **Apache License 2.0**.
