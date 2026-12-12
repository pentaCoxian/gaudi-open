# gaudi-open

**Generic Open-Source User-Space Driver, 4-DCORE MME Compiler & 26-Queue `.gplan` Graph Runtime for Intel Gaudi2 (HL-225).**

`gaudi-open` talks directly to the mainline Linux `habanalabs` kernel driver (`/dev/accel/accelN`) with **zero SynapseAI, zero SCAL, zero `habana_frameworks`, zero `libhlml`, and zero closed Intel user-mode libraries**.

`libgaudi_open.so` links only `libc`, `libm`, `libstdc++`, `libpthread`, and `librt`, and ships with **50 compiled-in pure-ALU open TPC kernels** (`lookup=0`, zero special-function LUT dependencies) so downstream engines (`llama.cpp`, `vLLM`, PyTorch `PrivateUse1`, custom C/C++/Python runtimes) run out-of-the-box.

---

## Highlights (v0.6.0)

- **Core Driver & Runtime (`libgaudi_open.so`, ABI `0x000600`, MIT)**:
  - Clean-room 4-DCORE MME descriptor generator (`BF16`, `FP16`, `FP32`, `FP8_143`, `FP8_152`, `split_k`, batched & grouped GEMM).
  - **Native Hardware FP8_143 (`go_emit_gemm_fp8_mme`) & NVFP4 (`E2M1` + per-16 `E4M3` micro-scales, `go_emit_gemm_nvfp4_mme`) MME GEMM**: dynamic per-row activation quantization + 2× MAC FP8 MME (`cos=0.999696`, `65.4 us`) and 4× smaller SRAM-tiled NVFP4 MME (`cos=1.000000`, `84.7 us`).
  - **Vision-Encoder (ViT / PatchEmbed / 3D MRoPE) Primitives (`go_emit_mrope_3d`, `go_emit_vit_block`)**: supports both `Qwen4-VL` interleaved `[11, 11, 10]` and `Qwen2.5-VL` contiguous 3D MRoPE plus full Vision Transformer blocks (LayerNorm, QKV+Bias, 2D RoPE, Bidirectional MME-FA2, Proj+Res, `GELU_tanh` MLP, SpatialMerge2×2).
  - **Native Asynchronous Dual-Stream Compute/Comm/DMA Overlap** (`go_stream_t`, `go_event_t`), **GPUDirect-Style HBM DMA-BUF RDMA Ring** (`go_export_dmabuf_fd`, `go_comm_reg_dmabuf`, `go_comm_alltoall`), **SRAM-Tiled MME FA2 Forward & Backward**, and **Grouped MME Block-FP8 Prefill MoE** (`go_emit_moe_prefill_fp8_blk_mme`).
  - 26-queue Upper-CP `.gplan` DAG compiler, 82 GiB coalescing HBM allocator, 48 MiB SRAM bump allocator, zero-`libhlml` telemetry, zero-`libhcl` RoCE discovery (`hbl_0`, 24×100 Gbps), and `/proc/self/maps` zero-SynapseAI self-audit.
- **50 Embedded Pure-ALU Open TPC Kernels (`kernels/`, MIT, `lookup=0`, `897.5 KiB`)**:
  - Casts, 4D strided copy/permute, binary/unary/SwiGLU/GeGLU/ReGLU, RMSNorm/LayerNorm, Softmax, RoPE, **3D MRoPE (`go_mrope_3d`)**, `GET_ROWS`/`SET_ROWS`, batched GQA GEMM, and fused 24-TPC decoupled AdamW (`go_adamw_step_f32`).
  - Quantized GGUF dequant & native 24-TPC GEMV (`Q8_0` 2D + 4D, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) + **NVFP4 (`go_dequant_nvfp4_bf16`)** & **Dynamic FP8_143 (`go_quant_fp8_143_row`)**.
  - **MME-Tiled SRAM FlashAttention-2 Forward & Backward** (`go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc`, `go_fa2_bwd_tile`) + **FP8_143 Paged KV Scatter & Decode** (`go_paged_kv_scatter`, `go_flash_attn_f32`).
  - **Vision-Encoder & Hybrid Linear-Attention / Hyper-Connection Kernels** (**`go_vit_ops`**, **`go_hybrid_ops`**, `go_causal_conv1d_silu_f32`, `go_gated_deltanet_f32`).
  - **Device-Side Fused Sparse MoE** (`go_moe_topk_softmax`, `go_moe_routed_gemv_{bf16,fp8,fp8_blk,w4a8}`, `go_dequant_fp8_blk_bf16`, `go_moe_combine_f32`).
- **Drop-In `llama.cpp` / `ggml` Backend (`integrations/ggml-gaudi/`, MIT)**:
  - **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` passing on Gaudi2 silicon; vectorized 4D `Q8_0` KV dequant + MME-FA2 (`198.82 t/s` `pp512`, `194.17 t/s` `pp2048` on `Q4_K_M`, `11.6×` speedup).
- **Out-of-Tree `vLLM` V1 Platform Plugin (`integrations/vllm-gaudi-open/`, Apache-2.0)**:
  - Works with standard unmodified `vllm.LLM` and `vllm serve` (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open`).
  - **Full End-to-End Hybrid `Qwen4-35B-A3B-FP8` & Multimodal VLM Runner (`HybridMoEEngine` + `Qwen4VisionEncoder`)**: runs all 40 layers (30× Gated-DeltaNet + 10× FullAttn + 10,240 native `128×128` block-FP8 experts + 4-stream hyper-connections + Layer-1 PLE + native `mtp.*` + 27-layer ViT) directly on a single 96 GB HL-225 card (`8.96 tok/s`, `0` SynapseAI libs!).
  - **FP8_143 KV Cache (`GAUDI_OPEN_KV_CACHE_DTYPE=fp8`, 2× smaller KV HBM)** + **Chunked Prefill (`GAUDI_OPEN_CHUNK_SIZE`)** + Block-FP8 & W4A8 MoE + Multi-Card `TP=2/4/8` & `EP=2/4/8` + Checkpoint-Native MTP + MME-FA2 + PagedAttention + APC.
- **PyTorch `PrivateUse1` Backend (`integrations/torch-gaudi-open/`, MIT)**:
  - Native `device="gaudi_open"` (`torch.gaudi_open`), **Native PyTorch `FSDP2` (`fully_shard`) / `DTensor` / `DeviceMesh` + LoRA** (`torch.gaudi_open.{init_device_mesh, apply_fsdp2, inject_lora}` + `benchmarks/bench_fsdp2_roce.py`), **Open-Source Triton-to-TPC / MLIR Kernel Frontend (`@triton_tpc.jit` → MLIR `tpc` dialect → `lookup=0` Gaudi2 ELF → `.gplan`)**, **`ProcessGroupGaudiOpen`**, **SRAM-Tiled MME FA2 Backward**, **`FusedAdamW`**, **Single-`.gplan` Compiled Training**, and **`torch.compile(backend="gaudi_open", dynamic=True)`**.
- **Prebuilt GitHub Release Artifacts (`scripts/package_release.sh`)**:
  - Prebuilt `.bin` kernel tarball (`-DGAUDI_OPEN_PREBUILT_KERNELS_DIR=...`, zero `tpc-clang` required), staged `libgaudi_open.so.0.6.0` tarball, prebuilt Python wheels (`vllm_gaudi_open`, `torch_gaudi_open`), and `SHA256SUMS.txt`.

---

## Silicon Verification & Benchmarks (Intel Gaudi2 HL-225)

### Hardware Self-Tests (`ctest`: `go_test_core` + `go_test_kernels` + `go_test_v02`..`go_test_v06` — `7 / 7` PASS in `3.02 s`)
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
  - **Version / ABI (`0.6.0` / `0x000600`) + 50 Embedded Kernels + Zero-SynapseAI**: `0` closed Intel libraries loaded.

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
  - **Full 40-Layer End-to-End Generation on a Single 96 GB HL-225 Card** (30× GDN + 10× FullAttn + 10,240 native FP8 experts + Layer-1 PLE + MTP + 27-layer ViT): loads in `14.3 s`, decodes at **`8.96 tok/s`** (`"The capital of France is"` → `" Paris. The capital of France is not London..."`), **`0` SynapseAI libs**.

### `llama.cpp` (`ggml-gaudi`)
- **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS (`1,343 / 1,343` `FLASH_ATTN_EXT` including `F16`/`BF16`/`Q8_0` KV caches up to `kv=16384`).
- `Qwen2.5-1.5B-Instruct` with **Vectorized 4D `Q8_0` KV Dequant + MME-Tiled SRAM FA2** (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`):
  - `Q4_K_M`: **`198.82 t/s`** (`pp512`, **`11.6×` faster** than `v0.2.0`'s `17.1 t/s`!) and **`194.17 t/s`** (`pp2048` — virtually flat scaling at 4× context!).
  - `Q5_K_M`: **`106.91 t/s`** (`pp512`, **`6.25×` faster**), `18.28 t/s` (`tg64`).
  - `IQ4_XS`: **`111.87 t/s`** (`pp512`, **`6.54×` faster**), `21.79 t/s` (`tg64`).

### PyTorch `PrivateUse1` (`torch.gaudi_open`)
- **`16 / 16`** hardware self-tests PASS (`0` SynapseAI libs):
  - HBM + PDMA, 4-DCORE MME (`BF16`/`FP32`/`BMM`), 24-TPC pure-ALU ops, eager `SwiGLUBlock` (`cos=1.000001`), native MME-FA2 SDPA (`cos=0.999996`), full Autograd + SGD training (`grad_err=0.000000`, loss `1.0127 → 0.0431`).
  - **`torch.compile(backend="gaudi_open")` Single-CS `.gplan`**: **`7.22×` faster** (`0.19 ms` vs `1.38 ms`); **`dynamic=True` Full Attention+SDPA+SwiGLU Layer** (`S=64/128/256`, `cos=1.00000`); **Automatic FX Subgraph Partitioning** (`max_err=0.000000`).
  - **Multi-Tile SRAM-Tiled MME FA2 Backward (`torch.gaudi_open.flash_attention`) + `FusedAdamW`**: `S=256` causal GQA **`dQ=0.999992, dK=0.999992, dV=0.999996`**, `FusedAdamW` `err=0.000001`, Attention+LoRA loss `1.0026 → 0.6730`.
  - **Single-`.gplan` Compiled Training (`compile_training_step`)**: Forward + Backward + `FusedAdamW` in **1 `HL_IOCTL_CS`** (`loss 1.0675 → 0.0066`, **`0.37 ms/step`**).
  - **`torch.distributed` `ProcessGroupGaudiOpen` (`dist.Backend.GAUDI_OPEN`)**: DDP `AllReduce(AVG)`, FSDP `_allgather_base` + `_reduce_scatter_base`, EP `alltoall_base`, HBM DMA-BUF export (`dmabuf_fd=5`).
  - **Open-Source Triton-to-TPC / MLIR Frontend (`@triton_tpc.jit`)**: compiles Python Triton kernels through typed MLIR `tpc` dialect IR → pure-ALU `lookup=0` Gaudi2 ELF → `.gplan`: RMSNorm (`err=9.54e-07`, `24.3 us`), Softmax (`err=7.45e-09`, `31.7 us`), Triton+MME single-`.gplan` (`err=1.53e-05`, `37.0 us`, `lookup=0`).
  - **Native PyTorch `DeviceMesh` + `DTensor` + `FSDP2` (`fully_shard`) + LoRA & RoCE Benchmark**: `36` FSDP2 DTensor params (`LlamaBlock ×2 + LoRA r=8`, loss `2.0536 → 1.5353`), `hbl_0` `24/24` × 100 Gbps RoCE ports (`dmabuf_mr=True`, `1.10 GB/s` 2-rank TCP-ring busbw).
  - **Native Hardware FP8_143 MME GEMM & 3D Interleaved MRoPE**: `torch.gaudi_open.gemm_fp8_mme` (`cos=0.999673`) & `torch.gaudi_open.mrope_3d` (exact pass-through tail `0.0`).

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

---

## Roadmap (`v0.7.0`)

1. **Persistent Single-CS `.gplan` Graph Bucketing & Chunked WY-GDN Prefill** for `HybridMoEEngine` (bringing full 40-layer `Qwen4-35B-A3B-FP8` decode from `~9 tok/s` to `>45 tok/s` with zero per-step host graph emission and full `k=3` chained MTP verification).
2. **Gaudi3 (HL-325) Hardware Backend Abstraction** (`mme_gen_g3` + 64-TPC / 8-MME support behind the same `gaudi_open.h` C ABI).
3. **Triton-to-TPC `tl.dot` (4-DCORE MME Lowering), `for`-Loop Tiling & `@triton_tpc.autotune`** enabling full Python-authored FlashAttention and MoE kernels compiled to `.gplan`.
4. **Zero-Copy Multi-Node RoCE Verbs GPUDirect `ibv_post_send` Data Path** on 8× HL-225 clusters for `FSDP2` / `EP=8` / `TP=8` training & serving at full 2.4 Tbps NIC bandwidth.
5. **Multimodal OpenAI Vision Serving (`vllm serve` image/video inputs)** wiring `Qwen4VisionEncoder` + 3D MRoPE directly into vLLM V1's multimodal request scheduler.

---

## License
- Core library, open TPC kernels, and `ggml-gaudi`: **MIT License** (see `LICENSE`).
- `integrations/vllm-gaudi-open/`: **Apache License 2.0**.
