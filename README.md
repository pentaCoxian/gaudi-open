# gaudi-open

**Generic Open-Source User-Space Driver, 4-DCORE MME Compiler & 26-Queue `.gplan` Graph Runtime for Intel Gaudi2 (HL-225).**

`gaudi-open` talks directly to the mainline Linux `habanalabs` kernel driver (`/dev/accel/accelN`) with **zero SynapseAI, zero SCAL, zero `habana_frameworks`, zero `libhlml`, and zero closed Intel user-mode libraries**.

`libgaudi_open.so` links only `libc`, `libm`, `libstdc++`, `libpthread`, and `librt`, and ships with **45 compiled-in pure-ALU open TPC kernels** (`lookup=0`, zero special-function LUT dependencies) so downstream engines (`llama.cpp`, `vLLM`, PyTorch `PrivateUse1`, custom C/C++/Python runtimes) run out-of-the-box.

---

## Highlights (v0.5.0)

- **Core Driver & Runtime (`libgaudi_open.so`, ABI `0x000500`, MIT)**:
  - Clean-room 4-DCORE MME descriptor generator (`BF16`, `FP16`, `FP32`, `FP8_143`, `FP8_152`, `split_k`, batched & grouped GEMM).
  - **Native Asynchronous Dual-Stream Compute/Comm/DMA Overlap** (`go_stream_t`, `go_event_t`, `go_stream_submit_{plan,allreduce_f32,alltoall,pdma_h2d,pdma_d2h}`): overlaps `go_plan_exec_async` 4-DCORE MME `.gplan` execution with concurrent RoCE/TCP collectives and PDMA KV prefetching.
  - **GPUDirect-Style HBM DMA-BUF Export (`go_export_dmabuf_fd`) & `libibverbs` `ibv_reg_dmabuf_mr` RDMA Ring** (`src/go_rdma.cpp`, `go_comm_reg_dmabuf`, `go_comm_alltoall`): exports Gaudi2 HBM via mainline `DRM_IOCTL_HL_MEMORY`, dynamically loads `libibverbs.so.1` with zero compile-time dependency, and provides `2*(W-1)`-step Ring `AllReduce`/`AllGather`/`Broadcast`/`Barrier` plus `(W-1)`-step Ring `All-to-All`.
  - **MME-Tiled 48 MiB SRAM FlashAttention-2 Forward (`go_emit_flash_attn_prefill_mme`, BF16 & FP8_143 KV) & Backward (`go_emit_flash_attn_backward_mme`)**: tiles `Q/K/V/dO/S/dP/P/dS` in 48 MiB SRAM with 4-DCORE MME and automatic MME GQA head reduction.
  - **Grouped MME Block-FP8 Prefill MoE (`go_emit_moe_prefill_fp8_blk_mme`)**: streams `128×128` `weight_scale_inv` FP8 weights into 48 MiB SRAM and fires 4-DCORE MME BF16 GEMMs for full-speed 35B–671B MoE prefill.
  - 26-queue Upper-CP `.gplan` DAG compiler, 82 GiB coalescing HBM allocator, 48 MiB SRAM bump allocator, zero-`libhlml` telemetry, zero-`libhcl` RoCE discovery (`hbl_0`, 24×100 Gbps), and `/proc/self/maps` zero-SynapseAI self-audit.
- **45 Embedded Pure-ALU Open TPC Kernels (`kernels/`, MIT, `lookup=0`, `786.0 KiB`)**:
  - Casts, 4D strided copy/permute, binary/unary/SwiGLU/GeGLU/ReGLU, RMSNorm/LayerNorm, Softmax, RoPE, `GET_ROWS`/`SET_ROWS`, batched GQA GEMM, and fused 24-TPC decoupled AdamW (`go_adamw_step_f32`).
  - Quantized GGUF dequant & native 24-TPC GEMV (`Q8_0` 2D + 4D, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`).
  - **MME-Tiled SRAM FlashAttention-2 Forward & Backward** (`go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc`, **`go_fa2_bwd_tile`**) + **FP8_143 Paged KV Scatter & Zero-Inner-Shuffle Decode** (`go_paged_kv_scatter`, `go_flash_attn_f32` `kv_dt=4`).
  - **Hybrid Linear-Attention / Gated-DeltaNet** (**`go_causal_conv1d_silu_f32`** `K=4` VRF shift-register + **`go_gated_deltanet_f32`** VRF-resident recurrence for `Qwen4-35B-A3B-FP8` / `Qwen3-Next`).
  - **Device-Side Fused Sparse MoE** (`go_moe_topk_softmax`, `go_moe_routed_gemv_{bf16,fp8,fp8_blk,w4a8}`, **`go_dequant_fp8_blk_bf16`**, `go_moe_combine_f32`).
- **Drop-In `llama.cpp` / `ggml` Backend (`integrations/ggml-gaudi/`, MIT)**:
  - **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` passing on Gaudi2 silicon; vectorized 4D `Q8_0` KV dequant + MME-FA2 (`198.82 t/s` `pp512`, `194.17 t/s` `pp2048` on `Q4_K_M`, `11.6×` speedup).
- **Out-of-Tree `vLLM` V1 Platform Plugin (`integrations/vllm-gaudi-open/`, Apache-2.0)**:
  - Works with standard unmodified `vllm.LLM` and `vllm serve` (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open`).
  - **FP8_143 KV Cache (`GAUDI_OPEN_KV_CACHE_DTYPE=fp8`, 2× smaller KV HBM for `128K+` context)** + **Chunked Prefill Scheduling (`GAUDI_OPEN_CHUNK_SIZE`)** + Native `128×128` Block-Scaled FP8 (`fp8_block`) & W4A8 (`w4a8`) MoE + Multi-Card `EP=2/4/8` (`go_comm_alltoall`) + Checkpoint-Native `mtp.*` Draft Head + MME-FA2 + PagedAttention + APC + Multi-Card `TP=2/4/8`.
- **PyTorch `PrivateUse1` Backend (`integrations/torch-gaudi-open/`, MIT)**:
  - Native `device="gaudi_open"` (`torch.gaudi_open`), **`torch.distributed` `ProcessGroupGaudiOpen` (`backend="gaudi_open"`, DDP/FSDP/TP×EP with HBM DMA-BUF)**, **SRAM-Tiled MME FA2 Backward (`torch.gaudi_open.flash_attention`)**, **`torch.gaudi_open.FusedAdamW`**, **Single-`.gplan` Compiled Training (`compile_training_step`, `backend="gaudi_open_train"`)**, and **`torch.compile(model, backend="gaudi_open", dynamic=True)`** with full Attention+SDPA+SwiGLU compilation, dynamic shape cache, and automatic FX subgraph partitioning.
- **Prebuilt GitHub Release Artifacts (`scripts/package_release.sh`)**:
  - Prebuilt `.bin` kernel tarball (`-DGAUDI_OPEN_PREBUILT_KERNELS_DIR=...`, zero `tpc-clang` required), staged `libgaudi_open.so.0.5.0` tarball, prebuilt Python wheels (`vllm_gaudi_open`, `torch_gaudi_open`), and `SHA256SUMS.txt`.

---

## Silicon Verification & Benchmarks (Intel Gaudi2 HL-225)

### Hardware Self-Tests (`ctest`: `go_test_core` + `go_test_kernels` + `go_test_v02` + `go_test_v03` + `go_test_v04` + `go_test_v05` — `6 / 6` PASS in `2.21 s`)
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

### `llama.cpp` (`ggml-gaudi`)
- **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS (`1,343 / 1,343` `FLASH_ATTN_EXT` including `F16`/`BF16`/`Q8_0` KV caches up to `kv=16384`).
- `Qwen2.5-1.5B-Instruct` with **Vectorized 4D `Q8_0` KV Dequant + MME-Tiled SRAM FA2** (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`):
  - `Q4_K_M`: **`198.82 t/s`** (`pp512`, **`11.6×` faster** than `v0.2.0`'s `17.1 t/s`!) and **`194.17 t/s`** (`pp2048` — virtually flat scaling at 4× context!).
  - `Q5_K_M`: **`106.91 t/s`** (`pp512`, **`6.25×` faster**), `18.28 t/s` (`tg64`).
  - `IQ4_XS`: **`111.87 t/s`** (`pp512`, **`6.54×` faster**), `21.79 t/s` (`tg64`).

### PyTorch `PrivateUse1` (`torch.gaudi_open`)
- **`13 / 13`** hardware self-tests PASS (`0` SynapseAI libs):
  - HBM + PDMA, 4-DCORE MME (`BF16`/`FP32`/`BMM`), 24-TPC pure-ALU ops, eager `SwiGLUBlock` (`cos=1.000001`), native MME-FA2 SDPA (`cos=0.999996`), full Autograd + SGD training (`grad_err=0.000000`, loss `1.0127 → 0.0431`).
  - **`torch.compile(backend="gaudi_open")` Single-CS `.gplan`**: **`7.12×` faster** (`0.20 ms` vs `1.39 ms`); **`dynamic=True` Full Attention+SDPA+SwiGLU Layer** (`S=64/128/256`, `cos=1.00000`); **Automatic FX Subgraph Partitioning** (`max_err=0.000000`).
  - **Multi-Tile SRAM-Tiled MME FA2 Backward (`torch.gaudi_open.flash_attention`) + `FusedAdamW`**: `S=256` causal GQA **`dQ=0.999992, dK=0.999992, dV=0.999996`**, `FusedAdamW` `err=0.000001`, Attention+LoRA loss `1.0026 → 0.6730`.
  - **Single-`.gplan` Compiled Training (`compile_training_step`)**: Forward + Backward + `FusedAdamW` in **1 `HL_IOCTL_CS`** (`loss 1.0675 → 0.0066`, **`0.34 ms/step`**).
  - **`torch.distributed` `ProcessGroupGaudiOpen` (`dist.Backend.GAUDI_OPEN`)**: DDP `AllReduce(AVG)`, FSDP `_allgather_base` + `_reduce_scatter_base`, EP `alltoall_base`, HBM DMA-BUF export (`dmabuf_fd=5`).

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

## Roadmap (`v0.6.0`)

1. **Full End-to-End Hybrid `Qwen4-35B-A3B-FP8` / DeepSeek-V3/R1 Multi-Layer Model Runner** in `vllm-gaudi-open` wiring Gated-DeltaNet + Sparse Indexer Full Attention + Grouped Block-FP8 MoE + Native MTP into a single persistent `.gplan` server.
2. **Gaudi3 (HL-325) Hardware Backend Abstraction** (`mme_gen_g3` + 64-TPC / 8-MME support behind the same `gaudi_open.h` C ABI).
3. **Full PyTorch `FSDP2` / `DTensor` & Multi-Node RoCE Benchmarks** scaling Llama-3-8B / Qwen3-32B LoRA & pretraining across 8× HL-225 nodes via `ProcessGroupGaudiOpen`.
4. **Native FP8 / NVFP4 MME GEMM & Vision-Encoder (ViT / PatchEmbed / MRoPE) Support** for multimodal VLMs (`Qwen4-VL`, `Qwen2.5-VL`) directly on `libgaudi_open.so`.
5. **Open-Source Triton-to-TPC / MLIR Kernel Frontend** compiling Python `@triton.jit` kernels directly to `lookup=0` Gaudi2 TPC binaries embedded in `.gplan`.

---

## License
- Core library, open TPC kernels, and `ggml-gaudi`: **MIT License** (see `LICENSE`).
- `integrations/vllm-gaudi-open/`: **Apache License 2.0**.
