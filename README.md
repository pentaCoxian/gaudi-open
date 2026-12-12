# gaudi-open

**Generic Open-Source User-Space Driver, 4-DCORE MME Compiler & 26-Queue `.gplan` Graph Runtime for Intel Gaudi2 (HL-225).**

`gaudi-open` talks directly to the mainline Linux `habanalabs` kernel driver (`/dev/accel/accelN`) with **zero SynapseAI, zero SCAL, zero `habana_frameworks`, zero `libhlml`, and zero closed Intel user-mode libraries**.

`libgaudi_open.so` links only `libc`, `libm`, `libstdc++`, `libpthread`, and `librt`, and ships with **41 compiled-in pure-ALU open TPC kernels** (`lookup=0`, zero special-function LUT dependencies) so downstream engines (`llama.cpp`, `vLLM`, PyTorch `PrivateUse1`, custom C/C++/Python runtimes) run out-of-the-box.

---

## Highlights (v0.4.0)

- **Core Driver & Runtime (`libgaudi_open.so`, ABI `0x000400`, MIT)**:
  - Clean-room 4-DCORE MME descriptor generator (`BF16`, `FP16`, `FP32`, `FP8_143`, `FP8_152`, `split_k`, batched & grouped GEMM).
  - **GPUDirect-Style HBM DMA-BUF Export (`go_export_dmabuf_fd`) & `libibverbs` `ibv_reg_dmabuf_mr` RDMA Ring** (`src/go_rdma.cpp`, `go_comm_reg_dmabuf`, **`go_comm_alltoall`**): exports Gaudi2 HBM via mainline `DRM_IOCTL_HL_MEMORY` (`HL_MEM_OP_EXPORT_DMABUF_FD`), dynamically loads `libibverbs.so.1` (`RDMA_WRITE_WITH_IMM` + `ibv_reg_dmabuf_mr`) with zero compile-time `libibverbs-dev` dependency, and provides bandwidth-optimal `2*(W-1)`-step Ring `AllReduce`/`AllGather`/`Broadcast`/`Barrier` plus `(W-1)`-step Ring **`All-to-All`** for Expert Parallelism.
  - **MME-Tiled 48 MiB SRAM Prefill FlashAttention-2** (`go_emit_flash_attn_prefill_mme`): tiles `Q`, `K`, `V`, `S`, `P`, `PV`, and `O_acc` inside 48 MiB on-chip SRAM with 4-DCORE MME `Q@K^T` / `P@V` and 24-TPC online softmax (head-major Q/O + explicit FP32/FP16 masks), powering `vLLM`, `llama.cpp`, and PyTorch `SDPA`.
  - 26-queue Upper-CP `.gplan` DAG compiler & single-`HL_IOCTL_CS` executor with self-clearing SOBs, automatic monitor-ring pressure tracking, kernel-native async fences, 82 GiB coalescing HBM allocator, 48 MiB SRAM bump allocator, zero-`libhlml` sysfs/hwmon telemetry, zero-`libhcl` RoCE discovery (`hbl_0`, 24×100 Gbps), and `/proc/self/maps` zero-SynapseAI self-audit.
- **41 Embedded Pure-ALU Open TPC Kernels (`kernels/`, MIT, `lookup=0`)**:
  - Casts (`F32↔BF16`, `F32↔F16`, dynamic per-row `F32→FP8_143`, `F32→Q8_0`), 4D strided copy/permute, binary/unary/SwiGLU/GeGLU/ReGLU, RMSNorm/LayerNorm, Softmax, RoPE, `GET_ROWS`/`SET_ROWS`, FP32/BF16/F16 batched GQA GEMM, and **fused 24-TPC decoupled AdamW (`go_adamw_step_f32`)**.
  - Quantized GGUF dequant & native 24-TPC GEMV: `Q8_0` (2D + vectorized 4D `go_dequant_q8_0_4d`), `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, and `IQ4_XS`.
  - **MME-Tiled SRAM FlashAttention-2** (`go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc`) + **Online-Softmax FlashAttention (`go_flash_attn_f32`)** + **Paged Causal KV Scatter (`go_paged_kv_scatter`)**.
  - **Device-Side Fused Sparse MoE** (`go_moe_topk_softmax`, `go_moe_routed_gemv_bf16`, `go_moe_routed_gemv_fp8`, **`go_moe_routed_gemv_fp8_blk`** for native `128×128` `weight_scale_inv`, **`go_moe_routed_gemv_w4a8`** for `0.5 B/wt` packed INT4 + group-128 scales, `go_moe_combine_f32`).
- **Drop-In `llama.cpp` / `ggml` Backend (`integrations/ggml-gaudi/`, MIT)**:
  - **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` passing on Gaudi2 silicon; vectorized 4D `Q8_0` KV dequant + MME-FA2 (`198.82 t/s` `pp512`, `194.17 t/s` `pp2048` on `Q4_K_M`, `11.6×` speedup).
- **Out-of-Tree `vLLM` V1 Platform Plugin (`integrations/vllm-gaudi-open/`, Apache-2.0)**:
  - Works with standard unmodified `vllm.LLM` and `vllm serve` (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open`).
  - **Native `128×128` Block-Scaled FP8 (`fp8_block`, zero-dequant `Qwen4-35B-A3B-FP8` / DeepSeek-V3/R1)**, **W4A8 (`w4a8`) MoE**, **Multi-Card Expert Parallelism (`EP=2/4/8`)** with `go_comm_alltoall`, Checkpoint-Native `mtp.*` Draft Head, MME-FA2, PagedAttention + APC, and Multi-Card TP (`TP=2/4/8`).
- **PyTorch `PrivateUse1` Backend (`integrations/torch-gaudi-open/`, MIT)**:
  - Native `device="gaudi_open"` (`torch.gaudi_open`) over `libgaudi_open.so` with Gaudi2 HBM `c10::Allocator`, 4-DCORE MME (`mm`, `addmm`, `bmm` with zero-copy `trans_a`/`trans_b`), native MME-FA2 `F.scaled_dot_product_attention`, **differentiable `torch.gaudi_open.flash_attention` (MME-FA2 forward + 4-DCORE MME/24-TPC backward `dQ/dK/dV`)**, **`torch.gaudi_open.FusedAdamW`** (`go_adamw_step_f32`), and **`torch.compile(model, backend="gaudi_open", dynamic=True)`** with **full Attention+SDPA+SwiGLU single-`.gplan` compilation, dynamic shape specialization cache, and automatic FX subgraph partitioning**.
- **Prebuilt GitHub Release Artifacts (`scripts/package_release.sh`)**:
  - Prebuilt `.bin` kernel tarball (`-DGAUDI_OPEN_PREBUILT_KERNELS_DIR=...`, zero `tpc-clang` required), staged `libgaudi_open.so.0.4.0` tarball, prebuilt Python wheels (`vllm_gaudi_open`, `torch_gaudi_open`), and `SHA256SUMS.txt`.

---

## Silicon Verification & Benchmarks (Intel Gaudi2 HL-225)

### Hardware Self-Tests (`ctest`: `go_test_core` + `go_test_kernels` + `go_test_v02` + `go_test_v03` + `go_test_v04` — `5 / 5` PASS in `1.90 s`)
- `go_test_core` (`9 / 9` PASS): telemetry, HBM, 48 MiB SRAM MME GEMM (`max_err=0.00000`, `20.3 us`), FP16/FP32/FP8_143 MME, 41 embedded kernels, async fences (`21.2 us`), 4800-monitor auto-flush stress (`0.69 ms`), non-aborting errors, 2-rank SHM AllReduce + AllGather, `0` forbidden libs.
- `go_test_kernels` (`4 / 4` PASS): `Q4_K` dequant `0.00000` / GEMV `0.00020`, `Q6_K` dequant `0.00000` / GEMV `0.00024`, Paged Causal FlashAttention `0.00098`, Dynamic FP8_143 MME `cos=0.998985`.
- `go_test_v02` (`3 / 3` PASS):
  - **MME-Tiled 48 MiB SRAM FlashAttention-2**: Paged APC `max_err = 0.00019`; `S = 2048` (`n_q=16, n_kv=8, D=128`): **`4.07 ms`** vs `322.07 ms` pure-TPC (**`79.05×` faster!**).
  - **Gaudi2 RoCE Scale-Out NIC**: `hbl_0 | fw=1.24.1 | 24/24 active ports @ 100 Gbps | mask=0xffffff | ibverbs=1`.
  - **Multi-Transport Collectives (`tcp-ring`)**: FP32 AllReduce `err=0.000000`, BF16 AllReduce + AllGather + Broadcast + Barrier PASS.
- `go_test_v03` (`5 / 5` PASS):
  - **4-Rank Direct-Neighbor Ring Collectives & RDMA Verbs Probe** (`tcp-ring` + `roce-fallback-tcp-ring`, `ring_steps=6 = 2*(W-1)`): non-divisible FP32 (`4099`) + BF16 AllReduce, AllGather, Broadcast (`root=2`), and Barrier PASS.
  - **Strided 4D `Q8_0` Dequant + Head-Major FP16-Masked MME-FA2**: **`cos = 0.999999`** (`118.5 us`).
  - **Device-Side `FP8_143` Sparse-Routed MoE GEMV**: **`cos = 0.999938`** (`150.1 us`).
- `go_test_v04` (`7 / 7` PASS):
  - **HBM DMA-BUF Export & RDMA Verbs Probe**: `2,097,152 B` kernel `/dmabuf:` fd exported via `DRM_IOCTL_HL_MEMORY`, `verbs=1`, `dmabuf_mr_supported=1`, `go_comm_reg_dmabuf` PASS.
  - **4-Rank All-to-All Expert Dispatch (`shm` & `tcp-ring`)**: `4,096 B/peer` exact byte-for-byte transpose.
  - **Native `128×128` Block-Scaled FP8 (`weight_scale_inv`) MoE GEMV**: **`cos = 0.999984`** (`148.4 us`).
  - **Native W4A8 (`0.5 B/wt` Packed INT4) Sparse MoE GEMV**: **`cos = 0.999856`** (`237.5 us`).
  - **Fused 24-TPC Decoupled AdamW (3 steps)**: **`max_err = 5.96e-08`** (`31.9 us/step`).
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
- **Multi-Card Expert Parallelism (`EP=2` vs `EP=1`, sharded 4+4 experts + TCP-Ring `go_comm_alltoall`)**: **`cos = 1.0000000`**, `rank0_vs_rank1_diff = 0.000000`, `5.00 MB/rank` vs `8.14 MB` `EP=1`.
- **Checkpoint-Native MTP Draft Head (`mtp.*` Transformer layer + `eh_proj` on Gaudi2)**: **`cos = 0.999990`** (BF16) / **`cos = 0.997060`** (FP8) vs PyTorch CPU, matching all 3 chained draft tokens bit-for-bit; falls back seamlessly to prompt-lookup drafting on models without `mtp.*` weights (`151.0` → `189.9 tok/s`, `1.26×` lossless on `Qwen3-1.7B`).

### `llama.cpp` (`ggml-gaudi`)
- **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS (`1,343 / 1,343` `FLASH_ATTN_EXT` including `F16`/`BF16`/`Q8_0` KV caches up to `kv=16384`).
- `Qwen2.5-1.5B-Instruct` with **Vectorized 4D `Q8_0` KV Dequant + MME-Tiled SRAM FA2** (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`):
  - `Q4_K_M`: **`198.82 t/s`** (`pp512`, **`11.6×` faster** than `v0.2.0`'s `17.1 t/s`!) and **`194.17 t/s`** (`pp2048` — virtually flat scaling at 4× context!).
  - `Q5_K_M`: **`106.91 t/s`** (`pp512`, **`6.25×` faster**), `18.28 t/s` (`tg64`).
  - `IQ4_XS`: **`111.87 t/s`** (`pp512`, **`6.54×` faster**), `21.79 t/s` (`tg64`).

### PyTorch `PrivateUse1` (`torch.gaudi_open`)
- **`10 / 10`** hardware self-tests PASS (`0` SynapseAI libs):
  - HBM + PDMA, 4-DCORE MME (`BF16`/`FP32`/`BMM`), 24-TPC pure-ALU ops, and eager `SwiGLUBlock` (`cos = 1.000001`).
  - **Native MME-FA2 `F.scaled_dot_product_attention`**: causal GQA `cos = 0.999996`, explicit FP32-masked GQA `cos = 0.999996`.
  - **Full Autograd + SGD Training on Gaudi2 HBM**: exact gradient parity vs CPU (`grad_err = 0.000000`), 20-step SGD+momentum loss `1.0127 → 0.0431`.
  - **`torch.compile(model, backend="gaudi_open")` Single-CS `.gplan`**: `cos = 1.000004`, **`0.19 ms`** compiled vs `1.38 ms` eager (**`7.21×` faster!**).
  - **FlashAttention-2 Backward (`torch.gaudi_open.flash_attention`) + `torch.gaudi_open.FusedAdamW`**: causal GQA **`dQ = 1.000000`, `dK = 1.000000`, `dV = 1.000000`**, `FusedAdamW` `err = 0.000001` vs PyTorch CPU `AdamW`, Attention + Q/V LoRA fine-tuning loss `1.0026 → 0.6693`.
  - **`torch.compile(..., dynamic=True)` Full Attention+SDPA+SwiGLU `.gplan`**: compiles an entire Transformer Decoder Layer (`RMSNorm + QKV + 4D permute + MME-FA2 SDPA + O_proj + SwiGLU`) into **1 single `.gplan`** per dynamic sequence length (**`S=64/128/256 cos = 1.00000 / 1.00000 / 1.00001`**).
  - **Automatic FX Subgraph Partitioning**: splits mixed graphs with unsupported ops (`torch.sin`) into 2 `.gplan` segments + eager fallback (**`max_err = 0.000000`**).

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
- `GAUDI_OPEN_MME_FA2`: Set `0` to disable MME-tiled SRAM prefill FlashAttention-2 (default `1`).
- `GAUDI_OPEN_GPLAN_CACHE`: Set `0` to disable persistent `.gplan` decode/MTP bucketing (default `1`).
- `GAUDI_OPEN_MTP_K`: Set `1`–`4` to enable lossless MTP speculative verification in `vllm-gaudi-open` (default `0`).
- `GAUDI_OPEN_COMM_TRANSPORT`: Select multi-card collective transport (`auto`, `shm`, `tcp`, `roce`).

---

## Roadmap (`v0.5.0`)

1. **Full Multi-Node Distributed Data/Tensor/Expert Parallelism (DDP / FSDP / TP×EP)** via `torch.distributed` `ProcessGroupGaudiOpen` backed by HBM-DMA-BUF RoCE RDMA (`go_comm_reg_dmabuf`).
2. **SRAM-Tiled FlashAttention-2 Backward Kernel (`go_fa2_bwd_tile`) & `.gplan`-Compiled Training Graphs** (AOTAutograd forward+backward+`FusedAdamW` in a single persistent `.gplan`) in `torch-gaudi-open`.
3. **Grouped MME FP8 Block-Scaled Prefill MoE & Hybrid Linear-Attention / Gated-DeltaNet Kernels** for full-speed 35B–671B hybrid MoE prefill (`Qwen4-35B-A3B-FP8`, DeepSeek-V3/R1, Qwen3-Next).
4. **Native Gaudi2 Asynchronous Dual-Stream Compute/Comm Overlap** overlapping 4-DCORE MME GEMMs with RoCE `AllReduce` / `All-to-All` and PDMA KV prefetching via `go_plan_exec_async`.
5. **FP8 KV Cache & Chunked Prefill Scheduling** in `vllm-gaudi-open` and `ggml-gaudi` for `128K+` context serving on 96 GB HL-225 cards.

---

## License
- Core library, open TPC kernels, and `ggml-gaudi`: **MIT License** (see `LICENSE`).
- `integrations/vllm-gaudi-open/`: **Apache License 2.0**.
