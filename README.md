# gaudi-open

**Generic Open-Source User-Space Driver, 4-DCORE MME Compiler & 26-Queue `.gplan` Graph Runtime for Intel Gaudi2 (HL-225).**

`gaudi-open` talks directly to the mainline Linux `habanalabs` kernel driver (`/dev/accel/accelN`) with **zero SynapseAI, zero SCAL, zero `habana_frameworks`, zero `libhlml`, and zero closed Intel user-mode libraries**.

`libgaudi_open.so` links only `libc`, `libm`, `libstdc++`, `libpthread`, and `librt`, and ships with **38 compiled-in pure-ALU open TPC kernels** (`lookup=0`, zero special-function LUT dependencies) so downstream engines (`llama.cpp`, `vLLM`, PyTorch `PrivateUse1`, custom C/C++/Python runtimes) run out-of-the-box.

---

## Highlights (v0.3.0)

- **Core Driver & Runtime (`libgaudi_open.so`, ABI `0x000300`, MIT)**:
  - Clean-room 4-DCORE MME descriptor generator (`BF16`, `FP16`, `FP32`, `FP8_143`, `FP8_152`, `split_k`, batched & grouped GEMM).
  - **Direct `libibverbs` `RDMA_WRITE_WITH_IMM` Ring AllReduce & Direct-Neighbor TCP-Ring Transport** (`src/go_rdma.cpp`, `go_comm_get_stats`): zero compile-time `libibverbs-dev` dependency (runtime `dlopen("libibverbs.so.1")` RC QP over Gaudi2 `hbl_N` RoCE ports) with seamless bandwidth-optimal `2*(W-1)`-step Direct-Neighbor TCP-Ring fallback for `AllReduce` (FP32 & BF16), `AllGather`, `Broadcast`, and `Barrier`.
  - **MME-Tiled 48 MiB SRAM Prefill FlashAttention-2** (`go_emit_flash_attn_prefill_mme`): tiles `Q`, `K`, `V`, `S`, `P`, `PV`, and `O_acc` inside 48 MiB on-chip SRAM with 4-DCORE MME `Q@K^T` / `P@V` and 24-TPC online softmax — now supporting **head-major Q/O layouts** (`q_head_major`, `o_head_major`) and **explicit FP32/FP16 additive attention masks** (`mask_mode=1/2`), powering `vLLM`, `llama.cpp`, and PyTorch `SDPA`.
  - 26-queue Upper-CP `.gplan` DAG compiler & single-`HL_IOCTL_CS` executor with self-clearing SOBs, automatic monitor-ring pressure tracking (`go_graph_needs_flush` / `go_graph_maybe_flush`), and resilient back-to-back `go_open()` context handoff.
  - Kernel-native asynchronous plan submission & fences (`go_plan_exec_async`, `go_fence_poll`, `go_fence_wait`).
  - 82 GiB coalescing HBM allocator, 2 GiB transient scratch arena, and **48 MiB on-chip SRAM bump allocator** (`go_sram_alloc`).
  - Zero-`libhlml` Linux sysfs/hwmon hardware telemetry (`go_get_telemetry`) and **zero-`libhcl` Gaudi2 RoCE scale-out NIC discovery** (`go_get_roce_info`: `hbl_0`, 24×100 Gbps ports, `libibverbs.so.1` probe).
  - Built-in `/proc/self/maps` self-audit (`go_audit_zero_synapse`), ABI versioning (`go_abi_version`), and non-aborting thread-local error reporting (`go_last_error`).
- **38 Embedded Pure-ALU Open TPC Kernels (`kernels/`, MIT, `lookup=0`)**:
  - Casts (`F32↔BF16`, `F32↔F16`, dynamic per-row `F32→FP8_143`, `F32→Q8_0`), 4D strided copy, binary/unary/SwiGLU/GeGLU/ReGLU, RMSNorm/LayerNorm, Softmax (ALiBi + causal mask), RoPE (standard & NeoX + YaRN), `GET_ROWS`/`SET_ROWS`, FP32/BF16/F16 batched GQA GEMM.
  - Quantized dequant & native 24-TPC GEMV: `Q8_0` (2D + **vectorized 4D strided `go_dequant_q8_0_4d`**), `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, and `IQ4_XS`.
  - **MME-Tiled SRAM FlashAttention-2** (`go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc` with head-major & FP32/FP16 mask support) + **Fused O(1)-memory Online-Softmax FlashAttention (`go_flash_attn_f32`)** and **Paged Causal KV Scatter (`go_paged_kv_scatter`)**.
  - **Device-Side Fused Sparse MoE** (`go_moe_topk_softmax`, `go_moe_routed_gemv_bf16`, **`go_moe_routed_gemv_fp8`**, `go_moe_combine_f32`) with zero host sync, O(K) expert bandwidth, and persistent `.gplan` compilation in both **BF16 and FP8_143**.
- **Drop-In `llama.cpp` / `ggml` Backend (`integrations/ggml-gaudi/`, MIT)**:
  - **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` passing on Gaudi2 silicon.
  - **Vectorized `Q8_0` KV Dequantization (`O(S)` once) + 4-DCORE MME-Tiled SRAM FlashAttention-2** directly inside `GGML_OP_FLASH_ATTN_EXT`: accelerates `llama-bench` `pp512` (`-fa 1 -ctk q8_0 -ctv q8_0`) by **`11.6×`** on `Q4_K_M` (`17.1 t/s` → **`198.82 t/s`**) and holds **`194.17 t/s`** at `pp2048`!
- **Out-of-Tree `vLLM` V1 Platform Plugin (`integrations/vllm-gaudi-open/`, Apache-2.0)**:
  - Works with standard unmodified `vllm.LLM` and `vllm serve` OpenAI HTTP API (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open`).
  - **Checkpoint-Native MTP Draft Head** (auto-loads DeepSeek-V3 / Qwen3 / Qwen4 `mtp.*` Transformer layers & executes chained draft steps in 1 `HL_IOCTL_CS` per step on Gaudi2!) + **FP8_143 Sparse MoE** persistent `.gplan` (`GAUDI_OPEN_QUANT=fp8`) + MME-FA2 + PagedAttention + APC + Multi-Card TP (`TP=2/4/8`).
- **PyTorch `PrivateUse1` Backend (`integrations/torch-gaudi-open/`, MIT)**:
  - Native `device="gaudi_open"` (`torch.gaudi_open`) over `libgaudi_open.so` with Gaudi2 HBM `c10::Allocator`, PDMA copies, 4-DCORE MME (`mm`, `addmm`, `bmm`), **native MME-FA2 `F.scaled_dot_product_attention`** (causal, GQA, explicit masks), **full Autograd backward + in-place SGD/optimizer training on Gaudi2 HBM**, and **`torch.compile(model, backend="gaudi_open")`** compiling TorchDynamo FX graphs into a **single persistent `.gplan` (`7.71×` faster than eager!)**.
- **Prebuilt GitHub Release Artifacts (`scripts/package_release.sh`)**:
  - Prebuilt `.bin` kernel tarball (`-DGAUDI_OPEN_PREBUILT_KERNELS_DIR=...`, zero `tpc-clang` required), staged `libgaudi_open.so.0.3.0` tarball, prebuilt Python wheels (`vllm_gaudi_open`, `torch_gaudi_open`), and `SHA256SUMS.txt`.

---

## Silicon Verification & Benchmarks (Intel Gaudi2 HL-225)

### Hardware Self-Tests (`ctest`: `go_test_core` + `go_test_kernels` + `go_test_v02` + `go_test_v03` — `4 / 4` PASS in `2.20 s`)
- `go_test_core` (`9 / 9` PASS): telemetry, HBM, 48 MiB SRAM MME GEMM (`max_err=0.00000`, `21.3 us`), FP16/FP32/FP8_143 MME, 38 embedded kernels, async fences (`20.8 us`), 4800-monitor auto-flush stress (`0.74 ms`), non-aborting errors, 2-rank SHM AllReduce + AllGather, `0` forbidden libs.
- `go_test_kernels` (`4 / 4` PASS): `Q4_K` dequant `0.00000` / GEMV `0.00020`, `Q6_K` dequant `0.00000` / GEMV `0.00024`, Paged Causal FlashAttention `0.00098`, Dynamic FP8_143 MME `cos=0.998985`.
- `go_test_v02` (`3 / 3` PASS):
  - **MME-Tiled 48 MiB SRAM FlashAttention-2**: Paged APC `max_err = 0.00019`; `S = 2048` (`n_q=16, n_kv=8, D=128`): **`3.94–4.49 ms`** vs `322.13 ms` pure-TPC (**`72–82×` faster!**).
  - **Gaudi2 RoCE Scale-Out NIC**: `hbl_0 | fw=1.24.1 | 24/24 active ports @ 100 Gbps | mask=0xffffff | ibverbs=1`.
  - **Multi-Transport Collectives (`tcp-ring`)**: FP32 AllReduce `err=0.000000`, BF16 AllReduce + AllGather + Broadcast + Barrier PASS.
- `go_test_v03` (`5 / 5` PASS):
  - **4-Rank Direct-Neighbor Ring Collectives & RDMA Verbs Probe** (`tcp-ring` + `roce-fallback-tcp-ring`, `ring_steps=6 = 2*(W-1)`): non-divisible FP32 (`4099`) + BF16 AllReduce, AllGather, Broadcast (`root=2`), and Barrier PASS.
  - **Strided 4D `Q8_0` Dequant + Head-Major FP16-Masked MME-FA2**: **`cos = 0.999999`** (`104.1 us`).
  - **Device-Side `FP8_143` Sparse-Routed MoE GEMV**: **`cos = 0.999938`** (`164.8 us`).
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
  - **BF16 MoE**: **`cos = 0.999992`**, `245.5 us` persistent `.gplan` (zero host round-trips).
  - **FP8_143 MoE (`GAUDI_OPEN_QUANT=fp8`)**: **`cos = 0.997866`**, `414.8 us` persistent `.gplan` (`2×` smaller expert HBM footprint).
- **Checkpoint-Native MTP Draft Head (`mtp.*` Transformer layer + `eh_proj` on Gaudi2)**: **`cos = 0.999990`** (BF16) / **`cos = 0.997060`** (FP8) vs PyTorch CPU, matching all 3 chained draft tokens bit-for-bit; falls back seamlessly to prompt-lookup drafting on models without `mtp.*` weights (`151.0` → `189.9 tok/s`, `1.26×` lossless on `Qwen3-1.7B`).

### `llama.cpp` (`ggml-gaudi`)
- **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS (`1,343 / 1,343` `FLASH_ATTN_EXT` including `F16`/`BF16`/`Q8_0` KV caches up to `kv=16384`).
- `Qwen2.5-1.5B-Instruct` with **Vectorized 4D `Q8_0` KV Dequant + MME-Tiled SRAM FA2** (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`):
  - `Q4_K_M`: **`198.82 t/s`** (`pp512`, **`11.6×` faster** than `v0.2.0`'s `17.1 t/s`!) and **`194.17 t/s`** (`pp2048` — virtually flat scaling at 4× context!).
  - `Q5_K_M`: **`106.91 t/s`** (`pp512`, **`6.25×` faster**), `18.28 t/s` (`tg64`).
  - `IQ4_XS`: **`111.87 t/s`** (`pp512`, **`6.54×` faster**), `21.79 t/s` (`tg64`).

### PyTorch `PrivateUse1` (`torch.gaudi_open`)
- **`7 / 7`** hardware self-tests PASS (`0` SynapseAI libs):
  - HBM + PDMA, 4-DCORE MME (`BF16`/`FP32`/`BMM`), 24-TPC pure-ALU ops, and eager `SwiGLUBlock` (`cos = 1.000000`).
  - **Native MME-FA2 `F.scaled_dot_product_attention`**: causal GQA `cos = 0.999996`, explicit FP32-masked GQA `cos = 0.999996`.
  - **Full Autograd + SGD Training on Gaudi2 HBM**: exact gradient parity vs CPU (`grad_err = 0.000000`), 20-step SGD+momentum loss `1.0127 → 0.0431`.
  - **`torch.compile(model, backend="gaudi_open")` Single-CS `.gplan`**: `cos = 1.000000`, **`0.18 ms`** compiled vs `1.40 ms` eager (**`7.71×` faster!**).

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
- `GAUDI_OPEN_QUANT`: Set `fp8` to enable Dynamic W8A8 FP8_143 4-DCORE MME in `vllm-gaudi-open`.
- `GAUDI_OPEN_MME_FA2`: Set `0` to disable MME-tiled SRAM prefill FlashAttention-2 (default `1`).
- `GAUDI_OPEN_GPLAN_CACHE`: Set `0` to disable persistent `.gplan` decode/MTP bucketing (default `1`).
- `GAUDI_OPEN_MTP_K`: Set `1`–`4` to enable lossless MTP speculative verification in `vllm-gaudi-open` (default `0`).
- `GAUDI_OPEN_COMM_TRANSPORT`: Select multi-card collective transport (`auto`, `shm`, `tcp`, `roce`).

---

## Roadmap (`v0.4.0`)

1. **GPUDirect-Style HBM-DMA-BUF RDMA (`ibv_reg_dmabuf_mr`)** for zero-host-bounce Gaudi2-to-Gaudi2 RoCE collectives on multi-card HL-225 nodes.
2. **FlashAttention-2 Backward Pass & Fused AdamW Kernel** in `torch-gaudi-open` for full Transformer pretraining / LoRA fine-tuning on `torch.gaudi_open`.
3. **Dynamic Shape & Subgraph Partitioning in `torch.compile(backend="gaudi_open")`** (including SDPA + Attention blocks inside `.gplan`).
4. **Native Block-Scaled FP8 (`weight_scale_inv`) & W4A8 MoE Kernels** for direct zero-dequant loading of 35B–671B FP8 MoE checkpoints (`Qwen4-35B-A3B-FP8`, DeepSeek-V3/R1).
5. **Multi-Card Expert Parallelism (`EP=2/4/8`)** with RDMA All-to-All token dispatch in `vllm-gaudi-open`.

---

## License
- Core library, open TPC kernels, and `ggml-gaudi`: **MIT License** (see `LICENSE`).
- `integrations/vllm-gaudi-open/`: **Apache License 2.0**.
