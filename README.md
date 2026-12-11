# gaudi-open

**Generic Open-Source User-Space Driver, 4-DCORE MME Compiler & 26-Queue `.gplan` Graph Runtime for Intel Gaudi2 (HL-225).**

`gaudi-open` talks directly to the mainline Linux `habanalabs` kernel driver (`/dev/accel/accelN`) with **zero SynapseAI, zero SCAL, zero `habana_frameworks`, zero `libhlml`, and zero closed Intel user-mode libraries**.

`libgaudi_open.so` links only `libc`, `libm`, `libstdc++`, `libpthread`, and `librt`, and ships with **36 compiled-in pure-ALU open TPC kernels** (`lookup=0`, zero special-function LUT dependencies) so downstream engines (`llama.cpp`, `vLLM`, PyTorch `PrivateUse1`, custom C/C++/Python runtimes) run out-of-the-box.

---

## Highlights (v0.2.0)

- **Core Driver & Runtime (`libgaudi_open.so`, ABI `0x000200`, MIT)**:
  - Clean-room 4-DCORE MME descriptor generator (`BF16`, `FP16`, `FP32`, `FP8_143`, `FP8_152`, `split_k`, batched & grouped GEMM).
  - **MME-Tiled 48 MiB SRAM Prefill FlashAttention-2** (`go_emit_flash_attn_prefill_mme`): tiles `Q`, `K`, `V`, `S`, `P`, `PV`, and `O_acc` inside 48 MiB on-chip SRAM with 4-DCORE MME `Q@K^T` / `P@V` and 24-TPC online softmax (**`81.8×` faster** than pure-TPC FA at `S=2048`: `3.94 ms` vs `322.13 ms`, supporting both contiguous and paged APC layouts).
  - 26-queue Upper-CP `.gplan` DAG compiler & single-`HL_IOCTL_CS` executor with self-clearing SOBs, automatic monitor-ring pressure tracking (`go_graph_needs_flush` / `go_graph_maybe_flush`), and resilient back-to-back `go_open()` context handoff.
  - Kernel-native asynchronous plan submission & fences (`go_plan_exec_async`, `go_fence_poll`, `go_fence_wait`).
  - 82 GiB coalescing HBM allocator, 2 GiB transient scratch arena, and **48 MiB on-chip SRAM bump allocator** (`go_sram_alloc`).
  - Zero-`libhlml` Linux sysfs/hwmon hardware telemetry (`go_get_telemetry`) and **zero-`libhcl` Gaudi2 RoCE scale-out NIC discovery** (`go_get_roce_info`: `hbl_0`, 24×100 Gbps ports, `libibverbs.so.1` probe).
  - **Multi-Transport Collectives (`go_comm_create_ex`)**: POSIX SHM + PDMA (`GO_COMM_SHM`), zero-dependency TCP star/ring (`GO_COMM_TCP`), and RoCE OOB (`GO_COMM_ROCE`), with `AllReduce` (FP32 & BF16), `AllGather`, `Broadcast`, and `Barrier`.
  - Built-in `/proc/self/maps` self-audit (`go_audit_zero_synapse`), ABI versioning (`go_abi_version`), and non-aborting thread-local error reporting (`go_last_error`).
- **36 Embedded Pure-ALU Open TPC Kernels (`kernels/`, MIT, `lookup=0`)**:
  - Casts (`F32↔BF16`, `F32↔F16`, dynamic per-row `F32→FP8_143`, `F32→Q8_0`), 4D strided copy, binary/unary/SwiGLU/GeGLU/ReGLU, RMSNorm/LayerNorm, Softmax (ALiBi + causal mask), RoPE (standard & NeoX + YaRN), `GET_ROWS`/`SET_ROWS`, FP32/BF16/F16 batched GQA GEMM.
  - Quantized dequant & native 24-TPC GEMV (zero indirect-SLM arrays): `Q8_0`, `Q4_0`, `Q4_K`, **`Q5_K`**, `Q6_K`, and **`IQ4_XS`**.
  - **MME-Tiled SRAM FlashAttention-2** (`go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc`) + **Fused O(1)-memory Online-Softmax FlashAttention (`go_flash_attn_f32`)** supporting contiguous `ggml` (`F32`/`BF16`/`F16`/**`Q8_0`** KV) and **Paged Causal KV caches** (`go_paged_kv_scatter`).
  - **Device-Side Fused Sparse MoE** (`go_moe_topk_softmax`, `go_moe_routed_gemv_bf16`, `go_moe_combine_f32`) with zero host sync and O(K) expert bandwidth.
- **Drop-In `llama.cpp` / `ggml` Backend (`integrations/ggml-gaudi/`, MIT)**:
  - **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` passing on Gaudi2 silicon (`FP16`, `BF16`, `FP32`, `Q8_0`, `Q4_0`, `Q4_K`, **`Q5_K`**, `Q6_K`, **`IQ4_XS`**, `FLASH_ATTN_EXT`, and **`Q8_0` KV cache `-ctk q8_0 -ctv q8_0`**).
- **Out-of-Tree `vLLM` V1 Platform Plugin (`integrations/vllm-gaudi-open/`, Apache-2.0)**:
  - Works with standard unmodified `vllm.LLM` and `vllm serve` OpenAI HTTP API (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open`).
  - **MME-Tiled SRAM Prefill FlashAttention-2** (`6.38×` faster end-to-end 2K prefill on `Qwen3-1.7B`), True **PagedAttention** + **APC**, **Persistent `.gplan` Decode Bucketing** (Dense & MoE), **Multi-Card Tensor Parallelism (`TP=2/4/8`)**, **Dynamic W8A8 FP8**, **Device-Side Fused Sparse MoE**, and **Lossless MTP Speculative Decoding (`GAUDI_OPEN_MTP_K=3`)**.
- **Experimental PyTorch `PrivateUse1` Backend (`integrations/torch-gaudi-open/`, MIT)**:
  - Native `device="gaudi_open"` (`torch.gaudi_open`) over `libgaudi_open.so` with Gaudi2 HBM `c10::Allocator`, PDMA copies, 4-DCORE MME (`mm`, `addmm`, `bmm`), and 24-TPC pure-ALU ops (`add`/`sub`/`mul`/`div`, `silu`/`gelu`/`relu`/`sigmoid`/`tanh`/`exp`/`sqrt`, `softmax`, `rms_norm`, `embedding`) + clean CPU fallback.

---

## Silicon Verification & Benchmarks (Intel Gaudi2 HL-225)

### Hardware Self-Tests (`ctest`: `go_test_core` + `go_test_kernels` + `go_test_v02` — `3 / 3` PASS in `1.59 s`)
- `go_test_core` (`9 / 9` PASS): telemetry, HBM, 48 MiB SRAM MME GEMM (`max_err=0.00000`, `22.3 us`), FP16/FP32/FP8_143 MME, 36 embedded kernels, async fences (`21.4 us`), 4800-monitor auto-flush stress (`0.70 ms`), non-aborting errors, 2-rank SHM AllReduce + AllGather, `0` forbidden libs.
- `go_test_kernels` (`4 / 4` PASS): `Q4_K` dequant `0.00000` / GEMV `0.00020`, `Q6_K` dequant `0.00000` / GEMV `0.00024`, Paged Causal FlashAttention `0.00098`, Dynamic FP8_143 MME `cos=0.998985`.
- `go_test_v02` (`3 / 3` PASS):
  - **MME-Tiled 48 MiB SRAM FlashAttention-2**: Paged APC `max_err = 0.00019`; `S = 2048` (`n_q=16, n_kv=8, D=128`): **`3.94 ms`** vs `322.13 ms` pure-TPC (**`81.81×` faster!**).
  - **Gaudi2 RoCE Scale-Out NIC**: `hbl_0 | fw=1.24.1 | 24/24 active ports @ 100 Gbps | mask=0xffffff | ibverbs=1`.
  - **Multi-Transport Collectives (`tcp`)**: FP32 AllReduce `err=0.000000`, BF16 AllReduce + AllGather + Broadcast + Barrier PASS.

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
- **Device-Side Fused Sparse MoE Persistent `.gplan`** (8 experts, top-2 vs PyTorch CPU): **`cos = 0.999980`**, `top1_match = True`, **`306.9 us`** persistent `.gplan` decode (zero host round-trips).
- **Lossless MTP Speculative Decoding (`GAUDI_OPEN_MTP_K=3` on `vllm.LLM` `Qwen3-1.7B`)**: `151.0 tok/s` (`k=0`) → **`189.9 tok/s` (`k=3`, `1.26×` speedup, `96/96` exact lossless token parity)**; 4-token persistent `.gplan` verifier runs in `8.12 ms`.

### `llama.cpp` (`ggml-gaudi`)
- **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS (`+204` new op tests for `Q5_K`, `IQ4_XS`, `CPY`/`SET_ROWS` `F32→Q8_0`, and `Q8_0` KV cache `FLASH_ATTN_EXT`).
- `Qwen2.5-1.5B-Instruct`:
  - `Q4_K_M` (`-ngl 99 -fa 1`): `170.25 t/s` (`pp512`), `22.95 t/s` (`tg64`).
  - `Q5_K_M` + **`Q8_0` KV cache** (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`): coherent greedy output, `16.94 t/s` (`tg64`).
  - `IQ4_XS` + **`Q8_0` KV cache** (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`): coherent greedy output, `18.81 t/s` (`tg64`).

### PyTorch `PrivateUse1` (`torch.gaudi_open`)
- `4 / 4` hardware self-tests PASS (`HBM + PDMA`, 4-DCORE MME `BF16`/`FP32`/`BMM`, 24-TPC ops, and end-to-end `torch.nn.Module` SwiGLU block: **`cos = 1.000000`**, `mme=6`, `tpc=28`, `pdma=34`, `0` SynapseAI libs).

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

## Roadmap (`v0.3.0`)

1. **Direct RDMA Verbs `RDMA_WRITE` Ring AllReduce** over Gaudi2 `hbl_N` RoCE ports (`libibverbs` QP fast-path for multi-node `TP=8` / `EP=8`).
2. **Vectorized `Q8_0` Prefill FlashAttention & MME-Tiled FA2 in `ggml-gaudi`** (`10×` faster `Q8_0` KV prefill in `llama.cpp`).
3. **Checkpoint-Native MTP Draft Head Weights** (Qwen4 / DeepSeek-V3 `mtp.*` Transformer layer) & FP8 Sparse MoE in `vllm-gaudi-open`.
4. **Expanded PyTorch `PrivateUse1` Op Coverage** (`scaled_dot_product_attention`, autograd backward kernels, and `torch.compile` graph capture into `.gplan`).
5. **Prebuilt GitHub Release Artifacts** (`.bin` kernel tarball, pre-installed `libgaudi_open.so`, and wheels).

---

## License
- Core library, open TPC kernels, and `ggml-gaudi`: **MIT License** (see `LICENSE`).
- `integrations/vllm-gaudi-open/`: **Apache License 2.0**.
