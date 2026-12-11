# gaudi-open

**Generic Open-Source User-Space Driver, 4-DCORE MME Compiler & 26-Queue `.gplan` Graph Runtime for Intel Gaudi2 (HL-225).**

`gaudi-open` talks directly to the mainline Linux `habanalabs` kernel driver (`/dev/accel/accelN`) with **zero SynapseAI, zero SCAL, zero `habana_frameworks`, zero `libhlml`, and zero closed Intel user-mode libraries**.

`libgaudi_open.so` links only `libc`, `libm`, `libstdc++`, `libpthread`, and `librt`, and ships with **25 compiled-in pure-ALU open TPC kernels** (`lookup=0`, zero special-function LUT dependencies) so downstream engines (`llama.cpp`, `vLLM`, custom C/C++/Python runtimes) run out-of-the-box.

---

## Highlights (v0.1.0)

- **Core Driver & Runtime (`libgaudi_open.so`, MIT)**:
  - Clean-room 4-DCORE MME descriptor generator (`BF16`, `FP16`, `FP32`, `FP8_143`, `FP8_152`, `split_k`, grouped GEMM).
  - 26-queue Upper-CP `.gplan` DAG compiler & single-`HL_IOCTL_CS` executor with self-clearing SOBs and automatic monitor-ring pressure tracking (`go_graph_needs_flush` / `go_graph_maybe_flush`).
  - Kernel-native asynchronous plan submission & fences (`go_plan_exec_async`, `go_fence_poll`, `go_fence_wait`).
  - 82 GiB coalescing HBM allocator, 2 GiB transient scratch arena, and **48 MiB on-chip SRAM bump allocator** (`go_sram_alloc`).
  - Zero-`libhlml` Linux sysfs/hwmon hardware telemetry (`go_get_telemetry`: power, temperature, clocks, PCI address, driver version).
  - POSIX SHM + PDMA multi-rank collectives (`go_comm_create_shm`, `go_comm_allreduce_f32`, `go_comm_allgather`).
  - Built-in `/proc/self/maps` self-audit (`go_audit_zero_synapse`), ABI versioning (`go_abi_version`), and non-aborting thread-local error reporting (`go_last_error`).
- **25 Embedded Pure-ALU Open TPC Kernels (`kernels/`, MIT)**:
  - Casts (`F32↔BF16`, `F32↔F16`, dynamic per-row `F32→FP8_143`), 4D strided copy, binary/unary/SwiGLU/GeGLU/ReGLU, RMSNorm/LayerNorm, Softmax (ALiBi + causal mask), RoPE (standard & NeoX + YaRN), `GET_ROWS`/`SET_ROWS`, FP32/BF16/F16 batched GQA GEMM.
  - Quantized dequant & native 24-TPC GEMV: `Q8_0`, `Q4_0`, **`Q4_K`**, and **`Q6_K`**.
  - **Fused O(1)-memory Online-Softmax FlashAttention (`go_flash_attn_f32`)** supporting both contiguous `ggml` layouts (ALiBi, softcap, F16/F32 masks) and **Paged Causal KV caches** (`go_paged_kv_scatter`).
- **Drop-In `llama.cpp` / `ggml` Backend (`integrations/ggml-gaudi/`, MIT)**:
  - **`3,010 / 3,010`** `test-backend-ops -b Gaudi0` passing on Gaudi2 silicon (`FP16`, `BF16`, `FP32`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `FLASH_ATTN_EXT`).
- **Out-of-Tree `vLLM` V1 Platform Plugin (`integrations/vllm-gaudi-open/`, Apache-2.0)**:
  - Works with standard unmodified `vllm.LLM` and `vllm serve` OpenAI HTTP API (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=gaudi_open`).
  - True **PagedAttention** + **Automatic Prefix Caching (APC)** + **Persistent `.gplan` Decode Bucketing** + **Dynamic W8A8 FP8 (`GAUDI_OPEN_QUANT=fp8`)** + **Sparse MoE CausalLM** support.

---

## Silicon Verification & Benchmarks (Intel Gaudi2 HL-225)

### Hardware Self-Tests (`go_test_core` + `go_test_kernels`)
- `9 / 9` core driver/runtime tests PASS (telemetry, HBM, 48 MiB SRAM MME GEMM `max_err=0.00000`, FP16/FP32/FP8_143 MME, embedded kernels, async fences `21.7 us`, 4800-monitor auto-flush stress, non-aborting errors, 2-rank SHM AllReduce + AllGather, 0 forbidden libs).
- `4 / 4` kernel parity tests PASS (`Q4_K` dequant `0.00000` / GEMV `0.00020`, `Q6_K` dequant `0.00000` / GEMV `0.00024`, Paged Causal FlashAttention `0.00098`, Dynamic FP8_143 MME `cos=0.998985`).

### `vLLM` V1 (`vllm-gaudi-open`: PagedAttention + APC + Persistent `.gplan`)
64 output tokens per request (`ignore_eos=True`), zero SynapseAI verified via `/proc/*/maps`:

| Model | Precision | `B=1` | `B=4` | `B=8` | `B=16` |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | `BF16` | `166.9 tok/s` | `515.0 tok/s` | `756.3 tok/s` | **`942.3 tok/s`** |
| `Qwen3-1.7B` (16/16 exact parity vs CPU) | `BF16` | `155.8 tok/s` | `401.0 tok/s` | `558.3 tok/s` | **`694.9 tok/s`** |
| `Qwen3-1.7B` (`GAUDI_OPEN_QUANT=fp8`) | `W8A8 FP8` | `141.9 tok/s` | — | `534.5 tok/s` | **`673.3 tok/s`** |

- **Automatic Prefix Caching (APC)** (~420-token shared prefix across 3×128-token KV pages): `1,055.2 ms` cold → **`309.1 ms` warm (`3.41×` faster)**.
- **Long Context**: `2,008`-token prompt verified with O(1)-memory Paged FlashAttention.
- **Sparse MoE CausalLM** (4 experts, top-2): `cos = 0.999977` vs PyTorch CPU reference.

### `llama.cpp` (`ggml-gaudi`)
- **`3,010 / 3,010`** `test-backend-ops -b Gaudi0` PASS (`1,153/1,153` `FLASH_ATTN_EXT`, `662/662` `MUL_MAT`, `27/27` `GET_ROWS`).
- `Qwen2.5-1.5B-Instruct Q4_K_M` (`-ngl 99 -fa 1`): `170.25 t/s` (`pp512`), `22.95 t/s` (`tg64`).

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

### Environment Variables
- `GAUDI_OPEN_LIB`: Override path to `libgaudi_open.so`.
- `GAUDI_OPEN_KERNELS_DIR`: Override directory for `.bin` TPC kernels (by default uses compiled-in embedded kernels).
- `GAUDI_OPEN_QUANT`: Set `fp8` to enable Dynamic W8A8 FP8_143 4-DCORE MME in `vllm-gaudi-open`.
- `GAUDI_OPEN_GPLAN_CACHE`: Set `0` to disable persistent `.gplan` decode bucketing (default `1`).

---

## Roadmap (`v0.2.0`)

1. **MME-Tiled Prefill FlashAttention-2** on Gaudi2 4-DCORE MME + 48 MiB SRAM (`~10×` faster 4K–32K long-context prefill).
2. **Multi-Card Tensor Parallelism (`TP=2/4/8`)** in `vllm-gaudi-open` using `go_comm` + Gaudi2 RoCE scale-out NICs.
3. **Device-Side Fused MoE Dispatch/Combine** + persistent `.gplan` MoE & MTP speculative decoding in `vllm-gaudi-open`.
4. **Additional GGUF K/I-Quants (`Q5_K`, `IQ4_XS`) & `Q8_0` KV Cache** in `ggml-gaudi`.
5. **PyTorch `PrivateUse1` (`torch.gaudi_open`)** experimental backend over `libgaudi_open.so`.

See [docs/RELEASE_PLAN_v0.1.md](docs/RELEASE_PLAN_v0.1.md) for the full `v0.1.0` verification matrix, known limitations, and distribution plan.

---

## License
- Core library, open TPC kernels, and `ggml-gaudi`: **MIT License** (see `LICENSE`).
- `integrations/vllm-gaudi-open/`: **Apache License 2.0**.
