# `gaudi-open` v0.1.0 Release Plan

## 1. Release Goal & Positioning
Ship `gaudi-open v0.1.0` as a clean, standalone, zero-SynapseAI open-source user-space driver, 4-DCORE MME descriptor compiler, and 26-queue `.gplan` graph runtime for **Intel Gaudi2 (HL-225)**, accompanied by two verified reference engine integrations:
- **`ggml-gaudi`** (`llama.cpp` backend)
- **`vllm-gaudi-open`** (`vLLM` V1 out-of-tree platform plugin)

## 2. Release Criteria & Verification Matrix (All Verified on HL-225 Silicon)

| Gate | Test / Command | Status | Result |
|---|---|---|---|
| Clean CMake build + install | `cmake -S . -B build && cmake --build build && cmake --install build` | PASS | Zero warnings, `.so` + headers + `.pc` + `GaudiOpenConfig.cmake` + 25 `.bin` |
| Pure-ALU kernel purity | `llvm-objdump --triple=tpc --mcpu=gaudi2 -d build/kernels/*.o \| grep -c lookup` | PASS | `0` LUT instructions across all 25 kernels |
| Core driver & runtime suite | `./build/go_test_core` | PASS | `9 / 9` PASS (telemetry, HBM, SRAM MME, FP16/FP32/FP8 MME, async fences, auto-flush, SHM collectives, 0 forbidden libs) |
| New kernel parity suite | `./build/go_test_kernels` | PASS | `4 / 4` PASS (`Q4_K`, `Q6_K`, Paged FlashAttn `0.00098`, Dynamic FP8 `cos=0.998985`) |
| `llama.cpp` op coverage | `test-backend-ops test -b Gaudi0` | PASS | `3,010 / 3,010` PASS (incl. `1,153/1,153` `FLASH_ATTN_EXT`, `Q4_K`, `Q6_K`) |
| `llama.cpp` end-to-end LLM | `llama-completion` & `llama-bench` on `Qwen2.5-1.5B Q4_K_M -fa 1` | PASS | Coherent greedy output; `170.25 t/s` `pp512`, `22.95 t/s` `tg64` |
| `vLLM` V1 offline batching | `vllm.LLM` on `Qwen2.5-1.5B` & `Qwen3-1.7B` (BF16 + FP8 + APC + 2K ctx) | PASS | `942.3 tok/s` (`Qwen2.5 B=16`), `694.9 tok/s` (`Qwen3 B=16`, 16/16 exact CPU parity), `3.41×` APC speedup |
| `vLLM` Sparse MoE parity | 2-layer 4-expert top-2 MoE vs PyTorch CPU | PASS | `cos = 0.999977`, `top1_match = True` |
| `vLLM` OpenAI HTTP API | `vllm serve` (`/v1/completions`, `/v1/chat/completions`) | PASS | Verified on `Qwen3-1.7B` with `--enable-prefix-caching` |
| Zero-SynapseAI audit | `/proc/<pid>/maps` across C++ tests, `vllm.LLM`, `vllm serve` & `EngineCore` | PASS | `0` closed Intel libraries loaded |

## 3. Packaging & Distribution Plan for v0.1.0
1. **Source Tarball + Git Tag (`v0.1.0`)**:
   - Clean MIT/Apache-2.0 source tree with zero proprietary headers or binaries.
   - `scripts/build_kernels.sh` compiles all 25 TPC kernels from `kernels/go_*.c` using open-source `HabanaAI/habana_tpc_llvm`.
2. **Release Artifacts (GitHub Releases)**:
   - `gaudi-open-kernels-0.1.0-gaudi2.tar.gz`: Prebuilt `.bin` bundle (394 KiB) + SHA256 checksums, enabling `cmake -DGAUDI_OPEN_PREBUILT_KERNELS_DIR=...` for users who do not want to build `habana_tpc_llvm` from source.
   - `gaudi-open-0.1.0-linux-x86_64.tar.gz`: Pre-installed `libgaudi_open.so.0.1.0` (with embedded kernels), `gaudi_open.h`, `gaudi-open.pc`, and CMake config files.
   - `vllm_gaudi_open-0.1.0` Python wheel (with `build_ext.sh` for building `libgaudi_open_vllm.so` against installed `gaudi-open`).
3. **ABI & Semantic Versioning Policy**:
   - `GO_ABI_VERSION` (`0x000100`) and `SOVERSION 0` signal `0.x` active evolution; existing `go_*` symbols remain append-only within `0.1.x` patch releases.

## 4. Known Limitations in v0.1.0
- **Hardware Target**: Intel Gaudi2 (HL-225) only; Gaudi3 packet/register layouts are out of scope for `v0.1`.
- **Kernel Build**: Rebuilding TPC `.bin` files requires open-source `tpc-clang` (`HabanaAI/habana_tpc_llvm`).
- **`vllm-gaudi-open`**:
  - `TP=1` single-card execution wired into `vLLM` worker (multi-card SHM collectives exist in `libgaudi_open.so` as TP foundation for `v0.2`).
  - Dense BF16/FP8 and Sparse MoE CausalLMs supported; MLA (DeepSeek), LoRA, multimodal vision encoders, and speculative/MTP decoding are slated for `v0.2`.
  - Long-context prefill attention uses 24-TPC online-softmax FlashAttention; hybrid MME-tiled prefill FlashAttention (for `10×` faster 4K–32K prefill) is slated for `v0.2`.
- **`ggml-gaudi`**:
  - Supports `F32`, `BF16`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`; `Q5_K`, `Q8_K`, and `IQ*` quants + quantized KV caches are slated for `v0.2`.

## 5. `v0.2.0` Roadmap
1. **MME-Tiled Prefill FlashAttention-2** on Gaudi2 4-DCORE MME + 48 MiB SRAM (`~10×` faster long-context prefill).
2. **Multi-Card Tensor Parallelism (`TP=2/4/8`)** in `vllm-gaudi-open` using `go_comm` + Gaudi2 RoCE scale-out NICs.
3. **Device-side Fused MoE Dispatch/Combine** + persistent `.gplan` MoE & MTP speculative decoding in `vllm-gaudi-open`.
4. **Additional GGUF K/I-quants (`Q5_K`, `IQ4_XS`) & Q8_0 KV Cache** in `ggml-gaudi`.
5. **PyTorch `PrivateUse1` (`torch.gaudi_open`)** experimental backend over `libgaudi_open.so`.
