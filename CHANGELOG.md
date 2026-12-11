# Changelog

All notable changes to `gaudi-open` are documented in this file.

## [0.2.0] - 2026-12-12

Major feature release implementing the complete `v0.2.0` roadmap across `libgaudi_open.so`, 11 new pure-ALU open TPC kernels (36 total, `lookup=0`), `vllm-gaudi-open`, `ggml-gaudi`, and a new experimental PyTorch `PrivateUse1` (`torch.gaudi_open`) backend — 100% free of SynapseAI and closed Intel user-mode libraries.

### Added
- **Core Driver & Runtime (`libgaudi_open.so`, ABI `0x000200`)**:
  - **MME-Tiled 48 MiB SRAM Prefill FlashAttention-2** (`go_emit_flash_attn_prefill_mme`): tiles `Q`, `K`, `V`, `S`, `P`, `PV`, and `O_acc` in on-chip SRAM with 4-DCORE MME `Q@K^T` / `P@V` and 24-TPC online softmax (`81.81×` faster than pure-TPC FA at `S=2048`: `3.94 ms` vs `322.13 ms`, paged APC `max_err=0.00019`).
  - **Gaudi2 RoCE Scale-Out NIC Telemetry** (`go_get_roce_info`): zero-`libhcl` sysfs + `libibverbs.so.1` discovery (`hbl_0`, 24×100 Gbps ports).
  - **Multi-Transport Collectives** (`go_comm_create_ex`, `go_comm_transport_name`, `go_comm_barrier`, `go_comm_allreduce_bf16`, `go_comm_broadcast`) supporting `GO_COMM_SHM`, `GO_COMM_TCP`, `GO_COMM_ROCE`, and `GO_COMM_AUTO`.
  - Resilient `go_open()` retry on transient `habanalabs` async context-teardown `EAGAIN`/`EBUSY`.
  - New `go_test_v02` CTest target (`ctest`: `3/3` PASS in `1.59 s`).
- **11 New Embedded Pure-ALU TPC Kernels (36 total, `583.4 KiB`, `lookup=0`)**:
  - FA2 SRAM kernels: `go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc`.
  - Device-side MoE kernels: `go_moe_topk_softmax`, `go_moe_routed_gemv_bf16`, `go_moe_combine_f32`.
  - GGUF K/I-quant & KV-cache kernels: `go_dequant_q5_k`, `go_gemv_q5_k`, `go_dequant_iq4_xs`, `go_gemv_iq4_xs`, `go_quant_f32_q8_0`, plus `Q5_K`/`IQ4_XS` in `go_get_rows` and native `Q8_0` KV in `go_flash_attn_f32`.
- **`vllm-gaudi-open` (`integrations/vllm-gaudi-open/`)**:
  - MME-Tiled SRAM Prefill FA2 (`6.38×` faster end-to-end 2,048-token prefill on `Qwen3-1.7B`: `10.52 s` → `1.65 s`).
  - Multi-Card Tensor Parallelism (`TP=2/4/8`) with Megatron column/row sharding + `go_comm_allreduce_f32` (`TP=2` vs `TP=1` `cos=0.999991`, `rank0_vs_rank1_diff=0.000000`).
  - Device-Side Fused Sparse MoE with persistent `.gplan` compilation (`cos=0.999980`, `306.9 us`, zero host round-trips).
  - Lossless MTP Speculative Decoding (`GAUDI_OPEN_MTP_K=3`, persistent `.gplan(T=4)` verifier, `1.26×` warmed-up speedup on `Qwen3-1.7B` with `96/96` exact token parity).
- **`ggml-gaudi` (`integrations/ggml-gaudi/`)**:
  - Added `Q5_K`, `IQ4_XS`, and `Q8_0` KV cache (`CPY`/`SET_ROWS` `F32→Q8_0` + `Q8_0` `FLASH_ATTN_EXT`): **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS.
- **Experimental PyTorch `PrivateUse1` Backend (`integrations/torch-gaudi-open/`)**:
  - New `torch.gaudi_open` (`device="gaudi_open"`) C++ extension with Gaudi2 HBM `c10::Allocator`, PDMA copy/cast, 4-DCORE MME (`mm`, `addmm`, `bmm`), 24-TPC pure-ALU ops, and CPU fallback (`4/4` self-tests PASS, SwiGLU `nn.Module` `cos=1.000000`, `0` SynapseAI libs).

### Fixed
- Eliminated `tpc-clang` indirect-SLM (`st_l S`) stack-array codegen hazard across `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` GEMV/dequant kernels (zero `tpc_address_exceed_slm` faults).

## [0.1.0] - 2026-12-12

Initial public release of the standalone Gaudi2 Generic Open Driver, 4-DCORE MME Compiler, 26-Queue `.gplan` Graph Runtime, 25 Embedded Pure-ALU TPC Kernels, `ggml-gaudi` (`llama.cpp`) backend, and `vllm-gaudi-open` (`vLLM` V1) platform plugin — 100% free of SynapseAI and closed Intel user-mode libraries.

### Added
- **Core Driver & Graph Runtime (`libgaudi_open.so`, ABI `0x000100`)**:
  - CMake + `pkg-config` (`gaudi-open.pc`) + `GaudiOpenConfig.cmake` packaging.
  - Built-in compiled-in embedded TPC kernel table (`go_list_embedded_kernels`, zero-config `go_open(0, NULL)`).
  - Non-aborting thread-local error reporting (`go_last_error`, `go_graph_error`) and ABI version API (`go_abi_version`, `go_version_string`).
  - Automatic SOB & MME-to-TPC monitor-ring pressure helpers (`go_graph_stats_ex`, `go_graph_needs_flush`, `go_graph_maybe_flush`).
  - 48 MiB on-chip SRAM bump allocator (`go_sram_reset`, `go_sram_alloc`, `go_sram_used`).
  - Kernel-native async plan submission & fence completion (`go_plan_exec_async`, `go_fence_poll`, `go_fence_wait`, `go_fence_destroy`).
  - Zero-`libhlml` Linux sysfs/hwmon hardware telemetry (`go_get_telemetry`).
  - Multi-rank POSIX SHM + PDMA collectives (`go_comm_create_shm`, `go_comm_allreduce_f32`, `go_comm_allgather`, `go_comm_destroy`).
  - Built-in `/proc/self/maps` zero-SynapseAI audit (`go_audit_zero_synapse`).
  - Standalone C++ hardware test suites (`go_test_core`, `go_test_kernels`).
- **Open Pure-ALU TPC Kernels (25 kernels, `lookup=0`)**:
  - Added `Q4_K` & `Q6_K` dequant + native 24-TPC GEMV + `go_get_rows` support.
  - Added unified O(1)-memory Online-Softmax FlashAttention (`go_flash_attn_f32`) for contiguous `ggml` and paged causal `vLLM` KV caches.
  - Added batched `go_paged_kv_scatter` and dynamic per-row `go_cast_f32_fp8_143`.
- **`ggml-gaudi` (`integrations/ggml-gaudi/`)**:
  - Upgraded to link standalone `gaudi-open` with zero hardcoded paths.
  - Added `Q4_K`, `Q6_K`, and `GGML_OP_FLASH_ATTN_EXT` (`3,010 / 3,010` `test-backend-ops` PASS).
- **`vllm-gaudi-open` (`integrations/vllm-gaudi-open/`)**:
  - True PagedAttention + Automatic Prefix Caching (`enable_prefix_caching=True`).
  - Persistent compiled HBM `.gplan` decode bucketing (up to `942.3 tok/s` on `Qwen2.5-1.5B` and `694.9 tok/s` on `Qwen3-1.7B` at `B=16`).
  - Dynamic W8A8 FP8_143 4-DCORE MME (`GAUDI_OPEN_QUANT=fp8`).
  - Generic Sparse MoE CausalLM support (Mixtral / Qwen2-MoE / Qwen3-MoE).
