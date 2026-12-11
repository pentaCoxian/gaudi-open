# Changelog

All notable changes to `gaudi-open` are documented in this file.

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
