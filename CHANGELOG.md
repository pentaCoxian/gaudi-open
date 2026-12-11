# Changelog

All notable changes to `gaudi-open` are documented in this file.

## [0.3.0] - 2026-12-12

Major feature release implementing all 5 `v0.3.0` roadmap deliverables across `libgaudi_open.so` (ABI `0x000300`), 38 embedded pure-ALU open TPC kernels (`lookup=0`), `ggml-gaudi`, `vllm-gaudi-open`, `torch-gaudi-open`, and automated prebuilt release packaging — 100% free of SynapseAI and closed Intel user-mode libraries.

### Added
- **Direct `libibverbs` `RDMA_WRITE_WITH_IMM` Ring & Direct-Neighbor TCP-Ring (`src/go_rdma.cpp`)**:
  - Zero compile-time `libibverbs-dev` dependency: dynamically loads standard Linux `libibverbs.so.1` at runtime, builds full `2*(W-1)`-step RC QP rings over Gaudi2 `hbl_N` RoCE ports, and falls back seamlessly to a bandwidth-optimal `2*(W-1)`-step Direct-Neighbor TCP-Ring.
  - Added `go_comm_get_stats()` (`struct go_comm_stats`) reporting active transport, RDMA device, ring steps, op count, and transferred bytes; verified across 4 concurrent ranks (`ring_steps=6`) in `go_test_v03`.
- **Vectorized `Q8_0` 4D Prefill FlashAttention & MME-Tiled FA2 in `ggml-gaudi`**:
  - Added pure-ALU `go_dequant_q8_0_4d` kernel (`O(S)` vectorized 4D strided `Q8_0→BF16` KV cache dequantization) and extended `go_emit_flash_attn_prefill_mme` (`go_fa2_pack_qkv`, `go_fa2_softmax_tile`, `go_fa2_rescale_acc`) with head-major Q/O layouts (`q_head_major`, `o_head_major`) and explicit FP32/FP16 additive masks (`mask_mode=1/2`).
  - Wired into `GGML_OP_FLASH_ATTN_EXT`: **`3,214 / 3,214`** unfiltered `test-backend-ops -b Gaudi0` PASS (`1,343 / 1,343` `FLASH_ATTN_EXT`); accelerates `llama-bench` `pp512` (`-fa 1 -ctk q8_0 -ctv q8_0`) by **`11.6×`** on `Q4_K_M` (`17.1` → **`198.82 t/s`**, **`194.17 t/s`** at `pp2048`), **`6.25×`** on `Q5_K_M` (`106.91 t/s`), and **`6.54×`** on `IQ4_XS` (`111.87 t/s`).
- **FP8 Sparse MoE & Checkpoint-Native MTP Draft Head in `vllm-gaudi-open`**:
  - Added pure-ALU `go_moe_routed_gemv_fp8` kernel (1-byte/weight IEEE FP8_143 E4M3FN with per-row FP32 scales, `cos=0.999938`, 100% persistent `.gplan` compatible in `GAUDI_OPEN_QUANT=fp8`, `cos=0.997866` full MoE layer vs CPU).
  - Added automatic detection, loading, and single-CS Gaudi2 execution (`go_vllm_run_mtp_draft_step`) of checkpoint-native DeepSeek-V3 / Qwen3 / Qwen4 `mtp.*` Transformer draft heads (`cos=0.999990` BF16 / `0.997060` FP8 vs CPU, matching all 3 chained draft tokens).
- **Expanded PyTorch `PrivateUse1` (`torch.gaudi_open`) Backend**:
  - Native 4-DCORE MME + 48 MiB SRAM `aten::scaled_dot_product_attention` (causal, GQA `enable_gqa=True`, explicit FP32/FP16 masks: `cos=0.999996`).
  - Registered `PrivateUse1HooksInterface` + native autograd backward (`silu_backward`, `_softmax_backward_data`) and in-place optimizer ops (`add_.Tensor`, `sub_.Tensor`, `mul_.Scalar`, `add.Scalar`, `mul.Scalar`): full forward + `loss.backward()` (`grad_err=0.000000`) + 20-step SGD+momentum training (`loss 1.0127 → 0.0431`) on Gaudi2 HBM.
  - Added **`torch.compile(model, backend="gaudi_open")`** FX-to-`.gplan` compiler (`torch_gaudi_open/compiler.py` + `PlanBuilder`/`CompiledPlan` C++ bindings): compiles multi-layer models into 1 persistent HBM `.gplan` executed in a single `HL_IOCTL_CS` (**`7.71×` faster** than eager: `0.18 ms` vs `1.40 ms`, `cos=1.000000`).
- **Prebuilt Release Packaging (`scripts/package_release.sh`)**:
  - Produces `gaudi-open-kernels-0.3.0-gaudi2.tar.gz`, `gaudi-open-0.3.0-linux-x86_64.tar.gz`, `vllm_gaudi_open-0.3.0` wheel, `torch_gaudi_open-0.3.0` wheel, and `SHA256SUMS.txt`, with automated `-DGAUDI_OPEN_PREBUILT_KERNELS_DIR` smoke testing.

### Fixed
- Fixed `go_device_count()` using `stat()` instead of `open(O_RDWR)` so querying device count while `/dev/accel/accel0` is already open in-process (e.g. inside PyTorch Autograd engine init) never returns `0` due to `EBUSY`.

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
