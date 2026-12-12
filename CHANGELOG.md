# Changelog

All notable changes to `gaudi-open` are documented in this file.

## [0.7.0] - 2026-12-12

Major feature release completing all 4 Gaudi2 `v0.7.0` roadmap deliverables (Gaudi3 HL-325 explicitly out of scope) across `libgaudi_open.so` (ABI `0x000700`, **50 embedded pure-ALU TPC kernels**), `torch-gaudi-open` (**18 / 18** silicon tests PASS), and `vllm-gaudi-open` (**39 pure-ALU `lookup=0` hybrid TPC kernels**, **7 / 7** real-weights multimodal & hybrid `.gplan` silicon tests PASS) — 100% free of SynapseAI and closed Intel user-mode libraries.

### Added
- **Triton-to-TPC `tl.dot` (4-DCORE MME Lowering), `for`-Loop Tiling & `@triton_tpc.autotune` (`integrations/torch-gaudi-open/torch_gaudi_open/triton_tpc/`)**:
  - Added `for k in tl.range(...)` / `range(...)` loop tiling with mutable loop-carried accumulators (`tl.zeros`, `tl.full`, `+=`, proper block-scoped variable lifetimes) and comparison/mask ops (`<, <=, >, >=, ==`, `&`) in `language.py`, `ir.py` (`scf.for`), and `compiler.py`.
  - Added `_HybridMMEPipelineCompiler` lowering `tl.dot` (2D GEMM + 3D/4D BMM on 4-DCORE MME), `tl.trans`, causal/scaled `tl.softmax` (`lookup=0`), and fused elementwise/SwiGLU TPC stages into **1 single persistent `.gplan`** (`inspect_mlir()` emits `mme.dot_batched` / `mme.dot` + `tpc.softmax_stage`).
  - Added `@triton_tpc.autotune(configs, key, warmup, rep)` (`Autotuner` + `triton_tpc.Config`) benchmarking candidate tile configurations directly on Gaudi2 HL-225 silicon and caching the fastest config per key.
  - **Silicon-verified on Intel Gaudi2 HL-225 (`test_torch_gaudi_open.py` Test 17, `lookup=0`)**:
    - `for`-loop tiled K-sum: **`err = 0.0e+00`** (bit-exact).
    - `for`-loop tiled online-softmax (`N=256`, `BLOCK_K=64`): **`err = 7.5e-09`**.
    - Python-authored Triton FlashAttention-2 (`tl.dot` + causal `tl.softmax` + `tl.dot` in 1 `.gplan`): **`cos = 0.999999`** (`132.1 us`).
    - Python-authored Triton Fused SwiGLU-MLP (3× `tl.dot` + SiLU*Up in 1 `.gplan`): **`cos = 0.999995`** (`40.8 us`).
    - `@triton_tpc.autotune` (3 `BLOCK_K` configs): selected `{'BLOCK_K': 256}` at **`27.9 us`**.
- **Zero-Copy Multi-Node RoCE Verbs GPUDirect `ibv_post_send` Data Path (`include/gaudi_open.h`, `src/go_rdma.{h,cpp}`, `src/gaudi_open.cpp`)**:
  - Bumped C ABI to **`0x000700`** (`0.7.0`) and added `struct go_roce_verbs_info`, `go_roce_probe_verbs(dev, out)`, and `go_comm_get_roce_info(comm, out)`.
  - Added open-source `rdma-core` `libibverbshl.so.1` + `libhbl.so.1` (`hbldv_open_device` sharing the active `/dev/accel/accelN` `core_fd`, zero SynapseAI) with seamless fallback to system `libibverbs.so.1`.
  - Implemented multi-port striped RC-QP pooling (up to 24 active 100 Gbps ports on `hbl_0` = **2,400 Gbps / 2.4 Tbps**, configurable via `GAUDI_OPEN_ROCE_PORTS`), batched striped `IBV_WR_RDMA_WRITE_WITH_IMM` (`rdma_striped_exchange`), RDMA-capable pipelined `go_ring_broadcast`, and true zero-copy GPUDirect HBM-to-HBM `go_ring_exchange_hbm` (exchanging peer HBM DMA-BUF `{hbm_va, bytes, rkey}` + on-chip 24-TPC FP32 reduction in `go_comm_allreduce_f32` / `go_comm_allgather`).
  - Added `tests/go_test_v07.cpp` (CTest **`8 / 8` PASS in `3.31 s`**), PyTorch `torch.gaudi_open.roce_probe_verbs()` & `CommGroup.roce_info()` (`test_torch_gaudi_open.py` **`18 / 18` PASS**), and upgraded `benchmarks/bench_fsdp2_roce.py` to benchmark 2-rank & 8-rank (`EP=8`/`TP=8`) rings + live Verbs probe (`hbl_0` `24/24` active ports, `2,400 Gbps`).
- **Persistent Single-CS `.gplan` Bucketing & Chunked WY-GDN Prefill for `HybridMoEEngine` + Compiled Multimodal Embedding Prefill (`integrations/vllm-gaudi-open/`)**:
  - Added pure-ALU `lookup=0` TPC kernel `kernels/k_rep4_bf16.c` (total **39 hybrid TPC kernels**) replicating pre-merged `[N, 2048]` BF16 vision+text embeddings into 4-stream Hyper-Connection state `Hs [N, 8192]`.
  - Added C APIs to `libgaudi_open_hybrid.so` (`csrc/q4_model.{h,cpp}`) and Python bindings in `CompiledHybridLLM`: `q4_engine_get_embed_rows`, `q4_engine_prefill_embeds`, `q4_engine_prefill_embeds_mtp` (full-silicon 40L Chunked WY-GDN + MME FA2 + LPT Grouped MoE prefill + MTP `k=3` initialization from pre-merged embeddings), and `q4_engine_get_last_logits_f32` (exact FP8 `lm_head` de-scaling matching on-device argmax).
  - Upgraded `HybridMoEEngine` (`hybrid_engine.py`) with `use_compiled="auto"` (delegating full 40L `Qwen4-35B-A3B-FP8` to `CompiledHybridLLM` — boosting decode from `8.96 tok/s` to **`163.3 tok/s` plain / `296.2 tok/s` lossless MTP `k=3`**!) plus persistent `.gplan` decode caching for the non-compiled fallback path.
- **Multimodal OpenAI Vision Serving (`vllm serve` & `vllm_gaudi_open.serve` Image & Video Inputs)**:
  - Added `vllm_gaudi_open/multimodal.py`: Qwen4-VL / Qwen2.5-VL image & multi-frame video preprocessor (`preprocess_image`, `preprocess_video`, PIL/NumPy/file/base64/URL), `build_multimodal_prompt_ids`, `build_mrope_positions_3d`, and `merge_vision_embeddings`.
  - Upgraded `Qwen4VisionEncoder` (`vision_encoder.py`) to support both Gaudi2 HL-225 HBM (`go_emit_vit_block`) and co-resident exact 27-layer Qwen4-VL ViT (PatchEmbed + bilinear 2D `pos_embed` + 2D Vision RoPE + `gelu_pytorch_tanh` + SpatialMerge 2×2 + Merger MLP) alongside exclusive `/dev/accel/accel0` ownership by `CompiledHybridLLM`.
  - Wired `Qwen4VisionEncoder` + `multimodal.py` + `q4_engine_prefill_embeds` directly into vLLM V1 `GaudiOpenWorker` & `GaudiOpenModelRunner` (`get_kv_cache_spec`, `initialize_kv_cache`, `mm_features` extraction, `_execute_hybrid_batch`).
  - Added standalone OpenAI-compatible Multimodal HTTP Server (`python -m vllm_gaudi_open.serve`) supporting `/health`, `/v1/models`, and `/v1/chat/completions` (`image_url`, multi-frame `video_url`, text) — verified **`7 / 7` PASS** on real `Qwen4-35B-A3B-FP8` weights on Gaudi2 HL-225 silicon (`image_url` red circle → `'A red circle.'` lossless plain == MTP `k=3`, 4-frame `video_url` at **`216.9 tok/s` MTP `k=3`**, `0` SynapseAI libs).

## [0.6.1] - 2026-12-12

Full-silicon performance release pushing `libgaudi_open.so` (ABI `0x000601`) and `vllm-gaudi-open` to **96.9% BF16 MME peak (`418.8 TFLOPS`), 96.7% FP8_143 MME peak (`836.6 TFLOPS`), and 93.9% HBM2E peak (`2,300.5 GB/s`)** on Intel Gaudi2 (HL-225), with a compiled AOT `.gplan` Hybrid Engine (`CompiledHybridLLM`) delivering up to **1.71× faster decode** and **+44.6% higher tokens/Joule** than Official SynapseAI `vllm-gaudi` with **zero SynapseAI libraries**.

### Performance & Architecture
- **Full-Silicon 4-DCORE MME Compiler & SRAM Transient Optimization (`src/mme_gen.c`, `src/gaudi_open.cpp`)**:
  - Enabled K-chunked 2D dual A+B SB reuse for FP8 `k_bytes > 2048` (`M, N >= 1024`) and `m_fac = 2` 2D dual A+B SB reuse for `k_bytes == 2048`, boosting FP8 `8192×8192×4096 NT` from `766.5` → **`836.6–838.1 TFLOPS` (`96.7–96.9%` of 865 TFLOPS peak)** and FP8 prefill projection `1024×12352×2048` from `688.4` → **`751.8 TFLOPS` (+9.2%)**.
  - Placed `go_emit_gemm_fp8_mme` transient `x_fp8`, `x_sc`, and `tmp_f32` buffers in the 48 MiB on-chip SRAM when they fit, eliminating 2× HBM round-trips.
  - Added `benchmarks/bench_silicon_peak.cpp` verifying **418.8–419.8 TFLOPS BF16 (`96.9–97.2%`)**, **836.6–838.1 TFLOPS FP8 (`96.7–96.9%`)**, and **2,300.5 GB/s HBM2E (`93.9%`)** with `0` SynapseAI libs.
- **LPT Shared-Expert Splitting & 4-Qword Fast-Emit Grouped MME (`src/q4_graph.cpp`)**:
  - Splits large grouped experts (`M >= 256`, e.g. always-on shared expert `M=1024/4096`) across both MME pairs in parallel, sorts descending by `M` (Longest-Processing-Time-First load balance + consecutive equal-`M` CB compression shrinking MME CBs by ~2×), and adds a per-pair descriptor template cache with a 4-qword base-address fast-emit path.
- **Compiled AOT `.gplan` Hybrid `Qwen4-35B-A3B-FP8` Engine in `vllm-gaudi-open` (`libgaudi_open_hybrid.so` + 38 Pure-ALU `lookup=0` TPC Kernels)**:
  - Integrated zero-PyTorch, zero-SynapseAI `CompiledHybridLLM` (`vllm_gaudi_open.CompiledHybridLLM`) with prefill PartA `.gplan` caching, hoisted `AV_all` batched MME + hoisted `k_gdn_wy_upd_norm` (`mode=1`), SRAM-resident log-decay `(dec, bt)` tables, hardware-packed `SW_PACK | SW_PCK_32_TO_16` BF16 stores + hoisted `fast_exp` + unrolled block-8 Schur in `k_gdn_wy_prep` (**`65.3 ms` → `25.5 ms`**, `2.56×` faster, also fixing a legacy `q=2/3` shuffle swap), and exact 24-TPC balanced FP32-shift-register `k_gdn_conv_gate` (`0 / 12,670,976` bit diffs).
  - Cut `Prefill-1024` from `242.9 ms` → **`168.1–171.5 ms` (`6,029 tok/s` sustained)** and `Prefill-4096` from `904.9 ms` → **`635.4–638.0 ms` (`6,420 tok/s`)** while validating `needle-1024` (`PASS`), `needle-4096` (`PASS`), and `5/5` bit-exact `k=0 == k=3` MTP parity.
- **Fresh Back-to-Back Head-to-Head & Dual-Rail Power Benchmark (`benchmarks/bench_vllm_vs_synapse.py`)**:
  - Same HL-225 card, same `Qwen4-35B-A3B-FP8` model, same prompts, synchronized 20 Hz dual-rail (`54V + 12V`) `hwmon` board power:
    - **Startup**: `29.93 s` vs `87.98 s` (`2.94×` faster plain; `29.66 s` vs `66.87 s` MTP `k=3`) + `20–29 ms` AOT compile vs >9 min JIT.
    - **Decode Plain**: `B=1` **`161.4` vs `94.5 tok/s` (`1.71×`)**, `B=4` **`444.4` vs `282.1 tok/s` (`1.58×`)**, `B=8` **`627.0` vs `429.4 tok/s` (`1.46×`)**, `B=32` **`1,153.9` vs `864.1 tok/s` (`1.34×`)**.
    - **Decode MTP `k=3` (lossless)**: `B=1` **`209.3` vs `177.4 tok/s` steady (`1.18×`; `193.8` vs `152.7` E2E, `1.27×`)**, `B=4` **`385.7` vs `312.8 tok/s` E2E (`1.23×`)**, `B=8` **`477.7 tok/s` steady**.
    - **Energy Efficiency (5/5 workloads won)**: `Prefill-1024` **`192.4 W` vs `283.7 W`** (`0.0319` vs `0.0454 J/tok`, **`+42.3%` tok/J**), Decode `B=1` (`+44.6%` tok/J), Decode `B=8` (`+37.9%` tok/J), MTP `B=1` (`+14.0%` tok/J), MTP `B=4` (`+7.1%` tok/J).

## [0.6.0] - 2026-12-12

Major feature release implementing all 4 Gaudi2 `v0.6.0` roadmap deliverables (Gaudi3 HL-325 deferred to `v0.7.0`) across `libgaudi_open.so` (ABI `0x000600`), **50 embedded pure-ALU open TPC kernels (`897.5 KiB`, `lookup=0`, `indirect_st_l=0`)**, `torch-gaudi-open`, and `vllm-gaudi-open` — 100% free of SynapseAI and closed Intel user-mode libraries.

### Added
- **Full End-to-End Hybrid `Qwen4-35B-A3B-FP8` & Multimodal VLM Model Runner (`vllm_gaudi_open/hybrid_engine.py`, `vision_encoder.py`)**:
  - Wires 4-stream Hyper-Connections (`go_hybrid_ops`, per-stream RMSNorm + `SiLU(0.25 * down)` mix + sigmoid inject), 30× Gated-DeltaNet linear-attention layers (`go_causal_conv1d_silu_f32` + `go_gated_deltanet_f32` persistent VRF state + `sigmoid(z)` gated RMSNorm), 10× Full GQA Attention layers (split Q/Gate + 3D Interleaved MRoPE + Paged KV BF16/FP8 + MME-FA2 + sigmoid output gate), Layer-1 Per-Layer N-Gram Embedding (PLE), 10,240 native `128×128` Block-Scaled FP8 experts (zero dequantization in HBM) + 40× Shared Experts, checkpoint-native `mtp.layers.0` drafting, and the 27-layer `Qwen4VisionEncoder` into `vllm-gaudi-open`.
  - **Verified on real `Qwen4-35B-A3B-FP8` safetensors on Gaudi2 HL-225 silicon**:
    - 4-layer hybrid prefix (3 GDN + 1 FullAttn + 1,024 FP8 experts) vs PyTorch CPU FP32: **`cos=0.999961`** (prefill) / **`cos=0.999499`** (stateful decode), bit-exact top-1 token parity on both.
    - Full 40-layer end-to-end generation (`"The capital of France is"` → `" Paris. The capital of France is not London. Therefore, Paris is not London"`, loaded in `14.3 s`, `8.96 tok/s`, `0` SynapseAI libs).
    - Full 27-layer `Qwen4-VL` Vision Encoder (`PatchEmbed -> 27× ViT Block -> SpatialMerge2x2 -> Merger MLP`) vs CPU FP32: **`cos=0.999829`**.
- **Native Hardware FP8_143 & NVFP4 (`E2M1` + `E4M3`) MME GEMM & Vision-Encoder (ViT / PatchEmbed / 3D MRoPE) APIs**:
  - Added 5 new pure-ALU open TPC kernels (`lookup=0`, `indirect_st_l=0`): `go_dequant_nvfp4_bf16`, `go_quant_fp8_143_row`, `go_mrope_3d`, `go_vit_ops`, and `go_hybrid_ops`.
  - Added C/C++ APIs in `gaudi_open.h` / `libgaudi_open.so` (`ABI 0x000600`) & Python bindings in `torch.gaudi_open`: `go_emit_gemm_fp8_mme` (`cos=0.999696`, `65.4 us`), `go_emit_gemm_nvfp4_mme` (**`cos=1.000000`**, 4× smaller HBM, `84.7 us`), `go_emit_mrope_3d` (Qwen4-VL interleaved `[11, 11, 10]` `err=2.68e-06` + Qwen2.5-VL contiguous `err=2.31e-06`), and `go_emit_vit_block` (`C=1152, H=16, D=72, M=4304`, `cos=0.999989`, `418.6 us`).
- **Open-Source Triton-to-TPC / MLIR Kernel Frontend (`torch_gaudi_open/triton_tpc/`)**:
  - Compiles Python `@triton_tpc.jit` kernels (`tl.program_id`, `tl.arange`, `tl.load`/`tl.store` with masks, `tl.where`, pure-ALU `tl.exp`/`log`/`sqrt`/`rsqrt`/`sigmoid`/`tanh`, `tl.sum`/`max`/`min` reductions, `tl.constexpr`) through typed SSA `tpc` MLIR-dialect IR (`.inspect_mlir()`) → Gaudi2 TPC-C → `tpc-clang -march=gaudi2` → automatic `llvm-objdump` `lookup=0` audit → disk cache → `go_register_kernel_mem` dynamic HBM loading.
  - Supports both Triton eager launch (`kernel[grid](...)`) and `.gplan` embedding (`kernel.emit_to_plan(pb, grid, ...)` fused with 4-DCORE MME GEMMs): verified RMSNorm (`err=9.54e-07`, `24.3 us`), Softmax (`err=7.45e-09`, `31.7 us`), SwiGLU (`err=4.77e-07`), BF16 Vector Add, and Triton+MME single-`.gplan` (`err=1.53e-05`, `37.0 us`, `lookup=0`).
- **Full PyTorch `FSDP2` (`fully_shard`) / `DTensor` / `DeviceMesh` & RoCE DMA-BUF Benchmark Suite**:
  - Added `resizePrivateUse1Bytes` in `GaudiOpenHooksInterface` (real HBM release on `storage.resize_(0)`), `Stream`/`Event` device-module hooks, `group_name` and coalesced collectives (`allgather_into_tensor_coalesced`, `reduce_scatter_tensor_coalesced`) in `ProcessGroupGaudiOpen`, and fixed a strided-copy staging use-after-free in `copy_from_impl`.
  - Added `torch_gaudi_open/fsdp2.py` (`init_device_mesh_gaudi_open`, `apply_fsdp2`, `GaudiOpenLoRALinear`, `inject_lora`) and `benchmarks/bench_fsdp2_roce.py`: verified `DeviceMesh` + `DTensor` `Shard->Replicate`, 2-block `LlamaBlock` + LoRA `r=8` `FSDP2` (`36` DTensor params, loss `2.0536 → 1.5353`), and 2-rank DMA-BUF ring collective bandwidth (`hbl_0` `24/24` × 100 Gbps RoCE ports, `dmabuf_mr=True`, `1.10 GB/s` TCP-ring busbw).
- **Expanded Hardware Self-Tests**: `go_test_v06` (`6 / 6` PASS) brings CTest to **`7 / 7` PASS (`3.02 s`)**; `test_torch_gaudi_open.py` expanded to **`16 / 16` PASS**.

## [0.5.0] - 2026-12-12

Major feature release implementing all 5 `v0.5.0` roadmap deliverables across `libgaudi_open.so` (ABI `0x000500`), 45 embedded pure-ALU open TPC kernels (`786.0 KiB`, `lookup=0`, `indirect_st_l=0`), `torch-gaudi-open`, and `vllm-gaudi-open` — 100% free of SynapseAI and closed Intel user-mode libraries.

### Added
- **Multi-Node Distributed DDP / FSDP / TP×EP via `torch.distributed` `ProcessGroupGaudiOpen` (`torch_gaudi_open/distributed.py`)**:
  - Registered native `dist.Backend.GAUDI_OPEN` (`backend="gaudi_open"`, `devices=["gaudi_open"]`) backed by `libgaudi_open.so` `go_comm_*` with automatic HBM DMA-BUF export (`go_comm_reg_dmabuf`).
  - Supports DDP `allreduce` (`SUM`/`AVG`), FSDP `_allgather_base` + `_reduce_scatter_base`, EP `alltoall_base`, `broadcast`, `barrier`, and 2D `TP × EP` sub-group mesh (`create_tp_ep_mesh`).
- **SRAM-Tiled 4-DCORE MME FlashAttention-2 Backward & Single-`.gplan` Compiled Training Graphs**:
  - Added pure-ALU `go_fa2_bwd_tile` kernel (`lookup=0`, `indirect_st_l=0`) and C API `go_emit_flash_attn_backward_mme`: computes `D_i`, multi-tile `LSE`, `P_bf16`, `dS_bf16`, `dQ`, and automatically GQA-reduced `dK`/`dV` in 48 MiB on-chip SRAM + 4-DCORE MME (`S=256` causal GQA `dQ=0.999965, dK=0.999978, dV=0.999996` in `239.3 us`).
  - Wired `_C.flash_attn_backward_mme` into `torch.gaudi_open.flash_attention` (`dQ=0.999992, dK=0.999992, dV=0.999996`).
  - Added `torch.gaudi_open.compile_training_step` (`CompiledTrainingStep`) and AOTAutograd `backend="gaudi_open_train"` compiling Forward + MSE Backward + `FusedAdamW` into **1 single persistent `.gplan`** (`loss 1.0675 → 0.0066`, `0.34 ms/step`).
- **Grouped MME FP8 Block-Scaled Prefill MoE & Hybrid Linear-Attention / Gated-DeltaNet Kernels**:
  - Added `go_dequant_fp8_blk_bf16` + `go_emit_moe_prefill_fp8_blk_mme`: streams `128×128` `weight_scale_inv` FP8 weights into 48 MiB SRAM and executes 4-DCORE MME BF16 GEMM (**`cos=1.0000029`**, `72.3 us` / `3.7 TFLOPS` on real `Qwen4-35B-A3B-FP8` expert weights).
  - Added `go_causal_conv1d_silu_f32` (VRF shift-register `K=4` depthwise causal Conv1D + SiLU with persistent state: `err=7.45e-08`, `28.0 us`) and `go_gated_deltanet_f32` (VRF-resident 24-TPC Gated DeltaNet recurrence: `T=64+1` `cos=1.000000`, `err=1.21e-08`, and **`cos=1.0000043`, `max_err=4.28e-08`** on real `Qwen4-35B-A3B-FP8` layer-0 `A_log`/`dt_bias` weights).
- **Native Gaudi2 Asynchronous Dual-Stream Compute/Comm/DMA Overlap (`go_stream_t`, `go_event_t`)**:
  - Added `go_stream_create/destroy/sync`, `go_event_create/destroy`, `go_stream_record_event/wait_event`, and `go_stream_submit_{plan,allreduce_f32,alltoall,pdma_h2d,pdma_d2h}` overlapping `go_plan_exec_async` MME compute with concurrent RoCE/TCP AllReduce & PDMA KV prefetch (`1.26×`–`1.33×` wall-clock overlap speedup in `go_test_v05`), plus `torch.gaudi_open.{AsyncStream, AsyncEvent}` bindings.
- **FP8_143 KV Cache (`1 B/elem`, 2× smaller) & Chunked Prefill Scheduling**:
  - Upgraded `go_paged_kv_scatter`, `go_fa2_pack_qkv`, `go_flash_attn_f32` (zero-inner-shuffle 256B FP8 paged decode), and `go_emit_flash_attn_prefill_mme` with native `kv_dt=4` (FP8_143 E4M3FN) + `k_scale`/`v_scale`.
  - Wired `GAUDI_OPEN_KV_CACHE_DTYPE=fp8` and `GAUDI_OPEN_CHUNK_SIZE` (`execute_batch_chunked`) into `vllm-gaudi-open`: verified on `Qwen3-1.7B` (`512`-token prompt in `2×256` chunks: **`cos=1.0000005`**, identical top-1 token; FP8 KV **`cos=0.999452`** with **2.0× smaller KV HBM**: `117.4 MB` vs `234.9 MB`).
- **New `go_test_v05` CTest Target**: `6 / 6` CTests pass in `2.21 s` on Gaudi2 HL-225 silicon; `13 / 13` `torch-gaudi-open` self-tests pass.

## [0.4.0] - 2026-12-12

Major feature release implementing all 5 `v0.4.0` roadmap deliverables across `libgaudi_open.so` (ABI `0x000400`), 41 embedded pure-ALU open TPC kernels (`lookup=0`, `indirect_st_l=0`), `vllm-gaudi-open`, and `torch-gaudi-open` — 100% free of SynapseAI and closed Intel user-mode libraries.

### Added
- **GPUDirect-Style HBM DMA-BUF Export & RDMA Verbs (`src/gaudi_open.cpp`, `src/go_rdma.cpp`)**:
  - Added `go_export_dmabuf_fd()` using mainline `DRM_IOCTL_HL_MEMORY` (`HL_MEM_OP_EXPORT_DMABUF_FD`) to export any Gaudi2 HBM allocation as a Linux kernel `/dmabuf:` file descriptor (verified `2 MiB` HBM export on HL-225 silicon).
  - Added runtime dynamic loading of `ibv_reg_dmabuf_mr` (`go_roce_info.dmabuf_mr_supported`), `go_comm_reg_dmabuf()` (registering zero-host-bounce HBM DMA-BUF MRs on active RoCE PDs), and `go_comm_stats.{dmabuf_active, dmabuf_fd}`.
  - Added **`go_comm_alltoall()`** (`(W-1)`-step clockwise ring relay over TCP/RoCE + POSIX SHM) for multi-card Expert Parallelism token dispatch; verified exact 4-rank byte-for-byte transpose in `go_test_v04`.
- **Native Block-Scaled FP8 (`weight_scale_inv`) & W4A8 Sparse MoE Kernels (`kernels/`)**:
  - Added `go_moe_routed_gemv_fp8_blk` (`128×128` block-scaled IEEE FP8 E4M3FN `weight_scale_inv`, `cos=0.999984` synthetic, **`cos=0.9999999`** on real `Qwen4-35B-A3B-FP8` safetensors weights directly off disk with zero dequantization).
  - Added `go_moe_routed_gemv_w4a8` (`0.5 B/wt` 512-tile packed INT4 + group-128 FP32 scales, `cos=0.999856`, `2.8×` smaller MoE HBM footprint vs BF16).
  - Added `go_adamw_step_f32` (fused 24-TPC decoupled AdamW optimizer step, `max_err=5.96e-08`, `31.9 us/step`, zero temporary HBM allocations).
  - Rebuilt `libgaudi_open.so` with **41 embedded pure-ALU TPC kernels (`645.5 KiB`)**, all audited with `lookup=0`.
- **Multi-Card Expert Parallelism (`EP=2/4/8`) & Block-FP8 / W4A8 in `vllm-gaudi-open`**:
  - Added `GAUDI_OPEN_QUANT=fp8_block` (auto-detecting checkpoint `weight_scale_inv` block scales) and `GAUDI_OPEN_QUANT=w4a8` into `go_vllm_fast.c` (`go_vllm_execute_step_v3`), `runtime.py`, and `engine.py`.
  - Added `ep_rank`, `ep_size`, and `ep_comm` expert-sharded MoE execution using `go_comm_alltoall` (`EP=2` vs `EP=1`: **`cos=1.0000000`**, `rank0_vs_rank1_diff=0.000000`, sharded expert HBM `5.00 MB/rank` vs `8.14 MB`).
- **FlashAttention-2 Backward, `FusedAdamW`, Dynamic Shapes & FX Subgraph Partitioning in `torch-gaudi-open`**:
  - Added `torch.gaudi_open.flash_attention` (`FlashAttention2Function`) combining native 4-DCORE MME + 48 MiB SRAM FA2 forward with exact 4-DCORE MME (zero-copy `trans_a`/`trans_b` `bmm`) + 24-TPC backward (`dQ/dK/dV` causal GQA `cos=1.000000` vs CPU).
  - Added `torch.gaudi_open.FusedAdamW` invoking `_C.fused_adamw_step` (`go_adamw_step_f32`) with automatic FP32 master weights for BF16/FP16 parameters (`err=0.000001` vs PyTorch CPU `AdamW`; verified end-to-end Attention + Q/V LoRA fine-tuning on Gaudi2 HBM).
  - Upgraded `torch.compile(model, backend="gaudi_open")` (`compiler.py` + `PlanBuilder.{emit_bmm, emit_sdpa, emit_permute_4d}`):
    - Full Transformer Decoder Layer (`RMSNorm + QKV + 4D permute + MME-FA2 SDPA + O_proj + SwiGLU`) compiles into **1 single persistent `.gplan`**.
    - **Dynamic Shape Specialization Cache** (`dynamic=True`) compiles & caches shape-specialized `.gplan`s across changing sequence lengths (`S=64/128/256`, `cos=1.00000`).
    - **Automatic FX Subgraph Partitioning** splits mixed graphs with unsupported ops (e.g., `torch.sin`) into maximal contiguous `.gplan` segments + eager fallback (`max_err=0.000000`).
- **New `go_test_v04` CTest Target**: `5 / 5` CTests (`go_test_core`, `go_test_kernels`, `go_test_v02`, `go_test_v03`, `go_test_v04`) pass in `1.90 s` on Gaudi2 HL-225 silicon; `10 / 10` `torch-gaudi-open` self-tests pass.

### Fixed
- Fixed 0-D wrapped CPU scalar promotion in `torch-gaudi-open` `run_binop_tpc` (`tensor * float`) by routing directly to the 24-TPC `SCALE` fast path.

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
