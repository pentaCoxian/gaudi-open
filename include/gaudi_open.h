/* SPDX-License-Identifier: MIT
 * gaudi_open.h — Generic Open-Source User-Space Driver & Graph Runtime for Intel Gaudi2 (HL-225).
 *
 * Reusable across any ML engine (llama.cpp / ggml, vLLM, SGLang, PyTorch PrivateUse1, custom C/Python).
 * Uses ONLY the open habanalabs Linux kernel driver (/dev/accel/accelN) + clean-room libgaudi-mme
 * + 26-queue Upper-CP .gplan compiler. ZERO SynapseAI, ZERO SCAL, ZERO closed Intel user-mode libs!
 */
#ifndef GAUDI_OPEN_H
#define GAUDI_OPEN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GO_API __attribute__((visibility("default")))

#define GO_VERSION_MAJOR 0u
#define GO_VERSION_MINOR 7u
#define GO_VERSION_PATCH 0u
#define GO_ABI_VERSION   ((GO_VERSION_MAJOR << 16) | (GO_VERSION_MINOR << 8) | GO_VERSION_PATCH)

typedef struct go_device go_device_t;
typedef struct go_graph  go_graph_t;
typedef struct go_plan   go_plan_t;
typedef struct go_fence  go_fence_t;
typedef struct go_comm   go_comm_t;
typedef struct go_stream go_stream_t;
typedef struct go_event  go_event_t;

enum go_dtype {
	GO_DT_FP16    = 0,
	GO_DT_BF16    = 1,
	GO_DT_FP32    = 2,
	GO_DT_FP8_143 = 3,
	GO_DT_FP8_152 = 4,
	GO_DT_INT32   = 5,
	GO_DT_UINT32  = 6,
	GO_DT_INT16   = 7,
	GO_DT_UINT16  = 8,
	GO_DT_INT8    = 9,
	GO_DT_UINT8   = 10,
};

struct go_device_info {
	int      dev_idx;
	char     name[128];
	uint64_t hbm_total_bytes;
	uint64_t hbm_free_bytes;
	uint64_t sram_va;
	uint64_t sram_size_bytes;
	uint32_t num_tpcs;
	uint32_t num_mme_pairs;
};

/* Live hardware telemetry read directly from Linux sysfs/hwmon (zero libhlml!). */
struct go_telemetry {
	uint32_t power_mw;
	uint32_t max_power_mw;
	int32_t  temp_c;
	uint32_t clk_cur_mhz;
	uint32_t clk_max_mhz;
	uint64_t hbm_used_bytes;
	uint64_t hbm_total_bytes;
	char     pci_addr[32];
	char     driver_ver[64];
};

/* Opaque completion signal handle for DAG dependencies inside a go_graph_t. */
typedef struct go_sig {
	uint32_t sob;
	uint32_t target;
} go_sig_t;

/* General 2D / Batched MME GEMM configuration. */
struct go_gemm_cfg {
	uint32_t      M;
	uint32_t      N;
	uint32_t      K;
	uint32_t      batch;    /* 0 or 1 for 2D GEMM; >=2 for batched GEMM */
	enum go_dtype dt_in;
	enum go_dtype dt_out;
	bool          trans_a;  /* false: A[M,K]; true: A[K,M] */
	bool          trans_b;  /* false: B[K,N]; true: B[N,K] */
	uint64_t      base_a;
	uint64_t      base_b;
	uint64_t      base_c;
	int           split_k;  /* 1 (default) or 2 */
};

/* Generic TPC tensor binding (up to 16 tensors, 5D dims). */
struct go_tensor_desc {
	uint64_t      va;
	enum go_dtype dt;
	uint32_t      dims[5];    /* 0 treated as 1 */
	uint64_t      strides[5]; /* 0 = auto contiguous from dims! */
};

/* Generic TPC kernel launch descriptor. */
struct go_tpc_op {
	struct go_tensor_desc tensors[16];
	int                   n_tensors;
	uint32_t              srf[32];
	uint32_t              grid[2];     /* index space [g0, g1] */
	int                   split_dim;   /* 0 or 1 */
	int                   core_start;  /* 0..23 */
	int                   max_cores;   /* 1..24 (0 -> 24) */
};

/* ============================================================================
 * Version, Diagnostics & Zero-SynapseAI Self-Audit
 * ============================================================================ */

GO_API uint32_t    go_abi_version(void);
GO_API const char *go_version_string(void);
GO_API const char *go_last_error(void);
/* Inspect /proc/self/maps; returns 0 if clean, >0 count of forbidden Intel libs found. */
GO_API int         go_audit_zero_synapse(char *buf, size_t buf_sz);

/* ============================================================================
 * Device Discovery, Telemetry & Lifecycle
 * ============================================================================ */

GO_API int          go_device_count(void);
/* kernels_dir may be NULL: falls back to GAUDI_OPEN_KERNELS_DIR -> embedded kernels -> install dir. */
GO_API go_device_t *go_open(int dev_idx, const char *kernels_dir);
GO_API void         go_close(go_device_t *dev);
GO_API void         go_get_info(go_device_t *dev, struct go_device_info *info);
GO_API int          go_get_telemetry(go_device_t *dev, struct go_telemetry *out);

/* ============================================================================
 * HBM Allocator, 48 MB On-Chip SRAM Allocator & PDMA Data Movement
 * ============================================================================ */

GO_API uint64_t go_malloc(go_device_t *dev, size_t size, size_t align);
GO_API void     go_free(go_device_t *dev, uint64_t va);

GO_API int go_memcpy_h2d(go_device_t *dev, uint64_t dst_va, const void *src, size_t bytes);
GO_API int go_memcpy_d2h(go_device_t *dev, void *dst, uint64_t src_va, size_t bytes);
GO_API int go_memcpy_d2d(go_device_t *dev, uint64_t dst_va, uint64_t src_va, size_t bytes);
GO_API int go_memset(go_device_t *dev, uint64_t dst_va, uint8_t val, size_t bytes);
/* Export a Gaudi2 HBM region [va, va+size) as a mainline Linux kernel DMA-BUF fd (HL_MEM_OP_EXPORT_DMABUF_FD). */
GO_API int go_export_dmabuf_fd(go_device_t *dev, uint64_t va, size_t size, int *fd_out);

/* Transient per-graph HBM scratch arena (reset before each graph build; zero fragmentation!). */
GO_API void     go_scratch_reset(go_device_t *dev);
GO_API uint64_t go_scratch_alloc(go_device_t *dev, size_t size, size_t align);

/* 48 MB on-chip SRAM bump allocator (usable directly by MME & TPC tensors!). */
GO_API void     go_sram_reset(go_device_t *dev);
GO_API uint64_t go_sram_alloc(go_device_t *dev, size_t size, size_t align);
GO_API size_t   go_sram_used(go_device_t *dev);

/* ============================================================================
 * Open TPC Kernel Registry (Embedded + Disk Override)
 * ============================================================================ */

/* Load & cache `<name>` into HBM (checks disk override first, then built-in embedded kernels). */
GO_API uint64_t go_load_kernel(go_device_t *dev, const char *name);
/* Register a raw compiled TPC binary from memory buffer. */
GO_API uint64_t go_register_kernel_mem(go_device_t *dev, const char *name,
				       const void *bin, size_t bytes);
/* List names of compiled-in embedded kernels; returns total count. */
GO_API int      go_list_embedded_kernels(const char **names_out, int max_names);

/* ============================================================================
 * 26-Queue Upper-CP DAG Graph Compiler, Single-CS Executor & Async Fences
 * ============================================================================ */

GO_API go_graph_t *go_graph_create(go_device_t *dev, uint32_t cb_stride);
GO_API void        go_graph_destroy(go_graph_t *g);
GO_API void        go_graph_reset(go_graph_t *g);
GO_API int         go_graph_error(const go_graph_t *g);

GO_API go_sig_t go_emit_mme(go_graph_t *g, const struct go_gemm_cfg *cfg,
			    const go_sig_t *deps, int n_deps);
GO_API go_sig_t go_emit_mme_grouped(go_graph_t *g, const struct go_gemm_cfg *cfgs, int n_cfgs,
				    const go_sig_t *deps, int n_deps);
GO_API go_sig_t go_emit_tpc(go_graph_t *g, uint64_t kernel_va, const struct go_tpc_op *op,
			    const go_sig_t *deps, int n_deps);

/* Compile graph into a persistent HBM-resident reusable plan (execute repeatedly in 1 CS!). */
GO_API go_plan_t *go_graph_compile(go_graph_t *g, const go_sig_t *final_deps, int n_final_deps);
GO_API int        go_plan_exec(go_device_t *dev, const go_plan_t *plan,
			       uint32_t timeout_s, double *us_out);
GO_API void       go_plan_destroy(go_device_t *dev, go_plan_t *plan);

/* Kernel-native asynchronous plan submission & fence completion (zero extra threads!). */
GO_API int  go_plan_exec_async(go_device_t *dev, const go_plan_t *plan,
			       uint32_t timeout_s, go_fence_t **fence_out);
/* Returns 1 if completed, 0 if still running, <0 on error. */
GO_API int  go_fence_poll(go_device_t *dev, go_fence_t *fence);
GO_API int  go_fence_wait(go_device_t *dev, go_fence_t *fence,
			  uint32_t timeout_s, double *us_out);
GO_API void go_fence_destroy(go_fence_t *fence);

/* Fast ephemeral execution: compiles into a reusable pre-allocated HBM CB slot and runs once! */
GO_API int go_graph_run_once(go_device_t *dev, go_graph_t *g,
			     const go_sig_t *final_deps, int n_final_deps,
			     uint32_t timeout_s, double *us_out);

/* Monitor-ring & SOB pressure helpers to guarantee zero hardware ring wrap on large graphs. */
GO_API void go_graph_stats(const go_graph_t *g, uint32_t *sobs, uint32_t *mme_ops, uint32_t *tpc_ops);
GO_API void go_graph_stats_ex(const go_graph_t *g, uint32_t *sobs, uint32_t *mons,
			      uint32_t *mons_since_mme, uint32_t *mme_ops, uint32_t *tpc_ops);
GO_API int  go_graph_needs_flush(const go_graph_t *g, uint32_t sob_limit, uint32_t mon_gap_limit);
/* If sig_inout->target != 0 and pressure exceeds limits (or force!=0), executes, resets graph+scratch, zeroes *sig_inout. */
GO_API int  go_graph_maybe_flush(go_device_t *dev, go_graph_t *g, go_sig_t *sig_inout,
				 uint32_t sob_limit, uint32_t mon_gap_limit, int force,
				 uint32_t timeout_s, double *us_accum);

/* ============================================================================
 * High-Level MME-Tiled SRAM Prefill FlashAttention-2 (4-DCORE MME + 48 MB SRAM)
 * ============================================================================ */

struct go_fa2_prefill_cfg {
	uint32_t q_len;        /* number of query tokens in this sequence */
	uint32_t kv_len;       /* total KV length visible (start_pos + q_len) */
	uint32_t start_pos;    /* position of query token 0 (0 for full prefill, >0 for APC continuation) */
	uint32_t n_q_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;     /* e.g. 64, 128, 256 */
	float    scale;        /* 0 -> auto 1/sqrt(head_dim) */
	bool     causal;       /* true for causal LM prefill */
	bool     is_paged;     /* false: contiguous BF16 K/V [D, kv_len, n_kv]; true: paged BF16 pools */
	uint32_t block_size;   /* paged only: power-of-2 block size (e.g. 128) */
	uint32_t block_shift;  /* paged only: log2(block_size) (e.g. 7) */
	uint32_t num_blocks;   /* paged only: total blocks in KV pool */
	uint32_t max_blocks_per_seq; /* paged only: stride of block_table */
	uint32_t req_idx;      /* paged only: row index in block_tables */

	/* Input/Output VAs:
	 * Q: FP32 [D, n_q_heads, q_len] (token-major, same as vLLM q_va)
	 * K, V: BF16 contiguous [D, kv_len, n_kv_heads] OR paged [D, block_size, n_kv_heads, num_blocks]
	 * O: FP32 [D, n_q_heads, q_len] (token-major, same as vLLM attn_out_va) */
	uint64_t q_va;
	uint64_t k_va;
	uint64_t v_va;
	uint64_t block_table_va; /* paged only: INT32 [max_blocks_per_seq] for this req (or full table + req_idx) */
	uint64_t o_va;

	/* Optional tile overrides (0 = auto-selected to fit cleanly in 48 MiB SRAM) */
	uint32_t tile_q;
	uint32_t tile_kv;

	/* v0.3 extensions (zero-initialized defaults remain 100% v0.2 compatible!):
	 *   q_head_major: 0 = [D, n_q, q_len] (vLLM), 1 = [D, q_len, n_q] (ggml / PyTorch SDPA)
	 *   o_head_major: 0 = [D, n_q, q_len] (vLLM / ggml permuted out), 1 = [D, q_len, n_q] (PyTorch SDPA)
	 *   mask_mode:    0 = built-in causal/none, 1 = explicit FP32 [kv_len, q_len] mask, 2 = FP16 mask */
	int      q_head_major;
	int      o_head_major;
	int      mask_mode;
	uint64_t mask_va;
	uint32_t mask_stride1; /* 0 -> kv_len */

	/* v0.5 extensions (zero-initialized defaults remain 100% backward compatible!):
	 *   kv_dt: 0 = BF16 [default], 4 = FP8_143 (1 byte/elem E4M3FN KV cache for 128K+ context!) */
	int      kv_dt;
	float    k_scale;      /* 0 -> 1.0f */
	float    v_scale;      /* 0 -> 1.0f */
};

/* Emit MME-tiled FlashAttention-2 into `g`, using 48 MiB on-chip SRAM for Q/K/V/S/P/O tiles.
 * Automatically flushes intermediate graphs via `go_graph_maybe_flush` if SOB/monitor limits approach. */
GO_API go_sig_t go_emit_flash_attn_prefill_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_fa2_prefill_cfg *cfg,
	const go_sig_t *deps,
	int n_deps,
	double *flush_us_accum);

/* ============================================================================
 * SRAM-Tiled FlashAttention-2 Backward Pass (4-DCORE MME + 48 MiB SRAM, v0.5)
 * ============================================================================ */

struct go_fa2_backward_cfg {
	uint32_t q_len;
	uint32_t kv_len;
	uint32_t n_q_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;     /* e.g. 64, 128 */
	float    scale;        /* 0 -> auto 1/sqrt(head_dim) */
	bool     causal;
	/* Head-major [n_heads, seq_len, head_dim] buffers */
	uint64_t q_va;         /* FP32 [n_q, q_len, D] */
	uint64_t k_va;         /* BF16 [n_kv, kv_len, D] */
	uint64_t v_va;         /* BF16 [n_kv, kv_len, D] */
	uint64_t o_va;         /* FP32 [n_q, q_len, D] */
	uint64_t do_va;        /* FP32 [n_q, q_len, D] */
	uint64_t dq_va;        /* FP32 [n_q, q_len, D] (out) */
	uint64_t dk_va;        /* FP32 [n_kv, kv_len, D] (out, GQA-reduced!) */
	uint64_t dv_va;        /* FP32 [n_kv, kv_len, D] (out, GQA-reduced!) */
	uint32_t tile_q;       /* 0 = auto */
	uint32_t tile_kv;      /* 0 = auto */
};

GO_API go_sig_t go_emit_flash_attn_backward_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_fa2_backward_cfg *cfg,
	const go_sig_t *deps,
	int n_deps,
	double *flush_us_accum);

/* ============================================================================
 * Grouped MME FP8 Block-Scaled Prefill MoE Helper (128x128 weight_scale_inv, v0.5)
 * ============================================================================ */

struct go_moe_prefill_fp8_blk_cfg {
	uint32_t M;            /* tokens routed to this expert */
	uint32_t N;            /* output features */
	uint32_t K;            /* input features */
	uint32_t n_experts;    /* total experts in weight tensor (1 for 2D weight) */
	uint32_t expert_idx;   /* active expert slice to dequant & multiply */
	enum go_dtype dt_out;  /* GO_DT_FP32 or GO_DT_BF16 */
	uint64_t x_bf16_va;    /* BF16 [M, K] */
	uint64_t w_fp8_va;     /* UINT8 [n_experts, N, K] */
	uint64_t w_sc_va;      /* FP32 [n_experts, ceil(N/128), ceil(K/128)] */
	uint64_t out_va;       /* dt_out [M, N] */
};

/* Stream 128x128 block-scaled FP8 expert weights into 48 MiB SRAM (or HBM scratch) via
 * go_dequant_fp8_blk_bf16 and fire 4-DCORE MME BF16 GEMM (X @ W^T). */
GO_API go_sig_t go_emit_moe_prefill_fp8_blk_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_moe_prefill_fp8_blk_cfg *cfg,
	const go_sig_t *deps,
	int n_deps);

/* ============================================================================
 * Native Hardware FP8_143 & NVFP4 (E2M1 + E4M3) MME GEMM Helpers (v0.6)
 * ============================================================================ */

struct go_gemm_fp8_cfg {
	uint32_t M;             /* rows of X and out */
	uint32_t N;             /* rows of W (output features) */
	uint32_t K;             /* inner dimension */
	enum go_dtype dt_x;     /* GO_DT_BF16, GO_DT_FP32, or GO_DT_FP8_143 (pre-quantized) */
	enum go_dtype dt_out;   /* GO_DT_BF16 or GO_DT_FP32 */
	int      w_per_channel; /* 0 = single float scale at w_scale_va[0], 1 = [N] per-channel scales */
	uint64_t x_va;          /* dt_x [M, K] */
	uint64_t x_scale_va;    /* FP32 [M] (optional if dt_x != GO_DT_FP8_143; auto-computed in scratch) */
	uint64_t w_fp8_va;      /* UINT8 FP8_143 [N, K] (row-major transposed B) */
	uint64_t w_scale_va;    /* FP32 [1] or [N] */
	uint64_t out_va;        /* dt_out [M, N] */
};

/* Native hardware 4-DCORE FP8_143 MME GEMM (2x BF16 MAC throughput) with optional
 * dynamic per-row activation quantization and fused post-MME rescaling. */
GO_API go_sig_t go_emit_gemm_fp8_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_gemm_fp8_cfg *cfg,
	const go_sig_t *deps,
	int n_deps);

struct go_gemm_nvfp4_cfg {
	uint32_t M;             /* rows of X and out */
	uint32_t N;             /* output features */
	uint32_t K;             /* input features (multiple of 128) */
	enum go_dtype dt_out;   /* GO_DT_BF16 or GO_DT_FP32 */
	float    global_scale;  /* global tensor scale (0.0f treated as 1.0f) */
	uint64_t x_bf16_va;     /* BF16 [M, K] */
	uint64_t w_fp4_va;      /* UINT8 [N, K/2] packed E2M1 (lo=even, hi=odd) */
	uint64_t w_scale_va;    /* UINT8 [N, K/16] per-16 FP8_143 E4M3 micro-scales */
	uint64_t out_va;        /* dt_out [M, N] */
};

/* Stream NVFP4 (E2M1 + per-16 E4M3 micro-scales) weight tiles through 48 MiB SRAM via
 * go_dequant_nvfp4_bf16 and fire 4-DCORE MME BF16 GEMMs (X @ W^T). */
GO_API go_sig_t go_emit_gemm_nvfp4_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_gemm_nvfp4_cfg *cfg,
	const go_sig_t *deps,
	int n_deps);

/* ============================================================================
 * Vision-Encoder (ViT / PatchEmbed / 3D MRoPE) Primitives for VLMs (v0.6)
 * ============================================================================ */

struct go_mrope_3d_cfg {
	uint32_t seq_len;       /* number of tokens S */
	uint32_t n_heads;       /* number of heads H_n */
	uint32_t head_dim;      /* full head dimension D */
	uint32_t rot_dim;       /* rotary dimension (<= head_dim, e.g. 64 for Qwen4-VL) */
	float    rope_theta;    /* e.g. 1e7f (0.0f -> 1e6f) */
	uint8_t  section[3];    /* [s0, s1, s2] summing to rot_dim/2 (e.g. {11, 11, 10}) */
	int      interleaved;   /* 1 = Qwen4-VL interleaved, 0 = Qwen2.5-VL contiguous */
	enum go_dtype dt;       /* GO_DT_FP32 or GO_DT_BF16 */
	uint64_t x_va;          /* dt [S, H_n, D] */
	uint64_t pos3d_va;      /* INT32 [3, S] (3 axes T, H, W of length S) */
	uint64_t y_va;          /* dt [S, H_n, D] (may alias x_va for in-place) */
};

GO_API go_sig_t go_emit_mrope_3d(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_mrope_3d_cfg *cfg,
	const go_sig_t *deps,
	int n_deps);

struct go_vit_block_cfg {
	uint32_t n_tokens;      /* number of vision patch tokens */
	uint32_t hidden_size;   /* C (e.g. 1152 for Qwen4-VL ViT) */
	uint32_t n_heads;       /* H (e.g. 16 -> head_dim=72) */
	uint32_t mlp_dim;       /* intermediate_size (e.g. 4304) */
	float    eps;           /* LayerNorm eps (e.g. 1e-6f) */
	uint64_t x_va;          /* BF16 [n_tokens, C] input */
	uint64_t out_va;        /* BF16 [n_tokens, C] output (may alias x_va) */
	uint64_t norm1_w_va;    /* BF16 [C] */
	uint64_t norm1_b_va;    /* BF16 [C] */
	uint64_t qkv_w_va;      /* BF16 [3*C, C] */
	uint64_t qkv_b_va;      /* BF16 [3*C] */
	uint64_t proj_w_va;     /* BF16 [C, C] */
	uint64_t proj_b_va;     /* BF16 [C] */
	uint64_t norm2_w_va;    /* BF16 [C] */
	uint64_t norm2_b_va;    /* BF16 [C] */
	uint64_t fc1_w_va;      /* BF16 [mlp_dim, C] */
	uint64_t fc1_b_va;      /* BF16 [mlp_dim] */
	uint64_t fc2_w_va;      /* BF16 [C, mlp_dim] */
	uint64_t fc2_b_va;      /* BF16 [C] */
	/* Optional 2D/3D rotary embeddings on ViT Q/K (set pos3d_va=0 to disable) */
	uint64_t pos3d_va;      /* INT32 [3, n_tokens] or 0 */
	uint32_t rope_rot_dim;  /* 0 -> head_dim */
	float    rope_theta;    /* e.g. 10000.0f */
	uint8_t  rope_section[3];
};

/* Emit a full Vision Transformer block (LayerNorm1 -> QKV MME+Bias -> optional RoPE ->
 * Bidirectional MME-FA2 -> Proj MME+Bias+Res -> LayerNorm2 -> FC1+Bias -> GELU_tanh -> FC2+Bias+Res). */
GO_API go_sig_t go_emit_vit_block(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vit_block_cfg *cfg,
	const go_sig_t *deps,
	int n_deps,
	double *flush_us_accum);

/* ============================================================================
 * Asynchronous Dual-Stream Compute / Comm / DMA Overlap (v0.5)
 * ============================================================================ */

enum go_stream_kind {
	GO_STREAM_COMPUTE = 0, /* Asynchronous .gplan CS submission (go_plan_exec_async) */
	GO_STREAM_COMM    = 1, /* Concurrent RoCE/TCP/SHM collective execution */
	GO_STREAM_DMA     = 2, /* Concurrent PDMA host<->HBM KV prefetch / offload */
};

GO_API go_stream_t *go_stream_create(go_device_t *dev, enum go_stream_kind kind);
GO_API void         go_stream_destroy(go_stream_t *stream);
GO_API go_event_t  *go_event_create(void);
GO_API void         go_event_destroy(go_event_t *ev);
GO_API int          go_stream_record_event(go_stream_t *stream, go_event_t *ev);
GO_API int          go_stream_wait_event(go_stream_t *stream, go_event_t *ev);
GO_API int          go_stream_submit_plan(go_stream_t *stream, const go_plan_t *plan, uint32_t timeout_s);
GO_API int          go_stream_submit_allreduce_f32(go_stream_t *stream, go_comm_t *comm,
						   uint64_t dst_va, uint64_t src_va, size_t count);
GO_API int          go_stream_submit_alltoall(go_stream_t *stream, go_comm_t *comm,
					      uint64_t dst_va, uint64_t src_va, size_t bytes_per_peer);
GO_API int          go_stream_submit_pdma_h2d(go_stream_t *stream, uint64_t dst_va,
					      const void *src_host, size_t bytes);
GO_API int          go_stream_submit_pdma_d2h(go_stream_t *stream, void *dst_host,
					      uint64_t src_va, size_t bytes);
GO_API int          go_stream_sync(go_stream_t *stream, double *last_us_out);

/* ============================================================================
 * Gaudi2 RoCE Scale-Out NIC Telemetry & Multi-Transport Collectives (TP=2/4/8)
 * ============================================================================ */

struct go_roce_info {
	char     dev_name[32];      /* e.g. "hbl_0" */
	char     fw_ver[64];
	char     node_guid[32];
	uint32_t num_ports;         /* 24 on Gaudi2 HL-225 */
	uint32_t active_ports;      /* ports currently in ACTIVE state */
	uint32_t ports_mask;        /* bitmask of enabled ports */
	uint32_t ext_ports_mask;    /* bitmask of scale-out external ports */
	uint32_t link_speed_gbps;   /* per-port speed if active (e.g. 100) */
	int      verbs_available;   /* 1 if libibverbs.so.1 opens hbl_N cleanly */
	int      dmabuf_mr_supported; /* 1 if libibverbs.so.1 exports ibv_reg_dmabuf_mr */
};

GO_API int go_get_roce_info(go_device_t *dev, struct go_roce_info *out);

struct go_roce_verbs_info {
	char     dev_name[32];        /* e.g. "hbl_0" */
	char     transport[32];       /* e.g. "roce-gpudirect-striped", "roce-rdma-striped", "roce-fallback-tcp-ring" */
	uint32_t num_ports;           /* total RDMA ports (24 on Gaudi2 HL-225) */
	uint32_t active_ports;        /* ports currently in ACTIVE state */
	uint32_t striped_ports;       /* number of RC-QP port pairs striped in parallel (1..24) */
	uint32_t qp_count;            /* total RC QPs allocated (2 * striped_ports) */
	uint32_t aggregate_gbps;      /* active_ports * link_speed_gbps (e.g. 2400 Gbps) */
	int      verbs_opened;        /* 1 if libibverbs.so.1 opened hbl_N + PD + CQ cleanly */
	int      qp_init_ok;          /* 1 if RC QP creation + RESET->INIT transition succeeded */
	int      routable_gid;        /* 1 if at least one active port has a routable RoCEv2 GID */
	int      rdma_active;         /* 1 if RC QPs are in RTS state (live ibv_post_send active) */
	int      dmabuf_mr_active;    /* 1 if HBM DMA-BUF MR registered via ibv_reg_dmabuf_mr */
	int      gpudirect_zero_copy; /* 1 if zero-copy HBM-to-HBM IBV_WR_RDMA_WRITE_WITH_IMM is active */
	uint64_t rdma_posts;          /* total ibv_post_send WRs issued */
	uint64_t zero_copy_bytes;     /* total zero-copy HBM bytes transferred directly via RDMA */
};

/* Probe live libibverbs.so.1 Verbs stack on Gaudi2 hbl_N (open_device -> alloc_pd -> create_cq
 * -> RC create_qp + modify_qp(INIT) -> HBM go_export_dmabuf_fd + ibv_reg_dmabuf_mr). */
GO_API int go_roce_probe_verbs(go_device_t *dev, struct go_roce_verbs_info *out);
/* Query live multi-port RoCE Verbs / GPUDirect zero-copy status of a communicator. */
GO_API int go_comm_get_roce_info(const go_comm_t *comm, struct go_roce_verbs_info *out);

enum go_comm_transport {
	GO_COMM_AUTO = 0, /* SHM for local ranks, RoCE if active RDMA links exist, else TCP */
	GO_COMM_SHM  = 1, /* POSIX shared memory + PDMA (single-node multi-card) */
	GO_COMM_TCP  = 2, /* Zero-dependency TCP ring collectives (multi-node / loopback) */
	GO_COMM_ROCE = 3, /* RDMA Verbs over Gaudi2 hbl_N RoCE NIC (falls back to TCP if link down) */
};

struct go_comm_cfg {
	const char            *group_name;
	int                    rank;
	int                    world_size;
	size_t                 max_bytes;
	enum go_comm_transport transport;
	const char            *master_addr; /* TCP/RoCE OOB rendezvous host (default "127.0.0.1") */
	int                    master_port; /* TCP/RoCE OOB rendezvous port (default 29500) */
	int                    roce_port;   /* 1..24 for hbl_N (0 = auto first active port) */
};

struct go_comm_stats {
	char     transport[32];
	char     rdma_dev[32];
	int      rdma_active;
	uint32_t ring_steps;
	uint64_t ops_count;
	uint64_t bytes_transferred;
	int      dmabuf_active;     /* 1 if HBM DMA-BUF MR is registered via ibv_reg_dmabuf_mr */
	int      dmabuf_fd;         /* exported Linux DMA-BUF fd (>=0) or -1 */
};

GO_API go_comm_t  *go_comm_create_shm(const char *group_name, int rank, int world_size, size_t max_bytes);
GO_API go_comm_t  *go_comm_create_ex(const struct go_comm_cfg *cfg);
GO_API const char *go_comm_transport_name(const go_comm_t *comm);
GO_API int         go_comm_get_stats(const go_comm_t *comm, struct go_comm_stats *out);
/* Export Gaudi2 HBM buffer as DMA-BUF and register GPUDirect-style RDMA MR via ibv_reg_dmabuf_mr. */
GO_API int         go_comm_reg_dmabuf(go_comm_t *comm, go_device_t *dev, uint64_t hbm_va, size_t bytes);
GO_API int         go_comm_barrier(go_comm_t *comm);
GO_API int         go_comm_allreduce_f32(go_comm_t *comm, go_device_t *dev,
				       uint64_t dst_va, uint64_t src_va, size_t count);
GO_API int         go_comm_allreduce_bf16(go_comm_t *comm, go_device_t *dev,
					uint64_t dst_va, uint64_t src_va, size_t count);
GO_API int         go_comm_allgather(go_comm_t *comm, go_device_t *dev,
				   uint64_t dst_va, uint64_t src_va, size_t bytes_per_rank);
/* All-to-All token dispatch for Expert Parallelism (EP=2/4/8): dst[src_rank] = src_of_src_rank[my_rank]. */
GO_API int         go_comm_alltoall(go_comm_t *comm, go_device_t *dev,
				  uint64_t dst_va, uint64_t src_va, size_t bytes_per_peer);
GO_API int         go_comm_broadcast(go_comm_t *comm, go_device_t *dev,
				   uint64_t va, size_t bytes, int root);
GO_API void        go_comm_destroy(go_comm_t *comm);

#ifdef __cplusplus
}
#endif

#endif /* GAUDI_OPEN_H */
