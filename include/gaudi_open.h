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
#define GO_VERSION_MINOR 1u
#define GO_VERSION_PATCH 0u
#define GO_ABI_VERSION   ((GO_VERSION_MAJOR << 16) | (GO_VERSION_MINOR << 8) | GO_VERSION_PATCH)

typedef struct go_device go_device_t;
typedef struct go_graph  go_graph_t;
typedef struct go_plan   go_plan_t;
typedef struct go_fence  go_fence_t;
typedef struct go_comm   go_comm_t;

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
 * Multi-Card Collective Primitives (TP Foundation over POSIX SHM + PDMA)
 * ============================================================================ */

GO_API go_comm_t *go_comm_create_shm(const char *group_name, int rank, int world_size, size_t max_bytes);
GO_API int        go_comm_allreduce_f32(go_comm_t *comm, go_device_t *dev,
					uint64_t dst_va, uint64_t src_va, size_t count);
GO_API int        go_comm_allgather(go_comm_t *comm, go_device_t *dev,
				    uint64_t dst_va, uint64_t src_va, size_t bytes_per_rank);
GO_API void       go_comm_destroy(go_comm_t *comm);

#ifdef __cplusplus
}
#endif

#endif /* GAUDI_OPEN_H */
