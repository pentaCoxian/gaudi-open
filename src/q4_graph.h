/* SPDX-License-Identifier: MIT
 * q4_graph.h — gaudi-ir Whole-Step AOT .gplan Compiler & 26-Queue Single-Submission Executor.
 *
 * Orchestrates all 4 DCORE MMEs (2 master/slave pairs, queues 16 & 92) + all 24 TPC cores
 * in ONE single HL_IOCTL_CS submission via HBM-resident Upper-CP CBs (CP_DMA, fence slot 4)
 * with CP-native SOB -> Monitor -> Fence synchronization and 48 MB on-chip SRAM intermediates.
 */
#ifndef Q4_GRAPH_H
#define Q4_GRAPH_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "gd2.h"
#include "gd2_mme.h"
#include "mme_gen.h"
#include "gd2_tpc_util.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_NUM_MME_PAIRS  2
#define Q4_NUM_TPCS       24
#define Q4_NUM_QUEUES     (Q4_NUM_MME_PAIRS + Q4_NUM_TPCS) /* 26 */
#define Q4_MON_RING_SIZE  1536u /* fits inside 2048 - 361 = 1687 available HW monitors */
#define Q4_MAX_SOBS       4096u /* fits inside 8192 - 437 = 7755 available HW SOBs */

/* Handle to a stage's completion signal (SOB index + expected signal count). */
struct q4_sig {
	uint32_t sob;
	uint32_t target;
};

/* Compiled AOT execution plan residing in HBM (zero rebuild per step!). */
struct q4_gplan {
	uint64_t hbm_base;           /* HBM VA of the 26 Upper-CP CBs */
	uint32_t cb_stride;          /* bytes reserved per queue in HBM */
	uint32_t cb_size[Q4_NUM_QUEUES]; /* actual bytes used per queue */
	bool     q_used[Q4_NUM_QUEUES];
	uint32_t n_sobs_used;
	uint32_t n_mons_armed;
	uint32_t n_mme_ops;
	uint32_t n_tpc_launches;
	/* Pre-built host Lower-CP kick CBs (16B CP_DMA each) */
	void    *kick_host;
	uint64_t kick_va;
	bool     owns_kick;
	struct hl_cs_chunk chunks[Q4_NUM_QUEUES];
	uint32_t n_chunks;
};

/* Builder state used during AOT compilation of one whole-step .gplan. */
struct q4_builder {
	struct gd2_dev *dev;
	uint32_t sob_base;
	uint32_t mon_base;
	uint32_t sob_cur;
	uint32_t mon_cur;
	uint32_t mons_since_mme;
	int      error_code;
	char     error_msg[256];

	/* Host staging buffers for building the 26 Upper-CP CBs before uploading to HBM */
	uint8_t       *stage_buf;
	uint32_t       cb_stride;
	struct gd2_cb  cb[Q4_NUM_QUEUES];
	bool           q_used[Q4_NUM_QUEUES];

	/* Per-MME-pair descriptor diff tracking */
	struct gd2_mme_desc prev_mme[Q4_NUM_MME_PAIRS];
	bool                has_prev_mme[Q4_NUM_MME_PAIRS];

	/* Per-TPC descriptor diff & icache tracking */
	struct gd2_tpc_desc prev_tpc[Q4_NUM_TPCS];
	bool                has_prev_tpc[Q4_NUM_TPCS];
	uint64_t            prev_k_va[Q4_NUM_TPCS];

	uint32_t n_mme_ops;
	uint32_t n_tpc_launches;
};

/* Initialize a builder (allocates host staging buffers: 26 * cb_stride). */
int q4_builder_init(struct q4_builder *b, struct gd2_dev *dev, uint32_t cb_stride);
void q4_builder_destroy(struct q4_builder *b);

/* Reset builder for compiling a new plan (reuses host staging buffer). */
void q4_builder_reset(struct q4_builder *b);

/* Emit an MME GEMM across 1 or 2 pairs (all 4 DCOREs), waiting on up to 2 upstream signals.
 * Returns the completion signal for downstream consumers. */
struct q4_sig q4_emit_mme(struct q4_builder *b,
			  const struct mme_gemm_cfg *cfg_in,
			  const struct q4_sig *deps, int n_deps);

/* Emit a batch of independent MME GEMMs load-balanced across BOTH MME pairs (all 4 DCOREs)
 * with zero inter-GEMM barriers — used for Zero-Copy Exact-M Grouped MoE in Prefill! */
struct q4_sig q4_emit_mme_grouped(struct q4_builder *b,
				  const struct mme_gemm_cfg *cfgs, int n_cfgs,
				  const struct q4_sig *deps, int n_deps);

/* Emit a TPC kernel across up to max_cores TPCs, splitting index dim `split_dim` (0 or 1),
 * waiting on up to 2 upstream signals. Returns completion signal. */
struct q4_sig q4_emit_tpc(struct q4_builder *b,
			  uint64_t kernel_va,
			  const struct gd2_tpc_desc *base_desc,
			  uint32_t g0, uint32_t g1, int split_dim, int max_cores,
			  const struct q4_sig *deps, int n_deps);

/* Emit a TPC kernel across a specific core range [core_start, core_start + n_cores),
 * allowing parallel independent TPC ops (e.g. k_moe_route + k_fp8_rows) to overlap! */
struct q4_sig q4_emit_tpc_range(struct q4_builder *b,
				uint64_t kernel_va,
				const struct gd2_tpc_desc *base_desc,
				uint32_t g0, uint32_t g1, int split_dim,
				int core_start, int max_cores,
				const struct q4_sig *deps, int n_deps);

/* Finalize the plan: append final barrier + self-clearing SOB reset on TPC 0,
 * upload all active CBs to HBM at `hbm_base` in ONE batched PDMA submission,
 * and prepare Lower-CP kick chunks (reusing ext_kick_host/va if non-NULL). */
int q4_builder_finalize_ex(struct q4_builder *b,
			   const struct q4_sig *final_deps, int n_final_deps,
			   uint64_t hbm_base,
			   void *pdma_cb_host, uint64_t pdma_cb_va,
			   void *stage_dma_host, uint64_t stage_dma_va, size_t stage_dma_sz,
			   void *ext_kick_host, uint64_t ext_kick_va,
			   struct q4_gplan *out);

int q4_builder_finalize(struct q4_builder *b,
			const struct q4_sig *final_deps, int n_final_deps,
			uint64_t hbm_base,
			void *pdma_cb_host, uint64_t pdma_cb_va,
			void *stage_dma_host, uint64_t stage_dma_va, size_t stage_dma_sz,
			struct q4_gplan *out);

void q4_gplan_destroy(struct gd2_dev *dev, struct q4_gplan *p);

/* Clear SOB range [sob_base, sob_base + count) once at startup. */
int q4_clear_sobs_now(struct gd2_dev *dev, void *cb_host, uint64_t cb_va,
		      uint32_t sob_base, uint32_t count);

/* Execute a compiled .gplan in ONE single HL_IOCTL_CS submission! */
int q4_gplan_exec(struct gd2_dev *dev, const struct q4_gplan *p,
		  uint32_t timeout_s, double *us_out);

/* Kernel-native asynchronous submission + poll/wait (zero extra threads). */
int q4_gplan_submit_async(struct gd2_dev *dev, const struct q4_gplan *p,
			  uint32_t timeout_s, uint64_t *cs_seq_out, double *t0_out);
int q4_gplan_poll_async(struct gd2_dev *dev, uint64_t cs_seq);
int q4_gplan_wait_async(struct gd2_dev *dev, uint64_t cs_seq,
			uint32_t timeout_s, double t0, double *us_out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_GRAPH_H */
