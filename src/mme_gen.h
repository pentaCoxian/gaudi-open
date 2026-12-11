/* SPDX-License-Identifier: MIT
 *
 * mme_gen.h — Clean-room Gaudi2 MME descriptor compiler (libgaudi-mme).
 *
 * Targets all 4 DCORE MME engines (Pair 0: DCORE0+1 via queue 16; Pair 1:
 * DCORE2+3 via queue 92) with zero SynapseAI or ARC firmware dependencies.
 */
#ifndef MME_GEN_H
#define MME_GEN_H

#include <stdbool.h>
#include <stdint.h>
#include "gd2.h"
#include "gd2_mme.h"

#ifdef __cplusplus
extern "C" {
#endif

enum mme_dtype {
	MME_DT_FP16    = 0x8,
	MME_DT_BF16    = 0x9,
	MME_DT_FP32    = 0xA,
	MME_DT_FP8_143 = 0xC,
	MME_DT_FP8_152 = 0xD,
};

enum mme_geom {
	MME_GEOM_AUTO = 0,
	MME_GEOM_2X2  = 1, /* 256 x 256 output tile per MME pair */
	MME_GEOM_1X4  = 2, /* 128 x 512 wide output tile per MME pair */
};

struct mme_gemm_cfg {
	uint32_t M;            /* rows of C */
	uint32_t N;            /* cols of C */
	uint32_t K;            /* reduction dim */
	uint32_t batch;        /* 0 or 1 for 2D GEMM; >=2 for batched GEMM */
	enum mme_dtype dt_in;
	enum mme_dtype dt_out;
	bool trans_a;          /* false: A is [M,K] row-major; true: A is [K,M] */
	bool trans_b;          /* false: B is [K,N] row-major; true: B is [N,K] */
	int bias_a;            /* -1 = dtype default (BF16/FP32:0, FP16/FP8_152:15, FP8_143:7) */
	int bias_b;
	int bias_out;
	uint64_t base_a;       /* device VA (HBM or 48 MB SRAM) */
	uint64_t base_b;
	uint64_t base_c;
	uint64_t base_c_split; /* optional: Pair 1 partial output for split_k=2 */
	enum mme_geom geom;
	int split_k;           /* 1 = no split-K; 2 = split K across Pair 0 & Pair 1 */
	int force_pairs;       /* 0 = auto (1 or 2 pairs), 1 = Pair 0 only, 2 = both pairs */
	uint32_t sob_pair0;    /* completion SOB index for Pair 0 */
	uint32_t sob_pair1;    /* completion SOB index for Pair 1 */
};

#define MME_MAX_DESCS_PER_PAIR 512

struct mme_pair_prog {
	int dcore;             /* 0 (DCORE0+1, q=16) or 2 (DCORE2+3, q=92) */
	uint32_t queue_id;
	int n_descs;
	struct gd2_mme_desc descs[MME_MAX_DESCS_PER_PAIR];
};

struct mme_plan {
	int n_pairs;           /* 1 or 2 */
	struct mme_pair_prog pair[2];
	enum mme_geom chosen_geom;
	int actual_split_k;
	uint32_t k_split_point; /* K0 for split_k=2 */
};

static inline uint32_t mme_dtype_bytes(enum mme_dtype dt)
{
	switch (dt) {
	case MME_DT_FP8_143:
	case MME_DT_FP8_152: return 1;
	case MME_DT_FP16:
	case MME_DT_BF16:    return 2;
	case MME_DT_FP32:    return 4;
	}
	return 2;
}

static inline uint32_t mme_default_bias(enum mme_dtype dt)
{
	switch (dt) {
	case MME_DT_FP8_143: return 7;
	case MME_DT_FP8_152:
	case MME_DT_FP16:    return 15;
	case MME_DT_BF16:
	case MME_DT_FP32:    return 0;
	}
	return 0;
}

/* Exact number of SOB increment signals emitted by a pair program. */
static inline uint32_t mme_pair_signal_count(const struct mme_pair_prog *prog)
{
	uint32_t n = 0;
	for (int i = 0; i < prog->n_descs; i++)
		if (prog->descs[i].sync_obj_dw0 & 0x40u)
			n++;
	return n;
}

/* Plan a GEMM / BGEMM into 1 or 2 MME pair programs. Returns 0 on success, <0 on error. */
int mme_plan_gemm(const struct mme_gemm_cfg *cfg, struct mme_plan *plan);

/* Emit a pair program into a QMAN command buffer with partial-descriptor diff compression.
 * If zero_sob is true, zeros the completion SOB before launching the first descriptor.
 * Returns total bytes emitted, or 0 on error. */
uint32_t mme_emit_pair_cb(struct gd2_cb *cb, const struct mme_pair_prog *prog,
			  uint32_t sob_idx, bool zero_sob);

/* Pipelined variant for grouped MoE / back-to-back GEMMs on the same MME pair:
 * diffs against *prev_desc (if has_prev), updates *prev_desc, and only sets eb=true + trailing NOP
 * when is_last is true so the MME descriptor FIFO stays 100% saturated with zero drain bubbles! */
uint32_t mme_emit_pair_cb_chained(struct gd2_cb *cb, const struct mme_pair_prog *prog,
				  struct gd2_mme_desc *prev_desc, bool *has_prev,
				  bool is_last);

#ifdef __cplusplus
}
#endif

#endif /* MME_GEN_H */
