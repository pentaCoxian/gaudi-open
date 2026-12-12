/* SPDX-License-Identifier: MIT
 * q4_loader.h — Direct Multi-Threaded C++ Safetensors -> Gaudi2 HBM Loader + Zero-Copy mmap PLE Table.
 * Zero PyTorch, zero SynapseAI, zero habana_frameworks!
 */
#ifndef Q4_LOADER_H
#define Q4_LOADER_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "gd2.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_NUM_LAYERS     40
#define Q4_HIDDEN         2048
#define Q4_HC_COUNT       4
#define Q4_HC_LOWRANK     256
#define Q4_4H             8192
#define Q4_VOCAB          248320
#define Q4_NUM_EXPERTS    256
#define Q4_E_ALL          257 /* 0..255 routed + 256 shared */
#define Q4_MOE_INTER      512
#define Q4_TOPK           8
#define Q4_K1             9   /* 8 routed + 1 shared */
#define Q4_GDN_NK         16
#define Q4_GDN_NV         32
#define Q4_GDN_D          128
#define Q4_GDN_CONV_DIM   8192
#define Q4_GDN_VAL_DIM    4096
#define Q4_GDN_IN_DIM     12352
#define Q4_ATTN_NQ        16
#define Q4_ATTN_NKV       2
#define Q4_ATTN_HD        256
#define Q4_ATTN_IN_DIM    9216
#define Q4_PLE_LAYER      1   /* 0-based index (ple_layer_ids = [2]) */
#define Q4_PLE_SHARDS     128
#define Q4_EOS_TOKEN_ID   248044

struct q4_hc_weights {
	uint64_t norm_w1p; /* [8192] bf16 */
	uint64_t di;       /* [260, 8192] bf16 (or [256, 8192] for final mixer) */
	uint64_t up;       /* [8192, 256] bf16 */
};

struct q4_layer_weights {
	bool is_full_attn;
	int  type_idx;     /* 0..29 for GDN, 0..9 for Full Attn */
	struct q4_hc_weights hc_a;
	struct q4_hc_weights hc_m;

	/* GDN weights (valid if !is_full_attn) */
	uint64_t gdn_in_w8;     /* [12352, 2048] fp8 */
	uint64_t gdn_in_ws_eo;  /* [12416] f32 */
	uint64_t gdn_out_w8;    /* [2048, 4096] fp8 */
	uint64_t gdn_out_ws_eo; /* [2048] f32 */
	uint64_t gdn_conv_w_T;  /* [4, 8192] bf16 */
	uint64_t gdn_A_log_eo;  /* [32] f32 */
	uint64_t gdn_dt_bias_eo;/* [32] f32 */
	uint64_t gdn_norm_w;    /* [128] bf16 (raw weight, NOT 1+w) */

	/* Full Attention weights (valid if is_full_attn) */
	uint64_t attn_in_w8;     /* [9216, 2048] fp8 */
	uint64_t attn_in_ws_eo;  /* [9216] f32 */
	uint64_t attn_o_w8;      /* [2048, 4096] fp8 */
	uint64_t attn_o_ws_eo;   /* [2048] f32 */
	uint64_t attn_qn_w1p;    /* [256] bf16 */
	uint64_t attn_kn_w1p;    /* [256] bf16 */

	/* MoE weights (all 40 layers) */
	uint64_t moe_rsg;        /* [257, 2048] bf16 */
	uint64_t moe_w13_T;      /* [257, 2048, 1024] fp8 */
	uint64_t moe_s13;        /* [257, 1024] f32 (natural) */
	uint64_t moe_s13_eo;     /* [257, 1024] f32 (even/odd per 128, for prefill MME) */
	uint64_t moe_w2_T;       /* [257, 512, 2048] fp8 */
	uint64_t moe_s2;         /* [257, 2048] f32 (natural) */
	uint64_t moe_s2_eo;      /* [257, 2048] f32 (even/odd per 128, for prefill MME) */
};

struct q4_ple_weights {
	uint64_t lut_u32;   /* [256] u32 (low 16b = bf16) */
	uint64_t key_proj;  /* [8192, 2048] bf16 */
	uint64_t value_proj;/* [2048, 2048] bf16 */
	uint64_t nk_w1p;    /* [8192] bf16 */
	uint64_t nq_w1p;    /* [8192] bf16 */
	uint64_t nc_w1p;    /* [8192] bf16 */
	uint64_t conv_w_T;  /* [4, 8192] bf16 */
};

struct q4_ple_host {
	int64_t  eos_id;
	int64_t  multipliers[3];
	int64_t  vocab_sizes[16];
	int64_t  offsets[16];
	float    scale;
	int64_t  rows_per_shard;
	int      dim;           /* 128 */
	int      heads;         /* 16 */
	const uint8_t *shards[Q4_PLE_SHARDS];
	/* Keep mmap'd safetensors files alive */
	void   **mmaps;
	size_t  *mmap_sizes;
	int      n_mmaps;
};

struct q4_mtp_weights {
	bool     loaded;
	uint64_t pre_e_w1p;     /* [2048] bf16 (1 + weight) */
	uint64_t pre_h_w1p;     /* [8192] bf16 (1 + weight) */
	uint64_t fc_e;          /* [2048, 2048] bf16 */
	uint64_t fc_h;          /* [2048, 2048] bf16 */
	struct q4_layer_weights layer0; /* full-attn + 257-expert FP8 MoE */
	struct q4_hc_weights mixer;     /* mtp.hyper_connection_mixer */
	/* Shared target lm_head quantized per-row to Gaudi2 FP8 for 2x faster draft logits */
	uint64_t lm_head_w8;    /* [248320, 2048] fp8 */
	uint64_t lm_head_ws_eo; /* [248320] f32 (even/odd per 128) */
};

struct q4_weights {
	uint64_t embed_tokens;   /* [248320, 2048] bf16 */
	uint64_t lm_head;        /* [248320, 2048] bf16 */
	struct q4_hc_weights mixer;
	struct q4_ple_weights ple;
	struct q4_layer_weights layer[Q4_NUM_LAYERS];
	struct q4_mtp_weights mtp;
	struct q4_ple_host ple_host;
	uint64_t hbm_used_bytes;
};

/* Load all Qwen4-35B-A3B-FP8 weights directly from safetensors into HBM starting at hbm_base.
 * Uses 16 CPU threads + 64 MB pinned host staging buffer via PDMA_0_0. */
int q4_load_weights(struct gd2_dev *dev,
		    const char *model_dir,
		    uint64_t hbm_base,
		    uint64_t hbm_capacity,
		    void *pdma_cb_host, uint64_t pdma_cb_va,
		    void *dma_stage_host, uint64_t dma_stage_va, size_t dma_stage_sz,
		    struct q4_weights *out,
		    double *load_sec_out);

void q4_weights_destroy(struct q4_weights *w);

/* Host-side exact PLE n-gram hash + uint8 code gather:
 * tokens[T], prev[n_prev] (0..2 preceding tokens) -> out_u8[T * 2048]. */
void q4_ple_gather(const struct q4_ple_host *ple,
		   const int64_t *tokens, int T,
		   const int64_t *prev, int n_prev,
		   uint8_t *out_u8);

#ifdef __cplusplus
}
#endif

#endif /* Q4_LOADER_H */
