/* SPDX-License-Identifier: Apache-2.0
 * go_vllm_fast.c — High-speed C graph emitter & persistent .gplan compiler for vllm-gaudi-open v0.2.
 *
 * Features:
 *   - MME-Tiled 48 MiB SRAM Prefill FlashAttention-2 (go_emit_flash_attn_prefill_mme) for q_len >= 64
 *     (~75x faster long-context prefill vs pure-TPC!) + Batched Paged Causal FlashAttention for decode.
 *   - Persistent HBM .gplan compilation for decode AND MTP k-token verification buckets (T == n_logits).
 *   - Multi-Card Tensor Parallelism (TP=2/4/8) via go_comm_allreduce_f32 after O_proj & Down_proj.
 *   - Device-Side Fused Sparse MoE (go_moe_topk_softmax + go_moe_routed_gemv_bf16 + go_moe_combine_f32)
 *     with ZERO host round-trip and full persistent .gplan compilation!
 *   - BF16 4-DCORE MME and Dynamic W8A8 FP8_143 4-DCORE MME.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "gaudi_open.h"

struct go_vllm_layer {
	uint64_t in_norm_va;
	uint64_t post_norm_va;
	uint64_t qkv_w_va;
	uint64_t qkv_w_sc_va;
	uint64_t qkv_b_va;
	uint64_t q_norm_va;
	uint64_t k_norm_va;
	uint64_t o_w_va;
	uint64_t o_w_sc_va;
	uint64_t gu_w_va;
	uint64_t gu_w_sc_va;
	uint64_t down_w_va;
	uint64_t down_w_sc_va;
	uint64_t k_pool_va;
	uint64_t v_pool_va;
	/* v0.2/v0.3/v0.4 Device-Side Sparse MoE fields (BF16 / FP8_ROW / FP8_BLK128 / W4A8) */
	int32_t  is_moe_layer;
	int32_t  moe_quant_mode;     /* 0=BF16, 1=FP8_ROW, 2=FP8_BLK128 (weight_scale_inv), 3=W4A8 */
	uint64_t router_w_va;        /* BF16 [H, E] */
	uint64_t experts_gu_3d_va;   /* BF16 / FP8 / packed-W4 [*, 2*I_moe, E_local] contiguous */
	uint64_t experts_down_3d_va; /* BF16 / FP8 / packed-W4 [*, H, E_local] contiguous */
	uint64_t experts_gu_sc_va;   /* FP32 scales: [2*I_moe, E] / [nb_k, nb_n, E] / [nb_k, 2*I_moe, E] */
	uint64_t experts_down_sc_va; /* FP32 scales: [H, E] / [nb_k, nb_n, E] / [nb_k, H, E] */
};

struct go_vllm_kernels {
	uint64_t cast_f32_bf16;
	uint64_t cast_f32_fp8_143;
	uint64_t cpy_4d;
	uint64_t binop_f32;
	uint64_t unary_f32;
	uint64_t rms_norm_f32;
	uint64_t rope_f32;
	uint64_t get_rows;
	uint64_t paged_kv_scatter;
	uint64_t flash_attn_f32;
	uint64_t moe_topk_softmax;
	uint64_t moe_routed_gemv_bf16;
	uint64_t moe_routed_gemv_fp8;
	uint64_t moe_routed_gemv_fp8_blk;
	uint64_t moe_routed_gemv_w4a8;
	uint64_t moe_combine_f32;
};

struct go_vllm_req_span {
	int32_t tok_off;
	int32_t q_len;
	int32_t start_pos;
	int32_t req_idx;
};

struct go_vllm_state {
	int32_t num_layers;
	int32_t hidden_size;
	int32_t intermediate_size;   /* local per-TP-rank intermediate_size */
	int32_t num_q_heads;         /* local per-TP-rank num_q_heads */
	int32_t num_kv_heads;        /* local per-TP-rank num_kv_heads */
	int32_t head_dim;
	int32_t vocab_size;
	int32_t block_size;
	int32_t block_shift;
	int32_t num_blocks;
	int32_t max_blocks_per_seq;
	int32_t max_num_seqs;
	int32_t use_fp8;
	int32_t use_mme_fa2;         /* 1 = use MME-tiled SRAM FA2 for prefill spans with q_len >= 64 */
	int32_t num_experts;
	int32_t top_k;
	int32_t moe_inter;           /* local per-TP-rank moe_intermediate_size */
	int32_t norm_topk_prob;
	float   rms_norm_eps;
	float   rope_theta;

	uint64_t embed_va;
	uint64_t lm_head_va;
	uint64_t final_norm_va;
	uint64_t tok_ids_va;
	uint64_t pos_va;
	uint64_t last_idx_va;
	uint64_t slot_mapping_va;
	uint64_t attn_meta_va;
	uint64_t block_tables_va;

	uint64_t h_va;
	uint64_t h_norm_va;
	uint64_t h_act_va;
	uint64_t act_sc_va;
	uint64_t qkv_va;
	uint64_t q_va;
	uint64_t k_va;
	uint64_t v_va;
	uint64_t attn_out_va;
	uint64_t o_out_va;
	uint64_t gu_va;
	uint64_t mlp_mid_va;
	uint64_t last_h_va;
	uint64_t logits_va;

	/* v0.2 Device-Side Sparse MoE workspaces */
	uint64_t router_logits_va;   /* FP32  [E, T] */
	uint64_t topk_ids_va;        /* INT32 [K, T] */
	uint64_t topk_weights_va;    /* FP32  [K, T] */
	uint64_t moe_gu_va;          /* FP32  [2*I_moe, K, T] */
	uint64_t moe_mid_va;         /* FP32  [I_moe, K, T] */
	uint64_t moe_mid_bf16_va;    /* BF16  [I_moe, K, T] */
	uint64_t moe_down_va;        /* FP32  [H, K, T] */

	/* v0.3 Checkpoint-Native MTP pre-norm hidden capture */
	uint64_t last_raw_h_va;      /* FP32  [H, max_logit_rows] (0 => disabled) */

	/* v0.4 Multi-Card Expert Parallelism (EP=2/4/8) via go_comm_alltoall */
	int32_t  ep_rank;
	int32_t  ep_size;
	uint64_t ep_send_va;
	uint64_t ep_recv_va;

	/* v0.5 FP8_143 KV Cache (kv_cache_dt: 0=BF16 [2B/elem], 4=FP8_143 [1B/elem, 128K+ ctx!]) */
	int32_t  kv_cache_dt;
	float    kv_k_scale;         /* 0 -> 1.0f */
	float    kv_v_scale;         /* 0 -> 1.0f */
};

struct go_vllm_mtp {
	uint64_t enorm_va;        /* FP32 [H] (0 => skip RMSNorm on embed) */
	uint64_t hnorm_va;        /* FP32 [H] (0 => skip RMSNorm on hidden) */
	uint64_t eh_proj_va;      /* BF16 [2*H, H] (cat([embed_proj, hidden_proj], dim=1)) */
	uint64_t head_norm_va;    /* FP32 [H] */
	uint64_t lm_head_va;      /* BF16 [H, V] */
	uint64_t mtp_tok_va;      /* INT32 [1] */
	uint64_t mtp_emb_va;      /* FP32 [H] */
	uint64_t mtp_concat_va;   /* FP32 [2*H] */
	uint64_t mtp_h_va;        /* FP32 [H] (in/out rolling pre-norm hidden state) */
	struct go_vllm_layer layer;
};

static inline uint32_t f32_bits(float v)
{
	uint32_t u;
	memcpy(&u, &v, sizeof(u));
	return u;
}

static inline struct go_tensor_desc mk_td(uint64_t va, enum go_dtype dt,
					  uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
					  uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3)
{
	struct go_tensor_desc td;
	memset(&td, 0, sizeof(td));
	td.va = va;
	td.dt = dt;
	td.dims[0] = d0; td.dims[1] = d1; td.dims[2] = d2; td.dims[3] = d3; td.dims[4] = 1;
	td.strides[0] = s0; td.strides[1] = s1; td.strides[2] = s2; td.strides[3] = s3;
	return td;
}

static inline go_sig_t emit_tpc1(go_graph_t *g, uint64_t kva, const struct go_tpc_op *op, go_sig_t dep)
{
	return go_emit_tpc(g, kva, op, dep.target ? &dep : NULL, dep.target ? 1 : 0);
}

static inline go_sig_t emit_binop(go_graph_t *g, const struct go_vllm_kernels *k,
				  uint64_t a, uint64_t b, uint64_t out,
				  uint32_t d0, uint32_t d1, uint32_t b0, uint32_t b1,
				  uint32_t code, go_sig_t dep)
{
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = mk_td(a,   GO_DT_FP32, d0, d1, 1, 1, 0, 0, 0, 0);
	op.tensors[1] = mk_td(b,   GO_DT_FP32, b0, b1, 1, 1, 0, 0, 0, 0);
	op.tensors[2] = mk_td(out, GO_DT_FP32, d0, d1, 1, 1, 0, 0, 0, 0);
	op.n_tensors = 3;
	op.srf[0] = d0; op.srf[1] = d1; op.srf[2] = 1; op.srf[3] = 1;
	op.srf[4] = b0; op.srf[5] = b1; op.srf[6] = 1; op.srf[7] = 1;
	op.srf[8] = code;
	op.grid[0] = d1;
	op.grid[1] = 1;
	return emit_tpc1(g, k->binop_f32, &op, dep);
}

static inline go_sig_t emit_cast_bf16(go_graph_t *g, const struct go_vllm_kernels *k,
				      uint64_t src, uint64_t dst, uint32_t ne0, uint32_t rows, go_sig_t dep)
{
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = mk_td(src, GO_DT_FP32, ne0, rows, 1, 1, 0, 0, 0, 0);
	op.tensors[1] = mk_td(dst, GO_DT_BF16, ne0, rows, 1, 1, 0, 0, 0, 0);
	op.n_tensors = 2;
	op.srf[0] = ne0;
	op.grid[0] = rows;
	op.grid[1] = 1;
	return emit_tpc1(g, k->cast_f32_bf16, &op, dep);
}

static inline go_sig_t emit_linear(go_graph_t *g, const struct go_vllm_kernels *k,
				   const struct go_vllm_state *st,
				   uint64_t x_f32, uint64_t w_va, uint64_t w_sc_va, uint64_t out_f32,
				   uint32_t M, uint32_t N, uint32_t K, go_sig_t dep)
{
	if (st->use_fp8 && w_sc_va != 0) {
		struct go_tpc_op q;
		memset(&q, 0, sizeof(q));
		q.tensors[0] = mk_td(x_f32,         GO_DT_FP32,  K, M, 1, 1, 0, 0, 0, 0);
		q.tensors[1] = mk_td(st->h_act_va,  GO_DT_UINT8, K, M, 1, 1, 0, 0, 0, 0);
		q.tensors[2] = mk_td(st->act_sc_va, GO_DT_FP32,  1, M, 1, 1, 0, 0, 0, 0);
		q.n_tensors = 3;
		q.srf[0] = K;
		q.grid[0] = M;
		q.grid[1] = 1;
		go_sig_t s = emit_tpc1(g, k->cast_f32_fp8_143, &q, dep);

		struct go_gemm_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = 1;
		cfg.dt_in = GO_DT_FP8_143; cfg.dt_out = GO_DT_FP32;
		cfg.trans_a = false; cfg.trans_b = true;
		cfg.base_a = st->h_act_va; cfg.base_b = w_va; cfg.base_c = out_f32;
		cfg.split_k = 1;
		s = go_emit_mme(g, &cfg, &s, 1);

		s = emit_binop(g, k, out_f32, w_sc_va,       out_f32, N, M, N, 1, 2u, s);
		s = emit_binop(g, k, out_f32, st->act_sc_va, out_f32, N, M, 1, M, 2u, s);
		return s;
	}

	go_sig_t s = emit_cast_bf16(g, k, x_f32, st->h_act_va, K, M, dep);
	struct go_gemm_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = 1;
	cfg.dt_in = GO_DT_BF16; cfg.dt_out = GO_DT_FP32;
	cfg.trans_a = false; cfg.trans_b = true;
	cfg.base_a = st->h_act_va; cfg.base_b = w_va; cfg.base_c = out_f32;
	cfg.split_k = 1;
	return go_emit_mme(g, &cfg, &s, 1);
}

static inline go_sig_t emit_rms_mul(go_graph_t *g, const struct go_vllm_kernels *k,
				    uint64_t x, uint64_t w, uint64_t out,
				    uint32_t ne0, uint32_t rows, float eps, go_sig_t dep)
{
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = mk_td(x,   GO_DT_FP32, ne0, rows, 1, 1, 0, 0, 0, 0);
	op.tensors[1] = mk_td(out, GO_DT_FP32, ne0, rows, 1, 1, 0, 0, 0, 0);
	op.n_tensors = 2;
	op.srf[0] = ne0;
	op.srf[1] = f32_bits(eps);
	op.srf[2] = 0;
	op.grid[0] = rows;
	op.grid[1] = 1;
	go_sig_t s = emit_tpc1(g, k->rms_norm_f32, &op, dep);
	return emit_binop(g, k, out, w, out, ne0, rows, ne0, 1, 2u, s);
}

static inline go_sig_t emit_get_rows(go_graph_t *g, const struct go_vllm_kernels *k,
				     uint64_t src, uint64_t ids, uint64_t dst,
				     uint32_t ne0, uint32_t n_src_rows, uint32_t n_ids,
				     uint32_t src_type, go_sig_t dep)
{
	enum go_dtype dt = (src_type == 0) ? GO_DT_FP32 : GO_DT_BF16;
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = mk_td(src, dt,          ne0, n_src_rows, 1, 1, 0, 0, 0, 0);
	op.tensors[1] = mk_td(ids, GO_DT_INT32, n_ids, 1, 1, 1, 0, 0, 0, 0);
	op.tensors[2] = mk_td(dst, GO_DT_FP32,  ne0, n_ids, 1, 1, 0, 0, 0, 0);
	op.n_tensors = 3;
	op.srf[0] = ne0; op.srf[1] = n_ids; op.srf[2] = 1; op.srf[3] = 1; op.srf[4] = 1;
	op.srf[5] = src_type;
	op.srf[6] = ne0 * (src_type == 0 ? 4u : 2u);
	op.srf[7] = n_src_rows;
	op.grid[0] = n_ids;
	op.grid[1] = 1;
	return emit_tpc1(g, k->get_rows, &op, dep);
}

static inline go_sig_t emit_rope(go_graph_t *g, const struct go_vllm_kernels *k,
				 uint64_t x, uint64_t pos, uint32_t hd, uint32_t nh, uint32_t T,
				 float rope_theta, go_sig_t dep)
{
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = mk_td(x,   GO_DT_FP32,  hd, nh, T, 1, 0, 0, 0, 0);
	op.tensors[1] = mk_td(pos, GO_DT_INT32, T,  1,  1, 1, 0, 0, 0, 0);
	op.tensors[2] = op.tensors[1];
	op.tensors[3] = op.tensors[0];
	op.n_tensors = 4;
	op.srf[0] = hd; op.srf[1] = nh; op.srf[2] = T; op.srf[3] = 1; op.srf[4] = hd;
	op.srf[5] = 2; /* NEOX */
	op.srf[6] = f32_bits(rope_theta);
	op.srf[7] = f32_bits(1.0f);
	op.srf[8] = f32_bits(0.0f);
	op.srf[9] = f32_bits(1.0f);
	op.srf[10] = f32_bits(0.0f);
	op.srf[11] = f32_bits(0.0f);
	op.srf[12] = 0;
	op.grid[0] = nh * T;
	op.grid[1] = 1;
	return emit_tpc1(g, k->rope_f32, &op, dep);
}

static inline go_sig_t emit_cpy4d(go_graph_t *g, const struct go_vllm_kernels *k,
				  struct go_tensor_desc src, struct go_tensor_desc dst,
				  uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, go_sig_t dep)
{
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = src;
	op.tensors[1] = dst;
	op.n_tensors = 2;
	op.srf[0] = d0; op.srf[1] = d1; op.srf[2] = d2; op.srf[3] = d3;
	op.srf[4] = 0; op.srf[5] = 0; op.srf[6] = 1;
	op.srf[7] = 1;
	op.grid[0] = d1 * d2 * d3;
	op.grid[1] = 1;
	return emit_tpc1(g, k->cpy_4d, &op, dep);
}

static go_sig_t emit_layer_attn(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *lw,
	const struct go_vllm_req_span *spans,
	int32_t B,
	int32_t T,
	go_sig_t sig,
	double *flush_us_accum)
{
	const uint32_t H = (uint32_t)st->hidden_size;
	const uint32_t n_q = (uint32_t)st->num_q_heads;
	const uint32_t n_kv = (uint32_t)st->num_kv_heads;
	const uint32_t hd = (uint32_t)st->head_dim;
	const uint32_t q_dim = n_q * hd;
	const uint32_t kv_dim = n_kv * hd;
	const uint32_t n_qkv = q_dim + 2u * kv_dim;
	const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);

	sig = emit_rms_mul(g, k, st->h_va, lw->in_norm_va, st->h_norm_va, H, (uint32_t)T, st->rms_norm_eps, sig);
	sig = emit_linear(g, k, st, st->h_norm_va, lw->qkv_w_va, lw->qkv_w_sc_va, st->qkv_va, (uint32_t)T, n_qkv, H, sig);
	if (lw->qkv_b_va) {
		sig = emit_binop(g, k, st->qkv_va, lw->qkv_b_va, st->qkv_va, n_qkv, (uint32_t)T, n_qkv, 1u, 0u, sig);
	}

	sig = emit_cpy4d(g, k,
			 mk_td(st->qkv_va, GO_DT_FP32, hd, n_q, (uint32_t)T, 1, 1, hd, n_qkv, (uint64_t)n_qkv * T),
			 mk_td(st->q_va,   GO_DT_FP32, hd, n_q, (uint32_t)T, 1, 0, 0, 0, 0),
			 hd, n_q, (uint32_t)T, 1, sig);
	sig = emit_cpy4d(g, k,
			 mk_td(st->qkv_va + (uint64_t)q_dim * 4ull, GO_DT_FP32, hd, n_kv, (uint32_t)T, 1, 1, hd, n_qkv, (uint64_t)n_qkv * T),
			 mk_td(st->k_va, GO_DT_FP32, hd, n_kv, (uint32_t)T, 1, 0, 0, 0, 0),
			 hd, n_kv, (uint32_t)T, 1, sig);
	sig = emit_cpy4d(g, k,
			 mk_td(st->qkv_va + (uint64_t)(q_dim + kv_dim) * 4ull, GO_DT_FP32, hd, n_kv, (uint32_t)T, 1, 1, hd, n_qkv, (uint64_t)n_qkv * T),
			 mk_td(st->v_va, GO_DT_FP32, hd, n_kv, (uint32_t)T, 1, 0, 0, 0, 0),
			 hd, n_kv, (uint32_t)T, 1, sig);

	if (lw->q_norm_va) {
		sig = emit_rms_mul(g, k, st->q_va, lw->q_norm_va, st->q_va, hd, n_q * (uint32_t)T, st->rms_norm_eps, sig);
	}
	if (lw->k_norm_va) {
		sig = emit_rms_mul(g, k, st->k_va, lw->k_norm_va, st->k_va, hd, n_kv * (uint32_t)T, st->rms_norm_eps, sig);
	}

	sig = emit_rope(g, k, st->q_va, st->pos_va, hd, n_q,  (uint32_t)T, st->rope_theta, sig);
	sig = emit_rope(g, k, st->k_va, st->pos_va, hd, n_kv, (uint32_t)T, st->rope_theta, sig);

	/* Batched Paged KV Scatter (BF16 or FP8_143 1B/elem) */
	const int is_fp8_kv = (st->kv_cache_dt == 4);
	const enum go_dtype kv_pool_dt = is_fp8_kv ? GO_DT_UINT8 : GO_DT_BF16;
	const float k_sc = (is_fp8_kv && st->kv_k_scale > 0.0f) ? st->kv_k_scale : 1.0f;
	const float v_sc = (is_fp8_kv && st->kv_v_scale > 0.0f) ? st->kv_v_scale : 1.0f;

	struct go_tpc_op sc;
	memset(&sc, 0, sizeof(sc));
	sc.tensors[0] = mk_td(st->k_va,            GO_DT_FP32,  hd, n_kv, (uint32_t)T, 1, 0, 0, 0, 0);
	sc.tensors[1] = mk_td(st->v_va,            GO_DT_FP32,  hd, n_kv, (uint32_t)T, 1, 0, 0, 0, 0);
	sc.tensors[2] = mk_td(st->slot_mapping_va, GO_DT_INT32, (uint32_t)T, 1, 1, 1, 0, 0, 0, 0);
	sc.tensors[3] = mk_td(lw->k_pool_va,       kv_pool_dt,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
	sc.tensors[4] = mk_td(lw->v_pool_va,       kv_pool_dt,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
	sc.n_tensors = 5;
	sc.srf[0] = hd; sc.srf[1] = n_kv; sc.srf[2] = (uint32_t)T;
	sc.srf[3] = (uint32_t)st->block_size; sc.srf[4] = (uint32_t)st->block_shift;
	if (is_fp8_kv) {
		sc.srf[5] = 4u;
		sc.srf[6] = f32_bits(1.0f / k_sc);
		sc.srf[7] = f32_bits(1.0f / v_sc);
	}
	sc.grid[0] = n_kv * (uint32_t)T;
	sc.grid[1] = 1;
	sig = emit_tpc1(g, k->paged_kv_scatter, &sc, sig);

	/* Choose MME-Tiled 48 MiB SRAM FlashAttention-2 for long prefill spans (q_len >= 64) */
	int use_mme_all = 0;
	if (dev && st->use_mme_fa2 && spans && B > 0) {
		int all_long = 1;
		for (int32_t i = 0; i < B; ++i) {
			if (spans[i].q_len < 64) { all_long = 0; break; }
		}
		use_mme_all = all_long;
	}

	if (use_mme_all) {
		for (int32_t i = 0; i < B; ++i) {
			const struct go_vllm_req_span *sp = &spans[i];
			uint64_t tok_byte_off = (uint64_t)sp->tok_off * (uint64_t)q_dim * 4ull;
			struct go_fa2_prefill_cfg fc;
			memset(&fc, 0, sizeof(fc));
			fc.q_len              = (uint32_t)sp->q_len;
			fc.kv_len             = (uint32_t)(sp->start_pos + sp->q_len);
			fc.start_pos          = (uint32_t)sp->start_pos;
			fc.n_q_heads          = n_q;
			fc.n_kv_heads         = n_kv;
			fc.head_dim           = hd;
			fc.scale              = inv_sqrt_hd;
			fc.causal             = true;
			fc.is_paged           = true;
			fc.block_size         = (uint32_t)st->block_size;
			fc.block_shift        = (uint32_t)st->block_shift;
			fc.num_blocks         = (uint32_t)st->num_blocks;
			fc.max_blocks_per_seq = (uint32_t)st->max_blocks_per_seq;
			fc.req_idx            = (uint32_t)sp->req_idx;
			fc.q_va               = st->q_va + tok_byte_off;
			fc.k_va               = lw->k_pool_va;
			fc.v_va               = lw->v_pool_va;
			fc.block_table_va     = st->block_tables_va;
			fc.o_va               = st->attn_out_va + tok_byte_off;
			if (is_fp8_kv) {
				fc.kv_dt   = 4;
				fc.k_scale = k_sc;
				fc.v_scale = v_sc;
			}
			sig = go_emit_flash_attn_prefill_mme(dev, g, &fc, &sig, 1, flush_us_accum);
		}
	} else {
		struct go_tpc_op fa;
		memset(&fa, 0, sizeof(fa));
		fa.tensors[0] = mk_td(st->q_va,            GO_DT_FP32,  hd, n_q, (uint32_t)T, 1, 0, 0, 0, 0);
		fa.tensors[1] = mk_td(lw->k_pool_va,       kv_pool_dt,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
		fa.tensors[2] = mk_td(lw->v_pool_va,       kv_pool_dt,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
		fa.tensors[3] = mk_td(st->attn_meta_va,    GO_DT_INT32, (uint32_t)T, 2, 1, 1, 0, 0, 0, 0);
		fa.tensors[4] = mk_td(st->block_tables_va, GO_DT_INT32, (uint32_t)st->max_blocks_per_seq, (uint32_t)st->max_num_seqs, 1, 1, 0, 0, 0, 0);
		fa.tensors[5] = mk_td(st->attn_out_va,     GO_DT_FP32,  hd, n_q, (uint32_t)T, 1, 0, 0, 0, 0);
		fa.n_tensors = 6;
		fa.srf[0] = hd; fa.srf[1] = (uint32_t)T; fa.srf[2] = (uint32_t)st->block_size;
		fa.srf[3] = n_q; fa.srf[4] = n_kv; fa.srf[5] = (uint32_t)st->block_shift;
		fa.srf[6] = 1u; /* mode 1: paged causal */
		fa.srf[7] = is_fp8_kv ? 4u : 1u; /* FP8_143 or BF16 KV pool */
		fa.srf[11] = f32_bits(inv_sqrt_hd);
		if (is_fp8_kv) {
			fa.srf[17] = f32_bits(k_sc);
			fa.srf[18] = f32_bits(v_sc);
		}
		fa.grid[0] = n_q * (uint32_t)T;
		fa.grid[1] = 1;
		sig = emit_tpc1(g, k->flash_attn_f32, &fa, sig);
	}

	/* O projection (leaves output in st->o_out_va for optional TP AllReduce before residual add) */
	sig = emit_linear(g, k, st, st->attn_out_va, lw->o_w_va, lw->o_w_sc_va, st->o_out_va, (uint32_t)T, H, q_dim, sig);
	return sig;
}

/* Execute local experts [0..E_local) given h_norm_va, topk_ids_va, topk_weights_va -> weighted combine into cmb_dst */
static go_sig_t emit_moe_experts_only(
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *lw,
	int32_t T,
	uint64_t cmb_dst,
	go_sig_t sig)
{
	const uint32_t H       = (uint32_t)st->hidden_size;
	const uint32_t E       = (uint32_t)st->num_experts;
	const uint32_t E_local = (st->ep_size > 1) ? (E / (uint32_t)st->ep_size) : E;
	const uint32_t K_top   = (uint32_t)st->top_k;
	const uint32_t I_moe   = (uint32_t)st->moe_inter;
	const uint32_t TK      = (uint32_t)T * K_top;

	int mq = lw->moe_quant_mode;
	if (mq == 0 && lw->experts_gu_sc_va != 0 && lw->experts_down_sc_va != 0 && k->moe_routed_gemv_fp8 != 0)
		mq = 1;

	if (mq == 2 && k->moe_routed_gemv_fp8_blk != 0) {
		const uint32_t nb_k = (H + 127u) >> 7;
		const uint32_t nb_n = (2u * I_moe + 127u) >> 7;
		struct go_tpc_op gu_op;
		memset(&gu_op, 0, sizeof(gu_op));
		gu_op.tensors[0] = mk_td(st->h_norm_va,         GO_DT_FP32,  H,          (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[1] = mk_td(lw->experts_gu_3d_va,  GO_DT_UINT8, H, 2u * I_moe, E_local, 1, 0, 0, 0, 0);
		gu_op.tensors[2] = mk_td(lw->experts_gu_sc_va,  GO_DT_FP32,  nb_k, nb_n, E_local, 1, 0, 0, 0, 0);
		gu_op.tensors[3] = mk_td(st->topk_ids_va,       GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[4] = mk_td(st->moe_gu_va,         GO_DT_FP32,  2u * I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		gu_op.n_tensors = 5;
		gu_op.srf[0] = H; gu_op.srf[1] = 2u * I_moe; gu_op.srf[2] = K_top; gu_op.srf[3] = 0u;
		gu_op.grid[0] = (2u * I_moe + 63u) >> 6;
		gu_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_fp8_blk, &gu_op, sig);
	} else if (mq == 3 && k->moe_routed_gemv_w4a8 != 0) {
		const uint32_t nb_k = (H + 127u) >> 7;
		struct go_tpc_op gu_op;
		memset(&gu_op, 0, sizeof(gu_op));
		gu_op.tensors[0] = mk_td(st->h_norm_va,         GO_DT_FP32,  H,          (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[1] = mk_td(lw->experts_gu_3d_va,  GO_DT_UINT8, H >> 1, 2u * I_moe, E_local, 1, 0, 0, 0, 0);
		gu_op.tensors[2] = mk_td(lw->experts_gu_sc_va,  GO_DT_FP32,  nb_k, 2u * I_moe, E_local, 1, 0, 0, 0, 0);
		gu_op.tensors[3] = mk_td(st->topk_ids_va,       GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[4] = mk_td(st->moe_gu_va,         GO_DT_FP32,  2u * I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		gu_op.n_tensors = 5;
		gu_op.srf[0] = H; gu_op.srf[1] = 2u * I_moe; gu_op.srf[2] = K_top; gu_op.srf[3] = 0u;
		gu_op.grid[0] = (2u * I_moe + 63u) >> 6;
		gu_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_w4a8, &gu_op, sig);
	} else if (mq == 1 && k->moe_routed_gemv_fp8 != 0) {
		struct go_tpc_op gu_op;
		memset(&gu_op, 0, sizeof(gu_op));
		gu_op.tensors[0] = mk_td(st->h_norm_va,         GO_DT_FP32,  H,          (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[1] = mk_td(lw->experts_gu_3d_va,  GO_DT_UINT8, H, 2u * I_moe, E_local, 1, 0, 0, 0, 0);
		gu_op.tensors[2] = mk_td(lw->experts_gu_sc_va,  GO_DT_FP32,  2u * I_moe, E_local, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[3] = mk_td(st->topk_ids_va,       GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[4] = mk_td(st->moe_gu_va,         GO_DT_FP32,  2u * I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		gu_op.n_tensors = 5;
		gu_op.srf[0] = H; gu_op.srf[1] = 2u * I_moe; gu_op.srf[2] = K_top; gu_op.srf[3] = 0u;
		gu_op.grid[0] = (2u * I_moe + 63u) >> 6;
		gu_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_fp8, &gu_op, sig);
	} else {
		sig = emit_cast_bf16(g, k, st->h_norm_va, st->h_act_va, H, (uint32_t)T, sig);
		struct go_tpc_op gu_op;
		memset(&gu_op, 0, sizeof(gu_op));
		gu_op.tensors[0] = mk_td(st->h_act_va,          GO_DT_BF16,  H,          (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[1] = mk_td(lw->experts_gu_3d_va,  GO_DT_BF16,  H, 2u * I_moe, E_local, 1, 0, 0, 0, 0);
		gu_op.tensors[2] = mk_td(st->topk_ids_va,       GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		gu_op.tensors[3] = mk_td(st->moe_gu_va,         GO_DT_FP32,  2u * I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		gu_op.n_tensors = 4;
		gu_op.srf[0] = H; gu_op.srf[1] = 2u * I_moe; gu_op.srf[2] = K_top; gu_op.srf[3] = 0u;
		gu_op.grid[0] = (2u * I_moe + 63u) >> 6;
		gu_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_bf16, &gu_op, sig);
	}

	struct go_tpc_op glu;
	memset(&glu, 0, sizeof(glu));
	glu.tensors[0] = mk_td(st->moe_gu_va,  GO_DT_FP32, 2u * I_moe, TK, 1, 1, 0, 0, 0, 0);
	glu.tensors[1] = mk_td(st->moe_mid_va, GO_DT_FP32, I_moe,      TK, 1, 1, 0, 0, 0, 0);
	glu.n_tensors = 2;
	glu.srf[0] = I_moe; glu.srf[1] = 12u; /* SWIGLU_SPLIT */
	glu.grid[0] = TK; glu.grid[1] = 1;
	sig = emit_tpc1(g, k->unary_f32, &glu, sig);

	if (mq == 2 && k->moe_routed_gemv_fp8_blk != 0) {
		const uint32_t nb_k = (I_moe + 127u) >> 7;
		const uint32_t nb_n = (H + 127u) >> 7;
		struct go_tpc_op dn_op;
		memset(&dn_op, 0, sizeof(dn_op));
		dn_op.tensors[0] = mk_td(st->moe_mid_va,          GO_DT_FP32,  I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.tensors[1] = mk_td(lw->experts_down_3d_va,  GO_DT_UINT8, I_moe, H, E_local, 1, 0, 0, 0, 0);
		dn_op.tensors[2] = mk_td(lw->experts_down_sc_va,  GO_DT_FP32,  nb_k, nb_n, E_local, 1, 0, 0, 0, 0);
		dn_op.tensors[3] = mk_td(st->topk_ids_va,         GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		dn_op.tensors[4] = mk_td(st->moe_down_va,         GO_DT_FP32,  H, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.n_tensors = 5;
		dn_op.srf[0] = I_moe; dn_op.srf[1] = H; dn_op.srf[2] = K_top; dn_op.srf[3] = 1u;
		dn_op.grid[0] = (H + 63u) >> 6;
		dn_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_fp8_blk, &dn_op, sig);
	} else if (mq == 3 && k->moe_routed_gemv_w4a8 != 0) {
		const uint32_t nb_k = (I_moe + 127u) >> 7;
		struct go_tpc_op dn_op;
		memset(&dn_op, 0, sizeof(dn_op));
		dn_op.tensors[0] = mk_td(st->moe_mid_va,          GO_DT_FP32,  I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.tensors[1] = mk_td(lw->experts_down_3d_va,  GO_DT_UINT8, I_moe >> 1, H, E_local, 1, 0, 0, 0, 0);
		dn_op.tensors[2] = mk_td(lw->experts_down_sc_va,  GO_DT_FP32,  nb_k, H, E_local, 1, 0, 0, 0, 0);
		dn_op.tensors[3] = mk_td(st->topk_ids_va,         GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		dn_op.tensors[4] = mk_td(st->moe_down_va,         GO_DT_FP32,  H, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.n_tensors = 5;
		dn_op.srf[0] = I_moe; dn_op.srf[1] = H; dn_op.srf[2] = K_top; dn_op.srf[3] = 1u;
		dn_op.grid[0] = (H + 63u) >> 6;
		dn_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_w4a8, &dn_op, sig);
	} else if (mq == 1 && k->moe_routed_gemv_fp8 != 0) {
		struct go_tpc_op dn_op;
		memset(&dn_op, 0, sizeof(dn_op));
		dn_op.tensors[0] = mk_td(st->moe_mid_va,          GO_DT_FP32,  I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.tensors[1] = mk_td(lw->experts_down_3d_va,  GO_DT_UINT8, I_moe, H, E_local, 1, 0, 0, 0, 0);
		dn_op.tensors[2] = mk_td(lw->experts_down_sc_va,  GO_DT_FP32,  H, E_local, 1, 1, 0, 0, 0, 0);
		dn_op.tensors[3] = mk_td(st->topk_ids_va,         GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		dn_op.tensors[4] = mk_td(st->moe_down_va,         GO_DT_FP32,  H, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.n_tensors = 5;
		dn_op.srf[0] = I_moe; dn_op.srf[1] = H; dn_op.srf[2] = K_top; dn_op.srf[3] = 1u;
		dn_op.grid[0] = (H + 63u) >> 6;
		dn_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_fp8, &dn_op, sig);
	} else {
		sig = emit_cast_bf16(g, k, st->moe_mid_va, st->moe_mid_bf16_va, I_moe, TK, sig);
		struct go_tpc_op dn_op;
		memset(&dn_op, 0, sizeof(dn_op));
		dn_op.tensors[0] = mk_td(st->moe_mid_bf16_va,     GO_DT_BF16,  I_moe, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.tensors[1] = mk_td(lw->experts_down_3d_va,  GO_DT_BF16,  I_moe, H, E_local, 1, 0, 0, 0, 0);
		dn_op.tensors[2] = mk_td(st->topk_ids_va,         GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		dn_op.tensors[3] = mk_td(st->moe_down_va,         GO_DT_FP32,  H, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
		dn_op.n_tensors = 4;
		dn_op.srf[0] = I_moe; dn_op.srf[1] = H; dn_op.srf[2] = K_top; dn_op.srf[3] = 1u;
		dn_op.grid[0] = (H + 63u) >> 6;
		dn_op.grid[1] = TK;
		sig = emit_tpc1(g, k->moe_routed_gemv_bf16, &dn_op, sig);
	}

	struct go_tpc_op cmb;
	memset(&cmb, 0, sizeof(cmb));
	cmb.tensors[0] = mk_td(st->moe_down_va,     GO_DT_FP32,  H, K_top, (uint32_t)T, 1, 0, 0, 0, 0);
	cmb.tensors[1] = mk_td(st->topk_ids_va,     GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
	cmb.tensors[2] = mk_td(st->topk_weights_va, GO_DT_FP32,  K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
	cmb.tensors[3] = mk_td(cmb_dst,             GO_DT_FP32,  H, (uint32_t)T, 1, 1, 0, 0, 0, 0);
	cmb.n_tensors = 4;
	cmb.srf[0] = H; cmb.srf[1] = K_top; cmb.srf[2] = 1u;
	cmb.grid[0] = (uint32_t)T; cmb.grid[1] = 1;
	return emit_tpc1(g, k->moe_combine_f32, &cmb, sig);
}

static go_sig_t emit_layer_mlp(
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *lw,
	int32_t T,
	int add_residual_inline,
	go_sig_t sig)
{
	const uint32_t H = (uint32_t)st->hidden_size;
	const uint32_t I = (uint32_t)st->intermediate_size;

	sig = emit_rms_mul(g, k, st->h_va, lw->post_norm_va, st->h_norm_va, H, (uint32_t)T, st->rms_norm_eps, sig);

	if (lw->is_moe_layer && lw->router_w_va && lw->experts_gu_3d_va && lw->experts_down_3d_va) {
		const uint32_t E     = (uint32_t)st->num_experts;
		const uint32_t K_top = (uint32_t)st->top_k;

		sig = emit_cast_bf16(g, k, st->h_norm_va, st->h_act_va, H, (uint32_t)T, sig);

		struct go_gemm_cfg rcfg;
		memset(&rcfg, 0, sizeof(rcfg));
		rcfg.M = (uint32_t)T; rcfg.N = E; rcfg.K = H; rcfg.batch = 1;
		rcfg.dt_in = GO_DT_BF16; rcfg.dt_out = GO_DT_FP32;
		rcfg.trans_a = false; rcfg.trans_b = true;
		rcfg.base_a = st->h_act_va; rcfg.base_b = lw->router_w_va; rcfg.base_c = st->router_logits_va;
		rcfg.split_k = 1;
		sig = go_emit_mme(g, &rcfg, &sig, 1);

		struct go_tpc_op tkop;
		memset(&tkop, 0, sizeof(tkop));
		tkop.tensors[0] = mk_td(st->router_logits_va, GO_DT_FP32,  E,     (uint32_t)T, 1, 1, 0, 0, 0, 0);
		tkop.tensors[1] = mk_td(st->topk_ids_va,      GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		tkop.tensors[2] = mk_td(st->topk_weights_va,  GO_DT_FP32,  K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
		tkop.n_tensors = 3;
		tkop.srf[0] = E; tkop.srf[1] = K_top; tkop.srf[2] = (uint32_t)st->norm_topk_prob;
		tkop.grid[0] = (uint32_t)T; tkop.grid[1] = 1;
		sig = emit_tpc1(g, k->moe_topk_softmax, &tkop, sig);

		return emit_moe_experts_only(g, st, k, lw, T, add_residual_inline ? st->h_va : st->o_out_va, sig);
	}

	/* Dense MLP: Gate/Up MME + SwiGLU + Down MME (+ optional inline residual add) */
	sig = emit_linear(g, k, st, st->h_norm_va, lw->gu_w_va, lw->gu_w_sc_va, st->gu_va, (uint32_t)T, 2u * I, H, sig);

	struct go_tpc_op glu;
	memset(&glu, 0, sizeof(glu));
	glu.tensors[0] = mk_td(st->gu_va,      GO_DT_FP32, 2u * I, (uint32_t)T, 1, 1, 0, 0, 0, 0);
	glu.tensors[1] = mk_td(st->mlp_mid_va, GO_DT_FP32, I,      (uint32_t)T, 1, 1, 0, 0, 0, 0);
	glu.n_tensors = 2;
	glu.srf[0] = I;
	glu.srf[1] = 12; /* SWIGLU_SPLIT */
	glu.grid[0] = (uint32_t)T;
	glu.grid[1] = 1;
	sig = emit_tpc1(g, k->unary_f32, &glu, sig);

	sig = emit_linear(g, k, st, st->mlp_mid_va, lw->down_w_va, lw->down_w_sc_va, st->o_out_va, (uint32_t)T, H, I, sig);
	if (add_residual_inline) {
		sig = emit_binop(g, k, st->h_va, st->o_out_va, st->h_va, H, (uint32_t)T, H, (uint32_t)T, 0u, sig);
	}
	return sig;
}

static go_sig_t emit_final_lm_head(
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	int32_t T,
	int32_t n_logits,
	go_sig_t sig)
{
	const uint32_t H = (uint32_t)st->hidden_size;
	if (T == n_logits) {
		if (st->last_raw_h_va) {
			sig = emit_cpy4d(g, k,
					 mk_td(st->h_va,          GO_DT_FP32, H, (uint32_t)n_logits, 1, 1, 0, 0, 0, 0),
					 mk_td(st->last_raw_h_va, GO_DT_FP32, H, (uint32_t)n_logits, 1, 1, 0, 0, 0, 0),
					 H, (uint32_t)n_logits, 1, 1, sig);
		}
		sig = emit_rms_mul(g, k, st->h_va, st->final_norm_va, st->last_h_va, H, (uint32_t)n_logits, st->rms_norm_eps, sig);
	} else {
		sig = emit_get_rows(g, k, st->h_va, st->last_idx_va, st->last_h_va, H, (uint32_t)T, (uint32_t)n_logits, 0u, sig);
		if (st->last_raw_h_va) {
			sig = emit_cpy4d(g, k,
					 mk_td(st->last_h_va,     GO_DT_FP32, H, (uint32_t)n_logits, 1, 1, 0, 0, 0, 0),
					 mk_td(st->last_raw_h_va, GO_DT_FP32, H, (uint32_t)n_logits, 1, 1, 0, 0, 0, 0),
					 H, (uint32_t)n_logits, 1, 1, sig);
		}
		sig = emit_rms_mul(g, k, st->last_h_va, st->final_norm_va, st->last_h_va, H, (uint32_t)n_logits, st->rms_norm_eps, sig);
	}
	sig = emit_cast_bf16(g, k, st->last_h_va, st->h_act_va, H, (uint32_t)n_logits, sig);
	struct go_gemm_cfg lm;
	memset(&lm, 0, sizeof(lm));
	lm.M = (uint32_t)n_logits; lm.N = (uint32_t)st->vocab_size; lm.K = H; lm.batch = 1;
	lm.dt_in = GO_DT_BF16; lm.dt_out = GO_DT_FP32;
	lm.trans_a = false; lm.trans_b = true;
	lm.base_a = st->h_act_va; lm.base_b = st->lm_head_va; lm.base_c = st->logits_va;
	lm.split_k = 1;
	return go_emit_mme(g, &lm, &sig, 1);
}

/* Compile a reusable persistent HBM .gplan for decode OR MTP k-token verification (T == n_logits, Dense OR MoE)! */
go_plan_t *go_vllm_compile_decode_plan(
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *layers,
	int32_t T_bucket)
{
	const uint32_t H = (uint32_t)st->hidden_size;
	go_graph_reset(g);
	go_sig_t sig = { 0, 0 };
	sig = emit_get_rows(g, k, st->embed_va, st->tok_ids_va, st->h_va,
			    H, (uint32_t)st->vocab_size, (uint32_t)T_bucket, 1u, sig);
	for (int32_t l = 0; l < st->num_layers; ++l) {
		sig = emit_layer_attn(NULL, g, st, k, &layers[l], NULL, T_bucket, T_bucket, sig, NULL);
		sig = emit_binop(g, k, st->h_va, st->o_out_va, st->h_va, H, (uint32_t)T_bucket, H, (uint32_t)T_bucket, 0u, sig);
		sig = emit_layer_mlp(g, st, k, &layers[l], T_bucket, 1, sig);
	}
	sig = emit_final_lm_head(g, st, k, T_bucket, T_bucket, sig);
	if (!sig.target || go_graph_error(g) != 0) return NULL;
	return go_graph_compile(g, &sig, 1);
}

/* v0.4 Multi-Card Expert Parallelism (EP=2/4/8):
 * All-to-All token+routing dispatch -> Local sharded experts -> All-to-All output combine! */
static int run_ep_moe_layer(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *lw,
	int32_t T,
	go_comm_t *ep_comm,
	go_sig_t *sig_io,
	double *total_us)
{
	const uint32_t H       = (uint32_t)st->hidden_size;
	const uint32_t E       = (uint32_t)st->num_experts;
	const uint32_t K_top   = (uint32_t)st->top_k;
	const int32_t  ep_sz   = st->ep_size;
	const int32_t  ep_rk   = st->ep_rank;
	const int32_t  e_local = (int32_t)(E / (uint32_t)ep_sz);
	const int32_t  e_start = ep_rk * e_local;
	const size_t   h_bytes = (size_t)T * H * 4ull;
	const size_t   k_bytes = (size_t)T * K_top * 4ull;
	const size_t   pkt_b   = h_bytes + 2ull * k_bytes;

	/* 1. Compute post_norm + router + topk_softmax and flush */
	go_sig_t sig = *sig_io;
	sig = emit_rms_mul(g, k, st->h_va, lw->post_norm_va, st->h_norm_va, H, (uint32_t)T, st->rms_norm_eps, sig);
	sig = emit_cast_bf16(g, k, st->h_norm_va, st->h_act_va, H, (uint32_t)T, sig);
	struct go_gemm_cfg rcfg;
	memset(&rcfg, 0, sizeof(rcfg));
	rcfg.M = (uint32_t)T; rcfg.N = E; rcfg.K = H; rcfg.batch = 1;
	rcfg.dt_in = GO_DT_BF16; rcfg.dt_out = GO_DT_FP32;
	rcfg.trans_a = false; rcfg.trans_b = true;
	rcfg.base_a = st->h_act_va; rcfg.base_b = lw->router_w_va; rcfg.base_c = st->router_logits_va;
	rcfg.split_k = 1;
	sig = go_emit_mme(g, &rcfg, &sig, 1);

	struct go_tpc_op tkop;
	memset(&tkop, 0, sizeof(tkop));
	tkop.tensors[0] = mk_td(st->router_logits_va, GO_DT_FP32,  E,     (uint32_t)T, 1, 1, 0, 0, 0, 0);
	tkop.tensors[1] = mk_td(st->topk_ids_va,      GO_DT_INT32, K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
	tkop.tensors[2] = mk_td(st->topk_weights_va,  GO_DT_FP32,  K_top, (uint32_t)T, 1, 1, 0, 0, 0, 0);
	tkop.n_tensors = 3;
	tkop.srf[0] = E; tkop.srf[1] = K_top; tkop.srf[2] = (uint32_t)st->norm_topk_prob;
	tkop.grid[0] = (uint32_t)T; tkop.grid[1] = 1;
	sig = emit_tpc1(g, k->moe_topk_softmax, &tkop, sig);

	if (go_graph_maybe_flush(dev, g, &sig, 1u, 1u, 1, 60u, total_us) != 0) return -1;

	/* 2. Pack local (h_norm, topk_ids, topk_weights) into ep_send_va for all EP peers & All-to-All #1 */
	for (int32_t p = 0; p < ep_sz; p++) {
		uint64_t dst = st->ep_send_va + (uint64_t)p * pkt_b;
		if (go_memcpy_d2d(dev, dst,                     st->h_norm_va,       h_bytes) != 0) return -1;
		if (go_memcpy_d2d(dev, dst + h_bytes,           st->topk_ids_va,     k_bytes) != 0) return -1;
		if (go_memcpy_d2d(dev, dst + h_bytes + k_bytes, st->topk_weights_va, k_bytes) != 0) return -1;
	}
	if (go_comm_alltoall(ep_comm, dev, st->ep_recv_va, st->ep_send_va, pkt_b) != 0) return -1;

	/* 3. Run local sharded experts [e_start, e_start + e_local) for each peer's tokens */
	int32_t *ids_h = (int32_t *)malloc(k_bytes);
	float   *wts_h = (float   *)malloc(k_bytes);
	if (!ids_h || !wts_h) { free(ids_h); free(wts_h); return -1; }

	for (int32_t src_r = 0; src_r < ep_sz; src_r++) {
		uint64_t pkt = st->ep_recv_va + (uint64_t)src_r * pkt_b;
		if (go_memcpy_d2d(dev, st->h_norm_va, pkt, h_bytes) != 0) { free(ids_h); free(wts_h); return -1; }
		if (go_memcpy_d2h(dev, ids_h, pkt + h_bytes,           k_bytes) != 0) { free(ids_h); free(wts_h); return -1; }
		if (go_memcpy_d2h(dev, wts_h, pkt + h_bytes + k_bytes, k_bytes) != 0) { free(ids_h); free(wts_h); return -1; }

		for (size_t i = 0; i < (size_t)T * K_top; i++) {
			int32_t e = ids_h[i];
			if (e >= e_start && e < e_start + e_local) {
				ids_h[i] = e - e_start;
			} else {
				ids_h[i] = 0;
				wts_h[i] = 0.0f;
			}
		}
		if (go_memcpy_h2d(dev, st->topk_ids_va,     ids_h, k_bytes) != 0) { free(ids_h); free(wts_h); return -1; }
		if (go_memcpy_h2d(dev, st->topk_weights_va, wts_h, k_bytes) != 0) { free(ids_h); free(wts_h); return -1; }
		if (go_memset(dev, st->o_out_va, 0, h_bytes) != 0) { free(ids_h); free(wts_h); return -1; }

		go_graph_reset(g);
		go_sig_t esig = { 0, 0 };
		esig = emit_moe_experts_only(g, st, k, lw, T, st->o_out_va, esig);
		double eus = 0.0;
		if (go_graph_run_once(dev, g, &esig, 1, 60, &eus) != 0) { free(ids_h); free(wts_h); return -1; }
		if (total_us) *total_us += eus;

		if (go_memcpy_d2d(dev, st->ep_send_va + (uint64_t)src_r * h_bytes, st->o_out_va, h_bytes) != 0) {
			free(ids_h); free(wts_h); return -1;
		}
	}
	free(ids_h);
	free(wts_h);

	/* 4. All-to-All #2: return partial expert outputs back to originating EP ranks & sum into h_va */
	if (go_comm_alltoall(ep_comm, dev, st->ep_recv_va, st->ep_send_va, h_bytes) != 0) return -1;
	go_graph_reset(g);
	sig.sob = 0; sig.target = 0;
	for (int32_t p = 0; p < ep_sz; p++) {
		sig = emit_binop(g, k, st->h_va, st->ep_recv_va + (uint64_t)p * h_bytes, st->h_va,
				 H, (uint32_t)T, H, (uint32_t)T, 0u, sig);
	}
	*sig_io = sig;
	return 0;
}

/* Execute ephemeral prefill / mixed / MTP / TP / EP step with MME-FA2 + TP AllReduce + EP All-to-All! */
int go_vllm_execute_step_v3(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *layers,
	const struct go_vllm_req_span *spans,
	int32_t B,
	int32_t T,
	int32_t n_logits,
	go_comm_t *tp_comm,
	go_comm_t *ep_comm,
	double *hw_us_out)
{
	const uint32_t H = (uint32_t)st->hidden_size;
	double total_us = 0.0;
	go_scratch_reset(dev);
	go_graph_reset(g);
	go_sig_t sig = { 0, 0 };

	sig = emit_get_rows(g, k, st->embed_va, st->tok_ids_va, st->h_va,
			    H, (uint32_t)st->vocab_size, (uint32_t)T, 1u, sig);

	for (int32_t l = 0; l < st->num_layers; ++l) {
		if (!tp_comm && !ep_comm && sig.target && go_graph_needs_flush(g, 950u, 800u)) {
			if (go_graph_maybe_flush(dev, g, &sig, 950u, 800u, 1, 60u, &total_us) != 0)
				return -1;
		}
		sig = emit_layer_attn(dev, g, st, k, &layers[l], spans, B, T, sig, &total_us);

		if (tp_comm) {
			if (go_graph_maybe_flush(dev, g, &sig, 1u, 1u, 1, 60u, &total_us) != 0)
				return -1;
			if (go_comm_allreduce_f32(tp_comm, dev, st->o_out_va, st->o_out_va, (size_t)T * H) != 0)
				return -1;
		}
		sig = emit_binop(g, k, st->h_va, st->o_out_va, st->h_va, H, (uint32_t)T, H, (uint32_t)T, 0u, sig);

		if (ep_comm && st->ep_size > 1 && layers[l].is_moe_layer) {
			if (run_ep_moe_layer(dev, g, st, k, &layers[l], T, ep_comm, &sig, &total_us) != 0)
				return -1;
		} else {
			int inline_res = (tp_comm == NULL || layers[l].is_moe_layer) ? 1 : 0;
			sig = emit_layer_mlp(g, st, k, &layers[l], T, inline_res, sig);

			if (tp_comm && !layers[l].is_moe_layer) {
				if (go_graph_maybe_flush(dev, g, &sig, 1u, 1u, 1, 60u, &total_us) != 0)
					return -1;
				if (go_comm_allreduce_f32(tp_comm, dev, st->o_out_va, st->o_out_va, (size_t)T * H) != 0)
					return -1;
				sig = emit_binop(g, k, st->h_va, st->o_out_va, st->h_va, H, (uint32_t)T, H, (uint32_t)T, 0u, sig);
			}
		}
	}

	sig = emit_final_lm_head(g, st, k, T, n_logits, sig);
	if (!sig.target || go_graph_error(g) != 0) return -1;
	double tail_us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 60, &tail_us);
	total_us += tail_us;
	if (hw_us_out) *hw_us_out = total_us;
	return rc;
}

int go_vllm_execute_step_v2(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *layers,
	const struct go_vllm_req_span *spans,
	int32_t B,
	int32_t T,
	int32_t n_logits,
	go_comm_t *tp_comm,
	double *hw_us_out)
{
	return go_vllm_execute_step_v3(dev, g, st, k, layers, spans, B, T, n_logits, tp_comm, NULL, hw_us_out);
}

/* Backwards-compatible v0.1 wrapper */
int go_vllm_execute_step(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *layers,
	int32_t B,
	int32_t T,
	double *hw_us_out)
{
	return go_vllm_execute_step_v2(dev, g, st, k, layers, NULL, B, T, B, NULL, hw_us_out);
}

/* v0.3 Checkpoint-Native MTP Draft Step (1 single HL_IOCTL_CS on Gaudi2!):
 *   1. embed(mtp_tok_va) -> mtp_emb_va
 *   2. enorm(mtp_emb_va) || hnorm(mtp_h_va) -> mtp_concat_va [2*H]
 *   3. eh_proj(mtp_concat_va) -> st->h_va [H]
 *   4. Full MTP Transformer layer (Attention + Paged KV + Dense/MoE MLP)
 *   5. Save updated pre-norm h_va -> mtp_h_va (for chained k=2,3 draft steps)
 *   6. head_norm(h_va) -> lm_head -> st->logits_va [V]
 */
int go_vllm_run_mtp_draft_step(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_mtp *mtp,
	double *hw_us_out)
{
	const uint32_t H = (uint32_t)st->hidden_size;
	go_scratch_reset(dev);
	go_graph_reset(g);
	go_sig_t sig = { 0, 0 };

	/* 1. Token embedding lookup -> mtp_emb_va */
	sig = emit_get_rows(g, k, st->embed_va, mtp->mtp_tok_va, mtp->mtp_emb_va,
			    H, (uint32_t)st->vocab_size, 1u, 1u, sig);

	/* 2. enorm(emb) -> mtp_concat_va[0..H-1], hnorm(h_prev) -> mtp_concat_va[H..2H-1] */
	if (mtp->enorm_va) {
		sig = emit_rms_mul(g, k, mtp->mtp_emb_va, mtp->enorm_va, mtp->mtp_concat_va,
				   H, 1u, st->rms_norm_eps, sig);
	} else {
		sig = emit_cpy4d(g, k,
				 mk_td(mtp->mtp_emb_va,    GO_DT_FP32, H, 1, 1, 1, 0, 0, 0, 0),
				 mk_td(mtp->mtp_concat_va, GO_DT_FP32, H, 1, 1, 1, 0, 0, 0, 0),
				 H, 1, 1, 1, sig);
	}
	uint64_t concat_hi_va = mtp->mtp_concat_va + (uint64_t)H * 4ull;
	if (mtp->hnorm_va) {
		sig = emit_rms_mul(g, k, mtp->mtp_h_va, mtp->hnorm_va, concat_hi_va,
				   H, 1u, st->rms_norm_eps, sig);
	} else {
		sig = emit_cpy4d(g, k,
				 mk_td(mtp->mtp_h_va,  GO_DT_FP32, H, 1, 1, 1, 0, 0, 0, 0),
				 mk_td(concat_hi_va,   GO_DT_FP32, H, 1, 1, 1, 0, 0, 0, 0),
				 H, 1, 1, 1, sig);
	}

	/* 3. eh_proj: [1, 2*H] @ [H, 2*H]^T -> st->h_va [1, H] */
	sig = emit_cast_bf16(g, k, mtp->mtp_concat_va, st->h_act_va, 2u * H, 1u, sig);
	struct go_gemm_cfg eh;
	memset(&eh, 0, sizeof(eh));
	eh.M = 1u; eh.N = H; eh.K = 2u * H; eh.batch = 1u;
	eh.dt_in = GO_DT_BF16; eh.dt_out = GO_DT_FP32;
	eh.trans_a = false; eh.trans_b = true;
	eh.base_a = st->h_act_va; eh.base_b = mtp->eh_proj_va; eh.base_c = st->h_va;
	eh.split_k = 1;
	sig = go_emit_mme(g, &eh, &sig, 1);

	/* 4. Full MTP Transformer layer (T=1, paged KV in mtp->layer.{k,v}_pool_va) */
	sig = emit_layer_attn(NULL, g, st, k, &mtp->layer, NULL, 1, 1, sig, NULL);
	sig = emit_binop(g, k, st->h_va, st->o_out_va, st->h_va, H, 1u, H, 1u, 0u, sig);
	sig = emit_layer_mlp(g, st, k, &mtp->layer, 1, 1, sig);

	/* 5. Save pre-norm hidden state back to mtp->mtp_h_va for chained draft steps */
	sig = emit_cpy4d(g, k,
			 mk_td(st->h_va,      GO_DT_FP32, H, 1, 1, 1, 0, 0, 0, 0),
			 mk_td(mtp->mtp_h_va, GO_DT_FP32, H, 1, 1, 1, 0, 0, 0, 0),
			 H, 1, 1, 1, sig);

	/* 6. Shared head RMSNorm + LM Head MME -> st->logits_va [V] */
	uint64_t hnorm_va = mtp->head_norm_va ? mtp->head_norm_va : st->final_norm_va;
	uint64_t lm_va    = mtp->lm_head_va   ? mtp->lm_head_va   : st->lm_head_va;
	sig = emit_rms_mul(g, k, st->h_va, hnorm_va, st->last_h_va, H, 1u, st->rms_norm_eps, sig);
	sig = emit_cast_bf16(g, k, st->last_h_va, st->h_act_va, H, 1u, sig);
	struct go_gemm_cfg lm;
	memset(&lm, 0, sizeof(lm));
	lm.M = 1u; lm.N = (uint32_t)st->vocab_size; lm.K = H; lm.batch = 1u;
	lm.dt_in = GO_DT_BF16; lm.dt_out = GO_DT_FP32;
	lm.trans_a = false; lm.trans_b = true;
	lm.base_a = st->h_act_va; lm.base_b = lm_va; lm.base_c = st->logits_va;
	lm.split_k = 1;
	sig = go_emit_mme(g, &lm, &sig, 1);

	if (!sig.target || go_graph_error(g) != 0) return -1;
	return go_graph_run_once(dev, g, &sig, 1, 60, hw_us_out);
}
