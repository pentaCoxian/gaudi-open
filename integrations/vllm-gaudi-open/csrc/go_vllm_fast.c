/* SPDX-License-Identifier: Apache-2.0
 * go_vllm_fast.c — High-speed C graph emitter & persistent .gplan compiler for vllm-gaudi-open.
 *
 * Features:
 *   - Batched Paged KV scatter (go_paged_kv_scatter) + Fused O(1)-memory Paged Causal FlashAttention
 *     (go_flash_attn_f32 mode 1) -> unlocks Automatic Prefix Caching (APC) & long contexts!
 *   - Persistent HBM .gplan compilation for decode batch buckets (ZERO per-token graph rebuild!).
 *   - Supports both BF16 4-DCORE MME and Dynamic W8A8 FP8_143 4-DCORE MME!
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "gaudi_open.h"

struct go_vllm_layer {
	uint64_t in_norm_va;
	uint64_t post_norm_va;
	uint64_t qkv_w_va;
	uint64_t qkv_w_sc_va;   /* 0 for BF16; FP32 [n_qkv] channel scales for FP8_143 */
	uint64_t qkv_b_va;
	uint64_t q_norm_va;
	uint64_t k_norm_va;
	uint64_t o_w_va;
	uint64_t o_w_sc_va;
	uint64_t gu_w_va;
	uint64_t gu_w_sc_va;
	uint64_t down_w_va;
	uint64_t down_w_sc_va;
	uint64_t k_pool_va;     /* BF16 [D, block_size, n_kv, num_blocks] */
	uint64_t v_pool_va;     /* BF16 [D, block_size, n_kv, num_blocks] */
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
};

struct go_vllm_state {
	int32_t num_layers;
	int32_t hidden_size;
	int32_t intermediate_size;
	int32_t num_q_heads;
	int32_t num_kv_heads;
	int32_t head_dim;
	int32_t vocab_size;
	int32_t block_size;
	int32_t block_shift;
	int32_t num_blocks;
	int32_t max_blocks_per_seq;
	int32_t max_num_seqs;
	int32_t use_fp8;        /* 0=BF16 MME, 1=Dynamic W8A8 FP8_143 MME */
	float   rms_norm_eps;
	float   rope_theta;

	uint64_t embed_va;
	uint64_t lm_head_va;
	uint64_t final_norm_va;
	uint64_t tok_ids_va;
	uint64_t pos_va;
	uint64_t last_idx_va;
	uint64_t slot_mapping_va;  /* i32 [T] */
	uint64_t attn_meta_va;     /* i32 [T, 2]: row 0 = q_pos[t], row 1 = req_idx[t] */
	uint64_t block_tables_va;  /* i32 [max_blocks_per_seq, max_num_seqs] */

	uint64_t h_va;
	uint64_t h_norm_va;
	uint64_t h_act_va;      /* BF16 or FP8_143 activation staging */
	uint64_t act_sc_va;     /* FP32 [T] per-row dynamic FP8 activation scales */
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

		/* Unscale: out[n, m] *= w_sc[n] * act_sc[m] */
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

static go_sig_t build_dense_graph(
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *layers,
	int32_t B,
	int32_t T)
{
	const uint32_t H = (uint32_t)st->hidden_size;
	const uint32_t I = (uint32_t)st->intermediate_size;
	const uint32_t n_q = (uint32_t)st->num_q_heads;
	const uint32_t n_kv = (uint32_t)st->num_kv_heads;
	const uint32_t hd = (uint32_t)st->head_dim;
	const uint32_t q_dim = n_q * hd;
	const uint32_t kv_dim = n_kv * hd;
	const uint32_t n_qkv = q_dim + 2u * kv_dim;
	const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);

	go_graph_reset(g);
	go_sig_t sig = { 0, 0 };

	/* 1. Token embeddings: GET_ROWS BF16 -> F32 [H, T] */
	sig = emit_get_rows(g, k, st->embed_va, st->tok_ids_va, st->h_va,
			    H, (uint32_t)st->vocab_size, (uint32_t)T, 1u, sig);

	/* 2. All L Transformer layers (batched PagedAttention: ~16 ops/layer regardless of B!) */
	for (int32_t l = 0; l < st->num_layers; ++l) {
		const struct go_vllm_layer *lw = &layers[l];

		sig = emit_rms_mul(g, k, st->h_va, lw->in_norm_va, st->h_norm_va, H, (uint32_t)T, st->rms_norm_eps, sig);
		sig = emit_linear(g, k, st, st->h_norm_va, lw->qkv_w_va, lw->qkv_w_sc_va, st->qkv_va, (uint32_t)T, n_qkv, H, sig);
		if (lw->qkv_b_va) {
			sig = emit_binop(g, k, st->qkv_va, lw->qkv_b_va, st->qkv_va, n_qkv, (uint32_t)T, n_qkv, 1u, 0u, sig);
		}

		/* Split fused QKV into token-major Q [hd, n_q, T], K [hd, n_kv, T], V [hd, n_kv, T] */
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

		/* Batched Paged KV Scatter (1 launch for ALL B requests!) */
		struct go_tpc_op sc;
		memset(&sc, 0, sizeof(sc));
		sc.tensors[0] = mk_td(st->k_va,            GO_DT_FP32,  hd, n_kv, (uint32_t)T, 1, 0, 0, 0, 0);
		sc.tensors[1] = mk_td(st->v_va,            GO_DT_FP32,  hd, n_kv, (uint32_t)T, 1, 0, 0, 0, 0);
		sc.tensors[2] = mk_td(st->slot_mapping_va, GO_DT_INT32, (uint32_t)T, 1, 1, 1, 0, 0, 0, 0);
		sc.tensors[3] = mk_td(lw->k_pool_va,       GO_DT_BF16,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
		sc.tensors[4] = mk_td(lw->v_pool_va,       GO_DT_BF16,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
		sc.n_tensors = 5;
		sc.srf[0] = hd; sc.srf[1] = n_kv; sc.srf[2] = (uint32_t)T;
		sc.srf[3] = (uint32_t)st->block_size; sc.srf[4] = (uint32_t)st->block_shift;
		sc.grid[0] = n_kv * (uint32_t)T;
		sc.grid[1] = 1;
		sig = emit_tpc1(g, k->paged_kv_scatter, &sc, sig);

		/* Batched Fused Online-Softmax Paged Causal FlashAttention (1 launch for ALL B requests, O(1) memory!) */
		struct go_tpc_op fa;
		memset(&fa, 0, sizeof(fa));
		fa.tensors[0] = mk_td(st->q_va,            GO_DT_FP32,  hd, n_q, (uint32_t)T, 1, 0, 0, 0, 0);
		fa.tensors[1] = mk_td(lw->k_pool_va,       GO_DT_BF16,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
		fa.tensors[2] = mk_td(lw->v_pool_va,       GO_DT_BF16,  hd, (uint32_t)st->block_size, n_kv, (uint32_t)st->num_blocks, 0, 0, 0, 0);
		fa.tensors[3] = mk_td(st->attn_meta_va,    GO_DT_INT32, (uint32_t)T, 2, 1, 1, 0, 0, 0, 0);
		fa.tensors[4] = mk_td(st->block_tables_va, GO_DT_INT32, (uint32_t)st->max_blocks_per_seq, (uint32_t)st->max_num_seqs, 1, 1, 0, 0, 0, 0);
		fa.tensors[5] = mk_td(st->attn_out_va,     GO_DT_FP32,  hd, n_q, (uint32_t)T, 1, 0, 0, 0, 0);
		fa.n_tensors = 6;
		fa.srf[0] = hd; fa.srf[1] = (uint32_t)T; fa.srf[2] = (uint32_t)st->block_size;
		fa.srf[3] = n_q; fa.srf[4] = n_kv; fa.srf[5] = (uint32_t)st->block_shift;
		fa.srf[6] = 1u; /* mode 1: paged causal */
		fa.srf[7] = 1u; /* BF16 KV pool */
		fa.srf[11] = f32_bits(inv_sqrt_hd);
		fa.grid[0] = n_q * (uint32_t)T;
		fa.grid[1] = 1;
		sig = emit_tpc1(g, k->flash_attn_f32, &fa, sig);

		/* O proj + residual add */
		sig = emit_linear(g, k, st, st->attn_out_va, lw->o_w_va, lw->o_w_sc_va, st->o_out_va, (uint32_t)T, H, q_dim, sig);
		sig = emit_binop(g, k, st->h_va, st->o_out_va, st->h_va, H, (uint32_t)T, H, (uint32_t)T, 0u, sig);

		/* Post-norm + Fused Gate/Up MME + SwiGLU + Down MME + residual add */
		sig = emit_rms_mul(g, k, st->h_va, lw->post_norm_va, st->h_norm_va, H, (uint32_t)T, st->rms_norm_eps, sig);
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
		sig = emit_binop(g, k, st->h_va, st->o_out_va, st->h_va, H, (uint32_t)T, H, (uint32_t)T, 0u, sig);
	}

	/* 3. Gather B last-token hidden states + Final RMSNorm + LM Head BF16 MME */
	if (T == B) {
		sig = emit_rms_mul(g, k, st->h_va, st->final_norm_va, st->last_h_va, H, (uint32_t)B, st->rms_norm_eps, sig);
	} else {
		sig = emit_get_rows(g, k, st->h_va, st->last_idx_va, st->last_h_va, H, (uint32_t)T, (uint32_t)B, 0u, sig);
		sig = emit_rms_mul(g, k, st->last_h_va, st->final_norm_va, st->last_h_va, H, (uint32_t)B, st->rms_norm_eps, sig);
	}
	sig = emit_cast_bf16(g, k, st->last_h_va, st->h_act_va, H, (uint32_t)B, sig);
	struct go_gemm_cfg lm;
	memset(&lm, 0, sizeof(lm));
	lm.M = (uint32_t)B; lm.N = (uint32_t)st->vocab_size; lm.K = H; lm.batch = 1;
	lm.dt_in = GO_DT_BF16; lm.dt_out = GO_DT_FP32;
	lm.trans_a = false; lm.trans_b = true;
	lm.base_a = st->h_act_va; lm.base_b = st->lm_head_va; lm.base_c = st->logits_va;
	lm.split_k = 1;
	sig = go_emit_mme(g, &lm, &sig, 1);

	return sig;
}

/* Compile a reusable persistent HBM .gplan for decode batch size B (T == B)! */
go_plan_t *go_vllm_compile_decode_plan(
	go_graph_t *g,
	const struct go_vllm_state *st,
	const struct go_vllm_kernels *k,
	const struct go_vllm_layer *layers,
	int32_t B)
{
	go_sig_t sig = build_dense_graph(g, st, k, layers, B, B);
	if (!sig.target || go_graph_error(g) != 0) return NULL;
	return go_graph_compile(g, &sig, 1);
}

/* Execute ephemeral prefill / mixed batch step in 1 CS (with auto-flush safety if >1100 SOBs) */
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
	go_scratch_reset(dev);
	go_sig_t sig = build_dense_graph(g, st, k, layers, B, T);
	if (!sig.target || go_graph_error(g) != 0) return -1;
	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 60, &us);
	if (hw_us_out) *hw_us_out = us;
	return rc;
}
