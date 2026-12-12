#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_attn_causal_softmax.c — In-place SRAM Causal Softmax for 4-DCORE MME Flash Attention.
 *   100% pure-ALU (0 hardware LUTs). Single SRAM read + single SRAM write via 16 KB VLM buffer!
 *
 *   inout: scores bf16 [M, K_eff] (TPC dims [K_eff, M], K_eff <= 4096)
 *   srf[0]: qt     (starting query token index of this tile; row r -> pos = qt + (r >> 3))
 *   srf[1]: K_eff  (number of key columns in scores tensor, <= 4096)
 * Index space: [M, 1]
 */
__local__ float64 sbuf_e[32]; /* even lanes for up to 32 * 128 = 4096 cols (8 KB VLM) */
__local__ float64 sbuf_o[32]; /* odd  lanes for up to 32 * 128 = 4096 cols (8 KB VLM) */

void main(tensor scores_in, tensor scores_out, int qt, int K_eff)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float64 scale = 0.0625f; /* 1 / sqrt(256) */
	const float64 neg_inf = -1.0e30f;
	const float64 fzero = 0.0f;
	const bfloat128 bzero = (bfloat128)0;
	const int64 ln_e = (int64)(V_LANE_ID_32 << 1);     /* 0, 2, 4, ..., 126 */
	const int64 ln_o = ln_e + (int64)1;                /* 1, 3, 5, ..., 127 */
	const int nchunks = (K_eff + 127) >> 7;

	for (int r = start[0]; r < end[0]; ++r) {
		const int pos = qt + (r >> 3);
		const int valid_chunks = (pos >> 7) + 1; /* chunks containing col <= pos */

		/* Pass 1: Load scores[r, 0..pos] from SRAM into VLM, scale by 1/16, causal mask, find max */
		float64 vmax = neg_inf;
		for (int c = 0; c < valid_chunks; ++c) {
			const int col0 = c << 7;
			const float128 s = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){col0, r, 0, 0, 0}, scores_in));
			float64 se = s.v1 * scale;
			float64 so = s.v2 * scale;
			if (col0 + 127 > pos) {
				const int64 rem = (int64)(pos - col0);
				se = v_f32_sel_leq_i32_b(ln_e, rem, se, neg_inf);
				so = v_f32_sel_leq_i32_b(ln_o, rem, so, neg_inf);
			}
			sbuf_e[c] = se;
			sbuf_o[c] = so;
			vmax = v_f32_max_b(vmax, v_f32_max_b(se, so));
		}
		const float64 m = q4_reduce_max(vmax);

		/* Pass 2: Pure-ALU exp(s - m) in VLM + sum */
		float64 vsum = fzero;
		for (int c = 0; c < valid_chunks; ++c) {
			const int col0 = c << 7;
			float64 pe = v_exp_cephes_f32(sbuf_e[c] - m);
			float64 po = v_exp_cephes_f32(sbuf_o[c] - m);
			if (col0 + 127 > pos) {
				const int64 rem = (int64)(pos - col0);
				pe = v_f32_sel_leq_i32_b(ln_e, rem, pe, fzero);
				po = v_f32_sel_leq_i32_b(ln_o, rem, po, fzero);
			}
			sbuf_e[c] = pe;
			sbuf_o[c] = po;
			vsum = vsum + pe + po;
		}
		const float64 inv_s = q4_rcp(q4_reduce_add(vsum));

		/* Pass 3: Normalize & write BF16 back to SRAM; zero masked chunks > pos */
		for (int c = 0; c < valid_chunks; ++c) {
			float128 p;
			p.v1 = sbuf_e[c] * inv_s;
			p.v2 = sbuf_o[c] * inv_s;
			v_bf16_st_tnsr((int5){c << 7, r, 0, 0, 0}, scores_out,
				       v_convert_f32_to_bf16_all_b(p));
		}
		for (int c = valid_chunks; c < nchunks; ++c) {
			v_bf16_st_tnsr((int5){c << 7, r, 0, 0, 0}, scores_out, bzero);
		}
	}
}
