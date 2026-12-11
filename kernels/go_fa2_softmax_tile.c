#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_fa2_softmax_tile.c — Online-Softmax FlashAttention-2 tile update in 48 MiB SRAM (24 TPCs, lookup=0).
 *
 *   t0: s_tile    FP32 [B_kv, M_tot]  (in,  from MME Q @ K^T)
 *   t1: p_tile    BF16 [B_kv, M_tot]  (out, for MME P @ V)
 *   t2: m_vec     FP32 [1, M_tot]     (inout, running row max)
 *   t3: l_vec     FP32 [1, M_tot]     (inout, running row exp sum)
 *   t4: alpha_vec FP32 [1, M_tot]     (out, exp(m_old - m_new) for O_acc rescale)
 *   t5: mask_t    FP32/FP16 [mask_stride1, q_len] (optional, read when mask_mode != 0)
 *
 * Index space: [M_tot, 1] where M_tot = n_q * B_q.
 * B_kv MUST be a multiple of 128 (e.g. 128 or 256).
 * mask_mode: 0 = none/causal, 1 = FP32 additive mask, 2 = FP16 additive mask.
 */
void main(tensor s_tile, tensor p_tile, tensor m_vec, tensor l_vec, tensor alpha_vec, tensor mask_t,
	  int B_kv, int B_q, int q_tile_off, int kv_tile_off, int kv_len,
	  int start_pos, int causal, int is_first, float scale, int mask_mode)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n128   = B_kv >> 7;
	const int64 lane = (int64)V_LANE_ID_32;
	const float64 neg_inf   = (float64)(-1e30f);
	const float64 mask_cut  = (float64)(-1e20f);
	const float64 fzero     = (float64)0.0f;
	const bfloat128 bzero   = (bfloat128)0;

	for (int r = start[0]; r < end[0]; ++r) {
		const int qb    = go_imod(r, B_q);
		const int q_tok = q_tile_off + qb;
		const int q_pos = start_pos + q_tok;

		int k_lim = kv_len - kv_tile_off;
		if (causal) {
			const int c_lim = q_pos - kv_tile_off + 1;
			if (c_lim < k_lim) k_lim = c_lim;
		}
		if (k_lim > B_kv) k_lim = B_kv;

		const float __global *m_p = (const float __global *)gen_addr((int5){0, r, 0, 0, 0}, m_vec);
		const float __global *l_p = (const float __global *)gen_addr((int5){0, r, 0, 0, 0}, l_vec);

		if (k_lim <= 0) {
			for (int c128 = 0; c128 < n128; ++c128)
				v_bf16_st_tnsr((int5){c128 << 7, r, 0, 0, 0}, p_tile, bzero);
			if (is_first) {
				v_f32_st_tnsr((int5){0, r, 0, 0, 0}, m_vec,     neg_inf);
				v_f32_st_tnsr((int5){0, r, 0, 0, 0}, l_vec,     fzero);
				v_f32_st_tnsr((int5){0, r, 0, 0, 0}, alpha_vec, fzero);
			} else {
				v_f32_st_tnsr((int5){0, r, 0, 0, 0}, alpha_vec, (float64)1.0f);
			}
			continue;
		}

		/* Pass 1: scaled (+ masked) row maximum over valid keys [0, k_lim) */
		float64 vmax = neg_inf;
		const int64 vlim = (int64)k_lim;
		const float64 vscale = (float64)scale;
		for (int c128 = 0; c128 < n128; ++c128) {
			const int col = c128 << 7;
			float64 s0 = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, s_tile) * vscale;
			float64 s1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, s_tile) * vscale;
			if (mask_mode == 1) {
				const float64 mk0 = v_f32_max_b(v_f32_ld_tnsr_b((int5){kv_tile_off + col,      q_tok, 0, 0, 0}, mask_t), neg_inf);
				const float64 mk1 = v_f32_max_b(v_f32_ld_tnsr_b((int5){kv_tile_off + col + 64, q_tok, 0, 0, 0}, mask_t), neg_inf);
				s0 = v_f32_max_b(s0 + mk0, neg_inf);
				s1 = v_f32_max_b(s1 + mk1, neg_inf);
			} else if (mask_mode == 2) {
				const float128 eo  = v_convert_f16_to_f32_all_b(
					v_f16_ld_tnsr_b((int5){kv_tile_off + col, q_tok, 0, 0, 0}, mask_t));
				const float128 lin = go_eo_to_lin128(eo);
				const float64 mk0 = v_f32_max_b(lin.v1, neg_inf);
				const float64 mk1 = v_f32_max_b(lin.v2, neg_inf);
				s0 = v_f32_max_b(s0 + mk0, neg_inf);
				s1 = v_f32_max_b(s1 + mk1, neg_inf);
			}
			const float64 m0 = v_f32_sel_less_i32_b(lane + (int64)col,        vlim, s0, neg_inf);
			const float64 m1 = v_f32_sel_less_i32_b(lane + (int64)(col + 64), vlim, s1, neg_inf);
			vmax = v_f32_max_b(vmax, v_f32_max_b(m0, m1));
		}
		const float64 rmax_v = go_reduce_max(vmax);

		const float m_old_s = is_first ? -1e30f : *m_p;
		const float l_old_s = is_first ? 0.0f   : *l_p;
		const float64 vmold = (float64)m_old_s;
		const float64 vlold = (float64)l_old_s;
		const float64 vmnew = v_f32_max_b(vmold, rmax_v);
		const float64 valpha = is_first ? fzero : v_f32_sel_grt_f32_b(vlold, fzero, go_exp(vmold - vmnew), fzero);

		/* Pass 2: exp(s*scale + mask - m_new), sum, and cast -> BF16 P tile in SRAM */
		float64 lsum = fzero;
		for (int c128 = 0; c128 < n128; ++c128) {
			const int col = c128 << 7;
			float64 s0 = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, s_tile) * vscale;
			float64 s1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, s_tile) * vscale;
			if (mask_mode == 1) {
				const float64 mk0 = v_f32_max_b(v_f32_ld_tnsr_b((int5){kv_tile_off + col,      q_tok, 0, 0, 0}, mask_t), neg_inf);
				const float64 mk1 = v_f32_max_b(v_f32_ld_tnsr_b((int5){kv_tile_off + col + 64, q_tok, 0, 0, 0}, mask_t), neg_inf);
				s0 = v_f32_max_b(s0 + mk0, neg_inf);
				s1 = v_f32_max_b(s1 + mk1, neg_inf);
			} else if (mask_mode == 2) {
				const float128 eo  = v_convert_f16_to_f32_all_b(
					v_f16_ld_tnsr_b((int5){kv_tile_off + col, q_tok, 0, 0, 0}, mask_t));
				const float128 lin = go_eo_to_lin128(eo);
				const float64 mk0 = v_f32_max_b(lin.v1, neg_inf);
				const float64 mk1 = v_f32_max_b(lin.v2, neg_inf);
				s0 = v_f32_max_b(s0 + mk0, neg_inf);
				s1 = v_f32_max_b(s1 + mk1, neg_inf);
			}
			float64 e0 = go_exp(s0 - vmnew);
			float64 e1 = go_exp(s1 - vmnew);
			if (mask_mode != 0) {
				e0 = v_f32_sel_grt_f32_b(s0, mask_cut, e0, fzero);
				e1 = v_f32_sel_grt_f32_b(s1, mask_cut, e1, fzero);
			}
			const float64 p0 = v_f32_sel_less_i32_b(lane + (int64)col,        vlim, e0, fzero);
			const float64 p1 = v_f32_sel_less_i32_b(lane + (int64)(col + 64), vlim, e1, fzero);
			lsum = lsum + p0 + p1;
			const float128 eo = go_lin128_to_eo(p0, p1);
			v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, p_tile, v_convert_f32_to_bf16_all_b(eo));
		}
		const float64 ltile_v = go_reduce_add(lsum);
		const float64 vlnew = v_f32_mac_b(valpha, vlold, ltile_v);

		v_f32_st_tnsr((int5){0, r, 0, 0, 0}, m_vec,     vmnew);
		v_f32_st_tnsr((int5){0, r, 0, 0, 0}, l_vec,     vlnew);
		v_f32_st_tnsr((int5){0, r, 0, 0, 0}, alpha_vec, valpha);
	}
}
