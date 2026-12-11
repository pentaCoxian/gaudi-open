#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_fa2_rescale_acc.c — Online O_acc rescale + final normalization writeback to HBM (24 TPCs, lookup=0).
 *
 *   t0: pv_tile   FP32 [D, M_tot]        (in,  SRAM, output of MME P @ V)
 *   t1: o_acc     FP32 [D, M_tot]        (inout, SRAM)
 *   t2: alpha_vec FP32 [M_tot]           (in,  SRAM)
 *   t3: l_vec     FP32 [M_tot]           (in,  SRAM)
 *   t4: o_hbm     FP32 [D, n_q, q_len] (o_head_major=0) or [D, q_len, n_q] (o_head_major=1)
 *
 * Index space: [M_tot, 1] where M_tot = n_q * B_q.
 */
void main(tensor pv_tile, tensor o_acc, tensor alpha_vec, tensor l_vec, tensor o_hbm,
	  int D, int B_q, int gqa, int q_tile_off, int q_len, int is_first, int is_last, int o_head_major)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n64    = (D + 63) >> 6;
	const int gqa_bq = gqa * B_q;

	for (int r = start[0]; r < end[0]; ++r) {
		const float __global *a_p = (const float __global *)gen_addr((int5){r, 0, 0, 0, 0}, alpha_vec);
		const float alpha = *a_p;
		const float64 valpha = (float64)alpha;

		int h_q = 0, q_tok = 0;
		float inv_l = 0.0f;
		if (is_last) {
			const int h_kv = go_idiv(r, gqa_bq);
			const int rem  = r - h_kv * gqa_bq;
			const int g    = go_idiv(rem, B_q);
			const int qb   = rem - g * B_q;
			h_q   = h_kv * gqa + g;
			q_tok = q_tile_off + qb;
			if (q_tok >= q_len) continue;
			const float __global *l_p = (const float __global *)gen_addr((int5){r, 0, 0, 0, 0}, l_vec);
			const float lv = *l_p;
			inv_l = (lv > 1e-30f) ? go_rcp_s(lv) : 0.0f;
		}
		const float64 vinv_l = (float64)inv_l;

		for (int c64 = 0; c64 < n64; ++c64) {
			const int col = c64 << 6;
			const float64 pv = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, pv_tile);
			float64 acc;
			if (is_first) {
				acc = pv;
			} else {
				const float64 prev = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, o_acc);
				acc = v_f32_mac_b(prev, valpha, pv);
			}
			if (is_last) {
				const int d1 = o_head_major ? q_tok : h_q;
				const int d2 = o_head_major ? h_q   : q_tok;
				v_f32_st_tnsr((int5){col, d1, d2, 0, 0}, o_hbm, acc * vinv_l);
			} else {
				v_f32_st_tnsr((int5){col, r, 0, 0, 0}, o_acc, acc);
			}
		}
	}
}
