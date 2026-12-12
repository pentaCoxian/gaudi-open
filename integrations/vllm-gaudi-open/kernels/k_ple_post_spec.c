#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_ple_post_spec.c — Layer 1 PLE post-projection with multi-slot per-token state snapshots!
 *   For t = 0..T-1, reads 9 frames from prev_slot (= init_slots[b] for t==0, else dst_slots[b*T+t-1])
 *   and writes the shifted 9 frames to dst_slots[b*T + t] for zero-copy speculative rollback.
 *
 *   in : Hs          bf16 [B*T, 4*H]        (TPC dims [4*H, B*T])
 *        key_in      bf16 [B*T, 4*H]        (TPC dims [4*H, B*T])
 *        val_in      bf16 [B*T, H]          (TPC dims [H, B*T])
 *        nk_w1p      bf16 [4*H]             (TPC dims [4*H])
 *        nq_w1p      bf16 [4*H]             (TPC dims [4*H])
 *        nc_w1p      bf16 [4*H]             (TPC dims [4*H])
 *        conv_w_T    bf16 [4, 4*H]          (TPC dims [4*H, 4])
 *        pconv_cache bf16 [slots, 9, 4*H]   (TPC dims [4*H, 9, slots])
 *        init_slots  i32  [B]               (TPC dims [B])
 *        dst_slots   i32  [B*T]             (TPC dims [B*T])
 *   out: Hs_out      bf16 [B*T, 4*H]        (may alias Hs)
 *   srf[0]: T (K + 1, e.g. 4)
 * Index space: [4, B]
 */
void main(tensor Hs, tensor key_in, tensor val_in,
	  tensor nk_w1p, tensor nq_w1p, tensor nc_w1p,
	  tensor conv_w_T, tensor pconv_cache,
	  tensor init_slots, tensor dst_slots, tensor Hs_out,
	  int T)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(val_in, 0); /* 2048 */
	const int nv = H >> 7;                 /* 16 */
	const float inv_H = 1.0f / (float)H;
	const float inv_sqrt_H = 1.0f / 45.254833995939045f;
	const float eps = 1e-6f;

	for (int b = start[1]; b < end[1]; ++b) {
		const int init_slot = *(int __global *)gen_addr((int5){b, 0, 0, 0, 0}, init_slots);
		for (int s = start[0]; s < end[0]; ++s) {
			const int base = s * H;
			int prev_slot = init_slot;

			for (int t = 0; t < T; ++t) {
				const int row = b * T + t;
				const int cur_slot = *(int __global *)gen_addr((int5){row, 0, 0, 0, 0}, dst_slots);

				float64 sk = 0.0f, sq = 0.0f;
				for (int j = 0; j < nv; ++j) {
					const int col = base + (j << 7);
					const float128 kf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, key_in));
					const float128 qf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, Hs));
					sk = v_f32_mac_b(kf.v1, kf.v1, sk);
					sk = v_f32_mac_b(kf.v2, kf.v2, sk);
					sq = v_f32_mac_b(qf.v1, qf.v1, sq);
					sq = v_f32_mac_b(qf.v2, qf.v2, sq);
				}
				const float64 inv_rk = q4_rsqrt(
					v_f32_mac_b(q4_reduce_add(sk), (float64)inv_H, (float64)eps));
				const float64 inv_rq = q4_rsqrt(
					v_f32_mac_b(q4_reduce_add(sq), (float64)inv_H, (float64)eps));

				float64 dp = 0.0f;
				for (int j = 0; j < nv; ++j) {
					const int col = base + (j << 7);
					const float128 kf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, key_in));
					const float128 wk = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, nk_w1p));
					const float128 qf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, Hs));
					const float128 wq = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, nq_w1p));
					dp = v_f32_mac_b((kf.v1 * inv_rk) * wk.v1, (qf.v1 * inv_rq) * wq.v1, dp);
					dp = v_f32_mac_b((kf.v2 * inv_rk) * wk.v2, (qf.v2 * inv_rq) * wq.v2, dp);
				}
				const float64 g_raw = q4_reduce_add(dp) * (float64)inv_sqrt_H;
				const float64 g_abs = v_f32_max_b(v_f32_abs_b(g_raw), (float64)eps);
				const float64 g_sqrt = q4_sqrt(g_abs);
				const float64 g_sgn = v_f32_sel_less_f32_b(g_raw, (float64)0.0f, -g_sqrt, g_sqrt);
				const float64 g_sig = q4_sigmoid(g_sgn);

				float64 sgv = 0.0f;
				for (int j = 0; j < nv; ++j) {
					const float128 vf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){j << 7, row, 0, 0, 0}, val_in));
					const float64 gv1 = vf.v1 * g_sig;
					const float64 gv2 = vf.v2 * g_sig;
					sgv = v_f32_mac_b(gv1, gv1, sgv);
					sgv = v_f32_mac_b(gv2, gv2, sgv);
				}
				const float64 inv_rgv = q4_rsqrt(
					v_f32_mac_b(q4_reduce_add(sgv), (float64)inv_H, (float64)eps));

				for (int j = 0; j < nv; ++j) {
					const int col = base + (j << 7);
					const float128 vf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){j << 7, row, 0, 0, 0}, val_in));
					const float128 wc = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, nc_w1p));
					const float64 gv1 = vf.v1 * g_sig;
					const float64 gv2 = vf.v2 * g_sig;
					float128 gvn_f;
					gvn_f.v1 = (gv1 * inv_rgv) * wc.v1;
					gvn_f.v2 = (gv2 * inv_rgv) * wc.v2;
					const bfloat128 gvn_b = v_convert_f32_to_bf16_all_b(gvn_f);
					const float128 gvn = v_convert_bf16_to_f32_all_b(gvn_b);

					const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){col, 0, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){col, 1, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){col, 2, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){col, 3, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){col, 4, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){col, 5, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){col, 6, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){col, 7, prev_slot, 0, 0}, pconv_cache);
					const bfloat128 b8 = v_bf16_ld_tnsr_b((int5){col, 8, prev_slot, 0, 0}, pconv_cache);

					const float128 s0 = v_convert_bf16_to_f32_all_b(b0);
					const float128 s3 = v_convert_bf16_to_f32_all_b(b3);
					const float128 s6 = v_convert_bf16_to_f32_all_b(b6);
					const float128 cw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, conv_w_T));
					const float128 cw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, conv_w_T));
					const float128 cw2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, conv_w_T));
					const float128 cw3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, conv_w_T));

					float64 c1 = s0.v1 * cw0.v1;
					float64 c2 = s0.v2 * cw0.v2;
					c1 = v_f32_mac_b(s3.v1, cw1.v1, c1);
					c2 = v_f32_mac_b(s3.v2, cw1.v2, c2);
					c1 = v_f32_mac_b(s6.v1, cw2.v1, c1);
					c2 = v_f32_mac_b(s6.v2, cw2.v2, c2);
					c1 = v_f32_mac_b(gvn.v1, cw3.v1, c1);
					c2 = v_f32_mac_b(gvn.v2, cw3.v2, c2);

					v_bf16_st_tnsr((int5){col, 0, cur_slot, 0, 0}, pconv_cache, b1);
					v_bf16_st_tnsr((int5){col, 1, cur_slot, 0, 0}, pconv_cache, b2);
					v_bf16_st_tnsr((int5){col, 2, cur_slot, 0, 0}, pconv_cache, b3);
					v_bf16_st_tnsr((int5){col, 3, cur_slot, 0, 0}, pconv_cache, b4);
					v_bf16_st_tnsr((int5){col, 4, cur_slot, 0, 0}, pconv_cache, b5);
					v_bf16_st_tnsr((int5){col, 5, cur_slot, 0, 0}, pconv_cache, b6);
					v_bf16_st_tnsr((int5){col, 6, cur_slot, 0, 0}, pconv_cache, b7);
					v_bf16_st_tnsr((int5){col, 7, cur_slot, 0, 0}, pconv_cache, b8);
					v_bf16_st_tnsr((int5){col, 8, cur_slot, 0, 0}, pconv_cache, gvn_b);

					float128 hs = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, Hs));
					hs.v1 = hs.v1 + gv1 + (c1 * q4_sigmoid(c1));
					hs.v2 = hs.v2 + gv2 + (c2 * q4_sigmoid(c2));
					v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, Hs_out, v_convert_f32_to_bf16_all_b(hs));
				}
				prev_slot = cur_slot;
			}
		}
	}
}
