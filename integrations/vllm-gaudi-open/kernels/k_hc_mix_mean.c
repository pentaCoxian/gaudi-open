#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_hc_mix_mean.c — Fused 4-stream hyper-connection sigmoid mix + mean on Gaudi2.
 *   in : up_out  bf16 [N, 4*H]  (TPC dims [4*H, N])
 *        Hn      bf16 [N, 4*H]  (TPC dims [4*H, N])
 *   out: x       bf16 [N, H]    (TPC dims [H, N])
 * Index space: [H / 128, N]
 */
void main(tensor up_out, tensor Hn, tensor out)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(out, 0);
	const float64 quarter = 0.25f;

	for (int n = start[1]; n < end[1]; ++n) {
		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			float64 a1 = 0.0f, a2 = 0.0f;
			for (int s = 0; s < 4; ++s) {
				const int5 c = {s * H + col, n, 0, 0, 0};
				const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, up_out));
				const float128 h = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, Hn));
				a1 = v_f32_mac_b(q4_sigmoid(u.v1), h.v1, a1);
				a2 = v_f32_mac_b(q4_sigmoid(u.v2), h.v2, a2);
			}
			float128 acc;
			acc.v1 = a1 * quarter;
			acc.v2 = a2 * quarter;
			v_bf16_st_tnsr((int5){col, n, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(acc));
		}
	}
}
