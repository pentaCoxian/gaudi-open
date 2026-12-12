#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_mtp_fuse_add.c — Combine projected hidden streams [N, 8192] + replicated projected embedding [N, 2048].
 *   Hm[n, s*2048 + c] = h[n, s*2048 + c] + e[n, c]  for s = 0..3.
 *   in : h_in bf16 [N, 8192]  (TPC dims [8192, N])
 *        e_in bf16 [N, 2048]  (TPC dims [2048, N])
 *   out: Hm   bf16 [N, 8192]  (TPC dims [8192, N])
 * Index space: [16, N]
 */
void main(tensor h_in, tensor e_in, tensor Hm)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(e_in, 0); /* 2048 */

	for (int n = start[1]; n < end[1]; ++n) {
		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			const float128 ef = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){col, n, 0, 0, 0}, e_in));
			for (int s = 0; s < 4; ++s) {
				const int scol = s * H + col;
				const float128 hf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){scol, n, 0, 0, 0}, h_in));
				float128 yf;
				yf.v1 = hf.v1 + ef.v1;
				yf.v2 = hf.v2 + ef.v2;
				v_bf16_st_tnsr((int5){scol, n, 0, 0, 0}, Hm, v_convert_f32_to_bf16_all_b(yf));
			}
		}
	}
}
