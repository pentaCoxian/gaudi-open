#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_silu_scale.c — HyperConnection down activation: SiLU(z[:, :256] * 0.25) + optional ij copy z[:, 256:260].
 *   in : z         bf16 [N, C]     (TPC dims [C, N], C = 260 if has_ij else 256)
 *   out: down_act  bf16 [N, 256]   (TPC dims [256, N])
 *        ij        bf16 [N, 4]     (TPC dims [4, N], written only if has_ij != 0)
 *   srf[0]: has_ij (0 or 1)
 * Index space: [N]
 */
void main(tensor z, tensor down_act, tensor ij, int has_ij)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float64 q = 0.25f;

	for (int n = start[0]; n < end[0]; ++n) {
		for (int t = 0; t < 2; ++t) {
			const int col = t << 7;
			const float128 xf = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){col, n, 0, 0, 0}, z));
			const float64 a1 = xf.v1 * q;
			const float64 a2 = xf.v2 * q;
			float128 yf;
			yf.v1 = a1 * q4_sigmoid(a1);
			yf.v2 = a2 * q4_sigmoid(a2);
			v_bf16_st_tnsr((int5){col, n, 0, 0, 0}, down_act, v_convert_f32_to_bf16_all_b(yf));
		}
		if (has_ij) {
			const bfloat128 iv = v_bf16_ld_tnsr_b((int5){256, n, 0, 0, 0}, z);
			v_bf16_st_tnsr((int5){0, n, 0, 0, 0}, ij, iv);
		}
	}
}
