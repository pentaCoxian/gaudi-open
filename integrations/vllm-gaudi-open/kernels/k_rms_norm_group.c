#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_rms_norm_group.c — Per-group RMSNorm with pre-added (1 + weight) for Qwen4 HyperConnection & PLE.
 *   in : x    bf16 [N, G*H]   (TPC dims [G*H, N], H = 2048, G = 4 -> 8192)
 *        w1p  bf16 [G*H]      (TPC dims [G*H])
 *   out: out  bf16 [N, G*H]   (TPC dims [G*H, N])
 *   srf[0]: group_dim (H, e.g. 2048, multiple of 128)
 * Index space: [G, N]
 */
void main(tensor x, tensor w1p, tensor out, int group_dim)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int nv = group_dim >> 7; /* H / 128 */
	const float inv_H = 1.0f / (float)group_dim;
	const float eps = 1e-6f;

	for (int n = start[1]; n < end[1]; ++n) {
		for (int g = start[0]; g < end[0]; ++g) {
			const int base = g * group_dim;
			float64 acc = 0.0f;
			for (int t = 0; t < nv; ++t) {
				const int col = base + (t << 7);
				const float128 xf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){col, n, 0, 0, 0}, x));
				acc = v_f32_mac_b(xf.v1, xf.v1, acc);
				acc = v_f32_mac_b(xf.v2, xf.v2, acc);
			}
			const float64 sum_v = q4_reduce_add(acc);
			const float64 ms = v_f32_mac_b(sum_v, (float64)inv_H, (float64)eps);
			const float64 inv_rms = q4_rsqrt(ms);

			for (int t = 0; t < nv; ++t) {
				const int col = base + (t << 7);
				const float128 xf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){col, n, 0, 0, 0}, x));
				const float128 wf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w1p));
				float128 yf;
				yf.v1 = (xf.v1 * inv_rms) * wf.v1;
				yf.v2 = (xf.v2 * inv_rms) * wf.v2;
				v_bf16_st_tnsr((int5){col, n, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(yf));
			}
		}
	}
}
