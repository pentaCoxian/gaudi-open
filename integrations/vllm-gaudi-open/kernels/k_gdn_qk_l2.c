#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_qk_l2.c — L2-normalize GDN q (* 1/sqrt(128)) and k per key head + compute k.q in FP32.
 *   in : qkv_conv bf16 [N, 8192]       (TPC dims [8192, N]: q[0..2047] | k[2048..4095] | v[4096..8191])
 *   out: kq       bf16 [N, 16, 2, 128] (TPC dims [128, 2, 16, N]: [0]=k_norm, [1]=q_norm*scale)
 *        kdq      f32  [N, 16]         (TPC dims [16, N])
 * Index space: [16, N]
 */
void main(tensor qkv_conv, tensor kq, tensor kdq)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float64 eps = 1e-6f;
	const float64 q_scale = 0.08838834764831845f; /* 1 / sqrt(128) */

	for (int n = start[1]; n < end[1]; ++n) {
		for (int kh = start[0]; kh < end[0]; ++kh) {
			const int q_col = kh << 7;
			const int k_col = 2048 + q_col;
			const float128 qf = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){q_col, n, 0, 0, 0}, qkv_conv));
			const float128 kf = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){k_col, n, 0, 0, 0}, qkv_conv));

			const float64 qs = q4_reduce_add(v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2)) + eps;
			const float64 ks = q4_reduce_add(v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2)) + eps;
			const float64 qinv = q4_rsqrt(qs) * q_scale;
			const float64 kinv = q4_rsqrt(ks);

			float128 qn, kn;
			qn.v1 = qf.v1 * qinv;
			qn.v2 = qf.v2 * qinv;
			kn.v1 = kf.v1 * kinv;
			kn.v2 = kf.v2 * kinv;

			const float64 dot = q4_reduce_add(v_f32_mac_b(kn.v1, qn.v1, kn.v2 * qn.v2));
			/* kdq has TPC dims [1, 16, N] so lane 0 writes kdq[n, kh] */
			v_f32_st_tnsr((int5){0, kh, n, 0, 0}, kdq, dot);

			v_bf16_st_tnsr((int5){0, 0, kh, n, 0}, kq, v_convert_f32_to_bf16_all_b(kn));
			v_bf16_st_tnsr((int5){0, 1, kh, n, 0}, kq, v_convert_f32_to_bf16_all_b(qn));
		}
	}
}
