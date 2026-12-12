#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_embed_norm.c — Fused embedding lookup + RMSNorm(2048, 1+w) for Qwen4 MTP pre-FC.
 *   in : tok_ids i32  [stride, N]  (stride=1 for packed [N], stride=64 for k_argmax_p2 output!)
 *        emb     bf16 [V, 2048]    (TPC dims [2048, V])
 *        w1p     bf16 [2048]       (TPC dims [2048], pre-added 1 + weight)
 *   out: out     bf16 [N, 2048]    (TPC dims [2048, N])
 * Index space: [N, 1]
 */
void main(tensor tok_ids, tensor emb, tensor w1p, tensor out)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(emb, 0); /* 2048 */
	const int nv = H >> 7;              /* 16 */
	const float inv_H = 1.0f / (float)H;
	const float eps = 1e-6f;

	for (int n = start[0]; n < end[0]; ++n) {
		const int tid = *(int __global *)gen_addr((int5){0, n, 0, 0, 0}, tok_ids);
		float64 acc = 0.0f;
		for (int t = 0; t < nv; ++t) {
			const int col = t << 7;
			const float128 xf = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){col, tid, 0, 0, 0}, emb));
			acc = v_f32_mac_b(xf.v1, xf.v1, acc);
			acc = v_f32_mac_b(xf.v2, xf.v2, acc);
		}
		const float64 sum_v = q4_reduce_add(acc);
		const float64 ms = v_f32_mac_b(sum_v, (float64)inv_H, (float64)eps);
		const float64 inv_rms = q4_rsqrt(ms);

		for (int t = 0; t < nv; ++t) {
			const int col = t << 7;
			const float128 xf = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){col, tid, 0, 0, 0}, emb));
			const float128 wf = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w1p));
			float128 yf;
			yf.v1 = (xf.v1 * inv_rms) * wf.v1;
			yf.v2 = (xf.v2 * inv_rms) * wf.v2;
			v_bf16_st_tnsr((int5){col, n, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(yf));
		}
	}
}
