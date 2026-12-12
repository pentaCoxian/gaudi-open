#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_moe_route.c — Top-8 softmax routing + shared-expert sigmoid gate directly from BF16 MME logits.
 *   in : z    bf16 [N, 257]   (TPC dims [257, N], cols 0..255 routed, col 256 shared gate)
 *   out: ids  i32  [N, 9]     (TPC dims [9, N], top-8 ids then 256)
 *        wts  f32  [N, 9]     (TPC dims [9, N], normalized softmax over top-8 then sigmoid(z[:, 256]))
 * Index space: [N]
 */
#define NEG_INF (-3.0e38f)
#define BIG 0x7fffffff

void main(tensor z, tensor ids, tensor wts)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int K = 8;
	const int E = 256;
	const int64 lane = (int64)V_LANE_ID_32;
	const int64 id0 = lane << 1;         /* 0, 2, ..., 126 */
	const int64 id1 = id0 + 1;           /* 1, 3, ..., 127 */
	const int64 id2 = id0 + 128;         /* 128, 130, ..., 254 */
	const int64 id3 = id1 + 128;         /* 129, 131, ..., 255 */

	for (int n = start[0]; n < end[0]; ++n) {
		const float128 b0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, n, 0, 0, 0}, z));
		const float128 b1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, n, 0, 0, 0}, z));
		const float128 b2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){256, n, 0, 0, 0}, z));
		float64 v0 = b0.v1, v1 = b0.v2, v2 = b1.v1, v3 = b1.v2;
		float64 resv = NEG_INF;
		int64 resi = 0;
		float64 m0 = 0.0f;

		for (int t = 0; t < K; ++t) {
			const float64 m = v_f32_max_b(v_f32_max_b(v0, v1), v_f32_max_b(v2, v3));
			const float64 M = q4_reduce_max(m);
			const int64 c0 = v_i32_sel_eq_f32_b(v0, M, id0, BIG);
			const int64 c1 = v_i32_sel_eq_f32_b(v1, M, id1, BIG);
			const int64 c2 = v_i32_sel_eq_f32_b(v2, M, id2, BIG);
			const int64 c3 = v_i32_sel_eq_f32_b(v3, M, id3, BIG);
			const int64 I = q4_reduce_min_i32(v_i32_min_b(v_i32_min_b(c0, c1), v_i32_min_b(c2, c3)));
			v0 = v_f32_sel_eq_i32_b(id0, I, NEG_INF, v0);
			v1 = v_f32_sel_eq_i32_b(id1, I, NEG_INF, v1);
			v2 = v_f32_sel_eq_i32_b(id2, I, NEG_INF, v2);
			v3 = v_f32_sel_eq_i32_b(id3, I, NEG_INF, v3);
			resv = v_f32_sel_eq_i32_b(lane, t, M, resv);
			resi = v_i32_sel_eq_i32_b(lane, t, I, resi);
			if (t == 0) m0 = M;
		}
		float64 e = v_exp_cephes_f32(resv - m0);
		e = v_f32_sel_less_i32_b(lane, K, e, 0.0f);
		const float64 s = q4_reduce_add(e);
		float64 w = e * q4_rcp(s);
		const float64 g = q4_reduce_max(v_f32_sel_eq_i32_b(lane, 0, b2.v1, NEG_INF));
		w = v_f32_sel_eq_i32_b(lane, K, q4_sigmoid(g), w);
		resi = v_i32_sel_eq_i32_b(lane, K, E, resi);
		v_i32_st_tnsr((int5){0, n, 0, 0, 0}, ids, resi);
		v_f32_st_tnsr((int5){0, n, 0, 0, 0}, wts, w);
	}
}
