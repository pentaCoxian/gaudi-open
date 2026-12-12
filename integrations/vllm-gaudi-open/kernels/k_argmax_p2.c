#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_argmax_p2.c — Stage 2 argmax reduction across P <= 64 partial chunks -> final token id [N].
 *   in : part_val f32 [N, P]  (TPC dims [P, N])
 *        part_idx i32 [N, P]  (TPC dims [P, N])
 *   out: tok_out  i32 [N]     (TPC dims [N])
 * Index space: [N]
 */
#define NEG_INF (-3.0e38f)
#define BIG 0x7fffffff

void main(tensor part_val, tensor part_idx, tensor tok_out, int P)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int64 lane = (int64)V_LANE_ID_32;

	for (int n = start[0]; n < end[0]; ++n) {
		float64 pv = NEG_INF;
		int64 pi = BIG;
		for (int p = 0; p < P; ++p) {
			const float64 v = v_f32_ld_tnsr_b((int5){0, p, n, 0, 0}, part_val);
			const int64   i = v_i32_ld_tnsr_b((int5){0, p, n, 0, 0}, part_idx);
			pv = v_f32_sel_eq_i32_b(lane, p, v, pv);
			pi = v_i32_sel_eq_i32_b(lane, p, i, pi);
		}
		const float64 M = q4_reduce_max(pv);
		const int64 cand = v_i32_sel_eq_f32_b(pv, M, pi, BIG);
		const int64 I = q4_reduce_min_i32(cand);
		/* tok_out has TPC dims [64, N] (256B per row -> zero cross-TPC clobbering!) */
		v_i32_st_tnsr((int5){0, n, 0, 0, 0}, tok_out, I);
	}
}
