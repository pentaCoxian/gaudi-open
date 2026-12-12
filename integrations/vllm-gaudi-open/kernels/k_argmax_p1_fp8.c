#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_argmax_p1_fp8.c — Stage 1 parallel argmax over FP8-MME logits [N, V] with per-row even/odd scales ws_eo [V].
 *   Note: xsc[n] > 0 is strictly positive per row, so multiplying by ws_eo[col] alone yields the exact argmax!
 *   in : logits   bf16 [N, V]       (TPC dims [V, N])
 *        ws_eo    f32  [V]          (TPC dims [V], even/odd per 128 matching v_convert_bf16_to_f32_all_b)
 *   out: part_val f32  [N, P]       (TPC dims [64, P, N])
 *        part_idx i32  [N, P]       (TPC dims [64, P, N])
 *   srf[0]: chunk_vecs (e.g. 81 -> 24 chunks cover 248320)
 * Index space: [P, N]
 */
#define NEG_INF (-3.0e38f)
#define BIG 0x7fffffff

void main(tensor logits, tensor ws_eo, tensor part_val, tensor part_idx, int chunk_vecs)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int V = get_dim_size(logits, 0);
	const int64 lane = (int64)V_LANE_ID_32;
	const int64 l_ev = lane << 1;
	const int64 l_od = l_ev + 1;

	for (int n = start[1]; n < end[1]; ++n) {
		for (int p = start[0]; p < end[0]; ++p) {
			const int v0 = p * chunk_vecs;
			int v1 = v0 + chunk_vecs;
			const int max_v = (V + 127) >> 7;
			if (v1 > max_v) v1 = max_v;

			float64 best_v = NEG_INF;
			int64 best_i = BIG;
			for (int vi = v0; vi < v1; ++vi) {
				const int base = vi << 7;
				const float128 xf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){base, n, 0, 0, 0}, logits));
				const float64 wse = v_f32_ld_tnsr_b((int5){base, 0, 0, 0, 0}, ws_eo);
				const float64 wso = v_f32_ld_tnsr_b((int5){base + 64, 0, 0, 0, 0}, ws_eo);
				const float64 se = xf.v1 * wse;
				const float64 so = xf.v2 * wso;
				const int64 i_ev = base + l_ev;
				const int64 i_od = base + l_od;
				const float64 ve = v_f32_sel_less_i32_b(i_ev, V, se, NEG_INF);
				const float64 vo = v_f32_sel_less_i32_b(i_od, V, so, NEG_INF);

				const int64 gt_e = v_i32_sel_grt_f32_b(ve, best_v, 1, 0);
				best_i = v_i32_sel_eq_i32_b(gt_e, 1, i_ev, best_i);
				best_v = v_f32_sel_eq_i32_b(gt_e, 1, ve, best_v);

				const int64 gt_o = v_i32_sel_grt_f32_b(vo, best_v, 1, 0);
				best_i = v_i32_sel_eq_i32_b(gt_o, 1, i_od, best_i);
				best_v = v_f32_sel_eq_i32_b(gt_o, 1, vo, best_v);
			}
			const float64 M = q4_reduce_max(best_v);
			const int64 cand = v_i32_sel_eq_f32_b(best_v, M, best_i, BIG);
			const int64 I = q4_reduce_min_i32(cand);
			v_f32_st_tnsr((int5){0, p, n, 0, 0}, part_val, M);
			v_i32_st_tnsr((int5){0, p, n, 0, 0}, part_idx, I);
		}
	}
}
