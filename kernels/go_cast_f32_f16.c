#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_cast_f32_f16.c — 2D F32 -> FP16 cast with optional lossless per-row dynamic scaling (24 TPCs).
 *   in : src    f32  [ne0, rows]
 *   out: dst    fp16 [ne0, rows]
 *        scales f32  [1, rows]  (written only when use_scale != 0: 1.0f if max<=32768 else max/32768)
 *   srf[0]: ne0
 *   srf[1]: use_scale (0 = exact IEEE F16 cast, 1 = per-row dynamic scale to prevent F16 overflow!)
 * Index space: [rows, 1]
 */
void main(tensor src, tensor dst, tensor scales, int ne0, int use_scale)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int n128 = (ne0 + 127) >> 7;
	const int64 lane = (int64)V_LANE_ID_32;

	for (int r = start[0]; r < end[0]; ++r) {
		float64 v_inv_sc = 1.0f;
		if (use_scale) {
			float64 rmax_v = 0.0f;
			const int n64 = (ne0 + 63) >> 6;
			for (int v = 0; v < n64; ++v) {
				const int col = v << 6;
				const float64 x = v_f32_abs_b(v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, src));
				const float64 xm = v_f32_sel_less_i32_b(col + lane, ne0, x, (float64)0.0f);
				rmax_v = v_f32_max_b(rmax_v, xm);
			}
			const float64 M = go_reduce_max(rmax_v);
			const float64 sc = v_f32_sel_grt_f32_b(M, (float64)32768.0f, M * (float64)(1.0f / 32768.0f), (float64)1.0f);
			v_inv_sc = v_f32_sel_grt_f32_b(M, (float64)32768.0f, go_rcp(sc), (float64)1.0f);
			v_f32_st_tnsr((int5){0, r, 0, 0, 0}, scales, sc);
		}
		for (int t = 0; t < n128; ++t) {
			const int col = t << 7;
			const float64 v0 = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, src) * v_inv_sc;
			const float64 v1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, src) * v_inv_sc;
			const float128 eo = go_lin128_to_eo(v0, v1);
			v_f16_st_tnsr((int5){col, r, 0, 0, 0}, dst, v_convert_f32_to_f16_all_b(eo));
		}
	}
}
