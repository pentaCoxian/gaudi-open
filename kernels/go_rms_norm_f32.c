#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_rms_norm_f32.c — Generic GGML_OP_RMS_NORM (mode=0) & GGML_OP_NORM LayerNorm (mode=1) in F32.
 *   Handles arbitrary ne0 with exact lane masking (0 LUTs, 24 TPCs).
 *   in : src f32 [ne0, rows]
 *   out: dst f32 [ne0, rows]
 *   srf[0]: ne0
 *   srf[1]: eps_bits (float bitcast)
 *   srf[2]: mode (0=RMSNorm, 1=LayerNorm)
 * Index space: [rows, 1]
 */
void main(tensor src, tensor dst, int ne0, int eps_bits, int mode)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int nv = (ne0 + 63) >> 6;
	const float eps = go_u32_as_f32((unsigned int)eps_bits);
	const float inv_n = go_rcp_s((float)ne0);
	const int64 lane = (int64)V_LANE_ID_32;

	for (int r = start[0]; r < end[0]; ++r) {
		float64 mean = 0.0f;
		if (mode == 1) {
			float64 acc_m = 0.0f;
			for (int v = 0; v < nv; ++v) {
				const int col = v << 6;
				const float64 x = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, src);
				const float64 xm = v_f32_sel_less_i32_b(col + lane, ne0, x, (float64)0.0f);
				acc_m = acc_m + xm;
			}
			mean = go_reduce_add(acc_m) * (float64)inv_n;
		}

		float64 acc_s = 0.0f;
		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			const float64 x = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, src);
			const float64 d = v_f32_sel_less_i32_b(col + lane, ne0, x - mean, (float64)0.0f);
			acc_s = v_f32_mac_b(d, d, acc_s);
		}
		const float64 var = v_f32_mac_b(go_reduce_add(acc_s), (float64)inv_n, (float64)eps);
		const float64 inv_s = go_rsqrt(var);

		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			const float64 x = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, src);
			const float64 y = (x - mean) * inv_s;
			v_f32_st_tnsr((int5){col, r, 0, 0, 0}, dst, y);
		}
	}
}
