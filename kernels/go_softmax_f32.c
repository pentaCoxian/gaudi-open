#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_softmax_f32.c — Generic GGML_OP_SOFT_MAX in F32 (optional F32/F16 mask, scale, ALiBi, softcap).
 *   in : src  f32 [ne0, ne1, ne2, ne3]
 *        mask f32 or f16 [ne0, ne1, m2, m3] (only read when mask_mode != 0)
 *   out: dst  f32 [ne0, ne1, ne2, ne3]
 *   srf[0..3]: ne0, ne1, ne2, ne3
 *   srf[4..5]: m2, m3 (mask dim2, dim3)
 *   srf[6]:    mask_mode (0=none, 1=F32 mask, 2=F16 mask)
 *   srf[7]:    scale_bits (float bitcast)
 *   srf[8]:    max_bias_bits (float bitcast, ALiBi)
 *   srf[9]:    n_head_log2 (ALiBi)
 *   srf[10]:   m0_bits (ALiBi)
 *   srf[11]:   m1_bits (ALiBi)
 * Index space: [ne1 * ne2 * ne3, 1]
 */
#define NEG_INF (-3.0e38f)

void main(tensor src, tensor mask, tensor dst,
	  int ne0, int ne1, int ne2, int ne3,
	  int m2, int m3, int mask_mode,
	  int scale_bits, int max_bias_bits, int n_head_log2, int m0_bits, int m1_bits)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int ne12 = ne1 * ne2;
	const int nv = (ne0 + 63) >> 6;
	const int64 lane = (int64)V_LANE_ID_32;
	const float scale = go_u32_as_f32((unsigned int)scale_bits);
	const float max_bias = go_u32_as_f32((unsigned int)max_bias_bits);
	const float m0 = go_u32_as_f32((unsigned int)m0_bits);
	const float m1 = go_u32_as_f32((unsigned int)m1_bits);
	const float64 vscale = (float64)scale;
	(void)ne3;

	for (int row = start[0]; row < end[0]; ++row) {
		const int i3 = go_idiv(row, ne12);
		const int rem = row - i3 * ne12;
		const int i2 = go_idiv(rem, ne1);
		const int i1 = rem - i2 * ne1;
		const int j2 = (m2 == 1) ? 0 : go_imod(i2, m2);
		const int j3 = (m3 == 1) ? 0 : go_imod(i3, m3);

		float slope = 1.0f;
		if (max_bias > 0.0f) {
			/* Exact ggml ALiBi slope for head h = i2 */
			if (i2 < n_head_log2) {
				slope = go_exp_s(go_log_s(m0) * (float)(i2 + 1));
			} else {
				slope = go_exp_s(go_log_s(m1) * (float)(2 * (i2 - n_head_log2) + 1));
			}
		}
		const float64 vslope = (float64)slope;

		/* Pass 1: find row max */
		float64 row_max = NEG_INF;
		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			float64 x = v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src) * vscale;
			if (mask_mode == 1) {
				const float64 mk = v_f32_ld_tnsr_b((int5){col, i1, j2, j3, 0}, mask);
				x = v_f32_mac_b(mk, vslope, x);
			} else if (mask_mode == 2) {
				const int base128 = col & ~127;
				const float128 eo = v_convert_f16_to_f32_all_b(
					v_f16_ld_tnsr_b((int5){base128, i1, j2, j3, 0}, mask));
				const float128 lin = go_eo_to_lin128(eo);
				const float64 mk = ((col & 64) == 0) ? lin.v1 : lin.v2;
				x = v_f32_mac_b(mk, vslope, x);
			}
			const float64 xm = v_f32_sel_less_i32_b(col + lane, ne0, x, (float64)NEG_INF);
			row_max = v_f32_max_b(row_max, xm);
		}
		const float64 M = go_reduce_max(row_max);

		/* Pass 2: sum exp(x - M) */
		float64 row_sum = 0.0f;
		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			float64 x = v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src) * vscale;
			if (mask_mode == 1) {
				const float64 mk = v_f32_ld_tnsr_b((int5){col, i1, j2, j3, 0}, mask);
				x = v_f32_mac_b(mk, vslope, x);
			} else if (mask_mode == 2) {
				const int base128 = col & ~127;
				const float128 eo = v_convert_f16_to_f32_all_b(
					v_f16_ld_tnsr_b((int5){base128, i1, j2, j3, 0}, mask));
				const float128 lin = go_eo_to_lin128(eo);
				const float64 mk = ((col & 64) == 0) ? lin.v1 : lin.v2;
				x = v_f32_mac_b(mk, vslope, x);
			}
			const float64 ex = go_exp(x - M);
			const float64 em = v_f32_sel_less_i32_b(col + lane, ne0, ex, (float64)0.0f);
			row_sum = row_sum + em;
		}
		const float64 inv_s = go_rcp(v_f32_max_b(go_reduce_add(row_sum), (float64)1e-30f));

		/* Pass 3: write normalized probabilities */
		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			float64 x = v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src) * vscale;
			if (mask_mode == 1) {
				const float64 mk = v_f32_ld_tnsr_b((int5){col, i1, j2, j3, 0}, mask);
				x = v_f32_mac_b(mk, vslope, x);
			} else if (mask_mode == 2) {
				const int base128 = col & ~127;
				const float128 eo = v_convert_f16_to_f32_all_b(
					v_f16_ld_tnsr_b((int5){base128, i1, j2, j3, 0}, mask));
				const float128 lin = go_eo_to_lin128(eo);
				const float64 mk = ((col & 64) == 0) ? lin.v1 : lin.v2;
				x = v_f32_mac_b(mk, vslope, x);
			}
			const float64 y = go_exp(x - M) * inv_s;
			v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, y);
		}
	}
}
