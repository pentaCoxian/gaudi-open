#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_unary_f32.c — Generic F32 unary, scale, clamp, and split-GLU ops (arbitrary ne0, 24 TPCs).
 *   op_code:
 *     0=SCALE(x*p0 + p1), 1=SILU, 2=GELU, 3=RELU, 4=SIGMOID, 5=TANH, 6=NEG, 7=ABS,
 *     8=SQR, 9=SQRT, 10=EXP, 11=CLAMP(p0, p1), 12=SWIGLU_SPLIT, 13=GEGLU_SPLIT, 14=REGLU_SPLIT
 *   in : src f32 [s0, rows]
 *   out: dst f32 [d0, rows]
 *   srf[0]: d0
 *   srf[1]: op_code
 *   srf[2]: p0_bits (float bitcast)
 *   srf[3]: p1_bits (float bitcast)
 *   srf[4]: swapped (for split GLU: 0 => gate=first half, up=second half; 1 => swapped)
 * Index space: [rows, 1]
 */
void main(tensor src, tensor dst, int d0, int op_code, int p0_bits, int p1_bits, int swapped)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float p0 = go_u32_as_f32((unsigned int)p0_bits);
	const float p1 = go_u32_as_f32((unsigned int)p1_bits);
	const float64 vp0 = (float64)p0;
	const float64 vp1 = (float64)p1;
	const int nv = (d0 + 63) >> 6;

	for (int r = start[0]; r < end[0]; ++r) {
		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			if (op_code >= 12) {
				const int off_g = swapped ? d0 : 0;
				const int off_u = swapped ? 0 : d0;
				const float64 vg = v_f32_ld_tnsr_b((int5){off_g + col, r, 0, 0, 0}, src);
				const float64 vu = v_f32_ld_tnsr_b((int5){off_u + col, r, 0, 0, 0}, src);
				float64 y;
				if (op_code == 12)      y = (vg * go_sigmoid(vg)) * vu;
				else if (op_code == 13) y = go_gelu(vg) * vu;
				else                    y = v_f32_max_b(vg, (float64)0.0f) * vu;
				v_f32_st_tnsr((int5){col, r, 0, 0, 0}, dst, y);
			} else {
				const float64 x = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, src);
				float64 y;
				if (op_code == 0)       y = v_f32_mac_b(x, vp0, vp1);
				else if (op_code == 1)  y = x * go_sigmoid(x);
				else if (op_code == 2)  y = go_gelu(x);
				else if (op_code == 3)  y = v_f32_max_b(x, (float64)0.0f);
				else if (op_code == 4)  y = go_sigmoid(x);
				else if (op_code == 5)  y = go_tanh(x);
				else if (op_code == 6)  y = -x;
				else if (op_code == 7)  y = v_f32_abs_b(x);
				else if (op_code == 8)  y = x * x;
				else if (op_code == 9)  y = go_sqrt(x);
				else if (op_code == 10) y = v_f32_sel_grt_f32_b(x, (float64)88.722839f,
										(float64)go_u32_as_f32(0x7F800000u), go_exp(x));
				else                    y = v_f32_min_b(v_f32_max_b(x, vp0), vp1);
				v_f32_st_tnsr((int5){col, r, 0, 0, 0}, dst, y);
			}
		}
	}
}
