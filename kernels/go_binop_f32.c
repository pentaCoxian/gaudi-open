#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_binop_f32.c — 4D broadcasting binary ops & GLU in F32 (arbitrary ne0, 24 TPCs).
 *   op_code: 0=ADD, 1=SUB, 2=MUL, 3=DIV, 4=SWIGLU(silu(a)*b), 5=GEGLU(gelu(a)*b), 6=REGLU(relu(a)*b)
 *   in : a   f32 [a0, a1, a2, a3]
 *        b   f32 [b0, b1, b2, b3]
 *   out: dst f32 [d0, d1, d2, d3]
 *   srf[0..3]: d0, d1, d2, d3
 *   srf[4..7]: b0, b1, b2, b3
 *   srf[8]:    op_code
 * Index space: [d1 * d2 * d3, 1]
 */
void main(tensor a, tensor b, tensor dst,
	  int d0, int d1, int d2, int d3,
	  int b0, int b1, int b2, int b3, int op_code)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int d12 = d1 * d2;
	const int nv = (d0 + 63) >> 6;
	(void)d3;

	for (int row = start[0]; row < end[0]; ++row) {
		const int i3 = go_idiv(row, d12);
		const int rem = row - i3 * d12;
		const int i2 = go_idiv(rem, d1);
		const int i1 = rem - i2 * d1;
		const int j1 = (b1 == 1) ? 0 : go_imod(i1, b1);
		const int j2 = (b2 == 1) ? 0 : go_imod(i2, b2);
		const int j3 = (b3 == 1) ? 0 : go_imod(i3, b3);

		const int64 lane = (int64)V_LANE_ID_32;
		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			const float64 va = v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, a);
			float64 vb;
			if (b0 == d0) {
				vb = v_f32_ld_tnsr_b((int5){col, j1, j2, j3, 0}, b);
			} else if (b0 == 1) {
				const float bs = *(float __global *)gen_addr((int5){0, j1, j2, j3, 0}, b);
				vb = (float64)bs;
			} else {
				vb = 0.0f;
				int end_c = col + 64;
				if (end_c > d0) end_c = d0;
				for (int c = col; c < end_c; ++c) {
					const int bc = go_imod(c, b0);
					const float bs = *(float __global *)gen_addr((int5){bc, j1, j2, j3, 0}, b);
					vb = v_f32_sel_eq_i32_b(lane, c - col, (float64)bs, vb);
				}
			}
			float64 y;
			if (op_code == 0)      y = va + vb;
			else if (op_code == 1) y = va - vb;
			else if (op_code == 2) y = va * vb;
			else if (op_code == 3) y = va * go_rcp(vb);
			else if (op_code == 4) y = (va * go_sigmoid(va)) * vb;
			else if (op_code == 5) y = go_gelu(va) * vb;
			else                   y = v_f32_max_b(va, (float64)0.0f) * vb;
			v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, y);
		}
	}
}
