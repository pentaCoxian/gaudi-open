#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_repeat_concat_f32.c — Generic GGML_OP_REPEAT (mode=0) & GGML_OP_CONCAT (mode=1) in F32.
 *   mode=0 (REPEAT): dst[i0,i1,i2,i3] = src0[i0%s0, i1%s1, i2%s2, i3%s3]
 *   mode=1 (CONCAT): along axis `axis` (0..3), combines src0 and src1 into dst
 *   srf[0..3]: d0, d1, d2, d3
 *   srf[4..7]: s0, s1, s2, s3 (src0 dims)
 *   srf[8]:    mode (0=repeat, 1=concat)
 *   srf[9]:    axis (0..3 for concat)
 * Index space: [d1 * d2 * d3, 1]
 */
void main(tensor src0, tensor src1, tensor dst,
	  int d0, int d1, int d2, int d3,
	  int s0, int s1, int s2, int s3, int mode, int axis)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int d12 = d1 * d2;
	const int nv = (d0 + 63) >> 6;
	const int64 lane = (int64)V_LANE_ID_32;
	(void)d3;

	for (int row = start[0]; row < end[0]; ++row) {
		const int i3 = go_idiv(row, d12);
		const int rem = row - i3 * d12;
		const int i2 = go_idiv(rem, d1);
		const int i1 = rem - i2 * d1;

		if (mode == 0) {
			const int j1 = go_imod(i1, s1);
			const int j2 = go_imod(i2, s2);
			const int j3 = go_imod(i3, s3);
			if (s0 == d0) {
				for (int v = 0; v < nv; ++v) {
					const int col = v << 6;
					const float64 x = v_f32_ld_tnsr_b((int5){col, j1, j2, j3, 0}, src0);
					v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, x);
				}
			} else {
				for (int v = 0; v < nv; ++v) {
					const int col = v << 6;
					float64 out_v = 0.0f;
					int end_c = col + 64;
					if (end_c > d0) end_c = d0;
					for (int c = col; c < end_c; ++c) {
						const float val = *(float __global *)gen_addr((int5){go_imod(c, s0), j1, j2, j3, 0}, src0);
						out_v = v_f32_sel_eq_i32_b(lane, c - col, (float64)val, out_v);
					}
					v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, out_v);
				}
			}
		} else {
			if (axis == 0) {
				for (int v = 0; v < nv; ++v) {
					const int col = v << 6;
					float64 out_v = 0.0f;
					int end_c = col + 64;
					if (end_c > d0) end_c = d0;
					for (int c = col; c < end_c; ++c) {
						float val;
						if (c < s0) val = *(float __global *)gen_addr((int5){c,      i1, i2, i3, 0}, src0);
						else        val = *(float __global *)gen_addr((int5){c - s0, i1, i2, i3, 0}, src1);
						out_v = v_f32_sel_eq_i32_b(lane, c - col, (float64)val, out_v);
					}
					v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, out_v);
				}
			} else {
				int use1 = 0;
				int j1 = i1, j2 = i2, j3 = i3;
				if (axis == 1 && i1 >= s1) { use1 = 1; j1 = i1 - s1; }
				if (axis == 2 && i2 >= s2) { use1 = 1; j2 = i2 - s2; }
				if (axis == 3 && i3 >= s3) { use1 = 1; j3 = i3 - s3; }
				for (int v = 0; v < nv; ++v) {
					const int col = v << 6;
					const float64 x = use1
						? v_f32_ld_tnsr_b((int5){col, j1, j2, j3, 0}, src1)
						: v_f32_ld_tnsr_b((int5){col, j1, j2, j3, 0}, src0);
					v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, x);
				}
			}
		}
	}
}
