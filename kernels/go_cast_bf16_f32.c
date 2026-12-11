#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_cast_bf16_f32.c — 2D BF16 -> F32 cast (arbitrary ne0, 24 TPCs).
 *   in : src bf16 [ne0, rows]
 *   out: dst f32  [ne0, rows]
 * Index space: [rows, 1]
 */
void main(tensor src, tensor dst, int ne0)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int n128 = (ne0 + 127) >> 7;

	for (int r = start[0]; r < end[0]; ++r) {
		for (int t = 0; t < n128; ++t) {
			const int col = t << 7;
			const float128 eo = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, src));
			const float128 lin = go_eo_to_lin128(eo);
			v_f32_st_tnsr((int5){col, r, 0, 0, 0}, dst, lin.v1);
			if (col + 64 < ne0)
				v_f32_st_tnsr((int5){col + 64, r, 0, 0, 0}, dst, lin.v2);
		}
	}
}
