#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_cast_f32_bf16.c — 2D F32 -> BF16 cast (arbitrary ne0, 24 TPCs).
 *   in : src f32  [ne0, rows]
 *   out: dst bf16 [ne0, rows]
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
			const float64 v0 = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, src);
			const float64 v1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, src);
			const float128 eo = go_lin128_to_eo(v0, v1);
			v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, dst, v_convert_f32_to_bf16_all_b(eo));
		}
	}
}
