#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_set_rows.c — Generic GGML_OP_SET_ROWS (F32 src -> F32/BF16/F16 dst at i64 row indices, 24 TPCs).
 *   in : src  f32 [ne0, ne1, ne2, ne3]
 *        ids  i32 [2, ne1, id2, id3]  (views i64 as 2x i32; lane 0 is exact row index!)
 *   out: dst  f32/bf16/f16 [ne0, dst_rows, ne2, ne3]
 *   srf[0..3]: ne0, ne1, ne2, ne3
 *   srf[4..5]: id2, id3
 *   srf[6]:    dst_dt (0=F32, 1=BF16, 2=F16)
 * Index space: [ne1 * ne2 * ne3, 1]
 */
void main(tensor src, tensor ids, tensor dst,
	  int ne0, int ne1, int ne2, int ne3,
	  int id2, int id3, int dst_dt)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int ne12 = ne1 * ne2;
	(void)ne3;

	for (int work = start[0]; work < end[0]; ++work) {
		const int i3 = go_idiv(work, ne12);
		const int rem = work - i3 * ne12;
		const int i2 = go_idiv(rem, ne1);
		const int i1 = rem - i2 * ne1;
		const int k2 = (id2 == 1) ? 0 : go_imod(i2, id2);
		const int k3 = (id3 == 1) ? 0 : go_imod(i3, id3);
		const int dst_row = *(int __global *)gen_addr((int5){0, i1, k2, k3, 0}, ids);

		if (dst_dt == 0) {
			const int n64 = (ne0 + 63) >> 6;
			for (int v = 0; v < n64; ++v) {
				const int col = v << 6;
				const float64 x = v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src);
				v_f32_st_tnsr((int5){col, dst_row, i2, i3, 0}, dst, x);
			}
		} else {
			const int n128 = (ne0 + 127) >> 7;
			for (int t = 0; t < n128; ++t) {
				const int col = t << 7;
				const float64 v0 = v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src);
				const float64 v1 = (col + 64 < ne0)
					? v_f32_ld_tnsr_b((int5){col + 64, i1, i2, i3, 0}, src)
					: (float64)0.0f;
				const float128 eo = go_lin128_to_eo(v0, v1);
				if (dst_dt == 1)
					v_bf16_st_tnsr((int5){col, dst_row, i2, i3, 0}, dst, v_convert_f32_to_bf16_all_b(eo));
				else
					v_f16_st_tnsr((int5){col, dst_row, i2, i3, 0}, dst, v_convert_f32_to_f16_all_b(eo));
			}
		}
	}
}
