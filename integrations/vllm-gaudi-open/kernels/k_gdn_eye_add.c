#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_eye_add.c — Elementwise BF16 matrix add C = A + B for [B_mat, 64, 64] in SRAM (Schur merge).
 *   in : A_bf  bf16 [B_mat, 64, 64] (TPC dims [64, 64, B_mat])
 *        B_bf  bf16 [B_mat, 64, 64] (TPC dims [64, 64, B_mat])
 *   out: C_bf  bf16 [B_mat, 64, 64] (TPC dims [64, 64, B_mat])
 * Index space: [B_mat, 1]
 */
void main(tensor A_bf, tensor B_bf, tensor C_bf)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();

	for (int m = start[0]; m < end[0]; ++m) {
		for (int i = 0; i < 64; ++i) {
			const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, i, m, 0, 0}, A_bf));
			const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, i, m, 0, 0}, B_bf));
			float128 c;
			c.v1 = a.v1 + b.v1;
			c.v2 = a.v2 + b.v2;
			v_bf16_st_tnsr((int5){0, i, m, 0, 0}, C_bf, v_convert_f32_to_bf16_all_b(c));
		}
	}
}
