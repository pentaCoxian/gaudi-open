#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_wy_vtilde.c — Compute V_tilde = U_c - WS for one chunk c across all 32 heads in SRAM.
 *   in : U_c   bf16 [32, 64, 128] (TPC dims [128, 64, 32])
 *        WS    bf16 [32, 64, 128] (TPC dims [128, 64, 32])
 *   out: Vt    bf16 [32, 64, 128] (TPC dims [128, 64, 32])
 * Index space: [32, 64]
 */
void main(tensor U_c, tensor WS, tensor Vt)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();

	for (int i = start[1]; i < end[1]; ++i) {
		for (int h = start[0]; h < end[0]; ++h) {
			const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, i, h, 0, 0}, U_c));
			const float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, i, h, 0, 0}, WS));
			float128 r;
			r.v1 = u.v1 - w.v1;
			r.v2 = u.v2 - w.v2;
			v_bf16_st_tnsr((int5){0, i, h, 0, 0}, Vt, v_convert_f32_to_bf16_all_b(r));
		}
	}
}
