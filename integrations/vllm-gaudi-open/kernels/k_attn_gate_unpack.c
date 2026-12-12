#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_attn_gate_unpack.c — Unpack MME attention output tile O_tile [8*qlen, 256] (for one KV head)
 *   with fused sigmoid(gate) into core_out [N, 16, 256].
 *
 *   in : o_tile   bf16 [8*qlen, 256] (TPC dims [256, 8*qlen])
 *        gate_in  bf16 [N, 16, 256]  (TPC dims [256, 16, N])
 *   out: core_out bf16 [N, 16, 256]  (TPC dims [256, 16, N])
 *   srf[0]: row_off (b_idx * T + qt)
 *   srf[1]: kvh     (0 or 1)
 * Index space: [qlen, 1]
 */
void main(tensor o_tile, tensor gate_in, tensor core_out, int row_off, int kvh)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int qh0 = kvh << 3;

	for (int t = start[0]; t < end[0]; ++t) {
		const int row = row_off + t;
		const int o0 = t << 3;
		for (int g = 0; g < 8; ++g) {
			const int qh = qh0 + g;
			const float128 a0 = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){0,   o0 + g, 0, 0, 0}, o_tile));
			const float128 a1 = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){128, o0 + g, 0, 0, 0}, o_tile));
			const float128 g0 = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){0,   qh, row, 0, 0}, gate_in));
			const float128 g1 = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){128, qh, row, 0, 0}, gate_in));
			float128 r0, r1;
			r0.v1 = a0.v1 * q4_sigmoid(g0.v1);
			r0.v2 = a0.v2 * q4_sigmoid(g0.v2);
			r1.v1 = a1.v1 * q4_sigmoid(g1.v1);
			r1.v2 = a1.v2 * q4_sigmoid(g1.v2);
			v_bf16_st_tnsr((int5){0,   qh, row, 0, 0}, core_out, v_convert_f32_to_bf16_all_b(r0));
			v_bf16_st_tnsr((int5){128, qh, row, 0, 0}, core_out, v_convert_f32_to_bf16_all_b(r1));
		}
	}
}
