#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_moe_silu_quant.c — Fused SiLU(gate)*up + per-row Gaudi2 FP8 E4M3 quantization.
 *   in : gu   f32 [S, 2*I]   (TPC dims [2*I, S], I = 512)
 *   out: h8   u8  [S, I]     (TPC dims [I, S], natural order)
 *        hs   f32 [S]        (TPC dims [S])
 * Index space: [S]
 */
#define GSWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

__local__ float64 hbuf[16];
__local__ uchar256 pck_lo[4][4];
__local__ uchar256 pck_hi[4][4];

void main(tensor gu, tensor h8, tensor hs)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int I = get_dim_size(h8, 0);
	const int nv = I >> 6;
	const float64 fz = 0.0f;
	const float64 eps = 1e-8f;
	const float64 inv240 = 1.0f / 240.0f;

	{
		const uint64 ln = V_LANE_ID_32;
		const uint64 il = ln & 15;
		const uint64 g_lane = il >> 2;
		const uint64 m4 = il & 3;
		const uint64 is_lo = v_u32_sel_less_u32_b(m4, 2, 1, 0);
		for (int g = 0; g < 4; ++g) {
			const uint64 match_g = v_u32_sel_eq_u32_b(g_lane, (unsigned int)g, 1, 0);
			for (int c = 0; c < 4; ++c) {
				const uint64 idx_lo = (((m4 & 1) << 2) + (unsigned int)c) | 0x80;
				const uint64 en_lo = v_u32_sel_eq_u32_b(is_lo, 1, idx_lo, 0);
				const uint64 en_hi = v_u32_sel_eq_u32_b(is_lo, 0, idx_lo, 0);
				const uint64 plo = v_u32_sel_eq_u32_b(match_g, 1, en_lo, 0);
				const uint64 phi = v_u32_sel_eq_u32_b(match_g, 1, en_hi, 0);
				pck_lo[g][c] = *(uchar256 *)&plo;
				pck_hi[g][c] = *(uchar256 *)&phi;
			}
		}
	}

	for (int s = start[0]; s < end[0]; ++s) {
		float64 amax = 0.0f;
		for (int j = 0; j < nv; ++j) {
			const int col = j << 6;
			const float64 g = v_f32_ld_tnsr_b((int5){col, s, 0, 0, 0}, gu);
			const float64 u = v_f32_ld_tnsr_b((int5){I + col, s, 0, 0, 0}, gu);
			const float64 h = (g * q4_sigmoid(g)) * u;
			hbuf[j] = h;
			amax = v_f32_max_b(amax, v_f32_abs_b(h));
		}
		const float64 m = q4_reduce_max(amax);
		const float64 sc = v_f32_max_b(m, eps) * inv240;
		v_f32_st_tnsr((int5){0, s, 0, 0, 0}, hs, sc);
		const float64 inv_sc = q4_rcp(sc);

		for (int j = 0; j < nv; j += 4) {
			const float64 r0 = hbuf[j] * inv_sc;
			const float64 r1 = (j + 1 < nv) ? (hbuf[j + 1] * inv_sc) : fz;
			const float64 r2 = (j + 2 < nv) ? (hbuf[j + 2] * inv_sc) : fz;
			const float64 r3 = (j + 3 < nv) ? (hbuf[j + 3] * inv_sc) : fz;

			float64 q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#define GATHER_DG(G)                                                                                  \
			{                                                                             \
				float64 sg = v_f32_mov_dual_group_all_b(r0, 0xffffffff, G, 0, 0, 0, MkWrA(3, 0, 0, 0), fz); \
				sg = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 0, G, 0, 0, MkWrA(0, 3, 0, 0), sg); \
				sg = v_f32_mov_dual_group_all_b(r2, 0xffffffff, 0, 0, G, 0, MkWrA(0, 0, 3, 0), sg); \
				sg = v_f32_mov_dual_group_all_b(r3, 0xffffffff, 0, 0, 0, G, MkWrA(0, 0, 0, 3), sg); \
				const float64 sgh = v_f32_mov_group_b(sg, 0xffffffff, GSWAP, fz);     \
				q0 = v_f32_shuffle_b(sg,  pck_lo[G][0], 0, q0);                       \
				q0 = v_f32_shuffle_b(sgh, pck_hi[G][0], 0, q0);                       \
				q1 = v_f32_shuffle_b(sg,  pck_lo[G][1], 0, q1);                       \
				q1 = v_f32_shuffle_b(sgh, pck_hi[G][1], 0, q1);                       \
				q2 = v_f32_shuffle_b(sg,  pck_lo[G][2], 0, q2);                       \
				q2 = v_f32_shuffle_b(sgh, pck_hi[G][2], 0, q2);                       \
				q3 = v_f32_shuffle_b(sg,  pck_lo[G][3], 0, q3);                       \
				q3 = v_f32_shuffle_b(sgh, pck_hi[G][3], 0, q3);                       \
			}
			GATHER_DG(0)
			GATHER_DG(1)
			GATHER_DG(2)
			GATHER_DG(3)

			minifloat256 out8 = 0;
			out8 = v_convert_f32_to_f8_b(q0, SW_RHNE, 0, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q1, SW_RHNE, 1, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q2, SW_RHNE, 2, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q3, SW_RHNE, 3, out8, 1, 0);
			v_f8_st_tnsr((int5){j << 6, s, 0, 0, 0}, h8, out8);
		}
	}
}
