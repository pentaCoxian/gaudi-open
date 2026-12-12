#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_moe_combine_inject.c — Fused weighted 9-expert combine + 4-stream HC inject (in-place safe).
 *   in : y_slots f32  [N*9, H]    (TPC dims [H, N*9])
 *        wts     f32  [N, 9]      (TPC dims [9, N])
 *        Hs      bf16 [N, 4*H]    (TPC dims [4*H, N])
 *        ij      bf16 [N, 4]      (TPC dims [4, N])
 *   out: out     bf16 [N, 4*H]    (TPC dims [4*H, N], may alias Hs)
 * Index space: [H / 128, N]
 */
#define GSWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

void main(tensor y_slots, tensor wts, tensor Hs, tensor ij, tensor out)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(y_slots, 0);
	const int K1 = get_dim_size(wts, 0); /* 9 */
	const float64 fz = 0.0f;

	const uint64 ln = V_LANE_ID_32;
	const uint64 il = ln & 15;
	const uint64 q4 = il >> 2;
	const uint64 e_even = ((il & 3) << 1) | 0x80;
	const uint64 e_odd  = (((il & 3) << 1) + 1) | 0x80;
	const uint64 ev0_u = v_u32_sel_eq_u32_b(q4, 0, e_even, 0);
	const uint64 ev1_u = v_u32_sel_eq_u32_b(q4, 1, e_even, 0);
	const uint64 ev2_u = v_u32_sel_eq_u32_b(q4, 2, e_even, 0);
	const uint64 ev3_u = v_u32_sel_eq_u32_b(q4, 3, e_even, 0);
	const uint64 od0_u = v_u32_sel_eq_u32_b(q4, 0, e_odd, 0);
	const uint64 od1_u = v_u32_sel_eq_u32_b(q4, 1, e_odd, 0);
	const uint64 od2_u = v_u32_sel_eq_u32_b(q4, 2, e_odd, 0);
	const uint64 od3_u = v_u32_sel_eq_u32_b(q4, 3, e_odd, 0);
	const uchar256 ix_ev0 = *(uchar256 *)&ev0_u, ix_ev1 = *(uchar256 *)&ev1_u;
	const uchar256 ix_ev2 = *(uchar256 *)&ev2_u, ix_ev3 = *(uchar256 *)&ev3_u;
	const uchar256 ix_od0 = *(uchar256 *)&od0_u, ix_od1 = *(uchar256 *)&od1_u;
	const uchar256 ix_od2 = *(uchar256 *)&od2_u, ix_od3 = *(uchar256 *)&od3_u;

	for (int n = start[1]; n < end[1]; ++n) {
		const float128 ij_f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, n, 0, 0, 0}, ij));
		const float64 iw_ev = v_f32_mov_dual_group_all_b(
			2.0f * q4_sigmoid(ij_f.v1 * 0.25f), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
		const float64 iw_od = v_f32_mov_dual_group_all_b(
			2.0f * q4_sigmoid(ij_f.v2 * 0.25f), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
		float64 iws[4];
		iws[0] = v_f32_shuffle_b(iw_ev, (uchar256)(0 | 0x80), 0, fz);
		iws[1] = v_f32_shuffle_b(iw_od, (uchar256)(0 | 0x80), 0, fz);
		iws[2] = v_f32_shuffle_b(iw_ev, (uchar256)(1 | 0x80), 0, fz);
		iws[3] = v_f32_shuffle_b(iw_od, (uchar256)(1 | 0x80), 0, fz);

		const float64 wv = v_f32_ld_tnsr_b((int5){0, n, 0, 0, 0}, wts);
		const float64 w_lo = v_f32_mov_dual_group_all_b(wv, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
		const float64 w_hi = v_f32_mov_group_b(w_lo, 0xffffffff, GSWAP, fz);

		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			float64 acc_lo = 0.0f, acc_hi = 0.0f;
			for (int k = 0; k < K1; ++k) {
				const float64 wk = (k < 8)
					? v_f32_shuffle_b(w_lo, (uchar256)((k) | 0x80), 0, fz)
					: v_f32_shuffle_b(w_hi, (uchar256)((k - 8) | 0x80), 0, fz);
				const int slot = n * K1 + k;
				acc_lo = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col,      slot, 0, 0, 0}, y_slots), wk, acc_lo);
				acc_hi = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col + 64, slot, 0, 0, 0}, y_slots), wk, acc_hi);
			}

			float64 src_a = v_f32_mov_dual_group_all_b(acc_lo, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), fz);
			src_a = v_f32_mov_dual_group_all_b(acc_hi, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), src_a);
			float64 src_b = v_f32_mov_dual_group_all_b(acc_lo, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), fz);
			src_b = v_f32_mov_dual_group_all_b(acc_hi, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), src_b);
			const float64 src_a_hi = v_f32_mov_group_b(src_a, 0xffffffff, GSWAP, fz);
			const float64 src_b_hi = v_f32_mov_group_b(src_b, 0xffffffff, GSWAP, fz);

			float64 y_ev = v_f32_shuffle_b(src_a, ix_ev0, 0, fz);
			y_ev = v_f32_shuffle_b(src_a_hi, ix_ev1, 0, y_ev);
			y_ev = v_f32_shuffle_b(src_b, ix_ev2, 0, y_ev);
			y_ev = v_f32_shuffle_b(src_b_hi, ix_ev3, 0, y_ev);

			float64 y_od = v_f32_shuffle_b(src_a, ix_od0, 0, fz);
			y_od = v_f32_shuffle_b(src_a_hi, ix_od1, 0, y_od);
			y_od = v_f32_shuffle_b(src_b, ix_od2, 0, y_od);
			y_od = v_f32_shuffle_b(src_b_hi, ix_od3, 0, y_od);

			for (int s = 0; s < 4; ++s) {
				const int5 c = {s * H + col, n, 0, 0, 0};
				float128 hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, Hs));
				hf.v1 = v_f32_mac_b(y_ev, iws[s], hf.v1);
				hf.v2 = v_f32_mac_b(y_od, iws[s], hf.v2);
				v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(hf));
			}
		}
	}
}
