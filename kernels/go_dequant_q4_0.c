#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_q4_0.c — Vectorized 24-TPC Q4_0 [K, rows] -> BF16 [K, rows] for 4-DCORE MME!
 *   in : src u8   [row_bytes, rows]  (18 bytes per 32 elems: fp16 d + uint8 qs[16])
 *   out: dst bf16 [K, rows]
 *   srf[0]: K (multiple of 32)
 * Index space: [rows, 1]
 */
void main(tensor src, tensor dst, int K)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int n128 = (K + 127) >> 7;
	const float64 fz = 0.0f;
	const uint64 grp = (V_LANE_ID_32 >> 3) & 1u;
	const uchar256 m0f = (uchar256)0x0Fu;
	const uchar256 v8  = (uchar256)8u;

	for (int r = start[0]; r < end[0]; ++r) {
		for (int t = 0; t < n128; ++t) {
			const int col = t << 7;
			float64 ev_all = 0.0f, od_all = 0.0f;
			for (int sb = 0; sb < 4; ++sb) {
				const int bidx = (t << 2) + sb;
				if ((bidx << 5) >= K) break;
				const int boff = bidx * 18;
				const float sc = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, r, 0, 0, 0}, src)));
				const float64 vsc = (float64)sc;
				const uchar256 raw = v_u8_ld_tnsr_b((int5){boff + 2, r, 0, 0, 0}, src);
				const uchar256 lo_u = (raw & m0f) - v8;
				const uchar256 hi_u = (raw >> (uchar256)4u) - v8;
				const float256 wlo = v_convert_i8_to_f32_all_b(*(char256 *)&lo_u);
				const float256 whi = v_convert_i8_to_f32_all_b(*(char256 *)&hi_u);

				/* wlo: 16 elems -> ev[0..7] in G0, od[0..7] in G0; whi: 16 elems -> ev[8..15] in G1, od[8..15] in G1 */
				float128 ev_lo_in; ev_lo_in.v1 = wlo.v1 * vsc; ev_lo_in.v2 = wlo.v3 * vsc;
				float128 od_lo_in; od_lo_in.v1 = wlo.v2 * vsc; od_lo_in.v2 = wlo.v4 * vsc;
				float128 ev_hi_in; ev_hi_in.v1 = whi.v1 * vsc; ev_hi_in.v2 = whi.v3 * vsc;
				float128 od_hi_in; od_hi_in.v1 = whi.v2 * vsc; od_hi_in.v2 = whi.v4 * vsc;

				const float64 ev_lo = go_eo_to_lin128(ev_lo_in).v1;
				const float64 od_lo = go_eo_to_lin128(od_lo_in).v1;
				const float64 ev_hi = v_f32_mov_group_b(go_eo_to_lin128(ev_hi_in).v1, 0xffffffff, GO_GSWAP, fz);
				const float64 od_hi = v_f32_mov_group_b(go_eo_to_lin128(od_hi_in).v1, 0xffffffff, GO_GSWAP, fz);
				const float64 ev_blk = v_f32_sel_eq_u32_b(grp, 0u, ev_lo, ev_hi);
				const float64 od_blk = v_f32_sel_eq_u32_b(grp, 0u, od_lo, od_hi);

				if (sb == 0) {
					ev_all = v_f32_mov_dual_group_all_b(ev_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
					od_all = v_f32_mov_dual_group_all_b(od_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
				} else if (sb == 1) {
					ev_all = v_f32_mov_dual_group_all_b(ev_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), ev_all);
					od_all = v_f32_mov_dual_group_all_b(od_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), od_all);
				} else if (sb == 2) {
					ev_all = v_f32_mov_dual_group_all_b(ev_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), ev_all);
					od_all = v_f32_mov_dual_group_all_b(od_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), od_all);
				} else {
					ev_all = v_f32_mov_dual_group_all_b(ev_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), ev_all);
					od_all = v_f32_mov_dual_group_all_b(od_blk, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), od_all);
				}
			}
			float128 eo; eo.v1 = ev_all; eo.v2 = od_all;
			v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, dst, v_convert_f32_to_bf16_all_b(eo));
		}
	}
}
