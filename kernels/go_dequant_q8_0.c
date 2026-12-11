#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_q8_0.c — Vectorized 24-TPC Q8_0 [K, rows] -> BF16 [K, rows] for 4-DCORE MME!
 *   in : src u8   [row_bytes, rows]  (34 bytes per 32 elems: fp16 d + int8 qs[32])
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

	for (int r = start[0]; r < end[0]; ++r) {
		for (int t = 0; t < n128; ++t) {
			const int col = t << 7;
			float64 ev_all = 0.0f, od_all = 0.0f;
			for (int sb = 0; sb < 4; ++sb) {
				const int bidx = (t << 2) + sb;
				if ((bidx << 5) >= K) break;
				const int boff = bidx * 34;
				const float sc = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, r, 0, 0, 0}, src)));
				const float64 vsc = (float64)sc;
				const uchar256 raw = v_u8_ld_tnsr_b((int5){boff + 2, r, 0, 0, 0}, src);
				const float256 wf = v_convert_i8_to_f32_all_b(*(char256 *)&raw);
				/* wf.v1=[0,4,8..28], wf.v3=[2,6,10..30] -> ev_blk.v1[0..15] = [0,2,4..30] */
				float128 ev_in; ev_in.v1 = wf.v1 * vsc; ev_in.v2 = wf.v3 * vsc;
				float128 od_in; od_in.v1 = wf.v2 * vsc; od_in.v2 = wf.v4 * vsc;
				const float64 ev_blk = go_eo_to_lin128(ev_in).v1;
				const float64 od_blk = go_eo_to_lin128(od_in).v1;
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
