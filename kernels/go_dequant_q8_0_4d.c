#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_q8_0_4d.c — Vectorized 24-TPC 4D strided Q8_0 [row_bytes, ne1, ne2, ne3] -> contiguous BF16 [K, ne1, ne2, ne3].
 *
 * Used by ggml-gaudi to dequantize strided Q8_0 KV cache views once in O(S) (<50 us)
 * before feeding 4-DCORE MME-Tiled FlashAttention-2!
 *
 *   in : src u8   [row_bytes, ne1, ne2, ne3]  (arbitrary byte strides nb[1], nb[2], nb[3])
 *   out: dst bf16 [K, ne1, ne2, ne3]          (contiguous BF16)
 *   srf[0..3]: K (multiple of 32), ne1, ne2, ne3
 * Index space: [ne1 * ne2 * ne3, 1]
 */
void main(tensor src, tensor dst, int K, int ne1, int ne2, int ne3)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int ne12   = ne1 * ne2;
	const int n128   = (K + 127) >> 7;
	const float64 fz = 0.0f;
	(void)ne3;

	for (int r = start[0]; r < end[0]; ++r) {
		const int i3  = go_idiv(r, ne12);
		const int rem = r - i3 * ne12;
		const int i2  = go_idiv(rem, ne1);
		const int i1  = rem - i2 * ne1;

		for (int t = 0; t < n128; ++t) {
			const int col = t << 7;
			float64 ev_all = 0.0f, od_all = 0.0f;
			for (int sb = 0; sb < 4; ++sb) {
				const int bidx = (t << 2) + sb;
				if ((bidx << 5) >= K) break;
				const int boff = bidx * 34;
				const float sc = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, i1, i2, i3, 0}, src)));
				const float64 vsc = (float64)sc;
				const uchar256 raw = v_u8_ld_tnsr_b((int5){boff + 2, i1, i2, i3, 0}, src);
				const float256 wf = v_convert_i8_to_f32_all_b(*(char256 *)&raw);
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
			v_bf16_st_tnsr((int5){col, i1, i2, i3, 0}, dst, v_convert_f32_to_bf16_all_b(eo));
		}
	}
}
