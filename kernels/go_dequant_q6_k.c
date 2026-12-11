#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_q6_k.c — 24-TPC Q6_K [K, rows] -> BF16 [K, rows] for 4-DCORE MME!
 *   GGML block_q6_K (QK_K=256, 210 bytes):
 *     [0..127]   u8 ql[128]
 *     [128..191] u8 qh[64]
 *     [192..207] i8 scales[16]
 *     [208..209] fp16 d
 *   in : src u8   [row_bytes, rows]
 *   out: dst bf16 [K, rows]
 *   srf[0]: K (multiple of 256)
 * Index space: [rows, 1]
 */
static inline int go_ld_i8(const void __global *p)
{
	unsigned int u = go_ld_u8(p);
	return (u >= 128u) ? ((int)u - 256) : (int)u;
}

void main(tensor src, tensor dst, int K)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int nb = K >> 8;
	const int64 lane = (int64)V_LANE_ID_32;

	for (int r = start[0]; r < end[0]; ++r) {
		for (int b = 0; b < nb; ++b) {
			const int boff = b * 210;
			const float d = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff + 208, r, 0, 0, 0}, src)));

			for (int h = 0; h < 2; ++h) {
				const int ql_off = boff + h * 64;
				const int qh_off = boff + 128 + h * 32;
				const int sc_off = boff + 192 + h * 8;
				float64 v0 = 0.0f, v1 = 0.0f;
				for (int is = 0; is < 2; ++is) {
					const float sc0 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 0, r, 0, 0, 0}, src));
					const float sc2 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 2, r, 0, 0, 0}, src));
					const float sc4 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 4, r, 0, 0, 0}, src));
					const float sc6 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 6, r, 0, 0, 0}, src));
					for (int ll = 0; ll < 16; ++ll) {
						const int l = (is << 4) + ll;
						const unsigned int ql0 = go_ld_u8(gen_addr((int5){ql_off + l,      r, 0, 0, 0}, src));
						const unsigned int ql1 = go_ld_u8(gen_addr((int5){ql_off + l + 32, r, 0, 0, 0}, src));
						const unsigned int qh  = go_ld_u8(gen_addr((int5){qh_off + l,      r, 0, 0, 0}, src));

						const int q1 = (int)((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
						const int q2 = (int)((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
						const int q3 = (int)((ql0 >> 4)   | (((qh >> 4) & 3u) << 4)) - 32;
						const int q4 = (int)((ql1 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32;

						v0 = v_f32_sel_eq_i32_b(lane, l,      (float64)(sc0 * (float)q1), v0);
						v0 = v_f32_sel_eq_i32_b(lane, l + 32, (float64)(sc2 * (float)q2), v0);
						v1 = v_f32_sel_eq_i32_b(lane, l,      (float64)(sc4 * (float)q3), v1);
						v1 = v_f32_sel_eq_i32_b(lane, l + 32, (float64)(sc6 * (float)q4), v1);
					}
				}
				const float128 eo = go_lin128_to_eo(v0, v1);
				v_bf16_st_tnsr((int5){b * 256 + h * 128, r, 0, 0, 0}, dst, v_convert_f32_to_bf16_all_b(eo));
			}
		}
	}
}
