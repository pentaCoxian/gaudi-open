#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_iq4_xs.c — 24-TPC IQ4_XS [K, rows] -> BF16 [K, rows] for 4-DCORE MME (lookup=0).
 *   GGML block_iq4_xs (QK_K=256, 136 bytes):
 *     [0..1]   fp16 d
 *     [2..3]   u16 scales_h  (upper 2 bits of 8 6-bit sub-block scales)
 *     [4..7]   u8  scales_l[4] (lower 4 bits of 8 6-bit sub-block scales)
 *     [8..135] u8  qs[128]   (8 sub-blocks of 16 bytes -> 32 elements each via kvalues_iq4nl[16])
 *   in : src u8   [row_bytes, rows]
 *   out: dst bf16 [K, rows]
 *   srf[0]: K (multiple of 256)
 * Index space: [rows, 1]
 */
static inline float go_iq4nl_val(unsigned int idx)
{
	switch (idx & 15u) {
	case  0u: return -127.0f;
	case  1u: return -104.0f;
	case  2u: return  -83.0f;
	case  3u: return  -65.0f;
	case  4u: return  -49.0f;
	case  5u: return  -35.0f;
	case  6u: return  -22.0f;
	case  7u: return  -10.0f;
	case  8u: return    1.0f;
	case  9u: return   13.0f;
	case 10u: return   25.0f;
	case 11u: return   38.0f;
	case 12u: return   53.0f;
	case 13u: return   69.0f;
	case 14u: return   89.0f;
	default:  return  113.0f;
	}
}

static inline float64 go_iq4xs_load64(tensor src, int r, int boff_qs, float dl0, float dl1)
{
	const int64 lane = (int64)V_LANE_ID_32;
	float64 v = 0.0f;
	for (int j = 0; j < 16; ++j) {
		const unsigned int q0 = go_ld_u8(gen_addr((int5){boff_qs + j, r, 0, 0, 0}, src));
		v = v_f32_sel_eq_i32_b(lane, j,      (float64)(dl0 * go_iq4nl_val(q0 & 0xFu)), v);
		v = v_f32_sel_eq_i32_b(lane, j + 16, (float64)(dl0 * go_iq4nl_val(q0 >> 4)),   v);
	}
	for (int j = 0; j < 16; ++j) {
		const unsigned int q1 = go_ld_u8(gen_addr((int5){boff_qs + 16 + j, r, 0, 0, 0}, src));
		v = v_f32_sel_eq_i32_b(lane, j + 32, (float64)(dl1 * go_iq4nl_val(q1 & 0xFu)), v);
		v = v_f32_sel_eq_i32_b(lane, j + 48, (float64)(dl1 * go_iq4nl_val(q1 >> 4)),   v);
	}
	return v;
}

void main(tensor src, tensor dst, int K)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int nb     = K >> 8;

	for (int r = start[0]; r < end[0]; ++r) {
		for (int b = 0; b < nb; ++b) {
			const int boff = b * 136;
			const float d = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, r, 0, 0, 0}, src)));
			const unsigned int sc_h = go_ld_u16(gen_addr((int5){boff + 2, r, 0, 0, 0}, src));
			unsigned int sc_l[4];
			for (int s = 0; s < 4; ++s)
				sc_l[s] = go_ld_u8(gen_addr((int5){boff + 4 + s, r, 0, 0, 0}, src));

			float dl[8];
			for (int ib = 0; ib < 8; ++ib) {
				const unsigned int lo4 = (sc_l[ib >> 1] >> (4 * (ib & 1))) & 0xFu;
				const unsigned int hi2 = (sc_h >> (2 * ib)) & 3u;
				const int ls = (int)(lo4 | (hi2 << 4));
				dl[ib] = d * (float)(ls - 32);
			}

			const float64 v0 = go_iq4xs_load64(src, r, boff + 8,      dl[0], dl[1]);
			const float64 v1 = go_iq4xs_load64(src, r, boff + 8 + 32, dl[2], dl[3]);
			v_bf16_st_tnsr((int5){b * 256, r, 0, 0, 0}, dst,
				       v_convert_f32_to_bf16_all_b(go_lin128_to_eo(v0, v1)));

			const float64 v2 = go_iq4xs_load64(src, r, boff + 8 + 64, dl[4], dl[5]);
			const float64 v3 = go_iq4xs_load64(src, r, boff + 8 + 96, dl[6], dl[7]);
			v_bf16_st_tnsr((int5){b * 256 + 128, r, 0, 0, 0}, dst,
				       v_convert_f32_to_bf16_all_b(go_lin128_to_eo(v2, v3)));
		}
	}
}
