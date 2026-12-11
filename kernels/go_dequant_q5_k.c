#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_q5_k.c — 24-TPC Q5_K [K, rows] -> BF16 [K, rows] for 4-DCORE MME (lookup=0).
 *   GGML block_q5_K (QK_K=256, 176 bytes):
 *     [0..1]    fp16 d
 *     [2..3]    fp16 dmin
 *     [4..15]   u8 scales[12] (packed 6-bit scale & min for 8 sub-blocks of 32 elems)
 *     [16..47]  u8 qh[32]     (high 5th bit: bit 2*c for chunk c low nibble, bit 2*c+1 for high nibble)
 *     [48..175] u8 qs[128]    (4 chunks of 32 bytes; low nibble -> 32 elems, high nibble -> 32 elems)
 *   in : src u8   [row_bytes, rows]
 *   out: dst bf16 [K, rows]
 *   srf[0]: K (multiple of 256)
 * Index space: [rows, 1]
 */
static inline unsigned int go_q5k_sc(int j, const unsigned int sc[12])
{
	return (j < 4) ? (sc[j] & 63u) : ((sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4));
}

static inline unsigned int go_q5k_min(int j, const unsigned int sc[12])
{
	return (j < 4) ? (sc[j + 4] & 63u) : ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
}

static inline void go_q5k_emit_128(tensor src, tensor dst, int r, int boff_qh, int boff_qs, int col,
				   unsigned int bit0,
				   float d0, float m0, float d1, float m1,
				   float d2, float m2, float d3, float m3)
{
	const int64 lane = (int64)V_LANE_ID_32;
	const unsigned int m_b0 = 1u << bit0;
	const unsigned int m_b1 = 1u << (bit0 + 1u);
	const unsigned int m_b2 = 1u << (bit0 + 2u);
	const unsigned int m_b3 = 1u << (bit0 + 3u);

	float64 v0 = 0.0f;
	for (int i = 0; i < 32; ++i) {
		const unsigned int q  = go_ld_u8(gen_addr((int5){boff_qs + i, r, 0, 0, 0}, src));
		const unsigned int qh = go_ld_u8(gen_addr((int5){boff_qh + i, r, 0, 0, 0}, src));
		const unsigned int ql = (q & 0xFu) + ((qh & m_b0) ? 16u : 0u);
		const unsigned int qi = (q >> 4)   + ((qh & m_b1) ? 16u : 0u);
		const float lo = d0 * (float)ql - m0;
		const float hi = d1 * (float)qi - m1;
		v0 = v_f32_sel_eq_i32_b(lane, i,      (float64)lo, v0);
		v0 = v_f32_sel_eq_i32_b(lane, i + 32, (float64)hi, v0);
	}
	float64 v1 = 0.0f;
	for (int i = 0; i < 32; ++i) {
		const unsigned int q  = go_ld_u8(gen_addr((int5){boff_qs + 32 + i, r, 0, 0, 0}, src));
		const unsigned int qh = go_ld_u8(gen_addr((int5){boff_qh + i,      r, 0, 0, 0}, src));
		const unsigned int ql = (q & 0xFu) + ((qh & m_b2) ? 16u : 0u);
		const unsigned int qi = (q >> 4)   + ((qh & m_b3) ? 16u : 0u);
		const float lo = d2 * (float)ql - m2;
		const float hi = d3 * (float)qi - m3;
		v1 = v_f32_sel_eq_i32_b(lane, i,      (float64)lo, v1);
		v1 = v_f32_sel_eq_i32_b(lane, i + 32, (float64)hi, v1);
	}
	const float128 eo = go_lin128_to_eo(v0, v1);
	v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, dst, v_convert_f32_to_bf16_all_b(eo));
}

void main(tensor src, tensor dst, int K)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int nb     = K >> 8;

	for (int r = start[0]; r < end[0]; ++r) {
		for (int b = 0; b < nb; ++b) {
			const int boff = b * 176;
			const float d    = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff,     r, 0, 0, 0}, src)));
			const float dmin = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff + 2, r, 0, 0, 0}, src)));
			unsigned int sc[12];
			for (int k = 0; k < 12; ++k)
				sc[k] = go_ld_u8(gen_addr((int5){boff + 4 + k, r, 0, 0, 0}, src));

			go_q5k_emit_128(src, dst, r, boff + 16, boff + 48, b * 256, 0u,
					d * (float)go_q5k_sc(0, sc), dmin * (float)go_q5k_min(0, sc),
					d * (float)go_q5k_sc(1, sc), dmin * (float)go_q5k_min(1, sc),
					d * (float)go_q5k_sc(2, sc), dmin * (float)go_q5k_min(2, sc),
					d * (float)go_q5k_sc(3, sc), dmin * (float)go_q5k_min(3, sc));

			go_q5k_emit_128(src, dst, r, boff + 16, boff + 48 + 64, b * 256 + 128, 4u,
					d * (float)go_q5k_sc(4, sc), dmin * (float)go_q5k_min(4, sc),
					d * (float)go_q5k_sc(5, sc), dmin * (float)go_q5k_min(5, sc),
					d * (float)go_q5k_sc(6, sc), dmin * (float)go_q5k_min(6, sc),
					d * (float)go_q5k_sc(7, sc), dmin * (float)go_q5k_min(7, sc));
		}
	}
}
