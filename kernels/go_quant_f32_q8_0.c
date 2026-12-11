#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_quant_f32_q8_0.c — 24-TPC F32 -> Q8_0 (34 B / 32 elems) quantizer for Q8_0 KV cache (lookup=0).
 *
 * Supports both contiguous CPY (use_ids=0) and indexed SET_ROWS (use_ids=1)!
 *   t0: src f32 [ne0, ne1, ne2, ne3]  (ne0 multiple of 32)
 *   t1: ids i32 [2, ne1, id2, id3]    (only read if use_ids != 0)
 *   t2: dst u8  [row_bytes, dst_rows, ne2, ne3]  (row_bytes = (ne0 / 32) * 34)
 *
 *   srf[0..3]: ne0, ne1, ne2, ne3
 *   srf[4..5]: id2, id3
 *   srf[6]:    use_ids (0 = CPY row i1 -> i1, 1 = SET_ROWS row i1 -> ids[0, i1, k2, k3])
 *
 * Index space: [ne1 * ne2 * ne3, 1]
 */
static inline unsigned int go_f32_to_fp16_s(float f)
{
	const unsigned int u = go_f32_as_u32(f);
	const unsigned int sign = (u >> 16) & 0x8000u;
	int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
	unsigned int mant = u & 0x7FFFFFu;
	if (exp <= 0) {
		if (exp < -10) return sign;
		mant = (mant | 0x800000u) >> (unsigned int)(1 - exp);
		return sign | ((mant + 0x1000u) >> 13);
	}
	if (exp >= 31) return sign | 0x7BFFu;
	mant += 0x1000u;
	if (mant & 0x800000u) {
		mant = 0u;
		exp += 1;
		if (exp >= 31) return sign | 0x7BFFu;
	}
	return sign | ((unsigned int)exp << 10) | (mant >> 13);
}

void main(tensor src, tensor ids, tensor dst,
	  int ne0, int ne1, int ne2, int ne3,
	  int id2, int id3, int use_ids)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int ne12   = ne1 * ne2;
	const int nb     = ne0 >> 5; /* blocks of 32 */
	(void)ne3;

	for (int work = start[0]; work < end[0]; ++work) {
		const int i3  = go_idiv(work, ne12);
		const int rem = work - i3 * ne12;
		const int i2  = go_idiv(rem, ne1);
		const int i1  = rem - i2 * ne1;
		int dst_row   = i1;
		if (use_ids) {
			const int k2 = (id2 == 1) ? 0 : go_imod(i2, id2);
			const int k3 = (id3 == 1) ? 0 : go_imod(i3, id3);
			dst_row = *(int __global *)gen_addr((int5){0, i1, k2, k3, 0}, ids);
		}

		for (int b = 0; b < nb; ++b) {
			const int col0 = b << 5;
			const int boff = b * 34;

			float vals[32];
			float amax = 0.0f;
			for (int j = 0; j < 32; ++j) {
				const float __global *xp = (const float __global *)gen_addr((int5){col0 + j, i1, i2, i3, 0}, src);
				const float v = *xp;
				vals[j] = v;
				const float av = (v < 0.0f) ? -v : v;
				if (av > amax) amax = av;
			}

			const float d    = amax * (1.0f / 127.0f);
			const float id   = (d > 1e-30f) ? go_rcp_s(d) : 0.0f;
			const unsigned int d16 = go_f32_to_fp16_s(d);

			unsigned char __global *p0 = (unsigned char __global *)gen_addr((int5){boff,     dst_row, i2, i3, 0}, dst);
			unsigned char __global *p1 = (unsigned char __global *)gen_addr((int5){boff + 1, dst_row, i2, i3, 0}, dst);
			*p0 = (unsigned char)(d16 & 0xFFu);
			*p1 = (unsigned char)((d16 >> 8) & 0xFFu);

			for (int j = 0; j < 32; ++j) {
				const float s = vals[j] * id;
				int q = (int)(s >= 0.0f ? (s + 0.5f) : (s - 0.5f));
				if (q > 127)  q = 127;
				if (q < -127) q = -127;
				signed char __global *qp = (signed char __global *)gen_addr((int5){boff + 2 + j, dst_row, i2, i3, 0}, dst);
				*qp = (signed char)q;
			}
		}
	}
}
