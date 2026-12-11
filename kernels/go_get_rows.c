#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_get_rows.c — Generic GGML_OP_GET_ROWS (F32, BF16, F16, Q8_0, Q4_0 -> F32 output, 24 TPCs).
 *   in : src  (byte-addressed uint8 for Q8_0/Q4_0; typed for F32/BF16/F16)
 *        ids  i32 [n_ids, n_b2, n_b3]
 *   out: dst  f32 [ne0, n_ids, n_b2, n_b3]
 *   srf[0]: ne0
 *   srf[1]: n_ids (dst ne1)
 *   srf[2]: n_b2  (dst ne2)
 *   srf[3]: s2    (src ne2)
 *   srf[4]: s3    (src ne3)
 *   srf[5]: src_type (0=F32, 1=BF16, 2=F16, 3=Q8_0, 4=Q4_0)
 *   srf[6]: row_bytes (for Q8_0/Q4_0: bytes per row of src)
 *   srf[7]: s_rows (src ne1, for Q8_0/Q4_0 3D offset)
 * Index space: [n_ids * n_b2 * n_b3, 1]
 */
void main(tensor src, tensor ids, tensor dst,
	  int ne0, int n_ids, int n_b2, int s2, int s3, int src_type, int row_bytes, int s_rows)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int n12 = n_ids * n_b2;
	const int64 lane = (int64)V_LANE_ID_32;
	(void)s3;

	for (int work = start[0]; work < end[0]; ++work) {
		const int i3 = go_idiv(work, n12);
		const int rem = work - i3 * n12;
		const int i2 = go_idiv(rem, n_ids);
		const int i1 = rem - i2 * n_ids;
		const int j2 = (s2 == 1) ? 0 : go_imod(i2, s2);
		const int row_id = *(int __global *)gen_addr((int5){i1, i2, i3, 0, 0}, ids);

		if (src_type == 0) {
			const int n64 = (ne0 + 63) >> 6;
			for (int v = 0; v < n64; ++v) {
				const int col = v << 6;
				const float64 x = v_f32_ld_tnsr_b((int5){col, row_id, j2, i3, 0}, src);
				v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, x);
			}
		} else if (src_type == 1 || src_type == 2) {
			const int n128 = (ne0 + 127) >> 7;
			for (int t = 0; t < n128; ++t) {
				const int col = t << 7;
				float128 eo;
				if (src_type == 1)
					eo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, row_id, j2, i3, 0}, src));
				else
					eo = v_convert_f16_to_f32_all_b(v_f16_ld_tnsr_b((int5){col, row_id, j2, i3, 0}, src));
				const float128 lin = go_eo_to_lin128(eo);
				v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, lin.v1);
				if (col + 64 < ne0)
					v_f32_st_tnsr((int5){col + 64, i1, i2, i3, 0}, dst, lin.v2);
			}
		} else if (src_type == 3) {
			/* Q8_0: 34 bytes per 32 elements */
			const int r_flat = ((i3 * s2) + j2) * s_rows + row_id;
			const int n64 = (ne0 + 63) >> 6;
			for (int v = 0; v < n64; ++v) {
				const int col = v << 6;
				float64 out = 0.0f;
				for (int sub = 0; sub < 2; ++sub) {
					const int bidx = (col >> 5) + sub;
					if ((bidx << 5) >= ne0) break;
					const int boff = bidx * 34;
					const unsigned int lo = go_ld_u8(gen_addr((int5){boff,     r_flat, 0, 0, 0}, src));
					const unsigned int hi = go_ld_u8(gen_addr((int5){boff + 1, r_flat, 0, 0, 0}, src));
					const float sc = go_fp16_to_f32_s(lo | (hi << 8));
					for (int j = 0; j < 32; ++j) {
						const int c = (bidx << 5) + j;
						if (c >= ne0) break;
						const int q = (int)(*(signed char __global *)gen_addr((int5){boff + 2 + j, r_flat, 0, 0, 0}, src));
						out = v_f32_sel_eq_i32_b(lane, (sub << 5) + j, (float64)((float)q * sc), out);
					}
				}
				v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, out);
			}
			(void)row_bytes;
		} else if (src_type == 4) {
			/* Q4_0: 18 bytes per 32 elements (low nibble -> 0..15, high nibble -> 16..31) */
			const int r_flat = ((i3 * s2) + j2) * s_rows + row_id;
			const int n64 = (ne0 + 63) >> 6;
			for (int v = 0; v < n64; ++v) {
				const int col = v << 6;
				float64 out = 0.0f;
				for (int sub = 0; sub < 2; ++sub) {
					const int bidx = (col >> 5) + sub;
					if ((bidx << 5) >= ne0) break;
					const int boff = bidx * 18;
					const unsigned int lo = go_ld_u8(gen_addr((int5){boff,     r_flat, 0, 0, 0}, src));
					const unsigned int hi = go_ld_u8(gen_addr((int5){boff + 1, r_flat, 0, 0, 0}, src));
					const float sc = go_fp16_to_f32_s(lo | (hi << 8));
					for (int j = 0; j < 16; ++j) {
						const unsigned int b = go_ld_u8(gen_addr((int5){boff + 2 + j, r_flat, 0, 0, 0}, src));
						const float v_lo = (float)((int)(b & 0x0Fu) - 8) * sc;
						const float v_hi = (float)((int)((b >> 4) & 0x0Fu) - 8) * sc;
						out = v_f32_sel_eq_i32_b(lane, (sub << 5) + j,      (float64)v_lo, out);
						out = v_f32_sel_eq_i32_b(lane, (sub << 5) + j + 16, (float64)v_hi, out);
					}
				}
				v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, out);
			}
		} else if (src_type == 5) {
			/* Q4_K: 144 bytes per 256 elements */
			const int r_flat = ((i3 * s2) + j2) * s_rows + row_id;
			const int nsb = ne0 >> 8;
			for (int b = 0; b < nsb; ++b) {
				const int boff = b * 144;
				const float d    = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff,     r_flat, 0, 0, 0}, src)));
				const float dmin = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff + 2, r_flat, 0, 0, 0}, src)));
				unsigned int sc[12];
				for (int k = 0; k < 12; ++k)
					sc[k] = go_ld_u8(gen_addr((int5){boff + 4 + k, r_flat, 0, 0, 0}, src));
				for (int c = 0; c < 4; ++c) {
					const int j0 = 2 * c, j1 = 2 * c + 1;
					const unsigned int s0 = (j0 < 4) ? (sc[j0] & 63u) : ((sc[j0 + 4] & 0xFu) | ((sc[j0 - 4] >> 6) << 4));
					const unsigned int m0 = (j0 < 4) ? (sc[j0 + 4] & 63u) : ((sc[j0 + 4] >> 4) | ((sc[j0] >> 6) << 4));
					const unsigned int s1 = (j1 < 4) ? (sc[j1] & 63u) : ((sc[j1 + 4] & 0xFu) | ((sc[j1 - 4] >> 6) << 4));
					const unsigned int m1 = (j1 < 4) ? (sc[j1 + 4] & 63u) : ((sc[j1 + 4] >> 4) | ((sc[j1] >> 6) << 4));
					const float d0 = d * (float)s0, dm0 = dmin * (float)m0;
					const float d1 = d * (float)s1, dm1 = dmin * (float)m1;
					float64 out = 0.0f;
					for (int j = 0; j < 32; ++j) {
						const unsigned int q = go_ld_u8(gen_addr((int5){boff + 16 + c * 32 + j, r_flat, 0, 0, 0}, src));
						out = v_f32_sel_eq_i32_b(lane, j,      (float64)(d0 * (float)(q & 0xFu) - dm0), out);
						out = v_f32_sel_eq_i32_b(lane, j + 32, (float64)(d1 * (float)(q >> 4)   - dm1), out);
					}
					v_f32_st_tnsr((int5){b * 256 + c * 64, i1, i2, i3, 0}, dst, out);
				}
			}
		} else if (src_type == 6) {
			/* Q6_K: 210 bytes per 256 elements */
			const int r_flat = ((i3 * s2) + j2) * s_rows + row_id;
			const int nsb = ne0 >> 8;
			for (int b = 0; b < nsb; ++b) {
				const int boff = b * 210;
				const float d = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff + 208, r_flat, 0, 0, 0}, src)));
				for (int h = 0; h < 2; ++h) {
					const int ql_off = boff + h * 64;
					const int qh_off = boff + 128 + h * 32;
					const int sc_off = boff + 192 + h * 8;
					float sc[8];
					for (int s = 0; s < 8; ++s) {
						unsigned int u = go_ld_u8(gen_addr((int5){sc_off + s, r_flat, 0, 0, 0}, src));
						int si = (u >= 128u) ? ((int)u - 256) : (int)u;
						sc[s] = d * (float)si;
					}
					float64 v0 = 0.0f, v1 = 0.0f;
					for (int l = 0; l < 32; ++l) {
						const int is = l >> 4;
						const unsigned int ql0 = go_ld_u8(gen_addr((int5){ql_off + l,      r_flat, 0, 0, 0}, src));
						const unsigned int ql1 = go_ld_u8(gen_addr((int5){ql_off + l + 32, r_flat, 0, 0, 0}, src));
						const unsigned int qh  = go_ld_u8(gen_addr((int5){qh_off + l,      r_flat, 0, 0, 0}, src));
						const int q1 = (int)((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
						const int q2 = (int)((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
						const int q3 = (int)((ql0 >> 4)   | (((qh >> 4) & 3u) << 4)) - 32;
						const int q4 = (int)((ql1 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32;
						v0 = v_f32_sel_eq_i32_b(lane, l,      (float64)(sc[is + 0] * (float)q1), v0);
						v0 = v_f32_sel_eq_i32_b(lane, l + 32, (float64)(sc[is + 2] * (float)q2), v0);
						v1 = v_f32_sel_eq_i32_b(lane, l,      (float64)(sc[is + 4] * (float)q3), v1);
						v1 = v_f32_sel_eq_i32_b(lane, l + 32, (float64)(sc[is + 6] * (float)q4), v1);
					}
					v_f32_st_tnsr((int5){b * 256 + h * 128,      i1, i2, i3, 0}, dst, v0);
					v_f32_st_tnsr((int5){b * 256 + h * 128 + 64, i1, i2, i3, 0}, dst, v1);
				}
			}
		} else if (src_type == 7) {
			/* Q5_K: 176 bytes per 256 elements */
			const int r_flat = ((i3 * s2) + j2) * s_rows + row_id;
			const int nsb = ne0 >> 8;
			for (int b = 0; b < nsb; ++b) {
				const int boff = b * 176;
				const float d    = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff,     r_flat, 0, 0, 0}, src)));
				const float dmin = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff + 2, r_flat, 0, 0, 0}, src)));
				unsigned int sc[12];
				for (int k = 0; k < 12; ++k)
					sc[k] = go_ld_u8(gen_addr((int5){boff + 4 + k, r_flat, 0, 0, 0}, src));
				for (int c = 0; c < 4; ++c) {
					const int j0 = 2 * c, j1 = 2 * c + 1;
					const unsigned int s0 = (j0 < 4) ? (sc[j0] & 63u) : ((sc[j0 + 4] & 0xFu) | ((sc[j0 - 4] >> 6) << 4));
					const unsigned int m0 = (j0 < 4) ? (sc[j0 + 4] & 63u) : ((sc[j0 + 4] >> 4) | ((sc[j0] >> 6) << 4));
					const unsigned int s1 = (j1 < 4) ? (sc[j1] & 63u) : ((sc[j1 + 4] & 0xFu) | ((sc[j1 - 4] >> 6) << 4));
					const unsigned int m1 = (j1 < 4) ? (sc[j1 + 4] & 63u) : ((sc[j1 + 4] >> 4) | ((sc[j1] >> 6) << 4));
					const float d0 = d * (float)s0, dm0 = dmin * (float)m0;
					const float d1 = d * (float)s1, dm1 = dmin * (float)m1;
					const unsigned int mb0 = 1u << (unsigned int)(2 * c);
					const unsigned int mb1 = 1u << (unsigned int)(2 * c + 1);
					float64 out = 0.0f;
					for (int j = 0; j < 32; ++j) {
						const unsigned int q  = go_ld_u8(gen_addr((int5){boff + 48 + c * 32 + j, r_flat, 0, 0, 0}, src));
						const unsigned int qh = go_ld_u8(gen_addr((int5){boff + 16 + j,          r_flat, 0, 0, 0}, src));
						const unsigned int ql = (q & 0xFu) + ((qh & mb0) ? 16u : 0u);
						const unsigned int qi = (q >> 4)   + ((qh & mb1) ? 16u : 0u);
						out = v_f32_sel_eq_i32_b(lane, j,      (float64)(d0 * (float)ql - dm0), out);
						out = v_f32_sel_eq_i32_b(lane, j + 32, (float64)(d1 * (float)qi - dm1), out);
					}
					v_f32_st_tnsr((int5){b * 256 + c * 64, i1, i2, i3, 0}, dst, out);
				}
			}
		} else {
			/* IQ4_XS (src_type == 8): 136 bytes per 256 elements */
			static const float kvals[16] = {
				-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
				   1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
			};
			const int r_flat = ((i3 * s2) + j2) * s_rows + row_id;
			const int nsb = ne0 >> 8;
			for (int b = 0; b < nsb; ++b) {
				const int boff = b * 136;
				const float d = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, r_flat, 0, 0, 0}, src)));
				const unsigned int sc_h = go_ld_u16(gen_addr((int5){boff + 2, r_flat, 0, 0, 0}, src));
				unsigned int sc_l[4];
				for (int s = 0; s < 4; ++s)
					sc_l[s] = go_ld_u8(gen_addr((int5){boff + 4 + s, r_flat, 0, 0, 0}, src));
				for (int c = 0; c < 4; ++c) {
					const int ib0 = 2 * c, ib1 = 2 * c + 1;
					const int ls0 = (int)(((sc_l[ib0 >> 1] >> (4 * (ib0 & 1))) & 0xFu) | (((sc_h >> (2 * ib0)) & 3u) << 4));
					const int ls1 = (int)(((sc_l[ib1 >> 1] >> (4 * (ib1 & 1))) & 0xFu) | (((sc_h >> (2 * ib1)) & 3u) << 4));
					const float dl0 = d * (float)(ls0 - 32);
					const float dl1 = d * (float)(ls1 - 32);
					float64 out = 0.0f;
					for (int j = 0; j < 16; ++j) {
						const unsigned int q0 = go_ld_u8(gen_addr((int5){boff + 8 + ib0 * 16 + j, r_flat, 0, 0, 0}, src));
						const unsigned int q1 = go_ld_u8(gen_addr((int5){boff + 8 + ib1 * 16 + j, r_flat, 0, 0, 0}, src));
						out = v_f32_sel_eq_i32_b(lane, j,      (float64)(dl0 * kvals[q0 & 0xFu]), out);
						out = v_f32_sel_eq_i32_b(lane, j + 16, (float64)(dl0 * kvals[q0 >> 4]),   out);
						out = v_f32_sel_eq_i32_b(lane, j + 32, (float64)(dl1 * kvals[q1 & 0xFu]), out);
						out = v_f32_sel_eq_i32_b(lane, j + 48, (float64)(dl1 * kvals[q1 >> 4]),   out);
					}
					v_f32_st_tnsr((int5){b * 256 + c * 64, i1, i2, i3, 0}, dst, out);
				}
			}
		}
	}
}
