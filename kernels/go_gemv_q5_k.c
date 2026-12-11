#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_gemv_q5_k.c — Vectorized 24-TPC Q5_K x F32 -> F32 GEMV (176 B / 256 weights, lookup=0).
 *   in : W   u8  [row_bytes, N, a2, a3]
 *        X   f32 [K, M, b2, b3]
 *   out: Y   f32 [N, M, b2, b3]
 *   srf[0..2]: K, N, M
 *   srf[3..4]: a2, a3
 *   srf[5..6]: b2, b3
 * Index space: [N_blks * M * b2 * b3, 1] where N_blks = ceil(N / 64)
 */
static inline float256 go_pack_x32_s5(float64 x_lin)
{
	const float64 fz = 0.0f;
	const int64 lane = (int64)V_LANE_ID_32;
	const float128 eo1  = go_lin128_to_eo(x_lin, fz);
	const float128 eo_e = go_lin128_to_eo(eo1.v1, fz);
	const float128 eo_o = go_lin128_to_eo(eo1.v2, fz);
	float256 r;
	r.v1 = v_f32_sel_less_i32_b(lane, 8, eo_e.v1, fz);
	r.v2 = v_f32_sel_less_i32_b(lane, 8, eo_o.v1, fz);
	r.v3 = v_f32_sel_less_i32_b(lane, 8, eo_e.v2, fz);
	r.v4 = v_f32_sel_less_i32_b(lane, 8, eo_o.v2, fz);
	return r;
}

void main(tensor W, tensor X, tensor Y,
	  int K, int N, int M, int a2, int a3, int b2, int b3)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int nblks  = (N + 63) >> 6;
	const int r2     = go_idiv(b2, a2);
	const int r3     = go_idiv(b3, a3);
	const int mb     = M * nblks;
	const int b2mb   = b2 * mb;
	const int nsb    = K >> 8;
	const int64 lane = (int64)V_LANE_ID_32;
	const uchar256 m0f = (uchar256)0x0Fu;
	const uchar256 m01 = (uchar256)0x01u;
	(void)b3;

	for (int work = start[0]; work < end[0]; ++work) {
		const int i3   = go_idiv(work, b2mb);
		const int rem1 = work - i3 * b2mb;
		const int i2   = go_idiv(rem1, mb);
		const int rem2 = rem1 - i2 * mb;
		const int m    = go_idiv(rem2, nblks);
		const int nb   = rem2 - m * nblks;
		const int n0   = nb << 6;
		int n1 = n0 + 64;
		if (n1 > N) n1 = N;

		const int j2 = go_idiv(i2, r2);
		const int j3 = go_idiv(i3, r3);

		float64 out = 0.0f;
		for (int n = n0; n < n1; ++n) {
			float64 acc = 0.0f;
			for (int b = 0; b < nsb; ++b) {
				const int boff  = b * 176;
				const int kbase = b << 8;
				const float d    = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff,     n, j2, j3, 0}, W)));
				const float dmin = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff + 2, n, j2, j3, 0}, W)));
				const uchar256 qh_v = v_u8_ld_tnsr_b((int5){boff + 16, n, j2, j3, 0}, W);

				for (int c = 0; c < 4; ++c) {
					const int j0 = 2 * c;
					const int j1 = 2 * c + 1;
					unsigned int s_lo, m_lo, s_hi, m_hi;
					if (c < 2) {
						s_lo = go_ld_u8(gen_addr((int5){boff + 4 + j0,     n, j2, j3, 0}, W)) & 63u;
						m_lo = go_ld_u8(gen_addr((int5){boff + 4 + j0 + 4, n, j2, j3, 0}, W)) & 63u;
						s_hi = go_ld_u8(gen_addr((int5){boff + 4 + j1,     n, j2, j3, 0}, W)) & 63u;
						m_hi = go_ld_u8(gen_addr((int5){boff + 4 + j1 + 4, n, j2, j3, 0}, W)) & 63u;
					} else {
						const unsigned int b0_a = go_ld_u8(gen_addr((int5){boff + 4 + j0 + 4, n, j2, j3, 0}, W));
						const unsigned int b0_b = go_ld_u8(gen_addr((int5){boff + 4 + j0 - 4, n, j2, j3, 0}, W));
						const unsigned int b0_c = go_ld_u8(gen_addr((int5){boff + 4 + j0,     n, j2, j3, 0}, W));
						s_lo = (b0_a & 0xFu) | ((b0_b >> 6) << 4);
						m_lo = (b0_a >> 4)   | ((b0_c >> 6) << 4);
						const unsigned int b1_a = go_ld_u8(gen_addr((int5){boff + 4 + j1 + 4, n, j2, j3, 0}, W));
						const unsigned int b1_b = go_ld_u8(gen_addr((int5){boff + 4 + j1 - 4, n, j2, j3, 0}, W));
						const unsigned int b1_c = go_ld_u8(gen_addr((int5){boff + 4 + j1,     n, j2, j3, 0}, W));
						s_hi = (b1_a & 0xFu) | ((b1_b >> 6) << 4);
						m_hi = (b1_a >> 4)   | ((b1_c >> 6) << 4);
					}

					const float64 xlo_v = v_f32_ld_tnsr_b((int5){kbase + c * 64,      m, i2, i3, 0}, X);
					const float64 xhi_v = v_f32_ld_tnsr_b((int5){kbase + c * 64 + 32, m, i2, i3, 0}, X);
					const float256 xlp  = go_pack_x32_s5(xlo_v);
					const float256 xhp  = go_pack_x32_s5(xhi_v);

					const uchar256 raw  = v_u8_ld_tnsr_b((int5){boff + 48 + c * 32, n, j2, j3, 0}, W);
					const uchar256 h_lo = ((qh_v >> (uchar256)(unsigned char)(2 * c))     & m01) << (uchar256)4u;
					const uchar256 h_hi = ((qh_v >> (uchar256)(unsigned char)(2 * c + 1)) & m01) << (uchar256)4u;
					const uchar256 lo_u = (raw & m0f) | h_lo;
					const uchar256 hi_u = (raw >> (uchar256)4u) | h_hi;
					const float256 wlo  = v_convert_i8_to_f32_all_b(*(char256 *)&lo_u);
					const float256 whi  = v_convert_i8_to_f32_all_b(*(char256 *)&hi_u);

					float64 d_lo = wlo.v1 * xlp.v1;
					d_lo = v_f32_mac_b(wlo.v2, xlp.v2, d_lo);
					d_lo = v_f32_mac_b(wlo.v3, xlp.v3, d_lo);
					d_lo = v_f32_mac_b(wlo.v4, xlp.v4, d_lo);

					float64 d_hi = whi.v1 * xhp.v1;
					d_hi = v_f32_mac_b(whi.v2, xhp.v2, d_hi);
					d_hi = v_f32_mac_b(whi.v3, xhp.v3, d_hi);
					d_hi = v_f32_mac_b(whi.v4, xhp.v4, d_hi);

					const float64 sum_xlo = v_f32_sel_less_i32_b(lane, 32, xlo_v, (float64)0.0f);
					const float64 sum_xhi = v_f32_sel_less_i32_b(lane, 32, xhi_v, (float64)0.0f);

					acc = v_f32_mac_b(d_lo, (float64)(d * (float)s_lo), acc);
					acc = v_f32_mac_b(d_hi, (float64)(d * (float)s_hi), acc);
					acc = v_f32_mac_b(sum_xlo, (float64)(-dmin * (float)m_lo), acc);
					acc = v_f32_mac_b(sum_xhi, (float64)(-dmin * (float)m_hi), acc);
				}
			}
			out = v_f32_sel_eq_i32_b(lane, n - n0, go_reduce_add(acc), out);
		}
		v_f32_st_tnsr((int5){n0, m, i2, i3, 0}, Y, out);
	}
}
