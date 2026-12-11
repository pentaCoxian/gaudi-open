#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_gemv_q4_0.c — Vectorized 24-TPC Q4_0 x F32 -> F32 GEMV (SIMD v_u8_ld_tnsr + v_convert_i8_to_f32_all_b).
 *   in : W   u8  [row_bytes, N, a2, a3]  (18 bytes per 32 weights)
 *        X   f32 [K, M, b2, b3]
 *   out: Y   f32 [N, M, b2, b3]
 *   srf[0..2]: K, N, M
 *   srf[3..4]: a2, a3
 *   srf[5..6]: b2, b3
 * Index space: [N_blks * M * b2 * b3, 1] where N_blks = ceil(N / 64)
 */
static inline float256 go_pack_x16_s4(float64 x_lin)
{
	const float64 fz = 0.0f;
	const int64 lane = (int64)V_LANE_ID_32;
	const float128 eo1  = go_lin128_to_eo(x_lin, fz);
	const float128 eo_e = go_lin128_to_eo(eo1.v1, fz);
	const float128 eo_o = go_lin128_to_eo(eo1.v2, fz);
	float256 r;
	r.v1 = v_f32_sel_less_i32_b(lane, 4, eo_e.v1, fz);
	r.v2 = v_f32_sel_less_i32_b(lane, 4, eo_o.v1, fz);
	r.v3 = v_f32_sel_less_i32_b(lane, 4, eo_e.v2, fz);
	r.v4 = v_f32_sel_less_i32_b(lane, 4, eo_o.v2, fz);
	return r;
}

static inline float64 go_q4_block_dot(uchar256 raw,
				      float64 xl0, float64 xl1, float64 xl2, float64 xl3,
				      float64 xh0, float64 xh1, float64 xh2, float64 xh3)
{
	const uchar256 m0f = (uchar256)0x0Fu;
	const uchar256 v8  = (uchar256)8u;
	const uchar256 lo_u = (raw & m0f) - v8;
	const uchar256 hi_u = (raw >> (uchar256)4u) - v8;
	const float256 wlo = v_convert_i8_to_f32_all_b(*(char256 *)&lo_u);
	const float256 whi = v_convert_i8_to_f32_all_b(*(char256 *)&hi_u);
	float64 d = wlo.v1 * xl0;
	d = v_f32_mac_b(wlo.v2, xl1, d);
	d = v_f32_mac_b(wlo.v3, xl2, d);
	d = v_f32_mac_b(wlo.v4, xl3, d);
	d = v_f32_mac_b(whi.v1, xh0, d);
	d = v_f32_mac_b(whi.v2, xh1, d);
	d = v_f32_mac_b(whi.v3, xh2, d);
	d = v_f32_mac_b(whi.v4, xh3, d);
	return d;
}

void main(tensor W, tensor X, tensor Y,
	  int K, int N, int M, int a2, int a3, int b2, int b3)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int nblks = (N + 63) >> 6;
	const int r2 = go_idiv(b2, a2);
	const int r3 = go_idiv(b3, a3);
	const int mb = M * nblks;
	const int b2mb = b2 * mb;
	const int nq = K >> 5;
	const int64 lane = (int64)V_LANE_ID_32;
	(void)b3;

	for (int work = start[0]; work < end[0]; ++work) {
		const int i3 = go_idiv(work, b2mb);
		const int rem1 = work - i3 * b2mb;
		const int i2 = go_idiv(rem1, mb);
		const int rem2 = rem1 - i2 * mb;
		const int m = go_idiv(rem2, nblks);
		const int nb = rem2 - m * nblks;
		const int n0 = nb << 6;
		int n1 = n0 + 64;
		if (n1 > N) n1 = N;

		const int j2 = go_idiv(i2, r2);
		const int j3 = go_idiv(i3, r3);

		float64 out = 0.0f;
		for (int ng = n0; ng < n1; ng += 4) {
			const int cnt = (ng + 4 <= n1) ? 4 : (n1 - ng);
			float64 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
			for (int b = 0; b < nq; ++b) {
				const int boff = b * 18;
				const int k0 = b << 5;
				const float64 xlo_v = v_f32_ld_tnsr_b((int5){k0,      m, i2, i3, 0}, X);
				const float64 xhi_v = v_f32_ld_tnsr_b((int5){k0 + 16, m, i2, i3, 0}, X);
				const float256 xlp = go_pack_x16_s4(xlo_v);
				const float256 xhp = go_pack_x16_s4(xhi_v);
				const float64 xl0 = xlp.v1, xl1 = xlp.v2, xl2 = xlp.v3, xl3 = xlp.v4;
				const float64 xh0 = xhp.v1, xh1 = xhp.v2, xh2 = xhp.v3, xh3 = xhp.v4;

				{
					const float sc = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, ng, j2, j3, 0}, W)));
					const uchar256 raw = v_u8_ld_tnsr_b((int5){boff + 2, ng, j2, j3, 0}, W);
					acc0 = v_f32_mac_b(go_q4_block_dot(raw, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3),
							   (float64)sc, acc0);
				}
				if (cnt > 1) {
					const float sc = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, ng + 1, j2, j3, 0}, W)));
					const uchar256 raw = v_u8_ld_tnsr_b((int5){boff + 2, ng + 1, j2, j3, 0}, W);
					acc1 = v_f32_mac_b(go_q4_block_dot(raw, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3),
							   (float64)sc, acc1);
				}
				if (cnt > 2) {
					const float sc = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, ng + 2, j2, j3, 0}, W)));
					const uchar256 raw = v_u8_ld_tnsr_b((int5){boff + 2, ng + 2, j2, j3, 0}, W);
					acc2 = v_f32_mac_b(go_q4_block_dot(raw, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3),
							   (float64)sc, acc2);
				}
				if (cnt > 3) {
					const float sc = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, ng + 3, j2, j3, 0}, W)));
					const uchar256 raw = v_u8_ld_tnsr_b((int5){boff + 2, ng + 3, j2, j3, 0}, W);
					acc3 = v_f32_mac_b(go_q4_block_dot(raw, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3),
							   (float64)sc, acc3);
				}
			}
			out = v_f32_sel_eq_i32_b(lane, ng - n0,     go_reduce_add(acc0), out);
			if (cnt > 1) out = v_f32_sel_eq_i32_b(lane, ng - n0 + 1, go_reduce_add(acc1), out);
			if (cnt > 2) out = v_f32_sel_eq_i32_b(lane, ng - n0 + 2, go_reduce_add(acc2), out);
			if (cnt > 3) out = v_f32_sel_eq_i32_b(lane, ng - n0 + 3, go_reduce_add(acc3), out);
		}
		v_f32_st_tnsr((int5){n0, m, i2, i3, 0}, Y, out);
	}
}
