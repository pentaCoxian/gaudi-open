#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_gemv_iq4_xs.c — Vectorized 24-TPC IQ4_XS x F32 -> F32 GEMV (136 B / 256 weights, lookup=0).
 *   in : W   u8  [row_bytes, N, a2, a3]
 *        X   f32 [K, M, b2, b3]
 *   out: Y   f32 [N, M, b2, b3]
 *   srf[0..2]: K, N, M
 *   srf[3..4]: a2, a3
 *   srf[5..6]: b2, b3
 * Index space: [N_blks * M * b2 * b3, 1] where N_blks = ceil(N / 64)
 */
static inline float64 go_iq4nl_map_v(float64 q)
{
	/* Pure-ALU branchless 16-entry non-linear mapping (ZERO lookup instructions!) */
	float64 r = (float64)(-127.0f);
	r = v_f32_sel_eq_f32_b(q, (float64)1.0f,  (float64)(-104.0f), r);
	r = v_f32_sel_eq_f32_b(q, (float64)2.0f,  (float64)(-83.0f),  r);
	r = v_f32_sel_eq_f32_b(q, (float64)3.0f,  (float64)(-65.0f),  r);
	r = v_f32_sel_eq_f32_b(q, (float64)4.0f,  (float64)(-49.0f),  r);
	r = v_f32_sel_eq_f32_b(q, (float64)5.0f,  (float64)(-35.0f),  r);
	r = v_f32_sel_eq_f32_b(q, (float64)6.0f,  (float64)(-22.0f),  r);
	r = v_f32_sel_eq_f32_b(q, (float64)7.0f,  (float64)(-10.0f),  r);
	r = v_f32_sel_eq_f32_b(q, (float64)8.0f,  (float64)(1.0f),    r);
	r = v_f32_sel_eq_f32_b(q, (float64)9.0f,  (float64)(13.0f),   r);
	r = v_f32_sel_eq_f32_b(q, (float64)10.0f, (float64)(25.0f),   r);
	r = v_f32_sel_eq_f32_b(q, (float64)11.0f, (float64)(38.0f),   r);
	r = v_f32_sel_eq_f32_b(q, (float64)12.0f, (float64)(53.0f),   r);
	r = v_f32_sel_eq_f32_b(q, (float64)13.0f, (float64)(69.0f),   r);
	r = v_f32_sel_eq_f32_b(q, (float64)14.0f, (float64)(89.0f),   r);
	r = v_f32_sel_eq_f32_b(q, (float64)15.0f, (float64)(113.0f),  r);
	return r;
}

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
				const int boff  = b * 136;
				const int kbase = b << 8;
				const float d   = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff, n, j2, j3, 0}, W)));
				const unsigned int sc_h = go_ld_u16(gen_addr((int5){boff + 2, n, j2, j3, 0}, W));

				for (int ib = 0; ib < 8; ++ib) {
					const unsigned int sc_lb = go_ld_u8(gen_addr((int5){boff + 4 + (ib >> 1), n, j2, j3, 0}, W));
					const unsigned int lo4 = (sc_lb >> (4 * (ib & 1))) & 0xFu;
					const unsigned int hi2 = (sc_h >> (2 * ib)) & 3u;
					const float dl = d * (float)((int)(lo4 | (hi2 << 4)) - 32);

					const float64 xlo_v = v_f32_ld_tnsr_b((int5){kbase + ib * 32,      m, i2, i3, 0}, X);
					const float64 xhi_v = v_f32_ld_tnsr_b((int5){kbase + ib * 32 + 16, m, i2, i3, 0}, X);
					const float256 xlp  = go_pack_x16_s4(xlo_v);
					const float256 xhp  = go_pack_x16_s4(xhi_v);

					const uchar256 raw  = v_u8_ld_tnsr_b((int5){boff + 8 + ib * 16, n, j2, j3, 0}, W);
					const uchar256 lo_u = raw & m0f;
					const uchar256 hi_u = raw >> (uchar256)4u;
					const float256 wlo  = v_convert_i8_to_f32_all_b(*(char256 *)&lo_u);
					const float256 whi  = v_convert_i8_to_f32_all_b(*(char256 *)&hi_u);

					float64 dp = go_iq4nl_map_v(wlo.v1) * xlp.v1;
					dp = v_f32_mac_b(go_iq4nl_map_v(wlo.v2), xlp.v2, dp);
					dp = v_f32_mac_b(go_iq4nl_map_v(wlo.v3), xlp.v3, dp);
					dp = v_f32_mac_b(go_iq4nl_map_v(wlo.v4), xlp.v4, dp);
					dp = v_f32_mac_b(go_iq4nl_map_v(whi.v1), xhp.v1, dp);
					dp = v_f32_mac_b(go_iq4nl_map_v(whi.v2), xhp.v2, dp);
					dp = v_f32_mac_b(go_iq4nl_map_v(whi.v3), xhp.v3, dp);
					dp = v_f32_mac_b(go_iq4nl_map_v(whi.v4), xhp.v4, dp);

					acc = v_f32_mac_b(dp, (float64)dl, acc);
				}
			}
			out = v_f32_sel_eq_i32_b(lane, n - n0, go_reduce_add(acc), out);
		}
		v_f32_st_tnsr((int5){n0, m, i2, i3, 0}, Y, out);
	}
}
