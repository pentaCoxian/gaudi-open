#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_gemv_q6_k.c — 24-TPC Q6_K x F32 -> F32 GEMV.
 *   in : W   u8  [row_bytes, N, a2, a3]  (210 bytes per 256 weights)
 *        X   f32 [K, M, b2, b3]
 *   out: Y   f32 [N, M, b2, b3]
 *   srf[0..2]: K, N, M
 *   srf[3..4]: a2, a3
 *   srf[5..6]: b2, b3
 * Index space: [N_blks * M * b2 * b3, 1] where N_blks = ceil(N / 64)
 */
static inline int go_ld_i8(const void __global *p)
{
	unsigned int u = go_ld_u8(p);
	return (u >= 128u) ? ((int)u - 256) : (int)u;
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
	const int nsb = K >> 8;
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
		for (int n = n0; n < n1; ++n) {
			float64 acc = 0.0f;
			for (int b = 0; b < nsb; ++b) {
				const int boff = b * 210;
				const int kbase = b << 8;
				const float d = go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){boff + 208, n, j2, j3, 0}, W)));

				for (int h = 0; h < 2; ++h) {
					const int ql_off = boff + h * 64;
					const int qh_off = boff + 128 + h * 32;
					const int sc_off = boff + 192 + h * 8;
					const float64 x0 = v_f32_ld_tnsr_b((int5){kbase + h * 128,      m, i2, i3, 0}, X);
					const float64 x1 = v_f32_ld_tnsr_b((int5){kbase + h * 128 + 64, m, i2, i3, 0}, X);
					float64 w0 = 0.0f, w1 = 0.0f;
					for (int is = 0; is < 2; ++is) {
						const float sc0 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 0, n, j2, j3, 0}, W));
						const float sc2 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 2, n, j2, j3, 0}, W));
						const float sc4 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 4, n, j2, j3, 0}, W));
						const float sc6 = d * (float)go_ld_i8(gen_addr((int5){sc_off + is + 6, n, j2, j3, 0}, W));
						for (int ll = 0; ll < 16; ++ll) {
							const int l = (is << 4) + ll;
							const unsigned int ql0 = go_ld_u8(gen_addr((int5){ql_off + l,      n, j2, j3, 0}, W));
							const unsigned int ql1 = go_ld_u8(gen_addr((int5){ql_off + l + 32, n, j2, j3, 0}, W));
							const unsigned int qh  = go_ld_u8(gen_addr((int5){qh_off + l,      n, j2, j3, 0}, W));

							const int q1 = (int)((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
							const int q2 = (int)((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
							const int q3 = (int)((ql0 >> 4)   | (((qh >> 4) & 3u) << 4)) - 32;
							const int q4 = (int)((ql1 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32;

							w0 = v_f32_sel_eq_i32_b(lane, l,      (float64)(sc0 * (float)q1), w0);
							w0 = v_f32_sel_eq_i32_b(lane, l + 32, (float64)(sc2 * (float)q2), w0);
							w1 = v_f32_sel_eq_i32_b(lane, l,      (float64)(sc4 * (float)q3), w1);
							w1 = v_f32_sel_eq_i32_b(lane, l + 32, (float64)(sc6 * (float)q4), w1);
						}
					}
					acc = v_f32_mac_b(w0, x0, acc);
					acc = v_f32_mac_b(w1, x1, acc);
				}
			}
			out = v_f32_sel_eq_i32_b(lane, n - n0, go_reduce_add(acc), out);
		}
		v_f32_st_tnsr((int5){n0, m, i2, i3, 0}, Y, out);
	}
}
