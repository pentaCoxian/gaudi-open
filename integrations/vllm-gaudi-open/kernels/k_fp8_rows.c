#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_fp8_rows.c — Per-row dynamic Gaudi2 FP8 E4M3 quantization (<= 240).
 *   in : x       bf16 [N, K]   (TPC dims [K, N], K % 256 == 0, K <= 8192)
 *   out: q       u8   [N, K]   (TPC dims [K, N], natural order)
 *        sc_out  f32  [N]      (TPC dims [N])
 * Index space: [N]
 */
#define GSWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

__local__ bfloat128 xbuf[48]; /* up to K = 6144 bf16 per row (12 KB + 2 KB tix < 16 KB) */
__local__ uchar256 tix[2][4];

void main(tensor x, tensor q, tensor sc_out)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int K = get_dim_size(x, 0);
	const int nv = K >> 7;
	const float64 fz = 0.0f;
	const float64 eps = 1e-8f;
	const float64 inv240 = 1.0f / 240.0f;

	{
		const uint64 ln = V_LANE_ID_32;
		const uint64 j = ln & 15;
		const uint64 isb = v_u32_sel_less_u32_b(j, 8, 0, 1);
		for (int cb = 0; cb < 2; ++cb) {
			const uint64 o = ((j & 7) << 1) + (unsigned int)cb;
			const uint64 ishi = v_u32_sel_less_u32_b(o, 8, 0, 1);
			const uint64 idx = (o & 7) | 0x80;
			for (int t = 0; t < 4; ++t) {
				const unsigned int want_b = t >> 1, want_hi = t & 1;
				uint64 m = v_u32_sel_eq_u32_b(isb, want_b, idx, 0);
				m = v_u32_sel_eq_u32_b(ishi, want_hi, m, 0);
				tix[cb][t] = *(uchar256 *)&m;
			}
		}
	}

	for (int s = start[0]; s < end[0]; ++s) {
		float64 amax = 0.0f;
		for (int jv = 0; jv < nv; ++jv) {
			const bfloat128 v = v_bf16_ld_tnsr_b((int5){jv << 7, s, 0, 0, 0}, x);
			xbuf[jv] = v;
			const float128 f = v_convert_bf16_to_f32_all_b(v);
			amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2)));
		}
		const float64 m = q4_reduce_max(amax);
		const float64 mm = v_f32_max_b(m, eps);
		float64 sc = mm * inv240;
		sc = v_f32_mac_b(v_f32_mac_b(sc, (float64)(-240.0f), mm), inv240, sc);
		/* Store 1 scalar float sc[s] (sc_out has TPC dims [1, N]) */
		v_f32_st_tnsr((int5){0, s, 0, 0, 0}, sc_out, sc);
		const float64 inv = q4_rcp(sc);
		const float64 nsc = -sc;

		for (int jv = 0; jv < nv; jv += 2) {
			const float128 fp = v_convert_bf16_to_f32_all_b(xbuf[jv]);
			const float128 fq = v_convert_bf16_to_f32_all_b(xbuf[jv + 1]);
#define DIV(X) v_f32_mac_b(v_f32_mac_b((X) * inv, nsc, (X)), inv, (X) * inv)
			const float64 e0 = DIV(fp.v1), o0 = DIV(fp.v2), e1 = DIV(fq.v1), o1 = DIV(fq.v2);
			float64 ae = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), fz);
			ae = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ae);
			float64 be = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), fz);
			be = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), be);
			float64 ao = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), fz);
			ao = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ao);
			float64 bo = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), fz);
			bo = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), bo);
			const float64 aeh = v_f32_mov_group_b(ae, 0xffffffff, GSWAP, fz);
			const float64 beh = v_f32_mov_group_b(be, 0xffffffff, GSWAP, fz);
			const float64 aoh = v_f32_mov_group_b(ao, 0xffffffff, GSWAP, fz);
			const float64 boh = v_f32_mov_group_b(bo, 0xffffffff, GSWAP, fz);
			float64 q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#define GATHER4(Q, CB, A, AH, B, BH)                       \
			Q = v_f32_shuffle_b(A, tix[CB][0], 0, Q);  \
			Q = v_f32_shuffle_b(AH, tix[CB][1], 0, Q); \
			Q = v_f32_shuffle_b(B, tix[CB][2], 0, Q);  \
			Q = v_f32_shuffle_b(BH, tix[CB][3], 0, Q);
			GATHER4(q0, 0, ae, aeh, be, beh)
			GATHER4(q1, 0, ao, aoh, bo, boh)
			GATHER4(q2, 1, ae, aeh, be, beh)
			GATHER4(q3, 1, ao, aoh, bo, boh)
			minifloat256 out8 = 0;
			out8 = v_convert_f32_to_f8_b(q0, SW_RHNE, 0, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q1, SW_RHNE, 1, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q2, SW_RHNE, 2, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q3, SW_RHNE, 3, out8, 1, 0);
			v_f8_st_tnsr((int5){jv << 7, s, 0, 0, 0}, q, out8);
		}
	}
}
