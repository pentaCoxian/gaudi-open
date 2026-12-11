#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_cast_f32_fp8_143.c — Per-row dynamic FP32 -> Gaudi2 FP8 E4M3 (bias=7, <=240) quantization.
 *   in : x      f32 [K, N]
 *   out: q      u8  [K, N]  (natural order FP8_143 ready for 4-DCORE GO_DT_FP8_143 MME!)
 *        sc_out f32 [1, N]  (per-row scale: x ~= q * sc_out[row])
 *   srf[0]: K
 * Index space: [N, 1]
 */
void main(tensor x, tensor q, tensor sc_out, int K)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int n64 = (K + 63) >> 6;
	const int n256 = (K + 255) >> 8;
	const float64 fz = 0.0f;
	const float64 eps = 1e-8f;
	const float64 inv240 = 1.0f / 240.0f;
	const int64 lane = (int64)V_LANE_ID_32;

	/* Precompute natural-order byte-pack shuffle tables (proven silicon layout for v_convert_f32_to_f8_b) */
	uchar256 tix[2][4];
	{
		const uint64 ln = V_LANE_ID_32;
		const uint64 j = ln & 15u;
		const uint64 isb = v_u32_sel_less_u32_b(j, 8u, 0u, 1u);
		for (int cb = 0; cb < 2; ++cb) {
			const uint64 o = ((j & 7u) << 1) + (unsigned int)cb;
			const uint64 ishi = v_u32_sel_less_u32_b(o, 8u, 0u, 1u);
			const uint64 idx = (o & 7u) | 0x80u;
			for (int t = 0; t < 4; ++t) {
				const unsigned int want_b = (unsigned int)(t >> 1), want_hi = (unsigned int)(t & 1);
				uint64 m = v_u32_sel_eq_u32_b(isb, want_b, idx, 0u);
				m = v_u32_sel_eq_u32_b(ishi, want_hi, m, 0u);
				tix[cb][t] = *(uchar256 *)&m;
			}
		}
	}

	for (int s = start[0]; s < end[0]; ++s) {
		/* Pass 1: find row abs-max */
		float64 amax = 0.0f;
		for (int v = 0; v < n64; ++v) {
			const int col = v << 6;
			const float64 xv = v_f32_sel_less_i32_b(col + lane, K,
				v_f32_ld_tnsr_b((int5){col, s, 0, 0, 0}, x), fz);
			amax = v_f32_max_b(amax, v_f32_abs_b(xv));
		}
		const float64 m = go_reduce_max(amax);
		const float64 mm = v_f32_max_b(m, eps);
		float64 sc = mm * inv240;
		sc = v_f32_mac_b(v_f32_mac_b(sc, (float64)(-240.0f), mm), inv240, sc);
		v_f32_st_tnsr((int5){0, s, 0, 0, 0}, sc_out, sc);
		const float64 inv = go_rcp(sc);

		/* Pass 2: quantize 256 elements per iteration into natural-order FP8_143 */
		for (int t = 0; t < n256; ++t) {
			const int col = t << 8;
			const float64 x0 = v_f32_sel_less_i32_b(col + lane, K,
				v_f32_ld_tnsr_b((int5){col, s, 0, 0, 0}, x), fz) * inv;
			const float64 x1 = (col + 64 < K)
				? v_f32_sel_less_i32_b(col + 64 + lane, K,
					v_f32_ld_tnsr_b((int5){col + 64, s, 0, 0, 0}, x), fz) * inv : fz;
			const float64 x2 = (col + 128 < K)
				? v_f32_sel_less_i32_b(col + 128 + lane, K,
					v_f32_ld_tnsr_b((int5){col + 128, s, 0, 0, 0}, x), fz) * inv : fz;
			const float64 x3 = (col + 192 < K)
				? v_f32_sel_less_i32_b(col + 192 + lane, K,
					v_f32_ld_tnsr_b((int5){col + 192, s, 0, 0, 0}, x), fz) * inv : fz;

			const float128 fp = go_lin128_to_eo(x0, x1);
			const float128 fq = go_lin128_to_eo(x2, x3);
			const float64 e0 = fp.v1, o0 = fp.v2, e1 = fq.v1, o1 = fq.v2;

			float64 ae = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), fz);
			ae = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ae);
			float64 be = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), fz);
			be = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), be);
			float64 ao = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), fz);
			ao = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ao);
			float64 bo = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), fz);
			bo = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), bo);

			const float64 aeh = v_f32_mov_group_b(ae, 0xffffffff, GO_GSWAP, fz);
			const float64 beh = v_f32_mov_group_b(be, 0xffffffff, GO_GSWAP, fz);
			const float64 aoh = v_f32_mov_group_b(ao, 0xffffffff, GO_GSWAP, fz);
			const float64 boh = v_f32_mov_group_b(bo, 0xffffffff, GO_GSWAP, fz);

			float64 q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#define GATHER4(Q, CB, A, AH, B, BH)                       \
			Q = v_f32_shuffle_b(A,  tix[CB][0], 0, Q); \
			Q = v_f32_shuffle_b(AH, tix[CB][1], 0, Q); \
			Q = v_f32_shuffle_b(B,  tix[CB][2], 0, Q); \
			Q = v_f32_shuffle_b(BH, tix[CB][3], 0, Q);
			GATHER4(q0, 0, ae, aeh, be, beh)
			GATHER4(q1, 0, ao, aoh, bo, boh)
			GATHER4(q2, 1, ae, aeh, be, beh)
			GATHER4(q3, 1, ao, aoh, bo, boh)
#undef GATHER4
			minifloat256 out8 = 0;
			out8 = v_convert_f32_to_f8_b(q0, SW_RHNE, 0, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q1, SW_RHNE, 1, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q2, SW_RHNE, 2, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q3, SW_RHNE, 3, out8, 1, 0);
			v_f8_st_tnsr((int5){col, s, 0, 0, 0}, q, out8);
		}
	}
}
