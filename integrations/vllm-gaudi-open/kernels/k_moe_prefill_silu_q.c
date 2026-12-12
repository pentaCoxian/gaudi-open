#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_moe_prefill_silu_q.c — Post-MME w13 FP8 dequant (xsc_grp * s13_eo[e]) + SiLU(g)*u + FP8 row quant.
 *   in : gu_raw   bf16 [S, 2*I]    (TPC dims [2*I, S], I = 512, directly from 4-DCORE MME FP8)
 *        xsc_grp  f32  [S]         (TPC dims [S])
 *        exp_grp  i32  [S]         (TPC dims [S], expert id e for each grouped row g)
 *        s13_eo   f32  [E, 2*I]    (TPC dims [2*I, E], pre-deinterleaved per 128 elems)
 *   out: h8_grp   u8   [S, I]      (TPC dims [I, S], natural order for MME w2!)
 *        hsc_grp  f32  [S]         (TPC dims [1, S])
 * Index space: [S]
 */
#define GSWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

__local__ bfloat128 hbuf[8]; /* I = 512 = 4 bfloat128 vectors */
__local__ uchar256 tix[2][4];

void main(tensor gu_raw, tensor xsc_grp, tensor exp_grp, tensor s13_eo, tensor h8_grp, tensor hsc_grp)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int I = get_dim_size(h8_grp, 0); /* 512 */
	const int nv = I >> 7;                 /* 4 bfloat128 vectors */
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
		const float xs = *(float __global *)gen_addr((int5){s, 0, 0, 0, 0}, xsc_grp);
		const int e = *(int __global *)gen_addr((int5){s, 0, 0, 0, 0}, exp_grp);
		const float64 xsv = (float64)xs;

		float64 amax = 0.0f;
		for (int jv = 0; jv < nv; ++jv) {
			const int col = jv << 7;
			float128 gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, s, 0, 0, 0}, gu_raw));
			float128 uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + col, s, 0, 0, 0}, gu_raw));
			gf.v1 = (gf.v1 * xsv) * v_f32_ld_tnsr_b((int5){col,          e, 0, 0, 0}, s13_eo);
			gf.v2 = (gf.v2 * xsv) * v_f32_ld_tnsr_b((int5){col + 64,     e, 0, 0, 0}, s13_eo);
			uf.v1 = (uf.v1 * xsv) * v_f32_ld_tnsr_b((int5){I + col,      e, 0, 0, 0}, s13_eo);
			uf.v2 = (uf.v2 * xsv) * v_f32_ld_tnsr_b((int5){I + col + 64, e, 0, 0, 0}, s13_eo);
			float128 hf;
			hf.v1 = (gf.v1 * q4_sigmoid(gf.v1)) * uf.v1;
			hf.v2 = (gf.v2 * q4_sigmoid(gf.v2)) * uf.v2;
			const bfloat128 hb = v_convert_f32_to_bf16_all_b(hf);
			hbuf[jv] = hb;
			const float128 hq = v_convert_bf16_to_f32_all_b(hb);
			amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(hq.v1), v_f32_abs_b(hq.v2)));
		}
		const float64 m = q4_reduce_max(amax);
		const float64 sc = v_f32_max_b(m, eps) * inv240;
		v_f32_st_tnsr((int5){0, s, 0, 0, 0}, hsc_grp, sc);
		const float64 inv = q4_rcp(sc);

		for (int jv = 0; jv < nv; jv += 2) {
			const float128 fp = v_convert_bf16_to_f32_all_b(hbuf[jv]);
			const float128 fq = v_convert_bf16_to_f32_all_b(hbuf[jv + 1]);
			const float64 e0 = fp.v1 * inv, o0 = fp.v2 * inv, e1 = fq.v1 * inv, o1 = fq.v2 * inv;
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
#define G4(Q, CB, A, AH, B, BH)                           \
			Q = v_f32_shuffle_b(A,  tix[CB][0], 0, Q); \
			Q = v_f32_shuffle_b(AH, tix[CB][1], 0, Q); \
			Q = v_f32_shuffle_b(B,  tix[CB][2], 0, Q); \
			Q = v_f32_shuffle_b(BH, tix[CB][3], 0, Q);
			G4(q0, 0, ae, aeh, be, beh)
			G4(q1, 0, ao, aoh, bo, boh)
			G4(q2, 1, ae, aeh, be, beh)
			G4(q3, 1, ao, aoh, bo, boh)
			minifloat256 out8 = 0;
			out8 = v_convert_f32_to_f8_b(q0, SW_RHNE, 0, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q1, SW_RHNE, 1, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q2, SW_RHNE, 2, out8, 1, 0);
			out8 = v_convert_f32_to_f8_b(q3, SW_RHNE, 3, out8, 1, 0);
			v_f8_st_tnsr((int5){jv << 7, s, 0, 0, 0}, h8_grp, out8);
		}
	}
}
