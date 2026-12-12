#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_rec_norm.c — VLM-resident GDN recurrence (T=1 decode OR T=1..4096 prefill!) + fused gated RMSNorm.
 *   Adapted from silicon-proven ext/mxfp4/gdn_rec_rows_ip_gaudi2.c for Qwen4-35B-A3B (16 K heads, 32 V heads).
 *   Keeps each head's 128x128 BF16 state (32 KB) inside TPC Vector Local Memory across all T tokens!
 *
 *   in : kq        bf16 [B*T, 16, 2, 128]   (TPC dims [128, 2, 16, B*T])
 *        kdq       f32  [B*T, 16]           (TPC dims [16, B*T])
 *        qkv_conv  bf16 [B*T, 8192]         (TPC dims [8192, B*T], v sits at col 4096 + h*128)
 *        z_in      bf16 [B*T, 4096]         (TPC dims [4096, B*T], z sits at col h*128)
 *        dec       f32  [B*T, 32]           (TPC dims [32, B*T])
 *        bt        f32  [B*T, 32]           (TPC dims [32, B*T])
 *        norm_w    bf16 [128]               (TPC dims [128], raw weight, NOT 1+w)
 *        ssm_state bf16 [slots, 32, 128, 128] (TPC dims [128, 128, 32, slots], in-place)
 *        seq_slots i32  [B]                 (TPC dims [B])
 *   out: core_out  bf16 [B*T, 4096]         (TPC dims [4096, B*T])
 *   srf[0]: T (tokens per sequence)
 *   srf[1]: reset_state (1 = zero initial state, 0 = read from ssm_state)
 * Index space: [32, B]
 */
#define GSWAP   (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define G0_ONLY (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define G1_ONLY (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

__local__ bfloat128 xst[128]; /* 32 KB: entire 128x128 BF16 head state in VLM */
__local__ uchar256 shix[6];
__local__ float64 vr_blk[16]; /* 4 KB: broadcast v[8*rb..8*rb+7] per rb */

#define MERGE_DG1(A, B, C)                                                                           \
	{                                                                                            \
		const float64 x_ = v_f32_mov_dual_group_all_b(B, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), A); \
		const float64 y_ = v_f32_mov_dual_group_all_b(A, 0xffffffff, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), B); \
		C = x_ + y_;                                                                         \
	}
#define MERGE_DG2(A, B, E)                                                                           \
	{                                                                                            \
		const float64 x_ = v_f32_mov_dual_group_all_b(B, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), A); \
		const float64 y_ = v_f32_mov_dual_group_all_b(A, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), B); \
		E = x_ + y_;                                                                         \
	}
#define MERGE_G(A, B, G)                                                                             \
	{                                                                                            \
		const float64 x_ = v_f32_mov_group_b(B, 0xffffffff, G1_ONLY, A);                     \
		const float64 y_ = v_f32_mov_group_b(A, 0xffffffff, G0_ONLY, B);                     \
		G = x_ + y_;                                                                         \
	}
#define GROUP_SUM(G)                                                                                 \
	{                                                                                            \
		for (int st_ = 0; st_ < 3; ++st_) {                                                  \
			const float64 gs_ = v_f32_mov_group_b(G, 0xffffffff, GSWAP, fz);             \
			float64 t_ = v_f32_shuffle_b(G, shix[2 * st_], 0, fz);                       \
			t_ = v_f32_shuffle_b(gs_, shix[2 * st_ + 1], 0, t_);                         \
			G = G + t_;                                                                  \
		}                                                                                    \
	}
#define NET8(P, S)                                                                                   \
	{                                                                                            \
		float64 c0_, c1_, c2_, c3_, e0_, e1_;                                                \
		MERGE_DG1(P[0], P[1], c0_)                                                           \
		MERGE_DG1(P[2], P[3], c1_)                                                           \
		MERGE_DG1(P[4], P[5], c2_)                                                           \
		MERGE_DG1(P[6], P[7], c3_)                                                           \
		MERGE_DG2(c0_, c1_, e0_)                                                             \
		MERGE_DG2(c2_, c3_, e1_)                                                             \
		MERGE_G(e0_, e1_, S)                                                                 \
		GROUP_SUM(S)                                                                         \
	}
#define BCAST(S, R, OUT)                                                                             \
	{                                                                                            \
		const float64 a_ = v_f32_mov_dual_group_all_b(S, 0xffffffff, (R) & 3, (R) & 3, (R) & 3, (R) & 3, \
							      MkWrA(3, 3, 3, 3), fz);                \
		OUT = ((R) < 4) ? v_f32_mov_group_b(a_, 0xffffffff, G1_ONLY, a_)                     \
				: v_f32_mov_group_b(a_, 0xffffffff, G0_ONLY, a_);                    \
	}
#define ROW_DOT(R, P, VB)                                                                            \
	{                                                                                            \
		const float128 m_ = v_bf16_mac_acc32_b(xr##R, VB, z128);                             \
		P[R] = m_.v1 + m_.v2;                                                                \
	}
#define ROW_UPD(R)                                                                                   \
	{                                                                                            \
		float64 bo_;                                                                         \
		BCAST(ov, R, bo_)                                                                    \
		if ((R) & 1)                                                                         \
			oo = v_f32_sel_eq_u32_b(ln, (unsigned int)(4 * rb + ((R) >> 1)), bo_, oo);   \
		else                                                                                 \
			oe = v_f32_sel_eq_u32_b(ln, (unsigned int)(4 * rb + ((R) >> 1)), bo_, oe);   \
		float128 bv_;                                                                        \
		BCAST(vnew, R, bv_.v1)                                                               \
		bv_.v2 = bv_.v1;                                                                     \
		const bfloat128 bvb_ = v_convert_f32_to_bf16_all_b(bv_);                             \
		xst[i0 + (R)] = v_bf16_add_b(v_bf16_mul_b(xr##R, db), v_bf16_mul_b(bvb_, kb));       \
	}

static inline float bf16_lo(unsigned int w) { unsigned int u = w << 16; return *(float *)&u; }
static inline float bf16_hi(unsigned int w) { unsigned int u = w & 0xffff0000u; return *(float *)&u; }

void main(tensor kq, tensor kdq, tensor qkv_conv, tensor z_in,
	  tensor dec, tensor bt, tensor norm_w, tensor ssm_state, tensor seq_slots,
	  tensor core_out, int T, int reset_state)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float64 fz = 0.0f;
	const float128 z128 = {fz, fz};
	const bfloat128 bzero = (bfloat128)0;
	const uint64 ln = V_LANE_ID_32;
	const float64 inv128 = 1.0f / 128.0f;
	const float64 eps = 1e-6f;
	const float128 nwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w));

	{
		const uint64 il = ln & 15;
		const uint64 g = il >> 3;
		for (int st_ = 0; st_ < 3; ++st_) {
			const uint64 p = il ^ (4u >> st_);
			const uint64 idx = (p & 7) | 0x80;
			const uint64 lo = v_u32_sel_eq_u32_b(g, 0, idx, 0);
			const uint64 hi = v_u32_sel_eq_u32_b(g, 1, idx, 0);
			shix[2 * st_]     = *(uchar256 *)&lo;
			shix[2 * st_ + 1] = *(uchar256 *)&hi;
		}
	}

	const uint64 dg = (ln >> 4) & 3;
	const uint64 grp = (ln >> 3) & 1;
	const uint64 row8 = (grp << 2) | dg;
	const uint64 row8_odd = row8 & 1;
	const uint64 sh0_u = (row8 >> 1) | 0x80;
	const uint64 sh4_u = (4u + (row8 >> 1)) | 0x80;
	const uchar256 sh_v0 = *(uchar256 *)&sh0_u;
	const uchar256 sh_v4 = *(uchar256 *)&sh4_u;

	for (int b = start[1]; b < end[1]; ++b) {
		const int slot = *(int __global *)gen_addr((int5){b, 0, 0, 0, 0}, seq_slots);
		for (int h = start[0]; h < end[0]; ++h) {
			const int kh = h >> 1; /* 32 V heads / 16 K heads = 2 */

			/* Stage 128x128 BF16 state once into VLM */
			if (reset_state) {
				for (int i = 0; i < 128; ++i)
					xst[i] = bzero;
			} else {
				for (int i = 0; i < 128; ++i)
					xst[i] = v_bf16_ld_tnsr_b((int5){0, i, h, slot, 0}, ssm_state);
			}

			for (int t = 0; t < T; ++t) {
				const int row = b * T + t;
				const bfloat128 kb = v_bf16_ld_tnsr_b((int5){0, 0, kh, row, 0}, kq);
				const bfloat128 qb = v_bf16_ld_tnsr_b((int5){0, 1, kh, row, 0}, kq);
				const int h_off = ((h & 1) << 4) + (h >> 1); /* even/odd layout from k_gdn_conv_gate */
				const float d = *(float __global *)gen_addr((int5){h_off, row, 0, 0, 0}, dec);
				const float bv = *(float __global *)gen_addr((int5){h_off, row, 0, 0, 0}, bt);
				const float kqv = *(float __global *)gen_addr((int5){kh, row, 0, 0, 0}, kdq);
				const int vbase = 4096 + (h << 7);

				const float64 dv = (float64)d;
				const float64 btv = (float64)bv;
				const float64 kqv_v = (float64)kqv;
				float128 df128 = {dv, dv};
				const bfloat128 db = v_convert_f32_to_bf16_all_b(df128);

				float64 oe = 0.0f, oo = 0.0f;

				/* Vectorized single-load of all 128 v elements + register broadcast into vr_blk[0..15] */
				{
					const float128 vf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){vbase, row, 0, 0, 0}, qkv_conv));
#define FILL_V_DG(D)                                                                                       \
	{                                                                                                  \
		const float64 de_ = v_f32_mov_dual_group_all_b(vf.v1, 0xffffffff, D, D, D, D, MkWrA(3, 3, 3, 3), fz); \
		const float64 do_ = v_f32_mov_dual_group_all_b(vf.v2, 0xffffffff, D, D, D, D, MkWrA(3, 3, 3, 3), fz); \
		const float64 e0_ = v_f32_mov_group_b(de_, 0xffffffff, G1_ONLY, de_);                      \
		const float64 o0_ = v_f32_mov_group_b(do_, 0xffffffff, G1_ONLY, do_);                      \
		vr_blk[4 * (D) + 0] = v_f32_sel_eq_u32_b(row8_odd, 0, v_f32_shuffle_b(e0_, sh_v0, 0, fz),  \
							 v_f32_shuffle_b(o0_, sh_v0, 0, fz));              \
		vr_blk[4 * (D) + 1] = v_f32_sel_eq_u32_b(row8_odd, 0, v_f32_shuffle_b(e0_, sh_v4, 0, fz),  \
							 v_f32_shuffle_b(o0_, sh_v4, 0, fz));              \
		const float64 e1_ = v_f32_mov_group_b(de_, 0xffffffff, G0_ONLY, de_);                      \
		const float64 o1_ = v_f32_mov_group_b(do_, 0xffffffff, G0_ONLY, do_);                      \
		vr_blk[4 * (D) + 2] = v_f32_sel_eq_u32_b(row8_odd, 0, v_f32_shuffle_b(e1_, sh_v0, 0, fz),  \
							 v_f32_shuffle_b(o1_, sh_v0, 0, fz));              \
		vr_blk[4 * (D) + 3] = v_f32_sel_eq_u32_b(row8_odd, 0, v_f32_shuffle_b(e1_, sh_v4, 0, fz),  \
							 v_f32_shuffle_b(o1_, sh_v4, 0, fz));              \
	}
					FILL_V_DG(0) FILL_V_DG(1) FILL_V_DG(2) FILL_V_DG(3)
#undef FILL_V_DG
				}

				for (int rb = 0; rb < 16; ++rb) {
					const int i0 = rb << 3;
					bfloat128 xr0 = xst[i0 + 0], xr1 = xst[i0 + 1], xr2 = xst[i0 + 2], xr3 = xst[i0 + 3];
					bfloat128 xr4 = xst[i0 + 4], xr5 = xst[i0 + 5], xr6 = xst[i0 + 6], xr7 = xst[i0 + 7];

					float64 pk[8], pq[8], hk, hq;
					ROW_DOT(0, pk, kb) ROW_DOT(1, pk, kb) ROW_DOT(2, pk, kb) ROW_DOT(3, pk, kb)
					ROW_DOT(4, pk, kb) ROW_DOT(5, pk, kb) ROW_DOT(6, pk, kb) ROW_DOT(7, pk, kb)
					NET8(pk, hk)
					ROW_DOT(0, pq, qb) ROW_DOT(1, pq, qb) ROW_DOT(2, pq, qb) ROW_DOT(3, pq, qb)
					ROW_DOT(4, pq, qb) ROW_DOT(5, pq, qb) ROW_DOT(6, pq, qb) ROW_DOT(7, pq, qb)
					NET8(pq, hq)

					const float64 vr = vr_blk[rb];

					const float64 vnew = (vr - dv * hk) * btv;
					const float64 ov = v_f32_mac_b(vnew, kqv_v, dv * hq);

					ROW_UPD(0) ROW_UPD(1) ROW_UPD(2) ROW_UPD(3)
					ROW_UPD(4) ROW_UPD(5) ROW_UPD(6) ROW_UPD(7)
				}

				/* Fused gated RMSNorm: rms_norm(o, norm_w) * sigmoid(z) */
				const float64 ss = q4_reduce_add(v_f32_mac_b(oe, oe, oo * oo));
				const float64 inv_rms = q4_rsqrt(v_f32_mac_b(ss, inv128, eps));
				const float128 zf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){h << 7, row, 0, 0, 0}, z_in));
				float128 op;
				op.v1 = ((oe * inv_rms) * nwf.v1) * q4_sigmoid(zf.v1);
				op.v2 = ((oo * inv_rms) * nwf.v2) * q4_sigmoid(zf.v2);
				v_bf16_st_tnsr((int5){h << 7, row, 0, 0, 0}, core_out, v_convert_f32_to_bf16_all_b(op));
			}

			/* Write final 128x128 BF16 state back to HBM once */
			for (int i = 0; i < 128; ++i)
				v_bf16_st_tnsr((int5){0, i, h, slot, 0}, ssm_state, xst[i]);
		}
	}
}
