#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_wy_prep.c — Fully-Vectorized Block-8 Exact FP32 Diagonal Inverse + 3-Level Schur Factors
 *   v0.6.1 full-silicon optimization:
 *     - Reads log-decay directly (srf[1]=1 -> dec holds log(decay) g, ZERO 64x scalar q4_log_s!)
 *     - Computes eG_vec, inv_eG_vec, edG_vec in 3x 64-wide VPU calls (ZERO 192x scalar q4_exp_s, ZERO scalar div!)
 *     - Computes dec_row = eGi_v * inv_eG_vec in 1 VPU mul when fast_exp (ZERO 64x v_exp_cephes_f32!)
 *     - Pure-VRF broadcast of (eGi, edGi, bi, negM_ij) with ZERO scalar gen_addr in inner loops!
 */
#define GSWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

__local__ float64 D_blk[8];
__local float G_slm[64];

static inline float q4_log_s(float x)
{
	if (x < 1.0e-37f) x = 1.0e-37f;
	unsigned int u = *(unsigned int *)&x;
	int e = (int)((u >> 23) & 0xFFu) - 127;
	unsigned int mu = (u & 0x007FFFFFu) | 0x3F800000u;
	float m = *(float *)&mu;
	if (m > 1.41421356f) { m *= 0.5f; e += 1; }
	float f = m - 1.0f;
	float f2 = f * f;
	float p = 0.09532939f;
	p = p * f - 0.11906173f;
	p = p * f + 0.14285714f;
	p = p * f - 0.16666667f;
	p = p * f + 0.20000000f;
	p = p * f - 0.25000000f;
	p = p * f + 0.33333333f;
	p = p * f - 0.50000000f;
	return (float)e * 0.69314718f + f + f2 * p;
}

static inline float q4_exp_s(float x)
{
	if (x < -87.0f) return 0.0f;
	if (x > 87.0f) x = 87.0f;
	float z = x * 1.44269504f;
	int k = (int)(z >= 0.0f ? (z + 0.5f) : (z - 0.5f));
	float r = x - (float)k * 0.69314718f;
	float p = 0.00138889f;
	p = p * r + 0.00833333f;
	p = p * r + 0.04166667f;
	p = p * r + 0.16666667f;
	p = p * r + 0.50000000f;
	float e_r = 1.0f + r + (r * r) * p;
	unsigned int pow2u = (unsigned int)(k + 127) << 23;
	return e_r * (*(float *)&pow2u);
}

static inline void st_f64_as_bf64(int5 coord, tensor out, float64 x)
{
	v_bf16_st_tnsr(coord, out, v_convert_f32_to_bf16_b(x, 0, 0, (bfloat128)0),
		       SW_PACK | SW_PCK_32_TO_16);
}

static inline float64 get_dg(float64 v, unsigned int ib16, unsigned int hi8)
{
	const float64 fz = 0.0f;
	float64 d;
	if (ib16 == 0u)      d = v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3,3,3,3), fz);
	else if (ib16 == 1u) d = v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3,3,3,3), fz);
	else if (ib16 == 2u) d = v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3,3,3,3), fz);
	else                 d = v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3,3,3,3), fz);
	if (hi8) d = v_f32_mov_group_b(d, 0xffffffff, GSWAP, fz);
	return d;
}

void main(tensor s_KK, tensor s_QK, tensor k_blk, tensor q_blk,
	  tensor qkv_conv, tensor dec, tensor bt,
	  tensor D0_bf, tensor E_all, tensor A_mat,
	  tensor K_bg, tensor V_b, tensor K_sc, tensor Q_sc, tensor g_end,
	  int row_base, int dec_is_log)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const uint64 ln = V_LANE_ID_32;
	const uint64 ln_b8  = ln >> 3;
	const uint64 ln_b16 = ln >> 4;
	const uint64 ln_b32 = ln >> 5;
	const float64 fzero = 0.0f;
	const float64 fone = 1.0f;
	const bfloat128 bzero = (bfloat128)0;
	const int nc = get_dim_size(g_end, 1);

	for (int work = start[0]; work < end[0]; ++work) {
		const int c = work >> 5;
		const int h = work & 31;
		if (c >= nc) continue;
		const int t0 = row_base + (c << 6);
		const int kh = h >> 1;
		const int h_off = ((h & 1) << 4) + (h >> 1);
		const int vbase = 4096 + (h << 7);

		float acc_g = 0.0f;
		float64 G_vec = fzero;
		float64 B_vec = fzero;
		if (dec_is_log) {
			for (int i = 0; i < 64; i += 4) {
				const float g0 = *(float __global *)gen_addr((int5){h_off, t0 + i + 0, 0, 0, 0}, dec);
				const float b0 = *(float __global *)gen_addr((int5){h_off, t0 + i + 0, 0, 0, 0}, bt);
				const float g1 = *(float __global *)gen_addr((int5){h_off, t0 + i + 1, 0, 0, 0}, dec);
				const float b1 = *(float __global *)gen_addr((int5){h_off, t0 + i + 1, 0, 0, 0}, bt);
				const float g2 = *(float __global *)gen_addr((int5){h_off, t0 + i + 2, 0, 0, 0}, dec);
				const float b2 = *(float __global *)gen_addr((int5){h_off, t0 + i + 2, 0, 0, 0}, bt);
				const float g3 = *(float __global *)gen_addr((int5){h_off, t0 + i + 3, 0, 0, 0}, dec);
				const float b3 = *(float __global *)gen_addr((int5){h_off, t0 + i + 3, 0, 0, 0}, bt);
				acc_g += g0; G_slm[i + 0] = acc_g;
				G_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 0), (float64)acc_g, G_vec);
				B_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 0), (float64)b0,    B_vec);
				acc_g += g1; G_slm[i + 1] = acc_g;
				G_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 1), (float64)acc_g, G_vec);
				B_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 1), (float64)b1,    B_vec);
				acc_g += g2; G_slm[i + 2] = acc_g;
				G_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 2), (float64)acc_g, G_vec);
				B_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 2), (float64)b2,    B_vec);
				acc_g += g3; G_slm[i + 3] = acc_g;
				G_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 3), (float64)acc_g, G_vec);
				B_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)(i + 3), (float64)b3,    B_vec);
			}
		} else {
			for (int i = 0; i < 64; ++i) {
				const float d = *(float __global *)gen_addr((int5){h_off, t0 + i, 0, 0, 0}, dec);
				const float b = *(float __global *)gen_addr((int5){h_off, t0 + i, 0, 0, 0}, bt);
				acc_g += q4_log_s(d);
				G_slm[i] = acc_g;
				G_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)i, (float64)acc_g, G_vec);
				B_vec = v_f32_sel_eq_u32_b(ln, (unsigned int)i, (float64)b, B_vec);
			}
		}
		const float G_end = acc_g;
		const int fast_exp = (G_end > -60.0f);
		*(float __global *)gen_addr((int5){h, c, 0, 0, 0}, g_end) = q4_exp_s(G_end);

		/* ALL 64 exp(G), exp(-G), exp(G_end - G) computed in JUST 3 64-wide VPU ops! */
		const float64 eG_vec     = v_exp_cephes_f32(G_vec);
		const float64 edG_vec    = v_exp_cephes_f32((float64)G_end - G_vec);
		const float64 inv_eG_vec = fast_exp ? v_exp_cephes_f32(-G_vec) : fzero;

#define WY_FAST_BLK(BLK) \
	do { \
		const unsigned int ib8  = (unsigned int)(BLK); \
		const unsigned int ib16 = ib8 >> 1; \
		const unsigned int hi8  = ib8 & 1u; \
		const float64 dg_eG  = get_dg(eG_vec,  ib16, hi8); \
		const float64 dg_edG = get_dg(edG_vec, ib16, hi8); \
		const float64 dg_B   = get_dg(B_vec,   ib16, hi8); \
		for (int loc = 0; loc < 8; ++loc) { \
			const int i = ((BLK) << 3) + loc; \
			const uint64 sh_iu = (uint64)((unsigned int)loc | 0x80u); \
			const uchar256 sh_i = *(uchar256 *)&sh_iu; \
			const float64 eGi_v  = v_f32_shuffle_b(dg_eG,  sh_i, 0, fzero); \
			const float64 edGi_v = v_f32_shuffle_b(dg_edG, sh_i, 0, fzero); \
			const float64 bi_v   = v_f32_shuffle_b(dg_B,   sh_i, 0, fzero); \
			const float64 s_kbg  = bi_v * eGi_v; \
			const float128 kf = v_convert_bf16_to_f32_all_b( \
				v_bf16_ld_tnsr_b((int5){0, i, kh, c, 0}, k_blk)); \
			const float128 qf = v_convert_bf16_to_f32_all_b( \
				v_bf16_ld_tnsr_b((int5){0, i, kh, c, 0}, q_blk)); \
			const float128 vf = v_convert_bf16_to_f32_all_b( \
				v_bf16_ld_tnsr_b((int5){vbase, t0 + i, 0, 0, 0}, qkv_conv)); \
			float128 t; \
			t.v1 = kf.v1 * s_kbg;  t.v2 = kf.v2 * s_kbg; \
			v_bf16_st_tnsr((int5){0, i, h, c, 0}, K_bg, v_convert_f32_to_bf16_all_b(t)); \
			t.v1 = vf.v1 * bi_v;   t.v2 = vf.v2 * bi_v; \
			v_bf16_st_tnsr((int5){0, i, h, c, 0}, V_b,  v_convert_f32_to_bf16_all_b(t)); \
			t.v1 = kf.v1 * edGi_v; t.v2 = kf.v2 * edGi_v; \
			v_bf16_st_tnsr((int5){0, i, h, c, 0}, K_sc, v_convert_f32_to_bf16_all_b(t)); \
			t.v1 = qf.v1 * eGi_v;  t.v2 = qf.v2 * eGi_v; \
			v_bf16_st_tnsr((int5){0, i, h, c, 0}, Q_sc, v_convert_f32_to_bf16_all_b(t)); \
			const float64 kk = v_f32_ld_tnsr_b((int5){0, i, kh, c, 0}, s_KK); \
			const float64 qk = v_f32_ld_tnsr_b((int5){0, i, kh, c, 0}, s_QK); \
			const float64 dec_row = v_f32_sel_leq_u32_b(ln, (unsigned int)i, eGi_v * inv_eG_vec, fzero); \
			const float64 Ai = v_f32_sel_leq_u32_b(ln, (unsigned int)i, qk * dec_row, fzero); \
			st_f64_as_bf64((int5){0, i, h, c, 0}, A_mat, Ai); \
			const float64 negM = -(kk * dec_row) * bi_v; \
			if ((BLK) & 1) \
				st_f64_as_bf64((int5){0, i, work, 0, 0}, E_all, \
					       v_f32_sel_eq_u32_b(ln_b8, (unsigned int)((BLK) - 1), negM, fzero)); \
			else \
				v_bf16_st_tnsr((int5){0, i, work, 0, 0}, E_all, bzero, SW_PACK | SW_PCK_32_TO_16); \
			if (((BLK) >> 1) & 1) \
				st_f64_as_bf64((int5){0, i, work, 1, 0}, E_all, \
					       v_f32_sel_eq_u32_b(ln_b16, (unsigned int)(((BLK) >> 1) - 1), negM, fzero)); \
			else \
				v_bf16_st_tnsr((int5){0, i, work, 1, 0}, E_all, bzero, SW_PACK | SW_PCK_32_TO_16); \
			if ((BLK) >= 4) \
				st_f64_as_bf64((int5){0, i, work, 2, 0}, E_all, \
					       v_f32_sel_eq_u32_b(ln_b32, 0u, negM, fzero)); \
			else \
				v_bf16_st_tnsr((int5){0, i, work, 2, 0}, E_all, bzero, SW_PACK | SW_PCK_32_TO_16); \
			float64 di = v_f32_sel_eq_u32_b(ln, (unsigned int)i, fone, fzero); \
			if (loc > 0) { \
				const float64 dg_m = get_dg(negM, ib16, hi8); \
				for (int jj = 0; jj < loc; ++jj) { \
					const uint64 sh_u = (uint64)((unsigned int)jj | 0x80u); \
					const uchar256 sh = *(uchar256 *)&sh_u; \
					const float64 w_ij = v_f32_shuffle_b(dg_m, sh, 0, fzero); \
					di = v_f32_mac_b(D_blk[jj], w_ij, di); \
				} \
			} \
			D_blk[loc] = di; \
			st_f64_as_bf64((int5){0, i, h, c, 0}, D0_bf, di); \
		} \
	} while (0)

		if (fast_exp) {
			WY_FAST_BLK(0); WY_FAST_BLK(1); WY_FAST_BLK(2); WY_FAST_BLK(3);
			WY_FAST_BLK(4); WY_FAST_BLK(5); WY_FAST_BLK(6); WY_FAST_BLK(7);
		} else {
			for (int blk = 0; blk < 8; ++blk) {
				const unsigned int ib8  = (unsigned int)blk;
				const unsigned int ib16 = ib8 >> 1;
				const unsigned int ib32 = ib8 >> 2;
				const unsigned int hi8  = ib8 & 1u;
				const float64 dg_eG  = get_dg(eG_vec,  ib16, hi8);
				const float64 dg_edG = get_dg(edG_vec, ib16, hi8);
				const float64 dg_B   = get_dg(B_vec,   ib16, hi8);
				for (int loc = 0; loc < 8; ++loc) {
					const int i = (blk << 3) + loc;
					const uint64 sh_iu = (uint64)((unsigned int)loc | 0x80u);
					const uchar256 sh_i = *(uchar256 *)&sh_iu;
					const float64 eGi_v  = v_f32_shuffle_b(dg_eG,  sh_i, 0, fzero);
					const float64 edGi_v = v_f32_shuffle_b(dg_edG, sh_i, 0, fzero);
					const float64 bi_v   = v_f32_shuffle_b(dg_B,   sh_i, 0, fzero);
					const float64 s_kbg  = bi_v * eGi_v;
					const float128 kf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){0, i, kh, c, 0}, k_blk));
					const float128 qf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){0, i, kh, c, 0}, q_blk));
					const float128 vf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){vbase, t0 + i, 0, 0, 0}, qkv_conv));
					float128 t;
					t.v1 = kf.v1 * s_kbg;  t.v2 = kf.v2 * s_kbg;
					v_bf16_st_tnsr((int5){0, i, h, c, 0}, K_bg, v_convert_f32_to_bf16_all_b(t));
					t.v1 = vf.v1 * bi_v;   t.v2 = vf.v2 * bi_v;
					v_bf16_st_tnsr((int5){0, i, h, c, 0}, V_b,  v_convert_f32_to_bf16_all_b(t));
					t.v1 = kf.v1 * edGi_v; t.v2 = kf.v2 * edGi_v;
					v_bf16_st_tnsr((int5){0, i, h, c, 0}, K_sc, v_convert_f32_to_bf16_all_b(t));
					t.v1 = qf.v1 * eGi_v;  t.v2 = qf.v2 * eGi_v;
					v_bf16_st_tnsr((int5){0, i, h, c, 0}, Q_sc, v_convert_f32_to_bf16_all_b(t));
					const float64 kk = v_f32_ld_tnsr_b((int5){0, i, kh, c, 0}, s_KK);
					const float64 qk = v_f32_ld_tnsr_b((int5){0, i, kh, c, 0}, s_QK);
					const float64 dG = v_f32_sel_leq_u32_b(ln, (unsigned int)i, (float64)G_slm[i] - G_vec, fzero);
					const float64 dec_row = v_exp_cephes_f32(dG);
					const float64 Ai = v_f32_sel_leq_u32_b(ln, (unsigned int)i, qk * dec_row, fzero);
					st_f64_as_bf64((int5){0, i, h, c, 0}, A_mat, Ai);
					const float64 negM = -(kk * dec_row) * bi_v;
					if (hi8)
						st_f64_as_bf64((int5){0, i, work, 0, 0}, E_all,
							       v_f32_sel_eq_u32_b(ln_b8, ib8 - 1u, negM, fzero));
					else
						v_bf16_st_tnsr((int5){0, i, work, 0, 0}, E_all, bzero, SW_PACK | SW_PCK_32_TO_16);
					if (ib16 & 1u)
						st_f64_as_bf64((int5){0, i, work, 1, 0}, E_all,
							       v_f32_sel_eq_u32_b(ln_b16, ib16 - 1u, negM, fzero));
					else
						v_bf16_st_tnsr((int5){0, i, work, 1, 0}, E_all, bzero, SW_PACK | SW_PCK_32_TO_16);
					if (ib32 == 1u)
						st_f64_as_bf64((int5){0, i, work, 2, 0}, E_all,
							       v_f32_sel_eq_u32_b(ln_b32, 0u, negM, fzero));
					else
						v_bf16_st_tnsr((int5){0, i, work, 2, 0}, E_all, bzero, SW_PACK | SW_PCK_32_TO_16);
					float64 di = v_f32_sel_eq_u32_b(ln, (unsigned int)i, fone, fzero);
					if (loc > 0) {
						const float64 dg_m = get_dg(negM, ib16, hi8);
						for (int jj = 0; jj < loc; ++jj) {
							const uint64 sh_u = (uint64)((unsigned int)jj | 0x80u);
							const uchar256 sh = *(uchar256 *)&sh_u;
							const float64 w_ij = v_f32_shuffle_b(dg_m, sh, 0, fzero);
							di = v_f32_mac_b(D_blk[jj], w_ij, di);
						}
					}
					D_blk[loc] = di;
					st_f64_as_bf64((int5){0, i, h, c, 0}, D0_bf, di);
				}
			}
		}
#undef WY_FAST_BLK
	}
}
