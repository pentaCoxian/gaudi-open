/* SPDX-License-Identifier: MIT
 * open_math.h — 100% Pure-ALU Gaudi2 TPC FP32 math (ZERO special-function LUT memory dependencies!).
 */
#ifndef OPEN_MATH_H
#define OPEN_MATH_H

static inline float64 go_rcp(float64 x)
{
	const uint64 ux = *(uint64 *)&x;
	const uint64 sign = ux & 0x80000000u;
	const uint64 ax_u = ux & 0x7FFFFFFFu;
	const float64 ax = *(float64 *)&ax_u;
	const uint64 y0_u = (uint64)0x7EF311C3u - ax_u;
	float64 y = *(float64 *)&y0_u;
	const float64 two = 2.0f;
	y = y * (two - ax * y);
	y = y * (two - ax * y);
	y = y * (two - ax * y);
	const uint64 res_u = (*(uint64 *)&y & 0x7FFFFFFFu) | sign;
	return *(float64 *)&res_u;
}

static inline float64 go_rsqrt(float64 x)
{
	const float64 xh = x * 0.5f;
	const uint64 xi = *(uint64 *)&x;
	const uint64 yi = (uint64)0x5F3759DFu - (xi >> 1);
	float64 y = *(float64 *)&yi;
	const float64 one_half = 1.5f;
	y = y * (one_half - xh * y * y);
	y = y * (one_half - xh * y * y);
	y = y * (one_half - xh * y * y);
	return y;
}

static inline float64 go_sqrt(float64 x)
{
	const float64 safe = v_f32_max_b(x, (float64)1e-30f);
	const float64 r = safe * go_rsqrt(safe);
	return v_f32_sel_grt_f32_b(x, (float64)0.0f, r, (float64)0.0f);
}

static inline float64 go_exp(float64 x)
{
	const float64 xc = v_f32_max_b(v_f32_min_b(x, (float64)88.0f), (float64)(-88.0f));
	return v_exp_cephes_f32(xc);
}

static inline float64 go_sigmoid(float64 x)
{
	const float64 nx = v_f32_min_b(-x, (float64)80.0f);
	return go_rcp((float64)1.0f + go_exp(nx));
}

static inline float64 go_tanh(float64 x)
{
	/* tanh(x) = 2*sigmoid(2*x) - 1, safe for all x */
	return (float64)2.0f * go_sigmoid((float64)2.0f * x) - (float64)1.0f;
}

static inline float64 go_gelu(float64 x)
{
	/* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
	const float64 x3 = x * x * x;
	const float64 inner = (float64)0.7978845608028654f * v_f32_mac_b(x3, (float64)0.044715f, x);
	return (float64)0.5f * x * ((float64)1.0f + go_tanh(inner));
}

static inline float64 go_log(float64 x)
{
	const uint64 ux = *(uint64 *)&x;
	int64 e = ((int64)(ux >> 23)) - 127;
	const uint64 m_u = (ux & 0x007FFFFFu) | 0x3F800000u;
	float64 m = *(float64 *)&m_u;
	const int64 big = v_i32_sel_grt_f32_b(m, (float64)1.41421356f, 1, 0);
	m = v_f32_sel_eq_i32_b(big, 1, m * 0.5f, m);
	e = v_i32_sel_eq_i32_b(big, 1, e + 1, e);
	const float64 f = (m - 1.0f) * go_rcp(m + 1.0f);
	const float64 f2 = f * f;
	float64 poly = (float64)(1.0f / 7.0f);
	poly = v_f32_mac_b(poly, f2, (float64)(1.0f / 5.0f));
	poly = v_f32_mac_b(poly, f2, (float64)(1.0f / 3.0f));
	poly = v_f32_mac_b(poly, f2, (float64)1.0f);
	const float64 ef = v_convert_i32_to_f32_b(e);
	return v_f32_mac_b(ef, (float64)0.6931471805599453f, (2.0f * f) * poly);
}

#define GO_GSWAP   (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define GO_G0_ONLY (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define GO_G1_ONLY (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

/* Convert linear float64 v0[0..63], v1[64..127] -> even/odd float128 {ev, od} for v_convert_f32_to_{bf16,f16}_all_b */
static inline float128 go_lin128_to_eo(float64 v0, float64 v1)
{
	const float64 fz = 0.0f;
	const uint64 ln = V_LANE_ID_32;
	const uint64 grp = (ln >> 3) & 1u;
	const uint64 il = ln & 7u;
	const uint64 hi4 = il >> 2;
	const uint64 il2 = (il & 3u) << 1;

	const uint64 u_same  = (il2 | grp) | 0x80u;
	const uchar256 sh_idx = *(uchar256 *)&u_same;

	const float64 v0s = v_f32_mov_group_b(v0, 0xffffffff, GO_GSWAP, fz);
	const float64 v0a = v_f32_shuffle_b(v0,  sh_idx, 0, fz);
	const float64 v0b = v_f32_shuffle_b(v0s, sh_idx, 0, fz);
	const float64 v0c = v_f32_sel_eq_u32_b(hi4, 0u, v0a, v0b);

	const float64 v1s = v_f32_mov_group_b(v1, 0xffffffff, GO_GSWAP, fz);
	const float64 v1a = v_f32_shuffle_b(v1,  sh_idx, 0, fz);
	const float64 v1b = v_f32_shuffle_b(v1s, sh_idx, 0, fz);
	const float64 v1c = v_f32_sel_eq_u32_b(hi4, 0u, v1a, v1b);

	float64 e_lo = v_f32_mov_dual_group_all_b(v0c, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), fz);
	e_lo         = v_f32_mov_dual_group_all_b(v1c, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), e_lo);
	float64 e_hi = v_f32_mov_dual_group_all_b(v0c, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), fz);
	e_hi         = v_f32_mov_dual_group_all_b(v1c, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), e_hi);

	const float64 e_hi_sw = v_f32_mov_group_b(e_hi, 0xffffffff, GO_GSWAP, fz);
	const float64 e_lo_sw = v_f32_mov_group_b(e_lo, 0xffffffff, GO_GSWAP, fz);

	float128 out;
	out.v1 = v_f32_sel_eq_u32_b(grp, 0u, e_lo, e_hi_sw);
	out.v2 = v_f32_sel_eq_u32_b(grp, 0u, e_lo_sw, e_hi);
	return out;
}

/* Convert even/odd float128 {ev, od} from v_convert_{bf16,f16}_to_f32_all_b -> linear v0[0..63], v1[64..127] */
static inline float128 go_eo_to_lin128(float128 eo)
{
	const float64 fz = 0.0f;
	const uint64 ln = V_LANE_ID_32;
	const uint64 grp = (ln >> 3) & 1u;
	const uint64 il = ln & 7u;
	const uint64 odd = il & 1u;
	const uint64 half_il = il >> 1;

	const uint64 u_idx   = (half_il | (grp << 2)) | 0x80u;
	const uchar256 sh_idx = *(uchar256 *)&u_idx;

	const float64 e0    = v_f32_mov_dual_group_all_b(eo.v1, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), fz);
	const float64 o0    = v_f32_mov_dual_group_all_b(eo.v2, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), fz);
	const float64 o0_sw = v_f32_mov_group_b(o0, 0xffffffff, GO_GSWAP, fz);
	const float64 e0_sw = v_f32_mov_group_b(e0, 0xffffffff, GO_GSWAP, fz);
	const float64 v0_ev = v_f32_sel_eq_u32_b(grp, 0u, e0, o0_sw);
	const float64 v0_od = v_f32_sel_eq_u32_b(grp, 0u, e0_sw, o0);
	const float64 v0c   = v_f32_mov_dual_group_all_b(v0_od, 0xffffffff, 0, 1, 0, 3, MkWrA(0, 3, 0, 3), v0_ev);

	const float64 e1    = v_f32_mov_dual_group_all_b(eo.v1, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), fz);
	const float64 o1    = v_f32_mov_dual_group_all_b(eo.v2, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), fz);
	const float64 o1_sw = v_f32_mov_group_b(o1, 0xffffffff, GO_GSWAP, fz);
	const float64 e1_sw = v_f32_mov_group_b(e1, 0xffffffff, GO_GSWAP, fz);
	const float64 v1_ev = v_f32_sel_eq_u32_b(grp, 0u, e1, o1_sw);
	const float64 v1_od = v_f32_sel_eq_u32_b(grp, 0u, e1_sw, o1);
	const float64 v1c   = v_f32_mov_dual_group_all_b(v1_od, 0xffffffff, 0, 1, 0, 3, MkWrA(0, 3, 0, 3), v1_ev);

	const float64 v0cs = v_f32_mov_group_b(v0c, 0xffffffff, GO_GSWAP, fz);
	const float64 r0a  = v_f32_shuffle_b(v0c,  sh_idx, 0, fz);
	const float64 r0b  = v_f32_shuffle_b(v0cs, sh_idx, 0, fz);
	const float64 r0   = v_f32_sel_eq_u32_b(odd, 0u, r0a, r0b);

	const float64 v1cs = v_f32_mov_group_b(v1c, 0xffffffff, GO_GSWAP, fz);
	const float64 r1a  = v_f32_shuffle_b(v1c,  sh_idx, 0, fz);
	const float64 r1b  = v_f32_shuffle_b(v1cs, sh_idx, 0, fz);
	const float64 r1   = v_f32_sel_eq_u32_b(odd, 0u, r1a, r1b);

	float128 out;
	out.v1 = r0;
	out.v2 = r1;
	return out;
}

static inline uchar256 go_shuf_xor(unsigned int mask)
{
	const uint64 idx = ((V_LANE_ID_32 & 7u) ^ mask) | 0x80u;
	return *(uchar256 *)&idx;
}

static inline float64 go_reduce_add(float64 x)
{
	const float64 fz = 0.0f;
	x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), fz);
	x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), fz);
	x = x + v_f32_mov_group_b(x, 0xffffffff, GO_GSWAP, fz);
	x = x + v_f32_shuffle_b(x, go_shuf_xor(4u), 0, fz);
	x = x + v_f32_shuffle_b(x, go_shuf_xor(2u), 0, fz);
	x = x + v_f32_shuffle_b(x, go_shuf_xor(1u), 0, fz);
	return x;
}

static inline float64 go_reduce_max(float64 x)
{
	const float64 fz = 0.0f;
	x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), fz));
	x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), fz));
	x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, GO_GSWAP, fz));
	x = v_f32_max_b(x, v_f32_shuffle_b(x, go_shuf_xor(4u), 0, fz));
	x = v_f32_max_b(x, v_f32_shuffle_b(x, go_shuf_xor(2u), 0, fz));
	x = v_f32_max_b(x, v_f32_shuffle_b(x, go_shuf_xor(1u), 0, fz));
	return x;
}

/* Pure-ALU scalar helpers (for RoPE & quantized block headers, 0 LUTs, 0 hw div!) */
static inline float go_u32_as_f32(unsigned int u) { return *(float *)&u; }
static inline unsigned int go_f32_as_u32(float f) { return *(unsigned int *)&f; }

/* Gaudi2 TPC ld_g always loads 32 bits even for i8/i16, and tpc-clang lowers zext(load i8) to unmasked ld_g!
 * Volatile uint32 load prevents LLVM InstCombine from narrowing (load i32 & 0xFF) back to load i8! */
static inline unsigned int go_ld_u8(const void __global *p)
{
	const unsigned int w = *(const volatile unsigned int __global *)p;
	return w & 0xFFu;
}
static inline unsigned int go_ld_u16(const void __global *p)
{
	const unsigned int w = *(const volatile unsigned int __global *)p;
	return w & 0xFFFFu;
}

static inline float go_rcp_s(float x)
{
	const unsigned int ux = go_f32_as_u32(x);
	const unsigned int sign = ux & 0x80000000u;
	const unsigned int ax_u = ux & 0x7FFFFFFFu;
	const float ax = go_u32_as_f32(ax_u);
	float y = go_u32_as_f32(0x7EF311C3u - ax_u);
	y = y * (2.0f - ax * y);
	y = y * (2.0f - ax * y);
	y = y * (2.0f - ax * y);
	return go_u32_as_f32((go_f32_as_u32(y) & 0x7FFFFFFFu) | sign);
}

static inline int go_idiv(int n, int d)
{
	if (d <= 1) return n;
	int q = (int)((float)n * go_rcp_s((float)d));
	while ((q + 1) * d <= n) ++q;
	while (q * d > n) --q;
	return q;
}

static inline int go_imod(int n, int d)
{
	if (d <= 1) return 0;
	return n - go_idiv(n, d) * d;
}

static inline float go_fp16_to_f32_s(unsigned int h)
{
	const unsigned int sign = (h & 0x8000u) << 16;
	const unsigned int exp  = (h >> 10) & 0x1Fu;
	const unsigned int mant = h & 0x3FFu;
	if (exp == 0u) {
		if (mant == 0u) return go_u32_as_f32(sign);
		float v = (float)mant * 5.960464477539063e-8f; /* 2^-24 */
		return (sign != 0u) ? -v : v;
	}
	if (exp == 31u)
		return go_u32_as_f32(sign | 0x7F800000u | (mant << 13));
	const unsigned int u = sign | ((exp + 112u) << 23) | (mant << 13);
	return go_u32_as_f32(u);
}

static inline float go_bf16_to_f32_s(unsigned int b)
{
	return go_u32_as_f32(b << 16);
}

static inline float go_exp_s(float x)
{
	if (x > 88.0f) x = 88.0f;
	if (x < -88.0f) x = -88.0f;
	const float inv_ln2 = 1.4426950408889634f;
	const float n_f = x * inv_ln2;
	int n = (int)(n_f >= 0.0f ? (n_f + 0.5f) : (n_f - 0.5f));
	const float r = x - (float)n * 0.6931471805599453f;
	float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
	unsigned int ebits = (unsigned int)(n + 127) << 23;
	return p * go_u32_as_f32(ebits);
}

static inline float go_log_s(float x)
{
	unsigned int ux = go_f32_as_u32(x);
	int e = (int)(ux >> 23) - 127;
	unsigned int mu = (ux & 0x007FFFFFu) | 0x3F800000u;
	float m = go_u32_as_f32(mu);
	if (m > 1.41421356f) { m *= 0.5f; e += 1; }
	float f = (m - 1.0f) * go_rcp_s(m + 1.0f);
	float f2 = f * f;
	float poly = 1.0f + f2 * (0.33333334f + f2 * (0.2f + f2 * (0.14285715f + f2 * 0.11111111f)));
	return (float)e * 0.6931471805599453f + 2.0f * f * poly;
}

/* Pure-ALU Cody-Waite range-reduced sin & cos accurate to ~1e-6 across all RoPE angles */
static inline float go_sin_s(float x)
{
	const float inv_pio2 = 0.6366197723675814f;
	const float qf = x * inv_pio2;
	int q = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
	const float r = (x - (float)q * 1.570796012878418f) - (float)q * 3.1391647326017846e-7f;
	const float r2 = r * r;
	const float sv = r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333331f - r2 * 0.000198409f)));
	const float cv = 1.0f + r2 * (-0.5f + r2 * (0.041666664f - r2 * 0.0013888397f));
	const int quad = q & 3;
	if (quad == 0)      return  sv;
	else if (quad == 1) return  cv;
	else if (quad == 2) return -sv;
	else                return -cv;
}

static inline float go_cos_s(float x)
{
	const float inv_pio2 = 0.6366197723675814f;
	const float qf = x * inv_pio2;
	int q = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
	const float r = (x - (float)q * 1.570796012878418f) - (float)q * 3.1391647326017846e-7f;
	const float r2 = r * r;
	const float sv = r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333331f - r2 * 0.000198409f)));
	const float cv = 1.0f + r2 * (-0.5f + r2 * (0.041666664f - r2 * 0.0013888397f));
	const int quad = q & 3;
	if (quad == 0)      return  cv;
	else if (quad == 1) return -sv;
	else if (quad == 2) return -cv;
	else                return  sv;
}

#endif /* OPEN_MATH_H */
