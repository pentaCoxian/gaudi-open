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

static inline float64 go_reduce_min(float64 x)
{
	const float64 fz = 0.0f;
	x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), fz));
	x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), fz));
	x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, GO_GSWAP, fz));
	x = v_f32_min_b(x, v_f32_shuffle_b(x, go_shuf_xor(4u), 0, fz));
	x = v_f32_min_b(x, v_f32_shuffle_b(x, go_shuf_xor(2u), 0, fz));
	x = v_f32_min_b(x, v_f32_shuffle_b(x, go_shuf_xor(1u), 0, fz));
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

/* Pure-ALU vectorized FP8_143 (E4M3FN, bias=7, max=240.0) decode & encode + 256B unpack/pack (lookup=0) */
static inline float64 go_fp8_143_to_f32_v(uint64 b)
{
	const uint64 sign    = (b & 0x80u) << 24;
	const uint64 exp4    = (b >> 3) & 0xFu;
	const uint64 mant    = b & 0x7u;
	const uint64 norm_u  = sign | ((exp4 + 120u) << 23) | (mant << 20);
	const float64 norm_f = *(float64 *)&norm_u;
	const float64 sub_m  = v_convert_u32_to_f32_b(mant) * (float64)(1.0f / 512.0f);
	const uint64 sub_u   = (*(uint64 *)&sub_m) | sign;
	const float64 sub_f  = *(float64 *)&sub_u;
	return v_f32_sel_eq_u32_b(exp4, 0u, sub_f, norm_f);
}

static inline uint64 go_f32_to_fp8_143_v(float64 x)
{
	const float64 xc    = v_f32_max_b(v_f32_min_b(x, (float64)240.0f), (float64)(-240.0f));
	const uint64  u     = *(uint64 *)&xc;
	const uint64  sgn   = (u >> 24) & 0x80u;
	const uint64  au    = u & 0x7FFFFFFFu;
	const float64 ax    = *(float64 *)&au;

	const int64   e_raw = (int64)(au >> 23) - 120;
	const uint64  m_rnd = ((au & 0x007FFFFFu) + 0x00080000u) >> 20;
	const int64   ovf   = v_i32_sel_grt_u32_b(m_rnd, 7u, 1, 0);
	int64         e_n   = e_raw + ovf;
	uint64        m_n   = v_u32_sel_grt_u32_b(m_rnd, 7u, 0u, m_rnd);
	const uint64  is_hi = v_u32_sel_grt_i32_b(e_n, 14, 1u, 0u);
	e_n = v_i32_sel_eq_u32_b(is_hi, 1u, 14, e_n);
	m_n = v_u32_sel_eq_u32_b(is_hi, 1u, 7u, m_n);
	const uint64 norm_b = (((uint64)e_n) << 3) | m_n;

	const float64 sub_f = ax * (float64)512.0f + (float64)0.5f;
	uint64        sub_b = (uint64)v_convert_f32_to_i32_b(sub_f);
	sub_b = v_u32_sel_grt_u32_b(sub_b, 7u, 7u, sub_b);

	const uint64 body = v_u32_sel_less_f32_b(ax, (float64)0.015625f, sub_b, norm_b);
	return sgn | body;
}

/* Gather one 64-element linear slice from stride-4 decoded vectors (f0..f3) for dual-group `dg` (0..3) */
static inline float64 go_unpack_s4_lane64(float64 g0, float64 g1, float64 g2, float64 g3,
					  uchar256 sh_div4, uint64 ln)
{
	const float64 fz = (float64)0.0f;
	const float64 p0 = v_f32_sel_less_u32_b(ln, 32u,
		v_f32_shuffle_b(g0, sh_div4, 0, fz),
		v_f32_shuffle_b(v_f32_mov_group_b(g0, 0xffffffff, GO_GSWAP, fz), sh_div4, 0, fz));
	const float64 p1 = v_f32_sel_less_u32_b(ln, 32u,
		v_f32_shuffle_b(g1, sh_div4, 0, fz),
		v_f32_shuffle_b(v_f32_mov_group_b(g1, 0xffffffff, GO_GSWAP, fz), sh_div4, 0, fz));
	const float64 p2 = v_f32_sel_less_u32_b(ln, 32u,
		v_f32_shuffle_b(g2, sh_div4, 0, fz),
		v_f32_shuffle_b(v_f32_mov_group_b(g2, 0xffffffff, GO_GSWAP, fz), sh_div4, 0, fz));
	const float64 p3 = v_f32_sel_less_u32_b(ln, 32u,
		v_f32_shuffle_b(g3, sh_div4, 0, fz),
		v_f32_shuffle_b(v_f32_mov_group_b(g3, 0xffffffff, GO_GSWAP, fz), sh_div4, 0, fz));
	const uint64 rem = ln & 3u;
	const float64 p01 = v_f32_sel_eq_u32_b(rem, 0u, p0, p1);
	const float64 p23 = v_f32_sel_eq_u32_b(rem, 2u, p2, p3);
	return v_f32_sel_less_u32_b(rem, 2u, p01, p23);
}

static inline float64 go_compact_s4_one(float64 v, uchar256 sh_r, uint64 il, uint64 grp)
{
	const float64 fz   = (float64)0.0f;
	const float64 v_sw = v_f32_mov_group_b(v, 0xffffffff, GO_GSWAP, fz);
	const float64 a    = v_f32_shuffle_b(v,    sh_r, 0, fz);
	const float64 a_sw = v_f32_shuffle_b(v_sw, sh_r, 0, fz);
	const float64 b    = v_f32_sel_less_u32_b(il & 3u, 2u, a, a_sw);
	const float64 d1   = v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
	const float64 c01  = v_f32_sel_less_u32_b(il, 4u, b, d1);
	const float64 d2   = v_f32_mov_dual_group_all_b(b, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
	const float64 d3   = v_f32_mov_dual_group_all_b(b, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
	const float64 c23g = v_f32_sel_less_u32_b(il, 4u, d2, d3);
	const float64 c23  = v_f32_mov_group_b(c23g, 0xffffffff, GO_GSWAP, fz);
	return v_f32_sel_eq_u32_b(grp, 0u, c01, c23);
}

static inline float64 go_pack_s4_from4(float64 x0, float64 x1, float64 x2, float64 x3,
				       uchar256 sh_r, uint64 il, uint64 grp)
{
	const float64 fz = (float64)0.0f;
	const float64 r0 = go_compact_s4_one(x0, sh_r, il, grp);
	const float64 r1 = go_compact_s4_one(x1, sh_r, il, grp);
	const float64 r2 = go_compact_s4_one(x2, sh_r, il, grp);
	const float64 r3 = go_compact_s4_one(x3, sh_r, il, grp);
	float64 out = v_f32_mov_dual_group_all_b(r0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
	out         = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), out);
	out         = v_f32_mov_dual_group_all_b(r2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), out);
	out         = v_f32_mov_dual_group_all_b(r3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), out);
	return out;
}

/* Pure-ALU vectorized NVFP4 (E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6) decode (lookup=0) */
static inline float64 go_fp4_e2m1_to_f32_v(uint64 nib)
{
	const uint64 sign_bits = (nib & 8u) << 28;
	const uint64 exp2      = (nib >> 1) & 3u;
	const uint64 mant1     = nib & 1u;
	const uint64 norm_bits = ((exp2 + 126u) << 23) | (mant1 << 22);
	const uint64 sub_bits  = v_u32_sel_eq_u32_b(mant1, 0u, (uint64)0u, (uint64)0x3F000000u);
	const uint64 mag_bits  = v_u32_sel_eq_u32_b(exp2, 0u, sub_bits, norm_bits);
	const uint64 u         = sign_bits | mag_bits;
	return *(float64 *)&u;
}

/* Pure-ALU scalar FP8_143 (E4M3FN, bias=7) decode for block micro-scales */
static inline float go_fp8_143_to_f32_s(unsigned int b)
{
	const unsigned int sign = (b & 0x80u) << 24;
	const unsigned int exp4 = (b >> 3) & 0xFu;
	const unsigned int mant = b & 0x7u;
	if (exp4 == 0u) {
		float v = (float)mant * (1.0f / 512.0f);
		return (sign != 0u) ? -v : v;
	}
	const unsigned int u = sign | ((exp4 + 120u) << 23) | (mant << 20);
	return go_u32_as_f32(u);
}

#endif /* OPEN_MATH_H */
