/* SPDX-License-Identifier: MIT
 * q4_math.h — 100% Pure-ALU Gaudi2 TPC FP32 math (ZERO special-function LUT memory dependencies!).
 * Accurate to full FP32 (~23-24 bits) using IEEE-754 bit-hacks + Newton-Raphson / Cephes polynomials.
 */
#ifndef Q4_MATH_H
#define Q4_MATH_H

static inline float64 q4_rcp(float64 x)
{
	/* Positive & negative safe reciprocal via sign-preserving bit-hack + 3 Newton-Raphson steps */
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

static inline float64 q4_rsqrt(float64 x)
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

static inline float64 q4_sqrt(float64 x)
{
	const float64 safe = v_f32_max_b(x, (float64)1e-30f);
	const float64 r = safe * q4_rsqrt(safe);
	return v_f32_sel_grt_f32_b(x, (float64)0.0f, r, (float64)0.0f);
}

static inline float64 q4_exp(float64 x)
{
	return v_exp_cephes_f32(x);
}

static inline float64 q4_sigmoid(float64 x)
{
	const float64 nx = v_f32_min_b(-x, (float64)80.0f);
	return q4_rcp((float64)1.0f + q4_exp(nx));
}

static inline float64 q4_log(float64 x)
{
	/* Range reduce x = 2^e * m with m in [sqrt(0.5), sqrt(2)], then log(m) = 2*f*(1 + f^2/3 + f^4/5 + f^6/7) */
	const uint64 ux = *(uint64 *)&x;
	int64 e = ((int64)(ux >> 23)) - 127;
	const uint64 m_u = (ux & 0x007FFFFFu) | 0x3F800000u;
	float64 m = *(float64 *)&m_u;
	const int64 big = v_i32_sel_grt_f32_b(m, (float64)1.41421356f, 1, 0);
	m = v_f32_sel_eq_i32_b(big, 1, m * 0.5f, m);
	e = v_i32_sel_eq_i32_b(big, 1, e + 1, e);
	const float64 f = (m - 1.0f) * q4_rcp(m + 1.0f);
	const float64 f2 = f * f;
	float64 poly = (float64)(1.0f / 7.0f);
	poly = v_f32_mac_b(poly, f2, (float64)(1.0f / 5.0f));
	poly = v_f32_mac_b(poly, f2, (float64)(1.0f / 3.0f));
	poly = v_f32_mac_b(poly, f2, (float64)1.0f);
	const float64 ef = v_convert_i32_to_f32_b(e);
	return v_f32_mac_b(ef, (float64)0.6931471805599453f, (2.0f * f) * poly);
}

#define Q4_GSWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline uchar256 q4_shuf_xor(unsigned int mask)
{
	const uint64 idx = ((V_LANE_ID_32 & 7u) ^ mask) | 0x80u;
	return *(uchar256 *)&idx;
}

static inline float64 q4_reduce_add(float64 x)
{
	const float64 fz = 0.0f;
	x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), fz);
	x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), fz);
	x = x + v_f32_mov_group_b(x, 0xffffffff, Q4_GSWAP, fz);
	x = x + v_f32_shuffle_b(x, q4_shuf_xor(4u), 0, fz);
	x = x + v_f32_shuffle_b(x, q4_shuf_xor(2u), 0, fz);
	x = x + v_f32_shuffle_b(x, q4_shuf_xor(1u), 0, fz);
	return x;
}

static inline float64 q4_reduce_max(float64 x)
{
	const float64 fz = 0.0f;
	x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), fz));
	x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), fz));
	x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, Q4_GSWAP, fz));
	x = v_f32_max_b(x, v_f32_shuffle_b(x, q4_shuf_xor(4u), 0, fz));
	x = v_f32_max_b(x, v_f32_shuffle_b(x, q4_shuf_xor(2u), 0, fz));
	x = v_f32_max_b(x, v_f32_shuffle_b(x, q4_shuf_xor(1u), 0, fz));
	return x;
}

static inline int64 q4_reduce_min_i32(int64 x)
{
	const int64 iz = 0;
	x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), iz));
	x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), iz));
	x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, Q4_GSWAP, iz));
	x = v_i32_min_b(x, v_i32_shuffle_b(x, q4_shuf_xor(4u), 0, iz));
	x = v_i32_min_b(x, v_i32_shuffle_b(x, q4_shuf_xor(2u), 0, iz));
	x = v_i32_min_b(x, v_i32_shuffle_b(x, q4_shuf_xor(1u), 0, iz));
	return x;
}

#endif /* Q4_MATH_H */
