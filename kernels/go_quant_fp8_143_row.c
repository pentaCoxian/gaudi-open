#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_quant_fp8_143_row.c — Dynamic per-row BF16/F32 -> FP8_143 quantizer & post-MME rescaler
 * for native hardware 4-DCORE FP8_143 MME GEMM (lookup=0).
 *
 * mode == 0 (Quantize):
 *   t0: x          BF16/F32 [K, M]
 *   t1: y_fp8      UINT8    [K, M]
 *   t2: row_scale  FP32     [M]
 *   t3: dummy
 *   srf[0]: K
 *   srf[1]: dt (0=f32, 1=bf16)
 *   srf[2]: 0
 *
 * mode == 1 (Post-MME Scale):
 *   t0: mme_in     F32/BF16 [N, M]
 *   t1: row_scale  FP32     [M]
 *   t2: col_scale  FP32     [N] (or [1] if has_col_scale == 0)
 *   t3: out        BF16/F32 [N, M]
 *   srf[0]: N
 *   srf[1]: flags = in_dt(b0: 0=f32,1=bf16) | (out_dt(b1: 0=f32,1=bf16) << 1) | (has_col_scale << 2)
 *   srf[2]: 1
 *
 * Index space: [M, 1]
 */
static inline float64 go_abs_f32(float64 x)
{
	const uint64 u = (*(uint64 *)&x) & 0x7FFFFFFFu;
	return *(float64 *)&u;
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, int D, int flags, int mode)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const uint64 ln  = V_LANE_ID_32;

	if (mode == 0) {
		const int dt = flags & 1;
		const uint64 il  = ln & 7u;
		const uint64 grp = (ln >> 3) & 1u;
		const uint64 sh_u0 = ((il & 1u) << 2) | 0x80u;
		const uint64 sh_u1 = (((il & 1u) << 2) + 1u) | 0x80u;
		const uint64 sh_u2 = (((il & 1u) << 2) + 2u) | 0x80u;
		const uint64 sh_u3 = (((il & 1u) << 2) + 3u) | 0x80u;
		const uchar256 sh0 = *(uchar256 *)&sh_u0;
		const uchar256 sh1 = *(uchar256 *)&sh_u1;
		const uchar256 sh2 = *(uchar256 *)&sh_u2;
		const uchar256 sh3 = *(uchar256 *)&sh_u3;

		for (int r = start[0]; r < end[0]; ++r) {
			float64 vmax = (float64)0.0f;
			if (dt == 1) {
				for (int c = 0; c < D; c += 128) {
					const float128 xf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
					const uint64 rem_e = (uint64)(c < D ? (D - c) : 0);
					const float128 xl = go_eo_to_lin128(xf);
					const float64 v0 = v_f32_sel_less_u32_b(ln, rem_e, go_abs_f32(xl.v1), (float64)0.0f);
					const float64 v1 = v_f32_sel_less_u32_b(ln + 64u, rem_e, go_abs_f32(xl.v2), (float64)0.0f);
					vmax = v_f32_max_b(vmax, v_f32_max_b(v0, v1));
				}
			} else {
				for (int c = 0; c < D; c += 64) {
					const float64 xf = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
					const uint64 rem = (uint64)(D - c);
					const float64 v0 = v_f32_sel_less_u32_b(ln, rem, go_abs_f32(xf), (float64)0.0f);
					vmax = v_f32_max_b(vmax, v0);
				}
			}
			const float64 amax_v = go_reduce_max(vmax);
			const float64 vscale = v_f32_sel_grt_f32_b(amax_v, (float64)2.4e-6f,
				amax_v * (float64)(1.0f / 240.0f), (float64)1e-8f);
			const float64 vinv = go_rcp(vscale);
			/* t2 has dims [1, M]: v_f32_st_tnsr writes exact 1 float for row r */
			v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t2, vscale);

			for (int c = 0; c < D; c += 256) {
				float64 x0, x1, x2, x3;
				if (dt == 1) {
					const float128 a = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0)));
					x0 = a.v1 * vinv;
					x1 = a.v2 * vinv;
					if (c + 128 < D) {
						const float128 b = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0)));
						x2 = b.v1 * vinv;
						x3 = b.v2 * vinv;
					} else {
						x2 = (float64)0.0f;
						x3 = (float64)0.0f;
					}
				} else {
					x0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0) * vinv;
					x1 = (c + 64  < D) ? (v_f32_ld_tnsr_b((int5){c + 64,  r, 0, 0, 0}, t0) * vinv) : (float64)0.0f;
					x2 = (c + 128 < D) ? (v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0) * vinv) : (float64)0.0f;
					x3 = (c + 192 < D) ? (v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t0) * vinv) : (float64)0.0f;
				}
				const uint64 q0 = go_f32_to_fp8_143_v(x0);
				const uint64 q1 = go_f32_to_fp8_143_v(x1);
				const uint64 q2 = go_f32_to_fp8_143_v(x2);
				const uint64 q3 = go_f32_to_fp8_143_v(x3);

				const float64 f0 = *(float64 *)&q0;
				const float64 f1 = *(float64 *)&q1;
				const float64 f2 = *(float64 *)&q2;
				const float64 f3 = *(float64 *)&q3;

				const float64 p0 = go_pack_s4_from4(f0, f1, f2, f3, sh0, il, grp);
				const float64 p1 = go_pack_s4_from4(f0, f1, f2, f3, sh1, il, grp);
				const float64 p2 = go_pack_s4_from4(f0, f1, f2, f3, sh2, il, grp);
				const float64 p3 = go_pack_s4_from4(f0, f1, f2, f3, sh3, il, grp);

				const uint64 packed = (*(uint64 *)&p0) | ((*(uint64 *)&p1) << 8)
						    | ((*(uint64 *)&p2) << 16) | ((*(uint64 *)&p3) << 24);
				v_u8_st_tnsr((int5){c, r, 0, 0, 0}, t1, *(uchar256 *)&packed);
			}
		}
	} else {
		const int in_dt  = flags & 1;
		const int out_dt = (flags >> 1) & 1;
		const int has_cs = (flags >> 2) & 1;
		const float cs_scalar = has_cs ? 1.0f : *(const float __global *)gen_addr((int5){0, 0, 0, 0, 0}, t2);

		for (int r = start[0]; r < end[0]; ++r) {
			const float rs = *(const float __global *)gen_addr((int5){0, r, 0, 0, 0}, t1);
			const float64 vrs = (float64)(has_cs ? rs : (rs * cs_scalar));
			for (int c = 0; c < D; c += 128) {
				float64 l0, l1;
				if (in_dt == 1) {
					const float128 xl = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0)));
					l0 = xl.v1;
					l1 = xl.v2;
				} else {
					l0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
					l1 = (c + 64 < D) ? v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t0) : (float64)0.0f;
				}
				if (has_cs) {
					const float64 cs0 = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2);
					const float64 cs1 = (c + 64 < D) ? v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t2) : (float64)1.0f;
					l0 = l0 * vrs * cs0;
					l1 = l1 * vrs * cs1;
				} else {
					l0 = l0 * vrs;
					l1 = l1 * vrs;
				}
				if (out_dt == 1) {
					v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t3,
						v_convert_f32_to_bf16_all_b(go_lin128_to_eo(l0, l1)));
				} else {
					v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, l0);
					if (c + 64 < D)
						v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, l1);
				}
			}
		}
	}
}
