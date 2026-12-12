#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_vit_ops.c — Pure-ALU Vision-Encoder (ViT) Fused Helper Kernel for Qwen4-VL / Qwen2.5-VL (lookup=0).
 *
 * mode == 0 (LayerNorm):  t0=X [C, R], t1=W [C], t2=B [C], t3=Y [C, R]; srf[0]=C, srf[1]=eps_bits
 * mode == 1 (GELU_tanh):  t0=X [C, R], t1=dummy, t2=dummy, t3=Y [C, R]; srf[0]=C, srf[1]=0
 * mode == 2 (Bias+Res):   t0=X [C, R], t1=bias [C], t2=res [C, R], t3=Y [C, R]; srf[0]=C, srf[1]=has_res
 * mode == 3 (Merge2x2):   t0=X [C, 4*R], t1=dummy, t2=dummy, t3=Y [4*C, R]; srf[0]=C, srf[1]=0
 * mode == 4 (SplitQKV):   t0=QKV [3*C, R] bf16, t1=Q [D, H, R] f32, t2=K [D, R, H] (or [D, H, R]) bf16,
 *                         t3=V [D, R, H] bf16; srf[0]=D, srf[1]=H | (k_tok_major << 16)
 * mode == 5 (TransK):     t0=K_in [D, H, R] bf16, t1..t2=dummy, t3=K_out [D, R, H] bf16; srf[0]=D, srf[1]=H
 *
 * srf[2] = mode | (dt << 4)   (dt: 0=f32, 1=bf16)
 * Index space: [R, 1]
 */
void main(tensor t0, tensor t1, tensor t2, tensor t3, int C, int param1, int mode_dt)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int mode   = mode_dt & 0xF;
	const int dt     = (mode_dt >> 4) & 1;
	const uint64 ln  = V_LANE_ID_32;

	if (mode == 0) {
		/* Full LayerNorm: (x - mean) * rsqrt(var + eps) * w + b */
		const float eps   = go_u32_as_f32((unsigned int)param1);
		const float inv_c = go_rcp_s((float)C);
		for (int r = start[0]; r < end[0]; ++r) {
			float64 s1 = (float64)0.0f;
			float64 s2 = (float64)0.0f;
			if (dt == 1) {
				for (int c = 0; c < C; c += 128) {
					const float128 xl = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0)));
					const uint64 rem = (uint64)(C - c);
					const float64 v0 = v_f32_sel_less_u32_b(ln, rem, xl.v1, (float64)0.0f);
					const float64 v1 = v_f32_sel_less_u32_b(ln + 64u, rem, xl.v2, (float64)0.0f);
					s1 = s1 + v0 + v1;
					s2 = v_f32_mac_b(v0, v0, v_f32_mac_b(v1, v1, s2));
				}
			} else {
				for (int c = 0; c < C; c += 64) {
					const float64 x = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
					const uint64 rem = (uint64)(C - c);
					const float64 v0 = v_f32_sel_less_u32_b(ln, rem, x, (float64)0.0f);
					s1 = s1 + v0;
					s2 = v_f32_mac_b(v0, v0, s2);
				}
			}
			const float64 vmean = go_reduce_add(s1) * (float64)inv_c;
			const float64 vex2  = go_reduce_add(s2) * (float64)inv_c;
			const float64 vvar  = v_f32_max_b(vex2 - vmean * vmean, (float64)0.0f);
			const float64 vinv  = go_rsqrt(vvar + (float64)eps);

			if (dt == 1) {
				for (int c = 0; c < C; c += 128) {
					const float128 xl = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0)));
					const float128 wl = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t1)));
					const float128 bl = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2)));
					const float64 y0 = ((xl.v1 - vmean) * vinv) * wl.v1 + bl.v1;
					const float64 y1 = ((xl.v2 - vmean) * vinv) * wl.v2 + bl.v2;
					v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t3,
						v_convert_f32_to_bf16_all_b(go_lin128_to_eo(y0, y1)));
				}
			} else {
				for (int c = 0; c < C; c += 64) {
					const float64 x = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
					const float64 w = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t1);
					const float64 b = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2);
					v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, ((x - vmean) * vinv) * w + b);
				}
			}
		}
	} else if (mode == 1) {
		/* Exact gelu_pytorch_tanh */
		for (int r = start[0]; r < end[0]; ++r) {
			if (dt == 1) {
				for (int c = 0; c < C; c += 128) {
					float128 xf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
					xf.v1 = go_gelu(xf.v1);
					xf.v2 = go_gelu(xf.v2);
					v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t3, v_convert_f32_to_bf16_all_b(xf));
				}
			} else {
				for (int c = 0; c < C; c += 64) {
					const float64 x = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
					v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, go_gelu(x));
				}
			}
		}
	} else if (mode == 2) {
		/* Add bias + optional residual (or pos_embed) */
		const int has_res = param1;
		for (int r = start[0]; r < end[0]; ++r) {
			if (dt == 1) {
				for (int c = 0; c < C; c += 128) {
					float128 x = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
					const float128 b = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t1));
					x.v1 = x.v1 + b.v1;
					x.v2 = x.v2 + b.v2;
					if (has_res) {
						const float128 res = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t2));
						x.v1 = x.v1 + res.v1;
						x.v2 = x.v2 + res.v2;
					}
					v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t3, v_convert_f32_to_bf16_all_b(x));
				}
			} else {
				for (int c = 0; c < C; c += 64) {
					float64 x = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0)
						  + v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t1);
					if (has_res)
						x = x + v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t2);
					v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, x);
				}
			}
		}
	} else if (mode == 3) {
		/* SpatialMerge2x2: pack 4 consecutive patches [C, 4*r + k] -> [4*C, r] */
		for (int r = start[0]; r < end[0]; ++r) {
			for (int k = 0; k < 4; ++k) {
				const int src_r = (r << 2) + k;
				const int dst_c0 = k * C;
				if (dt == 1) {
					for (int c = 0; c < C; c += 128) {
						const bfloat128 v = v_bf16_ld_tnsr_b((int5){c, src_r, 0, 0, 0}, t0);
						v_bf16_st_tnsr((int5){dst_c0 + c, r, 0, 0, 0}, t3, v);
					}
				} else {
					for (int c = 0; c < C; c += 64) {
						const float64 v = v_f32_ld_tnsr_b((int5){c, src_r, 0, 0, 0}, t0);
						v_f32_st_tnsr((int5){dst_c0 + c, r, 0, 0, 0}, t3, v);
					}
				}
			}
		}
	} else if (mode == 4) {
		/* SplitQKV: t0=QKV [3*H*D, R] bf16 -> t1=Q [D, H, R] f32, t2=K [D, R, H] (or [D, H, R]), t3=V [D, R, H] */
		const int D = C;
		const int H = param1 & 0xFFFF;
		const int k_tok_major = (param1 >> 16) & 1;
		const int HD = H * D;
		for (int r = start[0]; r < end[0]; ++r) {
			for (int h = 0; h < H; ++h) {
				const int q_off = h * D;
				const int k_off = HD + h * D;
				const int v_off = 2 * HD + h * D;
				for (int d = 0; d < D; d += 128) {
					const int rem = D - d;
					if (rem >= 128) {
						const float128 qf = go_eo_to_lin128(v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){q_off + d, r, 0, 0, 0}, t0)));
						v_f32_st_tnsr((int5){d,      h, r, 0, 0}, t1, qf.v1);
						v_f32_st_tnsr((int5){d + 64, h, r, 0, 0}, t1, qf.v2);
						const bfloat128 kv = v_bf16_ld_tnsr_b((int5){k_off + d, r, 0, 0, 0}, t0);
						if (k_tok_major)
							v_bf16_st_tnsr((int5){d, h, r, 0, 0}, t2, kv);
						else
							v_bf16_st_tnsr((int5){d, r, h, 0, 0}, t2, kv);
						const bfloat128 vv = v_bf16_ld_tnsr_b((int5){v_off + d, r, 0, 0, 0}, t0);
						v_bf16_st_tnsr((int5){d, r, h, 0, 0}, t3, vv);
					} else {
						for (int j = 0; j < rem; ++j) {
							const unsigned int qb = go_ld_u16(gen_addr((int5){q_off + d + j, r, 0, 0, 0}, t0));
							*(float __global *)gen_addr((int5){d + j, h, r, 0, 0}, t1) = go_bf16_to_f32_s(qb);
							const unsigned int kb = go_ld_u16(gen_addr((int5){k_off + d + j, r, 0, 0, 0}, t0));
							if (k_tok_major)
								*(bf16 __global *)gen_addr((int5){d + j, h, r, 0, 0}, t2) = *(const bf16 *)&kb;
							else
								*(bf16 __global *)gen_addr((int5){d + j, r, h, 0, 0}, t2) = *(const bf16 *)&kb;
							const unsigned int vb = go_ld_u16(gen_addr((int5){v_off + d + j, r, 0, 0, 0}, t0));
							*(bf16 __global *)gen_addr((int5){d + j, r, h, 0, 0}, t3) = *(const bf16 *)&vb;
						}
					}
				}
			}
		}
	} else {
		/* mode == 5: Transpose K [D, H, R] bf16 -> [D, R, H] bf16 */
		const int D = C;
		const int H = param1 & 0xFFFF;
		for (int r = start[0]; r < end[0]; ++r) {
			for (int h = 0; h < H; ++h) {
				for (int d = 0; d < D; d += 128) {
					if (d + 128 <= D) {
						const bfloat128 kv = v_bf16_ld_tnsr_b((int5){d, h, r, 0, 0}, t0);
						v_bf16_st_tnsr((int5){d, r, h, 0, 0}, t3, kv);
					} else {
						for (int j = d; j < D; ++j) {
							const unsigned int kb = go_ld_u16(gen_addr((int5){j, h, r, 0, 0}, t0));
							*(bf16 __global *)gen_addr((int5){j, r, h, 0, 0}, t3) = *(const bf16 *)&kb;
						}
					}
				}
			}
		}
	}
}
