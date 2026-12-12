#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_hybrid_ops.c — Pure-ALU Hybrid LLM Helpers for Qwen4-35B-A3B-FP8 / DeepSeek-V3 (lookup=0).
 *
 * mode == 0 (hc_mix_mean):
 *   t0=up_out [hc*H, N] bf16, t1=Hn [hc*H, N] bf16, t2=out [H, N] bf16, t3=dummy
 *   srf[0]=H, srf[1]=hc_count (e.g. 4); Index space: [N, 1]
 *
 * mode == 1 (hc_inject):
 *   t0=Hs [hc*H, N] bf16, t1=y [H, N] bf16, t2=ij [hc, N] bf16, t3=out [hc*H, N] bf16 (in-place safe)
 *   srf[0]=H, srf[1]=hc_count (4); Index space: [N, 1]
 *
 * mode == 2 (gdn_l2_norm):
 *   t0=in [D, H_n, N] f32/bf16, t1=out [D, H_n, N] f32/bf16, t2/t3=dummy
 *   srf[0]=D (128), srf[1]=scale_bits (e.g. 1/sqrt(128) for Q, 1.0 for K); Index space: [H_n, N]
 *
 * mode == 3 (gdn_norm_silu_gate):
 *   t0=o [D, H_n, N] f32/bf16, t1=z [D, H_n, N] bf16, t2=w [D] bf16, t3=out [D, H_n, N] bf16
 *   srf[0]=D (128), srf[1]=eps_bits; Index space: [H_n, N]
 *
 * mode == 4 (attn_sigmoid_gate):
 *   t0=attn_out [C, N] bf16, t1=gate [C, N] bf16, t2=out [C, N] bf16, t3=dummy
 *   srf[0]=C, srf[1]=0; Index space: [N, 1]
 *
 * srf[2] = mode | (in_dt << 4)  (in_dt: 0=f32, 1=bf16)
 */
void main(tensor t0, tensor t1, tensor t2, tensor t3, int D, int param1, int mode_dt)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int mode   = mode_dt & 0xF;
	const int in_dt  = (mode_dt >> 4) & 1;

	if (mode == 0) {
		const int hc = param1;
		const float64 inv_hc = (float64)go_rcp_s((float)hc);
		for (int n = start[0]; n < end[0]; ++n) {
			for (int col = 0; col < D; col += 128) {
				float64 a1 = (float64)0.0f, a2 = (float64)0.0f;
				for (int s = 0; s < hc; ++s) {
					const int5 c = {s * D + col, n, 0, 0, 0};
					const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, t0));
					const float128 h = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, t1));
					a1 = v_f32_mac_b(go_sigmoid(u.v1), h.v1, a1);
					a2 = v_f32_mac_b(go_sigmoid(u.v2), h.v2, a2);
				}
				float128 acc;
				acc.v1 = a1 * inv_hc;
				acc.v2 = a2 * inv_hc;
				v_bf16_st_tnsr((int5){col, n, 0, 0, 0}, t2, v_convert_f32_to_bf16_all_b(acc));
			}
		}
	} else if (mode == 1) {
		const int hc = param1;
		for (int n = start[0]; n < end[0]; ++n) {
			for (int s = 0; s < hc; ++s) {
				const float ij_s = go_bf16_to_f32_s(go_ld_u16(gen_addr((int5){s, n, 0, 0, 0}, t2)));
				const float w_s  = 2.0f * go_rcp_s(1.0f + go_exp_s(-0.25f * ij_s));
				const float64 vw = (float64)w_s;
				for (int col = 0; col < D; col += 128) {
					const int5 cy = {col, n, 0, 0, 0};
					const int5 ch = {s * D + col, n, 0, 0, 0};
					const float128 yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cy, t1));
					float128 hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ch, t0));
					hf.v1 = v_f32_mac_b(yf.v1, vw, hf.v1);
					hf.v2 = v_f32_mac_b(yf.v2, vw, hf.v2);
					v_bf16_st_tnsr(ch, t3, v_convert_f32_to_bf16_all_b(hf));
				}
			}
		}
	} else if (mode == 2) {
		const float64 vscale = (float64)go_u32_as_f32((unsigned int)param1);
		for (int n = start[1]; n < end[1]; ++n) {
			for (int h = start[0]; h < end[0]; ++h) {
				float64 ss = (float64)0.0f;
				if (in_dt == 1) {
					for (int d = 0; d < D; d += 128) {
						const float128 xf = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){d, h, n, 0, 0}, t0));
						ss = v_f32_mac_b(xf.v1, xf.v1, v_f32_mac_b(xf.v2, xf.v2, ss));
					}
					const float64 inv = go_rsqrt(go_reduce_add(ss) + (float64)1e-6f) * vscale;
					for (int d = 0; d < D; d += 128) {
						float128 xf = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){d, h, n, 0, 0}, t0));
						xf.v1 = xf.v1 * inv;
						xf.v2 = xf.v2 * inv;
						v_bf16_st_tnsr((int5){d, h, n, 0, 0}, t1, v_convert_f32_to_bf16_all_b(xf));
					}
				} else {
					for (int d = 0; d < D; d += 64) {
						const float64 xf = v_f32_ld_tnsr_b((int5){d, h, n, 0, 0}, t0);
						ss = v_f32_mac_b(xf, xf, ss);
					}
					const float64 inv = go_rsqrt(go_reduce_add(ss) + (float64)1e-6f) * vscale;
					for (int d = 0; d < D; d += 64) {
						const float64 xf = v_f32_ld_tnsr_b((int5){d, h, n, 0, 0}, t0);
						v_f32_st_tnsr((int5){d, h, n, 0, 0}, t1, xf * inv);
					}
				}
			}
		}
	} else if (mode == 3) {
		const float eps   = go_u32_as_f32((unsigned int)param1);
		const float inv_d = go_rcp_s((float)D);
		for (int n = start[1]; n < end[1]; ++n) {
			for (int h = start[0]; h < end[0]; ++h) {
				float64 ss = (float64)0.0f;
				if (in_dt == 1) {
					for (int d = 0; d < D; d += 128) {
						const float128 xf = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){d, h, n, 0, 0}, t0));
						ss = v_f32_mac_b(xf.v1, xf.v1, v_f32_mac_b(xf.v2, xf.v2, ss));
					}
				} else {
					for (int d = 0; d < D; d += 64) {
						const float64 xf = v_f32_ld_tnsr_b((int5){d, h, n, 0, 0}, t0);
						ss = v_f32_mac_b(xf, xf, ss);
					}
				}
				const float64 inv = go_rsqrt(go_reduce_add(ss) * (float64)inv_d + (float64)eps);
				for (int d = 0; d < D; d += 128) {
					float128 of;
					if (in_dt == 1) {
						of = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){d, h, n, 0, 0}, t0));
					} else {
						const float64 l0 = v_f32_ld_tnsr_b((int5){d,      h, n, 0, 0}, t0);
						const float64 l1 = v_f32_ld_tnsr_b((int5){d + 64, h, n, 0, 0}, t0);
						of = go_lin128_to_eo(l0, l1);
					}
					const float128 zf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){d, h, n, 0, 0}, t1));
					const float128 wf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, t2));
					const int use_sigmoid_only = (mode_dt >> 5) & 1;
					const float64 g1 = use_sigmoid_only ? go_sigmoid(zf.v1) : (zf.v1 * go_sigmoid(zf.v1));
					const float64 g2 = use_sigmoid_only ? go_sigmoid(zf.v2) : (zf.v2 * go_sigmoid(zf.v2));
					float128 res;
					res.v1 = (of.v1 * inv) * wf.v1 * g1;
					res.v2 = (of.v2 * inv) * wf.v2 * g2;
					v_bf16_st_tnsr((int5){d, h, n, 0, 0}, t3, v_convert_f32_to_bf16_all_b(res));
				}
			}
		}
	} else {
		/* attn_sigmoid_gate: out = attn_out * sigmoid(gate) */
		for (int n = start[0]; n < end[0]; ++n) {
			for (int c = 0; c < D; c += 128) {
				const float128 af = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){c, n, 0, 0, 0}, t0));
				const float128 gf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){c, n, 0, 0, 0}, t1));
				float128 out;
				out.v1 = af.v1 * go_sigmoid(gf.v1);
				out.v2 = af.v2 * go_sigmoid(gf.v2);
				v_bf16_st_tnsr((int5){c, n, 0, 0, 0}, t2, v_convert_f32_to_bf16_all_b(out));
			}
		}
	}
}
