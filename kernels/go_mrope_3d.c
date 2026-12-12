#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_mrope_3d.c — Pure-ALU 3D Multimodal RoPE (MRoPE) for Qwen4-VL / Qwen2.5-VL (lookup=0).
 * Supports both interleaved (Qwen4-VL: [11, 11, 10], partial_rotary_factor=0.25)
 * and contiguous sectioned (Qwen2.5-VL: [16, 24, 24]) 3D (T, H, W) rotary embeddings.
 *
 *   t0: X      BF16/F32 [D, H_n, S]
 *   t1: pos3d  INT32    [S, 3]       (dim0=S tokens, dim1=0:T, 1:H, 2:W)
 *   t2: Y      BF16/F32 [D, H_n, S]  (in-place safe: may alias X)
 *
 *   srf[0]: rot_dim    (even <= D; e.g. 64 for Qwen4 head_dim=256 partial 0.25, or 128)
 *   srf[1]: theta_bits (IEEE-754 float32 bits of rope_theta, e.g. 1e7)
 *   srf[2]: sec_packed = s0 | (s1 << 8) | (s2 << 16) | (interleaved << 24)
 *   srf[3]: dt         (0 = f32, 1 = bf16)
 *
 * Index space: [H_n, S]
 */
void main(tensor X, tensor pos3d, tensor Y, int rot_dim, int theta_bits, int sec_packed, int dt)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int D      = get_dim_size(X, 0);
	const int half_d = rot_dim >> 1;
	const float theta = go_u32_as_f32((unsigned int)theta_bits);
	const float ln_th = go_log_s(theta);
	const float inv_rd = go_rcp_s((float)rot_dim);
	const int s0 = sec_packed & 0xFF;
	const int s1 = (sec_packed >> 8) & 0xFF;
	const int s2 = (sec_packed >> 16) & 0xFF;
	const int interleaved = (sec_packed >> 24) & 1;

	for (int s = start[1]; s < end[1]; ++s) {
		const float p_t = (float)(*(const int __global *)gen_addr((int5){s, 0, 0, 0, 0}, pos3d));
		const float p_h = (float)(*(const int __global *)gen_addr((int5){s, 1, 0, 0, 0}, pos3d));
		const float p_w = (float)(*(const int __global *)gen_addr((int5){s, 2, 0, 0, 0}, pos3d));

		for (int h = start[0]; h < end[0]; ++h) {
			/* NeoX rotate-half on [0 .. rot_dim-1] */
			for (int j = 0; j < half_d; ++j) {
				int axis = 0;
				if (interleaved) {
					const int m3 = go_imod(j, 3);
					if (m3 == 1 && j < 3 * s1)      axis = 1;
					else if (m3 == 2 && j < 3 * s2) axis = 2;
					else                            axis = 0;
				} else {
					if (j < s0)           axis = 0;
					else if (j < s0 + s1) axis = 1;
					else                  axis = 2;
				}
				const float pos = (axis == 0) ? p_t : ((axis == 1) ? p_h : p_w);
				const float freq = go_exp_s(-((float)(2 * j) * inv_rd) * ln_th);
				const float ang = pos * freq;
				const float cs = go_cos_s(ang);
				const float sn = go_sin_s(ang);

				const int5 c0 = {j,          h, s, 0, 0};
				const int5 c1 = {j + half_d, h, s, 0, 0};
				float x0, x1;
				if (dt == 1) {
					x0 = go_bf16_to_f32_s(go_ld_u16(gen_addr(c0, X)));
					x1 = go_bf16_to_f32_s(go_ld_u16(gen_addr(c1, X)));
					const float y0 = x0 * cs - x1 * sn;
					const float y1 = x0 * sn + x1 * cs;
					const unsigned int u0 = (go_f32_as_u32(y0) + 0x8000u) >> 16;
					const unsigned int u1 = (go_f32_as_u32(y1) + 0x8000u) >> 16;
					*(bf16 __global *)gen_addr(c0, Y) = *(const bf16 *)&u0;
					*(bf16 __global *)gen_addr(c1, Y) = *(const bf16 *)&u1;
				} else {
					x0 = *(const float __global *)gen_addr(c0, X);
					x1 = *(const float __global *)gen_addr(c1, X);
					*(float __global *)gen_addr(c0, Y) = x0 * cs - x1 * sn;
					*(float __global *)gen_addr(c1, Y) = x0 * sn + x1 * cs;
				}
			}
			/* Pass-through tail [rot_dim .. D-1] */
			if (rot_dim < D) {
				if (dt == 1) {
					for (int d = rot_dim; d < D; d += 128) {
						if (d + 128 <= D) {
							const bfloat128 v = v_bf16_ld_tnsr_b((int5){d, h, s, 0, 0}, X);
							v_bf16_st_tnsr((int5){d, h, s, 0, 0}, Y, v);
						} else {
							for (int k = d; k < D; ++k) {
								const unsigned int b = go_ld_u16(gen_addr((int5){k, h, s, 0, 0}, X));
								*(bf16 __global *)gen_addr((int5){k, h, s, 0, 0}, Y) = *(const bf16 *)&b;
							}
						}
					}
				} else {
					for (int d = rot_dim; d < D; d += 64) {
						if (d + 64 <= D) {
							const float64 v = v_f32_ld_tnsr_b((int5){d, h, s, 0, 0}, X);
							v_f32_st_tnsr((int5){d, h, s, 0, 0}, Y, v);
						} else {
							for (int k = d; k < D; ++k)
								*(float __global *)gen_addr((int5){k, h, s, 0, 0}, Y) =
									*(const float __global *)gen_addr((int5){k, h, s, 0, 0}, X);
						}
					}
				}
			}
		}
	}
}
