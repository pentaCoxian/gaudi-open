#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_rope_f32.c — Generic GGML_OP_ROPE in F32 (Standard mode=0 & NeoX mode=2, YaRN, optional freq_factors).
 *   Zero LUTs, zero scalar stores (writes full float64 vectors via v_f32_st_tnsr).
 *   in : src   f32 [ne0, ne1, ne2, ne3]  (head_dim, n_heads, n_tokens, n_batch)
 *        pos   i32 [ne2]
 *        ffac  f32 [n_dims/2]            (used only when has_ffac != 0)
 *   out: dst   f32 [ne0, ne1, ne2, ne3]
 *   srf[0..3]: ne0, ne1, ne2, ne3
 *   srf[4]:    n_dims
 *   srf[5]:    mode (0=normal, 2=NEOX)
 *   srf[6]:    freq_base_bits
 *   srf[7]:    freq_scale_bits
 *   srf[8]:    ext_factor_bits
 *   srf[9]:    attn_factor_bits
 *   srf[10]:   corr_dim0_bits (precomputed on host!)
 *   srf[11]:   corr_dim1_bits (precomputed on host!)
 *   srf[12]:   has_ffac (0 or 1)
 * Index space: [ne1 * ne2 * ne3, 1]
 */
void main(tensor src, tensor pos, tensor ffac, tensor dst,
	  int ne0, int ne1, int ne2, int ne3,
	  int n_dims, int mode,
	  int freq_base_bits, int freq_scale_bits,
	  int ext_factor_bits, int attn_factor_bits,
	  int corr_dim0_bits, int corr_dim1_bits, int has_ffac)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int ne12 = ne1 * ne2;
	const float freq_base  = go_u32_as_f32((unsigned int)freq_base_bits);
	const float freq_scale = go_u32_as_f32((unsigned int)freq_scale_bits);
	const float ext_factor = go_u32_as_f32((unsigned int)ext_factor_bits);
	const float attn_factor = go_u32_as_f32((unsigned int)attn_factor_bits);
	const float corr0 = go_u32_as_f32((unsigned int)corr_dim0_bits);
	const float corr1 = go_u32_as_f32((unsigned int)corr_dim1_bits);
	const float inv_log_base = -go_log_s(freq_base) * go_rcp_s((float)n_dims);
	const int is_neox = (mode & 2) != 0;
	const int half_d = n_dims >> 1;
	const int nv = (ne0 + 63) >> 6;
	const int64 lane = (int64)V_LANE_ID_32;
	(void)ne3;

	for (int row = start[0]; row < end[0]; ++row) {
		const int i3 = go_idiv(row, ne12);
		const int rem = row - i3 * ne12;
		const int i2 = go_idiv(rem, ne1);
		const int i1 = rem - i2 * ne1;
		const int p = *(int __global *)gen_addr((int5){i2, 0, 0, 0, 0}, pos);
		const float pf = (float)p;

		for (int v = 0; v < nv; ++v) {
			const int col = v << 6;
			float64 out_v = v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src);

			if (col < n_dims) {
				int end_c = col + 64;
				if (end_c > n_dims) end_c = n_dims;
				for (int c = col; c < end_c; ++c) {
					int k, pair_c, is_second;
					if (is_neox) {
						is_second = (c >= half_d);
						k = is_second ? (c - half_d) : c;
						pair_c = is_second ? (c - half_d) : (c + half_d);
					} else {
						is_second = (c & 1);
						k = c >> 1;
						pair_c = is_second ? (c - 1) : (c + 1);
					}
					float theta_base = go_exp_s(inv_log_base * (float)(2 * k));
					if (has_ffac) {
						const float ff = *(float __global *)gen_addr((int5){k, 0, 0, 0, 0}, ffac);
						theta_base = theta_base * go_rcp_s(ff);
					}
					float theta_ext = pf * theta_base;
					float theta_int = freq_scale * theta_ext;
					float theta = theta_int;
					float mscale = attn_factor;
					if (ext_factor != 0.0f) {
						float diff = corr1 - corr0;
						if (diff < 0.001f) diff = 0.001f;
						float y = ((float)k - corr0) * go_rcp_s(diff);
						if (y < 0.0f) y = 0.0f;
						if (y > 1.0f) y = 1.0f;
						const float ramp = (1.0f - y) * ext_factor;
						theta = theta_int * (1.0f - ramp) + theta_ext * ramp;
						mscale = attn_factor * (1.0f + 0.1f * go_log_s(go_rcp_s(freq_scale)));
					}
					const float s_v = go_sin_s(theta) * mscale;
					const float c_v = go_cos_s(theta) * mscale;
					const float x_cur  = *(float __global *)gen_addr((int5){c,      i1, i2, i3, 0}, src);
					const float x_pair = *(float __global *)gen_addr((int5){pair_c, i1, i2, i3, 0}, src);
					const float res = is_second ? (x_pair * s_v + x_cur * c_v)
								    : (x_cur * c_v - x_pair * s_v);
					out_v = v_f32_sel_eq_i32_b(lane, c - col, (float64)res, out_v);
				}
			}
			v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, out_v);
		}
	}
}
