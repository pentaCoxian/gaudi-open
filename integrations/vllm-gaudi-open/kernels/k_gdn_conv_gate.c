#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_conv_gate.c — Fused GDN FP8-dequant + causal conv1d (k=4) + SiLU + z scale + (dec, bt) gating.
 *   Perfectly 24-TPC load-balanced (zero branch in hot loops, FP32 shift register):
 *     - Cores 0..15 (ch = 0..47, 3 ch/core): 3x qkv_conv + 1x z_out (ch % 3 == 0 -> z_ch = ch/3)
 *     - Cores 16..23 (ch = 48..63, 2 ch/core): 2x qkv_conv + 2x z_out (z_ch = 16 + ch - 48) + 1/16 gate
 * Index space: [64, B]
 */
void main(tensor raw, tensor xsc, tensor ws_eo, tensor conv_w_T,
	  tensor A_log_eo, tensor dt_bias_eo, tensor conv_state, tensor seq_slots,
	  tensor qkv_conv, tensor z_out, tensor dec_out, tensor bt_out,
	  int T, int reset_state, int out_log_dec)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const bfloat128 bzero = (bfloat128)0;
	const float64 fz = 0.0f;

	for (int b = start[1]; b < end[1]; ++b) {
		const int slot = *(int __global *)gen_addr((int5){b, 0, 0, 0, 0}, seq_slots);
		const int row_base = b * T;

		for (int ch = start[0]; ch < end[0]; ++ch) {
			const int col = ch << 7;
			const bfloat128 st0 = reset_state ? bzero : v_bf16_ld_tnsr_b((int5){col, 0, slot, 0, 0}, conv_state);
			const bfloat128 st1 = reset_state ? bzero : v_bf16_ld_tnsr_b((int5){col, 1, slot, 0, 0}, conv_state);
			const bfloat128 st2 = reset_state ? bzero : v_bf16_ld_tnsr_b((int5){col, 2, slot, 0, 0}, conv_state);
			float128 s0 = v_convert_bf16_to_f32_all_b(st0);
			float128 s1 = v_convert_bf16_to_f32_all_b(st1);
			float128 s2 = v_convert_bf16_to_f32_all_b(st2);

			const float128 cw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, conv_w_T));
			const float128 cw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, conv_w_T));
			const float128 cw2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, conv_w_T));
			const float128 cw3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, conv_w_T));

			const float64 wse = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, ws_eo);
			const float64 wso = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, ws_eo);

#define CONV_STEP_BODY() \
				const int row = row_base + t; \
				const float xs = *(float __global *)gen_addr((int5){row, 0, 0, 0, 0}, xsc); \
				const float64 xsv = (float64)xs; \
				float128 cur = v_convert_bf16_to_f32_all_b( \
					v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, raw)); \
				cur.v1 = (cur.v1 * xsv) * wse; \
				cur.v2 = (cur.v2 * xsv) * wso; \
				const float128 cur_q = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(cur)); \
				float64 c1 = s0.v1 * cw0.v1; \
				float64 c2 = s0.v2 * cw0.v2; \
				c1 = v_f32_mac_b(s1.v1, cw1.v1, c1); \
				c2 = v_f32_mac_b(s1.v2, cw1.v2, c2); \
				c1 = v_f32_mac_b(s2.v1, cw2.v1, c1); \
				c2 = v_f32_mac_b(s2.v2, cw2.v2, c2); \
				c1 = v_f32_mac_b(cur_q.v1, cw3.v1, c1); \
				c2 = v_f32_mac_b(cur_q.v2, cw3.v2, c2); \
				float128 out_f; \
				out_f.v1 = c1 * q4_sigmoid(c1); \
				out_f.v2 = c2 * q4_sigmoid(c2); \
				v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, qkv_conv, v_convert_f32_to_bf16_all_b(out_f)); \
				s0 = s1; s1 = s2; s2 = cur_q;

			const int k8 = ch >> 3;
			const int r8 = ch & 7;
			if (r8 < 2) {
				const int z_ch = (k8 << 1) + r8; /* 0..15, all on 2-item cores! */
				const int z_col = z_ch << 7;
				const int g_lane = z_ch;
				const float64 zse = v_f32_ld_tnsr_b((int5){8192 + z_col, 0, 0, 0, 0}, ws_eo);
				const float64 zso = v_f32_ld_tnsr_b((int5){8192 + z_col + 64, 0, 0, 0, 0}, ws_eo);
				const float64 bae_s = v_f32_ld_tnsr_b((int5){12288, 0, 0, 0, 0}, ws_eo);
				const float64 bao_s = v_f32_ld_tnsr_b((int5){12352, 0, 0, 0, 0}, ws_eo);
				const float64 neg_exp_al = -q4_exp(v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, A_log_eo));
				const float64 dtv = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias_eo);
				for (int t = 0; t < T; ++t) {
					CONV_STEP_BODY()
					float128 zf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){8192 + z_col, row, 0, 0, 0}, raw));
					zf.v1 = (zf.v1 * xsv) * zse;
					zf.v2 = (zf.v2 * xsv) * zso;
					v_bf16_st_tnsr((int5){z_col, row, 0, 0, 0}, z_out, v_convert_f32_to_bf16_all_b(zf));
					if ((t & 15) == g_lane) {
						float128 baf = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){12288, row, 0, 0, 0}, raw));
						baf.v1 = (baf.v1 * xsv) * bae_s;
						baf.v2 = (baf.v2 * xsv) * bao_s;
						float64 bv = v_f32_mov_dual_group_all_b(baf.v1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
						bv = v_f32_mov_dual_group_all_b(baf.v2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), bv);
						float64 av = v_f32_mov_dual_group_all_b(baf.v1, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
						av = v_f32_mov_dual_group_all_b(baf.v2, 0xffffffff, 0, 1, 0, 0, MkWrA(0, 3, 0, 0), av);
						const float64 xv = av + dtv;
						const float64 xc = v_f32_min_b(xv, (float64)20.0f);
						const float64 sp = v_f32_sel_leq_f32_b(xv, (float64)20.0f,
										       q4_log((float64)1.0f + q4_exp(xc)), xv);
						const float64 g = neg_exp_al * sp;
						const float64 decv = out_log_dec ? g : q4_exp(g);
						const float64 btv = q4_sigmoid(bv);
						v_f32_st_tnsr((int5){0, row, 0, 0, 0}, dec_out, decv);
						v_f32_st_tnsr((int5){0, row, 0, 0, 0}, bt_out, btv);
					}
				}
			} else if (r8 == 2 || r8 == 5) {
				const int z_ch = 16 + (k8 << 1) + (r8 == 5 ? 1 : 0); /* 16..31, 1 per 3-item core! */
				const int z_col = z_ch << 7;
				const float64 zse = v_f32_ld_tnsr_b((int5){8192 + z_col, 0, 0, 0, 0}, ws_eo);
				const float64 zso = v_f32_ld_tnsr_b((int5){8192 + z_col + 64, 0, 0, 0, 0}, ws_eo);
				for (int t = 0; t < T; ++t) {
					CONV_STEP_BODY()
					float128 zf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){8192 + z_col, row, 0, 0, 0}, raw));
					zf.v1 = (zf.v1 * xsv) * zse;
					zf.v2 = (zf.v2 * xsv) * zso;
					v_bf16_st_tnsr((int5){z_col, row, 0, 0, 0}, z_out, v_convert_f32_to_bf16_all_b(zf));
				}
			} else {
				for (int t = 0; t < T; ++t) {
					CONV_STEP_BODY()
				}
			}
#undef CONV_STEP_BODY

			v_bf16_st_tnsr((int5){col, 0, slot, 0, 0}, conv_state, v_convert_f32_to_bf16_all_b(s0));
			v_bf16_st_tnsr((int5){col, 1, slot, 0, 0}, conv_state, v_convert_f32_to_bf16_all_b(s1));
			v_bf16_st_tnsr((int5){col, 2, slot, 0, 0}, conv_state, v_convert_f32_to_bf16_all_b(s2));
		}
	}
}
