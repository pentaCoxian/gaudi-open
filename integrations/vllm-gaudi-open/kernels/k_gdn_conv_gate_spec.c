#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_conv_gate_spec.c — GDN conv1d + gating with multi-slot per-token state snapshots!
 *   Reads initial 3-frame conv state from conv_state[init_slots[b]], and snapshots post-token-t
 *   state into conv_state[dst_slots[b*T + t]] for zero-copy speculative rollback.
 *
 *   in : raw        bf16 [B*T, 12352]     (TPC dims [12352, B*T])
 *        xsc        f32  [B*T]            (TPC dims [B*T])
 *        ws_eo      f32  [12416]          (TPC dims [12416])
 *        conv_w_T   bf16 [4, 8192]        (TPC dims [8192, 4])
 *        A_log_eo   f32  [32]             (TPC dims [32])
 *        dt_bias_eo f32  [32]             (TPC dims [32])
 *        conv_state bf16 [slots, 3, 8192] (TPC dims [8192, 3, slots])
 *        init_slots i32  [B]              (TPC dims [B])
 *        dst_slots  i32  [B*T]            (TPC dims [B*T])
 *   out: qkv_conv   bf16 [B*T, 8192]      (TPC dims [8192, B*T])
 *        z_out      bf16 [B*T, 4096]      (TPC dims [4096, B*T])
 *        dec_out    f32  [B*T, 32]        (TPC dims [32, B*T])
 *        bt_out     f32  [B*T, 32]        (TPC dims [32, B*T])
 *   srf[0]: T (K + 1, e.g. 4)
 * Index space: [64, B]
 */
void main(tensor raw, tensor xsc, tensor ws_eo, tensor conv_w_T,
	  tensor A_log_eo, tensor dt_bias_eo, tensor conv_state,
	  tensor init_slots, tensor dst_slots,
	  tensor qkv_conv, tensor z_out, tensor dec_out, tensor bt_out,
	  int T)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float64 fz = 0.0f;

	for (int b = start[1]; b < end[1]; ++b) {
		const int init_slot = *(int __global *)gen_addr((int5){b, 0, 0, 0, 0}, init_slots);

		for (int ch = start[0]; ch < end[0]; ++ch) {
			const int col = ch << 7;
			bfloat128 st0 = v_bf16_ld_tnsr_b((int5){col, 0, init_slot, 0, 0}, conv_state);
			bfloat128 st1 = v_bf16_ld_tnsr_b((int5){col, 1, init_slot, 0, 0}, conv_state);
			bfloat128 st2 = v_bf16_ld_tnsr_b((int5){col, 2, init_slot, 0, 0}, conv_state);

			const float128 cw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, conv_w_T));
			const float128 cw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, conv_w_T));
			const float128 cw2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, conv_w_T));
			const float128 cw3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, conv_w_T));

			const float64 wse = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, ws_eo);
			const float64 wso = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, ws_eo);
			const float64 zse = (ch < 32) ? v_f32_ld_tnsr_b((int5){8192 + col, 0, 0, 0, 0}, ws_eo) : (float64)1.0f;
			const float64 zso = (ch < 32) ? v_f32_ld_tnsr_b((int5){8192 + col + 64, 0, 0, 0, 0}, ws_eo) : (float64)1.0f;

			const float64 bae_s = (ch == 0) ? v_f32_ld_tnsr_b((int5){12288, 0, 0, 0, 0}, ws_eo) : (float64)1.0f;
			const float64 bao_s = (ch == 0) ? v_f32_ld_tnsr_b((int5){12352, 0, 0, 0, 0}, ws_eo) : (float64)1.0f;
			const float64 alv   = (ch == 0) ? v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, A_log_eo) : fz;
			const float64 dtv   = (ch == 0) ? v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias_eo) : fz;

			for (int t = 0; t < T; ++t) {
				const int row = b * T + t;
				const int dslot = *(int __global *)gen_addr((int5){row, 0, 0, 0, 0}, dst_slots);
				const float xs = *(float __global *)gen_addr((int5){row, 0, 0, 0, 0}, xsc);
				const float64 xsv = (float64)xs;

				float128 cur = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, raw));
				cur.v1 = (cur.v1 * xsv) * wse;
				cur.v2 = (cur.v2 * xsv) * wso;
				const bfloat128 cur_b = v_convert_f32_to_bf16_all_b(cur);
				const float128 cur_q = v_convert_bf16_to_f32_all_b(cur_b);

				const float128 s0 = v_convert_bf16_to_f32_all_b(st0);
				const float128 s1 = v_convert_bf16_to_f32_all_b(st1);
				const float128 s2 = v_convert_bf16_to_f32_all_b(st2);

				float64 c1 = s0.v1 * cw0.v1;
				float64 c2 = s0.v2 * cw0.v2;
				c1 = v_f32_mac_b(s1.v1, cw1.v1, c1);
				c2 = v_f32_mac_b(s1.v2, cw1.v2, c2);
				c1 = v_f32_mac_b(s2.v1, cw2.v1, c1);
				c2 = v_f32_mac_b(s2.v2, cw2.v2, c2);
				c1 = v_f32_mac_b(cur_q.v1, cw3.v1, c1);
				c2 = v_f32_mac_b(cur_q.v2, cw3.v2, c2);

				float128 out_f;
				out_f.v1 = c1 * q4_sigmoid(c1);
				out_f.v2 = c2 * q4_sigmoid(c2);
				v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, qkv_conv, v_convert_f32_to_bf16_all_b(out_f));

				st0 = st1;
				st1 = st2;
				st2 = cur_b;

				v_bf16_st_tnsr((int5){col, 0, dslot, 0, 0}, conv_state, st0);
				v_bf16_st_tnsr((int5){col, 1, dslot, 0, 0}, conv_state, st1);
				v_bf16_st_tnsr((int5){col, 2, dslot, 0, 0}, conv_state, st2);

				if (ch < 32) {
					float128 zf = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){8192 + col, row, 0, 0, 0}, raw));
					zf.v1 = (zf.v1 * xsv) * zse;
					zf.v2 = (zf.v2 * xsv) * zso;
					v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, z_out, v_convert_f32_to_bf16_all_b(zf));
				}

				if (ch == 0) {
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
					const float64 g = -q4_exp(alv) * sp;
					const float64 decv = q4_exp(g);
					const float64 btv = q4_sigmoid(bv);
					v_f32_st_tnsr((int5){0, row, 0, 0, 0}, dec_out, decv);
					v_f32_st_tnsr((int5){0, row, 0, 0, 0}, bt_out, btv);
				}
			}
		}
	}
}
