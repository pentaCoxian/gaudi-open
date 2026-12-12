#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_wy_upd_norm.c — Dual-mode WY-GDN State Update & Batched Output Norm kernel:
 *   mode == 0 (inside serial chunk loop, SRAM-only, zero HBM traffic unless save_to_hbm==1):
 *     Updates SRAM state S = exp(G_end)*S + dS across [64] = (32 heads x 2 halves).
 *   mode == 1 (post-loop batched across ALL nc chunks in 1 launch!):
 *     Computes core_out = rms_norm(QS_all + AV_all, norm_w) * sigmoid(z) across [nc * 64] items!
 *
 *   inout: s_state   bf16 [32, 128, 128]        (TPC dims [128, 128, 32])
 *   in   : s_dS      bf16 [32, 128, 128]        (TPC dims [128, 128, 32])
 *          s_QS      bf16 [nc, 32, 64, 128]     (TPC dims [128, 64, 32, nc])
 *          s_AV      bf16 [nc, 32, 64, 128]     (TPC dims [128, 64, 32, nc])
 *          z_in      bf16 [N, 4096]             (TPC dims [4096, N])
 *          norm_w    bf16 [128]                 (TPC dims [128], raw weight)
 *          g_end     f32  [NC_cur, 32]          (TPC dims [32, NC_cur])
 *          seq_slots i32  [B]                   (TPC dims [B])
 *   out  : s_state_o bf16 [32, 128, 128]        (aliases s_state)
 *          ssm_state bf16 [slots, 32, 128, 128] (TPC dims [128, 128, 32, slots])
 *          core_out  bf16 [N, 4096]             (TPC dims [4096, N])
 *   srf[0]: chunk_local_c (mode 0) or unused (mode 1)
 *   srf[1]: t0            (row_base for mode 1)
 *   srf[2]: b_idx
 *   srf[3]: save_to_hbm   (1 on final chunk of sequence in mode 0)
 *   srf[4]: mode          (0 = state update only, 1 = batched output norm only)
 */
void main(tensor s_state, tensor s_dS, tensor s_QS, tensor s_AV,
	  tensor z_in, tensor norm_w, tensor g_end, tensor seq_slots,
	  tensor s_state_o, tensor ssm_state, tensor core_out,
	  int c_loc, int t0, int b_idx, int save_to_hbm, int mode)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();

	if (mode == 0) {
		const int slot = save_to_hbm
			? *(int __global *)gen_addr((int5){b_idx, 0, 0, 0, 0}, seq_slots)
			: 0;
		/* 1D flattened [64] = (h=0..31, half=0..1) -> SRAM-only state update! */
		for (int work = start[0]; work < end[0]; ++work) {
			const int h = work >> 1;
			const int hf = work & 1;
			const float ge = *(float __global *)gen_addr((int5){h, c_loc, 0, 0, 0}, g_end);
			const float64 gev = (float64)ge;
			const int r0 = hf << 6;
			for (int r = r0; r < r0 + 64; ++r) {
				const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, s_state));
				const float128 df = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, s_dS));
				float128 nf;
				nf.v1 = v_f32_mac_b(sf.v1, gev, df.v1);
				nf.v2 = v_f32_mac_b(sf.v2, gev, df.v2);
				const bfloat128 nb = v_convert_f32_to_bf16_all_b(nf);
				v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_state_o, nb);
				if (save_to_hbm)
					v_bf16_st_tnsr((int5){0, r, h, slot, 0}, ssm_state, nb);
			}
		}
	} else {
		const float64 inv128 = 1.0f / 128.0f;
		const float64 eps = 1e-6f;
		const float128 nwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w));
		/* 1D flattened [nc * 64] = (c=0..nc-1, h=0..31, half=0..1) -> 512 items across 24 TPCs! */
		for (int work = start[0]; work < end[0]; ++work) {
			const int c  = work >> 6;
			const int h  = (work >> 1) & 31;
			const int hf = work & 1;
			const int col = h << 7;
			const int i0 = hf << 5;
			const int base_row = t0 + (c << 6);
			for (int i = i0; i < i0 + 32; ++i) {
				const int row = base_row + i;
				const float128 qs = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, i, h, c, 0}, s_QS));
				const float128 av = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, i, h, c, 0}, s_AV));
				const float64 oe = qs.v1 + av.v1;
				const float64 oo = qs.v2 + av.v2;
				const float64 ss = q4_reduce_add(v_f32_mac_b(oe, oe, oo * oo));
				const float64 inv_rms = q4_rsqrt(v_f32_mac_b(ss, inv128, eps));
				const float128 zf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, z_in));
				float128 op;
				op.v1 = ((oe * inv_rms) * nwf.v1) * q4_sigmoid(zf.v1);
				op.v2 = ((oo * inv_rms) * nwf.v2) * q4_sigmoid(zf.v2);
				v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, core_out, v_convert_f32_to_bf16_all_b(op));
			}
		}
	}
}
