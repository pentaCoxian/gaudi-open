#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_moe_prefill_comb_inj.c — Post-MME w2 FP8 dequant + weighted 9-expert gather-combine + 4-stream HC inject!
 *   in : y2_raw   bf16 [S, H]      (TPC dims [H, S], raw MME w2 output in grouped order)
 *        hsc_grp  f32  [S]         (TPC dims [S])
 *        s2_eo    f32  [E, H]      (TPC dims [H, E], pre-deinterleaved per 128 elems)
 *        tok_map  i32  [N, 9]      (TPC dims [9, N], grouped row index g for each (token n, slot k=0..8))
 *        ids      i32  [N, 9]      (TPC dims [9, N], expert id e for each (token n, slot k=0..8))
 *        wts      f32  [N, 9]      (TPC dims [9, N])
 *        Hs       bf16 [N, 4*H]    (TPC dims [4*H, N])
 *        ij       bf16 [N, 4]      (TPC dims [4, N])
 *   out: Hs_out   bf16 [N, 4*H]    (may alias Hs)
 * Index space: [H / 128, N]
 */
void main(tensor y2_raw, tensor hsc_grp, tensor s2_eo, tensor tok_map,
	  tensor ids, tensor wts, tensor Hs, tensor ij, tensor Hs_out)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(y2_raw, 0);
	const float64 fz = 0.0f;

	for (int n = start[1]; n < end[1]; ++n) {
		const float128 ij_f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, n, 0, 0, 0}, ij));
		const float64 iw_ev = v_f32_mov_dual_group_all_b(
			2.0f * q4_sigmoid(ij_f.v1 * 0.25f), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
		const float64 iw_od = v_f32_mov_dual_group_all_b(
			2.0f * q4_sigmoid(ij_f.v2 * 0.25f), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
		float64 iws[4];
		iws[0] = v_f32_shuffle_b(iw_ev, (uchar256)(0 | 0x80), 0, fz);
		iws[1] = v_f32_shuffle_b(iw_od, (uchar256)(0 | 0x80), 0, fz);
		iws[2] = v_f32_shuffle_b(iw_ev, (uchar256)(1 | 0x80), 0, fz);
		iws[3] = v_f32_shuffle_b(iw_od, (uchar256)(1 | 0x80), 0, fz);

		int gs[9], es[9];
		float wfs[9];
		for (int k = 0; k < 9; ++k) {
			const int g = *(int __global *)gen_addr((int5){k, n, 0, 0, 0}, tok_map);
			const int e = *(int __global *)gen_addr((int5){k, n, 0, 0, 0}, ids);
			const float w = *(float __global *)gen_addr((int5){k, n, 0, 0, 0}, wts);
			const float hsc = *(float __global *)gen_addr((int5){g, 0, 0, 0, 0}, hsc_grp);
			gs[k] = g;
			es[k] = e;
			wfs[k] = w * hsc;
		}

		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			float64 acc_ev = 0.0f, acc_od = 0.0f;
			for (int k = 0; k < 9; ++k) {
				const int g = gs[k];
				const int e = es[k];
				const float64 wf = (float64)wfs[k];
				const float128 yf = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){col, g, 0, 0, 0}, y2_raw));
				const float64 se = v_f32_ld_tnsr_b((int5){col,      e, 0, 0, 0}, s2_eo);
				const float64 so = v_f32_ld_tnsr_b((int5){col + 64, e, 0, 0, 0}, s2_eo);
				acc_ev = v_f32_mac_b(yf.v1 * se, wf, acc_ev);
				acc_od = v_f32_mac_b(yf.v2 * so, wf, acc_od);
			}
			for (int s = 0; s < 4; ++s) {
				const int5 c = {s * H + col, n, 0, 0, 0};
				float128 hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, Hs));
				hf.v1 = v_f32_mac_b(acc_ev, iws[s], hf.v1);
				hf.v2 = v_f32_mac_b(acc_od, iws[s], hf.v2);
				v_bf16_st_tnsr(c, Hs_out, v_convert_f32_to_bf16_all_b(hf));
			}
		}
	}
}
