#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_fa2_bwd_tile.c — SRAM-Tiled FlashAttention-2 Backward Kernel (24 TPCs, lookup=0, indirect_st_l=0).
 *
 * Modes:
 *   mode == 0 (Precompute D_i = sum_d(dO[q,d] * O[q,d])):
 *     t0: o_hbm  FP32 [D, S_q, n_q]
 *     t1: do_hbm FP32 [D, S_q, n_q]
 *     t2: D_vec  FP32 [1, S_q, n_q] (out)
 *     t3..t5: unused dummy
 *     srf: D, S_q, n_q, 0, 0, 0, 0, 0, mode(=0)
 *     Index space: [n_q * S_q, 1]
 *
 *   mode == 1 (Update running LSE stats m_vec / l_vec over S_tile [B_kv, M_tot] for multi-tile FA2 bwd):
 *     t0: s_tile FP32 [B_kv, M_tot] (from 4-DCORE MME Q @ K^T)
 *     t1: m_vec  FP32 [1, M_tot]    (inout running max)
 *     t2: l_vec  FP32 [1, M_tot]    (inout running exp sum)
 *     t3: lse_out FP32 [1, M_tot]   (out: when is_last != 0, stores m_new + log(l_new))
 *     t4..t5: unused dummy
 *     srf: B_kv, B_q, q_tile_off, kv_tile_off, kv_len, causal, is_first, scale_bits, mode(=1), is_last
 *     Index space: [M_tot, 1]
 *
 *   mode == 2 (Fused Backward Tile: compute P_bf16 & dS_bf16 in 48 MiB SRAM!):
 *     t0: s_tile   FP32 [B_kv, M_tot]  (in,  from MME Q @ K^T)
 *     t1: dp_tile  FP32 [B_kv, M_tot]  (in,  from MME dO @ V^T)
 *     t2: D_vec    FP32 [1, S_q, n_q]  (in,  D_i = <dO_i, O_i>)
 *     t3: lse_vec  FP32 [1, M_tot]     (in,  LSE_i = m_i + log(l_i))
 *     t4: p_tile   BF16 [B_kv, M_tot]  (out, P_bf16 for MME P^T @ dO)
 *     t5: ds_tile  BF16 [B_kv, M_tot]  (out, dS_bf16 = bf16(P * (dP - D_i) * scale) for MME dS@K & dS^T@Q)
 *     srf: B_kv, B_q, q_tile_off, kv_tile_off, kv_len, causal, S_q, scale_bits, mode(=2), gqa
 *     Index space: [M_tot, 1] where M_tot = n_q * B_q (row layout: (h_kv * gqa + g) * B_q + qb)
 */
void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5,
	  int p0, int p1, int p2, int p3, int p4, int p5, int p6, int scale_bits, int mode, int p9)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int64 lane = (int64)V_LANE_ID_32;
	const float64 fzero   = (float64)0.0f;
	const float64 neg_inf = (float64)(-1e30f);
	const bfloat128 bzero = (bfloat128)0;

	if (mode == 0) {
		const int D   = p0;
		const int S_q = p1;
		const int n64 = (D + 63) >> 6;
		for (int r = start[0]; r < end[0]; ++r) {
			const int h = go_idiv(r, S_q);
			const int q = r - h * S_q;
			float64 acc = fzero;
			for (int c64 = 0; c64 < n64; ++c64) {
				const int col = c64 << 6;
				const float64 ov  = v_f32_sel_less_i32_b(lane + (int64)col, D,
					v_f32_ld_tnsr_b((int5){col, q, h, 0, 0}, t0), fzero);
				const float64 dov = v_f32_sel_less_i32_b(lane + (int64)col, D,
					v_f32_ld_tnsr_b((int5){col, q, h, 0, 0}, t1), fzero);
				acc = v_f32_mac_b(ov, dov, acc);
			}
			const float64 d_val = go_reduce_add(acc);
			v_f32_st_tnsr((int5){0, q, h, 0, 0}, t2, d_val);
		}
		return;
	}

	const int B_kv        = p0;
	const int B_q         = p1;
	const int q_tile_off  = p2;
	const int kv_tile_off = p3;
	const int kv_len      = p4;
	const int causal      = p5;
	const float scale     = go_u32_as_f32((unsigned int)scale_bits);
	const float64 vscale  = (float64)scale;
	const int n128        = B_kv >> 7;

	if (mode == 1) {
		const int is_first = p6;
		const int is_last  = p9;
		for (int r = start[0]; r < end[0]; ++r) {
			const int qb    = go_imod(r, B_q);
			const int q_pos = q_tile_off + qb;
			int k_lim = kv_len - kv_tile_off;
			if (causal) {
				const int c_lim = q_pos - kv_tile_off + 1;
				if (c_lim < k_lim) k_lim = c_lim;
			}
			if (k_lim > B_kv) k_lim = B_kv;

			const float m_old_s = is_first ? -1e30f : *(const float __global *)gen_addr((int5){0, r, 0, 0, 0}, t1);
			const float l_old_s = is_first ? 0.0f   : *(const float __global *)gen_addr((int5){0, r, 0, 0, 0}, t2);
			const float64 vmold = (float64)m_old_s;
			const float64 vlold = (float64)l_old_s;

			if (k_lim <= 0) {
				v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t1, vmold);
				v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t2, vlold);
				if (is_last) {
					const float64 lse = vmold + go_log(v_f32_max_b(vlold, (float64)1e-30f));
					v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t3, lse);
				}
				continue;
			}

			float64 vmax = neg_inf;
			const int64 vlim = (int64)k_lim;
			for (int c128 = 0; c128 < n128; ++c128) {
				const int col = c128 << 7;
				const float64 s0 = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, t0) * vscale;
				const float64 s1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, t0) * vscale;
				const float64 m0 = v_f32_sel_less_i32_b(lane + (int64)col,        vlim, s0, neg_inf);
				const float64 m1 = v_f32_sel_less_i32_b(lane + (int64)(col + 64), vlim, s1, neg_inf);
				vmax = v_f32_max_b(vmax, v_f32_max_b(m0, m1));
			}
			const float64 rmax_v = go_reduce_max(vmax);
			const float64 vmnew  = v_f32_max_b(vmold, rmax_v);
			const float64 valpha = is_first ? fzero : v_f32_sel_grt_f32_b(vlold, fzero, go_exp(vmold - vmnew), fzero);

			float64 lsum = fzero;
			for (int c128 = 0; c128 < n128; ++c128) {
				const int col = c128 << 7;
				const float64 s0 = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, t0) * vscale;
				const float64 s1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, t0) * vscale;
				const float64 e0 = v_f32_sel_less_i32_b(lane + (int64)col,        vlim, go_exp(s0 - vmnew), fzero);
				const float64 e1 = v_f32_sel_less_i32_b(lane + (int64)(col + 64), vlim, go_exp(s1 - vmnew), fzero);
				lsum = lsum + e0 + e1;
			}
			const float64 ltile_v = go_reduce_add(lsum);
			const float64 vlnew   = v_f32_mac_b(valpha, vlold, ltile_v);
			v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t1, vmnew);
			v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t2, vlnew);
			if (is_last) {
				const float64 lse = vmnew + go_log(v_f32_max_b(vlnew, (float64)1e-30f));
				v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t3, lse);
			}
		}
		return;
	}

	/* mode == 2: Fused Backward Tile -> P_bf16 & dS_bf16 in SRAM */
	const int S_q = p6;
	(void)p9;
	for (int r = start[0]; r < end[0]; ++r) {
		const int h_q   = go_idiv(r, B_q);
		const int qb    = r - h_q * B_q;
		const int q_tok = q_tile_off + qb;
		int k_lim = kv_len - kv_tile_off;
		if (causal) {
			const int c_lim = q_tok - kv_tile_off + 1;
			if (c_lim < k_lim) k_lim = c_lim;
		}
		if (k_lim > B_kv) k_lim = B_kv;

		if (q_tok >= S_q || k_lim <= 0) {
			for (int c128 = 0; c128 < n128; ++c128) {
				const int col = c128 << 7;
				v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, t4, bzero);
				v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, t5, bzero);
			}
			continue;
		}

		const float D_s   = *(const float __global *)gen_addr((int5){0, q_tok, h_q, 0, 0}, t2);
		const float lse_s = *(const float __global *)gen_addr((int5){0, r, 0, 0, 0}, t3);
		const float64 vD   = (float64)D_s;
		const float64 vlse = (float64)lse_s;
		const int64 vlim   = (int64)k_lim;

		for (int c128 = 0; c128 < n128; ++c128) {
			const int col = c128 << 7;
			const float64 s0  = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, t0) * vscale;
			const float64 s1  = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, t0) * vscale;
			const float64 dp0 = v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, t1);
			const float64 dp1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, t1);

			const float64 p0  = v_f32_sel_less_i32_b(lane + (int64)col,        vlim, go_exp(s0 - vlse), fzero);
			const float64 p1  = v_f32_sel_less_i32_b(lane + (int64)(col + 64), vlim, go_exp(s1 - vlse), fzero);
			const float64 ds0 = p0 * (dp0 - vD) * vscale;
			const float64 ds1 = p1 * (dp1 - vD) * vscale;

			v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, t4, v_convert_f32_to_bf16_all_b(go_lin128_to_eo(p0,  p1)));
			v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b(go_lin128_to_eo(ds0, ds1)));
		}
	}
}
