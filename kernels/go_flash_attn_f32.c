#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_flash_attn_f32.c — Fused 24-TPC Online-Softmax FlashAttention (O(1) scratch memory, ZERO V transpose!).
 *
 * Supports TWO unified modes:
 *   mode == 0 (Contiguous — llama.cpp / ggml GGML_OP_FLASH_ATTN_EXT):
 *     Q   : f32          [D, T_q, n_q, B]
 *     K   : f32/bf16/f16 [D, kv_len, n_kv, B]
 *     V   : f32/bf16/f16 [D, kv_len, n_kv, B]
 *     Msk : f32/f16      [kv_len, T_q, m2, m3]  (when mask_mode != 0)
 *     Aux : unused (pass Q)
 *     Out : f32          [D, T_q, n_q, B]       (arbitrary strides via dst descriptor!)
 *     Index space: [T_q * n_q * B, 1]
 *
 *   mode == 1 (Paged Causal — vLLM PagedAttention + Prefix Caching + persistent .gplan decode!):
 *     Q   : f32  [D, n_q, T_total, 1]           (token-major directly from RoPE!)
 *     K   : bf16 [D, block_size, n_kv, num_blocks]
 *     V   : bf16 [D, block_size, n_kv, num_blocks]
 *     Msk : i32  [T_total, 2, 1, 1]             (row 0 = q_pos[t], row 1 = req_slot[t])
 *     Aux : i32  [max_blocks, max_num_seqs, 1, 1] (block_tables)
 *     Out : f32  [D, n_q, T_total, 1]           (token-major directly into attn_out!)
 *     Index space: [n_q * T_total, 1]
 *
 * SRF layout:
 *   srf[0] : D (head_dim <= 256)
 *   srf[1] : T_q (mode 0) or T_total (mode 1)
 *   srf[2] : kv_len (mode 0) or block_size (mode 1, power of 2)
 *   srf[3] : n_q
 *   srf[4] : n_kv
 *   srf[5] : B (mode 0) or block_shift = log2(block_size) (mode 1)
 *   srf[6] : mode (0=contiguous, 1=paged causal)
 *   srf[7] : kv_dt (0=F32, 1=BF16, 2=F16, 3=Q8_0, 4=FP8_143)
 *   srf[8] : mask_mode (0=none, 1=F32 mask, 2=F16 mask)
 *   srf[9] : m2 (mask dim2)
 *   srf[10]: m3 (mask dim3)
 *   srf[11]: scale_bits (float)
 *   srf[12]: max_bias_bits (float, ALiBi)
 *   srf[13]: n_head_log2 (ALiBi)
 *   srf[14]: m0_bits (ALiBi)
 *   srf[15]: m1_bits (ALiBi)
 *   srf[16]: softcap_bits (float, 0 = disabled)
 *   srf[17]: k_scale_bits (float, for kv_dt==4; 0 -> 1.0f)
 *   srf[18]: v_scale_bits (float, for kv_dt==4; 0 -> 1.0f)
 */
static inline float128 fa_ld_kv128(tensor t, int kv_dt, int d0, int c1, int c2, int c3, int D)
{
	float128 r;
	if (kv_dt == 1) {
		r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d0, c1, c2, c3, 0}, t));
	} else if (kv_dt == 2) {
		r = v_convert_f16_to_f32_all_b(v_f16_ld_tnsr_b((int5){d0, c1, c2, c3, 0}, t));
	} else if (kv_dt == 4) {
		/* FP8_143 (E4M3FN) KV cache: 256-byte load -> unpack 128 linear floats [d0..d0+127] */
		const float64 fz = (float64)0.0f;
		const uint64 ln  = V_LANE_ID_32;
		const uint64 shu = ((ln >> 2) & 7u) | 0x80u;
		const uchar256 sh_div4 = *(uchar256 *)&shu;
		const int base256 = d0 & ~255;
		const uchar256 wb = v_u8_ld_tnsr_b((int5){base256, c1, c2, c3, 0}, t);
		const uint64   wu = *(uint64 *)&wb;
		const float64  f0 = go_fp8_143_to_f32_v(wu & 0xFFu);
		const float64  f1 = go_fp8_143_to_f32_v((wu >> 8) & 0xFFu);
		const float64  f2 = go_fp8_143_to_f32_v((wu >> 16) & 0xFFu);
		const float64  f3 = go_fp8_143_to_f32_v((wu >> 24) & 0xFFu);
		if ((d0 & 128) == 0) {
			r.v1 = go_unpack_s4_lane64(
				v_f32_mov_dual_group_all_b(f0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f2, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f3, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				sh_div4, ln);
			r.v2 = go_unpack_s4_lane64(
				v_f32_mov_dual_group_all_b(f0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f1, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f2, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f3, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				sh_div4, ln);
		} else {
			r.v1 = go_unpack_s4_lane64(
				v_f32_mov_dual_group_all_b(f0, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f1, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f2, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f3, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
				sh_div4, ln);
			r.v2 = go_unpack_s4_lane64(
				v_f32_mov_dual_group_all_b(f0, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f1, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f2, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f3, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
				sh_div4, ln);
		}
	} else if (kv_dt == 3) {
		/* Q8_0 KV cache (34 bytes per 32 elements, linear output) */
		const int64 lane = (int64)V_LANE_ID_32;
		float64 v0 = 0.0f, v1 = 0.0f;
		for (int sub = 0; sub < 4; ++sub) {
			const int bidx = (d0 >> 5) + sub;
			if ((bidx << 5) >= D) break;
			const int boff = bidx * 34;
			const unsigned int lo = go_ld_u8(gen_addr((int5){boff,     c1, c2, c3, 0}, t));
			const unsigned int hi = go_ld_u8(gen_addr((int5){boff + 1, c1, c2, c3, 0}, t));
			const float sc = go_fp16_to_f32_s(lo | (hi << 8));
			for (int j = 0; j < 32; ++j) {
				const unsigned int qb = go_ld_u8(gen_addr((int5){boff + 2 + j, c1, c2, c3, 0}, t));
				const int qs = (qb >= 128u) ? ((int)qb - 256) : (int)qb;
				const float64 fv = (float64)((float)qs * sc);
				if (sub < 2)
					v0 = v_f32_sel_eq_i32_b(lane, (sub << 5) + j, fv, v0);
				else
					v1 = v_f32_sel_eq_i32_b(lane, ((sub - 2) << 5) + j, fv, v1);
			}
		}
		r.v1 = v0;
		r.v2 = v1;
	} else {
		const float64 v0 = v_f32_ld_tnsr_b((int5){d0, c1, c2, c3, 0}, t);
		const float64 v1 = (d0 + 64 < D)
			? v_f32_ld_tnsr_b((int5){d0 + 64, c1, c2, c3, 0}, t)
			: (float64)0.0f;
		r.v1 = v0;
		r.v2 = v1;
	}
	return r;
}

static inline float fa_ld_mask_s(tensor msk, int mask_mode, int k, int q, int j2, int j3)
{
	if (mask_mode == 1)
		return *(float __global *)gen_addr((int5){k, q, j2, j3, 0}, msk);
	return go_fp16_to_f32_s(go_ld_u16(gen_addr((int5){k, q, j2, j3, 0}, msk)));
}

void main(tensor Q, tensor K, tensor V, tensor Msk, tensor Aux, tensor Out,
	  int D, int T_q, int kv_or_bs, int n_q, int n_kv, int B_or_bshift,
	  int mode, int kv_dt, int mask_mode, int m2, int m3,
	  int scale_bits, int max_bias_bits, int n_head_log2,
	  int m0_bits, int m1_bits, int softcap_bits,
	  int k_scale_bits, int v_scale_bits)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float scale = go_u32_as_f32((unsigned int)scale_bits);
	const float k_sc  = (kv_dt == 4 && k_scale_bits != 0) ? go_u32_as_f32((unsigned int)k_scale_bits) : 1.0f;
	const float v_sc  = (kv_dt == 4 && v_scale_bits != 0) ? go_u32_as_f32((unsigned int)v_scale_bits) : 1.0f;
	const float max_bias = go_u32_as_f32((unsigned int)max_bias_bits);
	const float m0 = go_u32_as_f32((unsigned int)m0_bits);
	const float m1 = go_u32_as_f32((unsigned int)m1_bits);
	const float softcap = go_u32_as_f32((unsigned int)softcap_bits);
	const float inv_softcap = (softcap > 0.0f) ? go_rcp_s(softcap) : 0.0f;
	const float64 vscale = (float64)(scale * k_sc);
	const float64 vvsc   = (float64)v_sc;
	const int r_gqa = go_idiv(n_q, n_kv);
	const int64 lane = (int64)V_LANE_ID_32;
	const int has_hi = (D > 128);
	const int use_eo = (kv_dt == 1 || kv_dt == 2); /* BF16/F16 loads are in even/odd layout: keep Q & O in EO for ZERO inner shuffle! */
	const float64 NEG_INF_V = (float64)(-3.0e38f);

	for (int work = start[0]; work < end[0]; ++work) {
		int q_idx, qh, b_idx;
		int kvh;
		float64 q0_v1, q0_v2, q1_v1 = 0.0f, q1_v2 = 0.0f;

		if (mode == 0) {
			/* Contiguous mode: work = (b * n_q + qh) * T_q + q_idx */
			const int nq_tq = n_q * T_q;
			b_idx = go_idiv(work, nq_tq);
			const int rem = work - b_idx * nq_tq;
			qh = go_idiv(rem, T_q);
			q_idx = rem - qh * T_q;
			kvh = go_idiv(qh, r_gqa);

			const float64 ql0 = v_f32_sel_less_i32_b(lane, D,
				v_f32_ld_tnsr_b((int5){0, q_idx, qh, b_idx, 0}, Q), (float64)0.0f);
			const float64 ql1 = (D > 64)
				? v_f32_sel_less_i32_b(lane + 64, D,
					v_f32_ld_tnsr_b((int5){64, q_idx, qh, b_idx, 0}, Q), (float64)0.0f)
				: (float64)0.0f;
			if (use_eo) {
				const float128 qeo0 = go_lin128_to_eo(ql0, ql1);
				q0_v1 = qeo0.v1; q0_v2 = qeo0.v2;
			} else {
				q0_v1 = ql0; q0_v2 = ql1;
			}
			if (has_hi) {
				const float64 ql2 = v_f32_sel_less_i32_b(lane + 128, D,
					v_f32_ld_tnsr_b((int5){128, q_idx, qh, b_idx, 0}, Q), (float64)0.0f);
				const float64 ql3 = (D > 192)
					? v_f32_sel_less_i32_b(lane + 192, D,
						v_f32_ld_tnsr_b((int5){192, q_idx, qh, b_idx, 0}, Q), (float64)0.0f)
					: (float64)0.0f;
				if (use_eo) {
					const float128 qeo1 = go_lin128_to_eo(ql2, ql3);
					q1_v1 = qeo1.v1; q1_v2 = qeo1.v2;
				} else {
					q1_v1 = ql2; q1_v2 = ql3;
				}
			}

			/* ALiBi slope for head qh */
			float slope = 1.0f;
			if (max_bias > 0.0f) {
				if (qh < n_head_log2)
					slope = go_exp_s(go_log_s(m0) * (float)(qh + 1));
				else
					slope = go_exp_s(go_log_s(m1) * (float)(2 * (qh - n_head_log2) + 1));
			}
			const int j2 = (m2 <= 1) ? 0 : go_imod(qh, m2);
			const int j3 = (m3 <= 1) ? 0 : go_imod(b_idx, m3);
			const int kv_len = kv_or_bs;

			float64 m_cur = NEG_INF_V;
			float64 l_cur = 0.0f;
			float64 o0_v1 = 0.0f, o0_v2 = 0.0f;
			float64 o1_v1 = 0.0f, o1_v2 = 0.0f;

			for (int k = 0; k < kv_len; ++k) {
				float mk = 0.0f;
				if (mask_mode != 0) {
					mk = fa_ld_mask_s(Msk, mask_mode, k, q_idx, j2, j3);
					if (mk <= -1.0e8f) continue; /* Exact masked-out skip! */
				}
				const float128 k0 = fa_ld_kv128(K, kv_dt, 0, k, kvh, b_idx, D);
				float64 prod = q0_v1 * k0.v1 + q0_v2 * k0.v2;
				if (has_hi) {
					const float128 k1 = fa_ld_kv128(K, kv_dt, 128, k, kvh, b_idx, D);
					prod = v_f32_mac_b(q1_v1, k1.v1, prod);
					prod = v_f32_mac_b(q1_v2, k1.v2, prod);
				}
				float64 s = go_reduce_add(prod) * vscale;
				if (softcap > 0.0f)
					s = (float64)softcap * go_tanh(s * (float64)inv_softcap);
				if (mask_mode != 0)
					s = s + (float64)(mk * slope);

				const float128 v0 = fa_ld_kv128(V, kv_dt, 0, k, kvh, b_idx, D);
				const float64 m_new = v_f32_max_b(m_cur, s);
				const float64 alpha = go_exp(m_cur - m_new);
				const float64 p     = go_exp(s - m_new);
				l_cur = v_f32_mac_b(l_cur, alpha, p);
				m_cur = m_new;
				o0_v1 = v_f32_mac_b(v0.v1, p, o0_v1 * alpha);
				o0_v2 = v_f32_mac_b(v0.v2, p, o0_v2 * alpha);
				if (has_hi) {
					const float128 v1 = fa_ld_kv128(V, kv_dt, 128, k, kvh, b_idx, D);
					o1_v1 = v_f32_mac_b(v1.v1, p, o1_v1 * alpha);
					o1_v2 = v_f32_mac_b(v1.v2, p, o1_v2 * alpha);
				}
			}

			const float64 safe_l = v_f32_max_b(l_cur, (float64)1e-30f);
			const float64 inv_l = v_f32_sel_grt_f32_b(l_cur, (float64)0.0f, go_rcp(safe_l), (float64)0.0f) * vvsc;
			if (use_eo) {
				float128 eo0; eo0.v1 = o0_v1 * inv_l; eo0.v2 = o0_v2 * inv_l;
				const float128 lin0 = go_eo_to_lin128(eo0);
				v_f32_st_tnsr((int5){0, q_idx, qh, b_idx, 0}, Out, lin0.v1);
				if (D > 64) v_f32_st_tnsr((int5){64, q_idx, qh, b_idx, 0}, Out, lin0.v2);
				if (has_hi) {
					float128 eo1; eo1.v1 = o1_v1 * inv_l; eo1.v2 = o1_v2 * inv_l;
					const float128 lin1 = go_eo_to_lin128(eo1);
					v_f32_st_tnsr((int5){128, q_idx, qh, b_idx, 0}, Out, lin1.v1);
					if (D > 192) v_f32_st_tnsr((int5){192, q_idx, qh, b_idx, 0}, Out, lin1.v2);
				}
			} else {
				v_f32_st_tnsr((int5){0, q_idx, qh, b_idx, 0}, Out, o0_v1 * inv_l);
				if (D > 64) v_f32_st_tnsr((int5){64, q_idx, qh, b_idx, 0}, Out, o0_v2 * inv_l);
				if (has_hi) {
					v_f32_st_tnsr((int5){128, q_idx, qh, b_idx, 0}, Out, o1_v1 * inv_l);
					if (D > 192) v_f32_st_tnsr((int5){192, q_idx, qh, b_idx, 0}, Out, o1_v2 * inv_l);
				}
			}
		} else {
			/* Mode 1: Paged Causal FlashAttention (vLLM)
			 * work = t * n_q + qh; Q/Out are token-major [D, n_q, T_total, 1] */
			const int t = go_idiv(work, n_q);
			qh = work - t * n_q;
			kvh = go_idiv(qh, r_gqa);

			const int q_pos    = *(int __global *)gen_addr((int5){t, 0, 0, 0, 0}, Msk);
			const int req_slot = *(int __global *)gen_addr((int5){t, 1, 0, 0, 0}, Msk);
			const int kv_len   = q_pos + 1;
			const int blk_sz   = kv_or_bs;
			const int blk_sh   = B_or_bshift;
			const int n_blks   = (kv_len + blk_sz - 1) >> blk_sh;

			const float64 ql0 = v_f32_sel_less_i32_b(lane, D,
				v_f32_ld_tnsr_b((int5){0, qh, t, 0, 0}, Q), (float64)0.0f);
			const float64 ql1 = (D > 64)
				? v_f32_sel_less_i32_b(lane + 64, D,
					v_f32_ld_tnsr_b((int5){64, qh, t, 0, 0}, Q), (float64)0.0f)
				: (float64)0.0f;
			const float64 ql2 = (D > 128)
				? v_f32_sel_less_i32_b(lane + 128, D,
					v_f32_ld_tnsr_b((int5){128, qh, t, 0, 0}, Q), (float64)0.0f)
				: (float64)0.0f;
			const float64 ql3 = (D > 192)
				? v_f32_sel_less_i32_b(lane + 192, D,
					v_f32_ld_tnsr_b((int5){192, qh, t, 0, 0}, Q), (float64)0.0f)
				: (float64)0.0f;

			if (kv_dt == 4) {
				/* Zero-inner-shuffle FP8_143 Paged Decode: 1x 256B load for K, 1x 256B load for V! */
				const float64 fz = (float64)0.0f;
				const uint64 ln  = V_LANE_ID_32;
				const uint64 il  = ln & 7u;
				const uint64 grp = (ln >> 3) & 1u;
				const uint64 bsh = ((il & 1u) << 2) | 0x80u;
				const uint64 s0u = bsh | 0u, s1u = bsh | 1u, s2u = bsh | 2u, s3u = bsh | 3u;
				const uchar256 sh0 = *(uchar256 *)&s0u;
				const uchar256 sh1 = *(uchar256 *)&s1u;
				const uchar256 sh2 = *(uchar256 *)&s2u;
				const uchar256 sh3 = *(uchar256 *)&s3u;
				const float64 qs0 = go_pack_s4_from4(ql0, ql1, ql2, ql3, sh0, il, grp);
				const float64 qs1 = go_pack_s4_from4(ql0, ql1, ql2, ql3, sh1, il, grp);
				const float64 qs2 = go_pack_s4_from4(ql0, ql1, ql2, ql3, sh2, il, grp);
				const float64 qs3 = go_pack_s4_from4(ql0, ql1, ql2, ql3, sh3, il, grp);

				float64 m_cur = NEG_INF_V, l_cur = fz;
				float64 os0 = fz, os1 = fz, os2 = fz, os3 = fz;
				for (int bi = 0; bi < n_blks; ++bi) {
					const int phys_blk = *(int __global *)gen_addr((int5){bi, req_slot, 0, 0, 0}, Aux);
					int rem_tok = kv_len - (bi << blk_sh);
					if (rem_tok > blk_sz) rem_tok = blk_sz;
					for (int off = 0; off < rem_tok; ++off) {
						const uchar256 kb = v_u8_ld_tnsr_b((int5){0, off, kvh, phys_blk, 0}, K);
						const uint64   ku = *(uint64 *)&kb;
						float64 prod = qs0 * go_fp8_143_to_f32_v(ku & 0xFFu);
						prod = v_f32_mac_b(qs1, go_fp8_143_to_f32_v((ku >> 8) & 0xFFu), prod);
						prod = v_f32_mac_b(qs2, go_fp8_143_to_f32_v((ku >> 16) & 0xFFu), prod);
						prod = v_f32_mac_b(qs3, go_fp8_143_to_f32_v((ku >> 24) & 0xFFu), prod);
						const float64 s = go_reduce_add(prod) * vscale;

						const uchar256 vb = v_u8_ld_tnsr_b((int5){0, off, kvh, phys_blk, 0}, V);
						const uint64   vu = *(uint64 *)&vb;
						const float64 m_new = v_f32_max_b(m_cur, s);
						const float64 alpha = go_exp(m_cur - m_new);
						const float64 p     = go_exp(s - m_new);
						l_cur = v_f32_mac_b(l_cur, alpha, p);
						m_cur = m_new;
						os0 = v_f32_mac_b(go_fp8_143_to_f32_v(vu & 0xFFu),         p, os0 * alpha);
						os1 = v_f32_mac_b(go_fp8_143_to_f32_v((vu >> 8) & 0xFFu),  p, os1 * alpha);
						os2 = v_f32_mac_b(go_fp8_143_to_f32_v((vu >> 16) & 0xFFu), p, os2 * alpha);
						os3 = v_f32_mac_b(go_fp8_143_to_f32_v((vu >> 24) & 0xFFu), p, os3 * alpha);
					}
				}
				const float64 inv_l = go_rcp(v_f32_max_b(l_cur, (float64)1e-30f)) * vvsc;
				os0 = os0 * inv_l; os1 = os1 * inv_l; os2 = os2 * inv_l; os3 = os3 * inv_l;
				const uint64 shu = ((ln >> 2) & 7u) | 0x80u;
				const uchar256 sh_div4 = *(uchar256 *)&shu;
				v_f32_st_tnsr((int5){0, qh, t, 0, 0}, Out, go_unpack_s4_lane64(
					v_f32_mov_dual_group_all_b(os0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os2, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os3, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
					sh_div4, ln));
				if (D > 64) v_f32_st_tnsr((int5){64, qh, t, 0, 0}, Out, go_unpack_s4_lane64(
					v_f32_mov_dual_group_all_b(os0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os1, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os2, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os3, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
					sh_div4, ln));
				if (D > 128) v_f32_st_tnsr((int5){128, qh, t, 0, 0}, Out, go_unpack_s4_lane64(
					v_f32_mov_dual_group_all_b(os0, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os1, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os2, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os3, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					sh_div4, ln));
				if (D > 192) v_f32_st_tnsr((int5){192, qh, t, 0, 0}, Out, go_unpack_s4_lane64(
					v_f32_mov_dual_group_all_b(os0, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os1, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os2, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(os3, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					sh_div4, ln));
				continue;
			}

			const float128 qeo0 = go_lin128_to_eo(ql0, ql1);
			q0_v1 = qeo0.v1; q0_v2 = qeo0.v2;
			if (has_hi) {
				const float128 qeo1 = go_lin128_to_eo(ql2, ql3);
				q1_v1 = qeo1.v1; q1_v2 = qeo1.v2;
			}

			float64 m_cur = NEG_INF_V;
			float64 l_cur = 0.0f;
			float64 o0_v1 = 0.0f, o0_v2 = 0.0f;
			float64 o1_v1 = 0.0f, o1_v2 = 0.0f;

			for (int bi = 0; bi < n_blks; ++bi) {
				const int phys_blk = *(int __global *)gen_addr((int5){bi, req_slot, 0, 0, 0}, Aux);
				int rem_tok = kv_len - (bi << blk_sh);
				if (rem_tok > blk_sz) rem_tok = blk_sz;

				for (int off = 0; off < rem_tok; ++off) {
					const float128 k0 = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){0, off, kvh, phys_blk, 0}, K));
					float64 prod = q0_v1 * k0.v1 + q0_v2 * k0.v2;
					if (has_hi) {
						const float128 k1 = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){128, off, kvh, phys_blk, 0}, K));
						prod = v_f32_mac_b(q1_v1, k1.v1, prod);
						prod = v_f32_mac_b(q1_v2, k1.v2, prod);
					}
					const float64 s = go_reduce_add(prod) * vscale;
					const float128 v0 = v_convert_bf16_to_f32_all_b(
						v_bf16_ld_tnsr_b((int5){0, off, kvh, phys_blk, 0}, V));

					const float64 m_new = v_f32_max_b(m_cur, s);
					const float64 alpha = go_exp(m_cur - m_new);
					const float64 p     = go_exp(s - m_new);
					l_cur = v_f32_mac_b(l_cur, alpha, p);
					m_cur = m_new;
					o0_v1 = v_f32_mac_b(v0.v1, p, o0_v1 * alpha);
					o0_v2 = v_f32_mac_b(v0.v2, p, o0_v2 * alpha);
					if (has_hi) {
						const float128 v1 = v_convert_bf16_to_f32_all_b(
							v_bf16_ld_tnsr_b((int5){128, off, kvh, phys_blk, 0}, V));
						o1_v1 = v_f32_mac_b(v1.v1, p, o1_v1 * alpha);
						o1_v2 = v_f32_mac_b(v1.v2, p, o1_v2 * alpha);
					}
				}
			}

			const float64 inv_l = go_rcp(v_f32_max_b(l_cur, (float64)1e-30f));
			float128 eo0; eo0.v1 = o0_v1 * inv_l; eo0.v2 = o0_v2 * inv_l;
			const float128 lin0 = go_eo_to_lin128(eo0);
			v_f32_st_tnsr((int5){0, qh, t, 0, 0}, Out, lin0.v1);
			if (D > 64) v_f32_st_tnsr((int5){64, qh, t, 0, 0}, Out, lin0.v2);
			if (has_hi) {
				float128 eo1; eo1.v1 = o1_v1 * inv_l; eo1.v2 = o1_v2 * inv_l;
				const float128 lin1 = go_eo_to_lin128(eo1);
				v_f32_st_tnsr((int5){128, qh, t, 0, 0}, Out, lin1.v1);
				if (D > 192) v_f32_st_tnsr((int5){192, qh, t, 0, 0}, Out, lin1.v2);
			}
		}
	}
}
