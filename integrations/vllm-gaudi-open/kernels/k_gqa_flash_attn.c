#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gqa_flash_attn.c — Causal online-softmax GQA Flash Attention (16Q/2KV, D=256) + fused sigmoid(gate).
 *   Works for BOTH Decode (T=1) and Prefill (T=1..4096) with zero intermediate score matrices!
 *
 *   in : q_in      bf16 [N, 16, 256]          (TPC dims [256, 16, N])
 *        gate_in   bf16 [N, 16, 256]          (TPC dims [256, 16, N])
 *        k_cache   bf16 [seqs, max_len, 2, 256] (TPC dims [256, 2, max_len, seqs])
 *        v_cache   bf16 [seqs, max_len, 2, 256] (TPC dims [256, 2, max_len, seqs])
 *        positions i32  [N]                   (TPC dims [N], attend to 0..positions[n])
 *        seq_ids   i32  [N]                   (TPC dims [N])
 *   out: ao_out    bf16 [N, 16, 256]          (TPC dims [256, 16, N], contiguous [N, 4096])
 * Index space: [16, N]
 */
void main(tensor q_in, tensor gate_in, tensor k_cache, tensor v_cache,
	  tensor positions, tensor seq_ids, tensor ao_out)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float64 fz = 0.0f;
	const float128 z128 = {fz, fz};
	const float64 scale = 0.0625f; /* 1 / sqrt(256) */

	/* 1D flattened [16 * N] -> perfect 24-TPC load balance for ALL batch sizes B=1..32! */
	for (int work = start[0]; work < end[0]; ++work) {
		const int n  = work >> 4;
		const int qh = work & 15;
		const int pos = *(int __global *)gen_addr((int5){n, 0, 0, 0, 0}, positions);
		const int sid = *(int __global *)gen_addr((int5){n, 0, 0, 0, 0}, seq_ids);
		{
			const int kvh = qh >> 3; /* 16 Q / 2 KV = 8 */
			const bfloat128 q0 = v_bf16_ld_tnsr_b((int5){0,   qh, n, 0, 0}, q_in);
			const bfloat128 q1 = v_bf16_ld_tnsr_b((int5){128, qh, n, 0, 0}, q_in);

			float64 m_cur = 0.0f;
			float64 l_cur = 0.0f;
			float64 o0_v1 = 0.0f, o0_v2 = 0.0f;
			float64 o1_v1 = 0.0f, o1_v2 = 0.0f;

			for (int j = 0; j <= pos; ++j) {
				const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0,   kvh, j, sid, 0}, k_cache);
				const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, kvh, j, sid, 0}, k_cache);
				float128 dot = v_bf16_mac_acc32_b(q0, k0, z128);
				dot = v_bf16_mac_acc32_b(q1, k1, dot);
				const float64 s = q4_reduce_add(dot.v1 + dot.v2) * scale;

				const float128 v0 = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){0,   kvh, j, sid, 0}, v_cache));
				const float128 v1 = v_convert_bf16_to_f32_all_b(
					v_bf16_ld_tnsr_b((int5){128, kvh, j, sid, 0}, v_cache));

				if (j == 0) {
					m_cur = s;
					l_cur = 1.0f;
					o0_v1 = v0.v1; o0_v2 = v0.v2;
					o1_v1 = v1.v1; o1_v2 = v1.v2;
				} else {
					const float64 m_new = v_f32_max_b(m_cur, s);
					const float64 alpha = v_exp_cephes_f32(m_cur - m_new);
					const float64 p = v_exp_cephes_f32(s - m_new);
					l_cur = v_f32_mac_b(l_cur, alpha, p);
					m_cur = m_new;
					o0_v1 = v_f32_mac_b(v0.v1, p, o0_v1 * alpha);
					o0_v2 = v_f32_mac_b(v0.v2, p, o0_v2 * alpha);
					o1_v1 = v_f32_mac_b(v1.v1, p, o1_v1 * alpha);
					o1_v2 = v_f32_mac_b(v1.v2, p, o1_v2 * alpha);
				}
			}

			const float64 inv_l = q4_rcp(l_cur);
			const float128 g0 = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){0,   qh, n, 0, 0}, gate_in));
			const float128 g1 = v_convert_bf16_to_f32_all_b(
				v_bf16_ld_tnsr_b((int5){128, qh, n, 0, 0}, gate_in));

			float128 r0, r1;
			r0.v1 = (o0_v1 * inv_l) * q4_sigmoid(g0.v1);
			r0.v2 = (o0_v2 * inv_l) * q4_sigmoid(g0.v2);
			r1.v1 = (o1_v1 * inv_l) * q4_sigmoid(g1.v1);
			r1.v2 = (o1_v2 * inv_l) * q4_sigmoid(g1.v2);

			v_bf16_st_tnsr((int5){0,   qh, n, 0, 0}, ao_out, v_convert_f32_to_bf16_all_b(r0));
			v_bf16_st_tnsr((int5){128, qh, n, 0, 0}, ao_out, v_convert_f32_to_bf16_all_b(r1));
		}
	}
}
