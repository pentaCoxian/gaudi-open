#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_mtp_accept.c — On-device greedy speculative acceptance check (B <= 32, T = K+1 = 4).
 *   Computes n_acc[b] in {0..K}, p2_pos[b] = cur_pos[b] + n_acc + 1, p3_pos[b] = cur_pos[b] + n_acc + 2.
 *   Uses ONLY vector stores (zero scalar stores, zero cross-TPC hazards). Launch on 1 core (g0=1, g1=1).
 *
 *   in : in_toks    i32 [B*T]       (TPC dims [B*T]: [t0, d1, d2, d3] per seq)
 *        ver_toks   i32 [64, B*T]   (TPC dims [64, B*T]: k_argmax_p2 output [v1, v2, v3, v4] per seq)
 *        in_pos     i32 [B*T]       (TPC dims [B*T]: [cur_pos, cur_pos+1, ...])
 *   out: n_acc_out  i32 [64]        (TPC dims [64]: lane b = n_acc[b])
 *        p2_pos_out i32 [64]        (TPC dims [64]: lane b = min(cur_pos + n_acc + 1, max_seq_len - 1))
 *        p3_pos_out i32 [64]        (TPC dims [64]: lane b = min(cur_pos + n_acc + 2, max_seq_len - 1))
 *   srf[0]: B
 *   srf[1]: T (K + 1, e.g. 4)
 *   srf[2]: max_seq_len
 * Index space: [1, 1]
 */
void main(tensor in_toks, tensor ver_toks, tensor in_pos,
	  tensor n_acc_out, tensor p2_pos_out, tensor p3_pos_out,
	  int B, int T, int max_seq_len)
{
	const int64 lane = (int64)V_LANE_ID_32;
	int64 v_nacc = 0;
	int64 v_p2 = 0;
	int64 v_p3 = 0;
	const int max_p = max_seq_len - 1;

	for (int b = 0; b < B; ++b) {
		int n_acc = 0;
		int ok = 1;
		for (int t = 0; t < T - 1; ++t) {
			const int draft = *(int __global *)gen_addr((int5){b * T + t + 1, 0, 0, 0, 0}, in_toks);
			const int ver   = *(int __global *)gen_addr((int5){0, b * T + t, 0, 0, 0}, ver_toks);
			if (ok && draft == ver) {
				n_acc = n_acc + 1;
			} else {
				ok = 0;
			}
		}
		const int p0 = *(int __global *)gen_addr((int5){b * T, 0, 0, 0, 0}, in_pos);
		int p2 = p0 + n_acc + 1;
		int p3 = p0 + n_acc + 2;
		if (p2 > max_p) p2 = max_p;
		if (p3 > max_p) p3 = max_p;
		v_nacc = v_i32_sel_eq_i32_b(lane, b, n_acc, v_nacc);
		v_p2   = v_i32_sel_eq_i32_b(lane, b, p2,    v_p2);
		v_p3   = v_i32_sel_eq_i32_b(lane, b, p3,    v_p3);
	}

	v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, n_acc_out,  v_nacc);
	v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, p2_pos_out, v_p2);
	v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, p3_pos_out, v_p3);
}
