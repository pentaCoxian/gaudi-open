#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_attn_pack_kvh.c — Pack Q [T, 16, 256] + K/V cache [seqs, max_len, 2, 256] for one KV head
 *   into contiguous 48MB-SRAM matrices for 4-DCORE MME Flash Attention:
 *     Q_pack [8*T, 256] BF16 (row t*8 + g = q[b*T + t, kvh*8 + g, :])
 *     K_pack [T,   256] BF16 (row t       = k_cache[sid, t, kvh, :])
 *     V_pack [T,   256] BF16 (row t       = v_cache[sid, t, kvh, :])
 *
 *   in : q_in      bf16 [N, 16, 256]              (TPC dims [256, 16, N])
 *        k_cache   bf16 [seqs, max_len, 2, 256]   (TPC dims [256, 2, max_len, seqs])
 *        v_cache   bf16 [seqs, max_len, 2, 256]   (TPC dims [256, 2, max_len, seqs])
 *        seq_slots i32  [B]                       (TPC dims [B])
 *   out: q_pack    bf16 [8*T, 256]                (TPC dims [256, 8*T])
 *        k_pack    bf16 [T,   256]                (TPC dims [256, T])
 *        v_pack    bf16 [T,   256]                (TPC dims [256, T])
 *   srf[0]: b_idx (sequence index in batch)
 *   srf[1]: kvh   (0 or 1)
 *   srf[2]: T     (sequence length)
 * Index space: [T, 1]
 */
void main(tensor q_in, tensor k_cache, tensor v_cache, tensor seq_slots,
	  tensor q_pack, tensor k_pack, tensor v_pack,
	  int b_idx, int kvh, int T)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int sid = *(int __global *)gen_addr((int5){b_idx, 0, 0, 0, 0}, seq_slots);
	const int qh0 = kvh << 3;
	const int row_base = b_idx * T;

	for (int t = start[0]; t < end[0]; ++t) {
		const int row = row_base + t;
		const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0,   kvh, t, sid, 0}, k_cache);
		const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, kvh, t, sid, 0}, k_cache);
		v_bf16_st_tnsr((int5){0,   t, 0, 0, 0}, k_pack, k0);
		v_bf16_st_tnsr((int5){128, t, 0, 0, 0}, k_pack, k1);

		const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0,   kvh, t, sid, 0}, v_cache);
		const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, kvh, t, sid, 0}, v_cache);
		v_bf16_st_tnsr((int5){0,   t, 0, 0, 0}, v_pack, v0);
		v_bf16_st_tnsr((int5){128, t, 0, 0, 0}, v_pack, v1);

		const int qdst0 = t << 3;
		for (int g = 0; g < 8; ++g) {
			const bfloat128 q0 = v_bf16_ld_tnsr_b((int5){0,   qh0 + g, row, 0, 0}, q_in);
			const bfloat128 q1 = v_bf16_ld_tnsr_b((int5){128, qh0 + g, row, 0, 0}, q_in);
			v_bf16_st_tnsr((int5){0,   qdst0 + g, 0, 0, 0}, q_pack, q0);
			v_bf16_st_tnsr((int5){128, qdst0 + g, 0, 0, 0}, q_pack, q1);
		}
	}
}
