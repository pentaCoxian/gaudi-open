/* SPDX-License-Identifier: MIT
 * k_embed_rep4.c — Token embedding gather + 4-stream replication for Qwen4-35B-A3B.
 *   in : tok_ids  i32  [N]           (TPC dims [N])
 *        emb      bf16 [V, H]        (TPC dims [H, V], H = 2048)
 *   out: Hs       bf16 [N, 4*H]      (TPC dims [4*H, N])
 * Index space: [H / 128, N]
 */
void main(tensor tok_ids, tensor emb, tensor Hs)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(emb, 0);

	for (int n = start[1]; n < end[1]; ++n) {
		const int tid = *(int __global *)gen_addr((int5){n, 0, 0, 0, 0}, tok_ids);
		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			const bfloat128 v = v_bf16_ld_tnsr_b((int5){col, tid, 0, 0, 0}, emb);
			for (int s = 0; s < 4; ++s)
				v_bf16_st_tnsr((int5){s * H + col, n, 0, 0, 0}, Hs, v);
		}
	}
}
