/* SPDX-License-Identifier: MIT
 * k_rep4_bf16.c — Replicate pre-merged multimodal embeddings [N, H] BF16 -> 4-stream Hs [N, 4*H] BF16.
 *   in : emb_in   bf16 [N, H]         (TPC dims [H, N], H = 2048)
 *   out: Hs       bf16 [N, 4*H]       (TPC dims [4*H, N])
 * Index space: [H / 128, N]
 */
void main(tensor emb_in, tensor Hs)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(emb_in, 0);

	for (int n = start[1]; n < end[1]; ++n) {
		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			const bfloat128 v = v_bf16_ld_tnsr_b((int5){col, n, 0, 0, 0}, emb_in);
			for (int s = 0; s < 4; ++s)
				v_bf16_st_tnsr((int5){s * H + col, n, 0, 0, 0}, Hs, v);
		}
	}
}
