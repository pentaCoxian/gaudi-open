/* SPDX-License-Identifier: MIT
 * k_moe_prefill_gather.c — Gather token FP8 rows into expert-grouped contiguous order for MME Grouped MoE.
 *   in : xq       u8  [N, H]    (TPC dims [H, N], H = 2048)
 *        xsc      f32 [N]       (TPC dims [N])
 *        src_tok  i32 [S]       (TPC dims [S], source token index for each grouped row g = 0..S-1)
 *   out: xq_grp   u8  [S, H]    (TPC dims [H, S])
 *        xsc_grp  f32 [S]       (TPC dims [1, S])
 * Index space: [S]
 */
void main(tensor xq, tensor xsc, tensor src_tok, tensor xq_grp, tensor xsc_grp)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(xq, 0);
	const int nv = H >> 8; /* H / 256 */

	for (int g = start[0]; g < end[0]; ++g) {
		const int tok = *(int __global *)gen_addr((int5){g, 0, 0, 0, 0}, src_tok);
		const float sc = *(float __global *)gen_addr((int5){tok, 0, 0, 0, 0}, xsc);
		v_f32_st_tnsr((int5){0, g, 0, 0, 0}, xsc_grp, (float64)sc);
		for (int j = 0; j < nv; ++j) {
			const uchar256 v = v_u8_ld_tnsr_b((int5){j << 8, tok, 0, 0, 0}, xq);
			v_u8_st_tnsr((int5){j << 8, g, 0, 0, 0}, xq_grp, v);
		}
	}
}
