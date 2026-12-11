#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_fa2_pack_qkv.c — Pack Q (FP32->BF16) or K/V (BF16 contiguous/paged -> BF16) tiles into 48 MiB SRAM
 * for MME-Tiled Prefill FlashAttention-2.
 *
 * mode == 0 (Pack Q tile):
 *   t0: q_hbm  FP32 [D, n_q, q_len] (q_head_major=0) or [D, q_len, n_q] (q_head_major=1)
 *   t1: q_sram BF16 [D, gqa * B_q, n_kv]
 *   t2..t4: unused dummy
 *   grid: [n_q * B_q, 1]
 *   srf: D, B_q, gqa, q_tile_off, q_len, mode(=0), q_head_major, 0, 0
 *
 * mode == 1 (Pack K & V tile):
 *   t0: k_src  BF16 [D, kv_len, n_kv] (is_paged=0) or [D, block_size, n_kv, num_blocks] (is_paged=1)
 *   t1: v_src  BF16 same layout
 *   t2: block_table INT32 [max_blocks_per_seq, max_num_seqs] (used if is_paged=1)
 *   t3: k_sram BF16 [D, B_kv, n_kv]
 *   t4: v_sram BF16 [D, B_kv, n_kv]
 *   grid: [n_kv * B_kv, 1]
 *   srf: D, B_kv, kv_tile_off, kv_len, is_paged, mode(=1), block_size, block_shift, req_idx
 */
void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
	  int D, int tile_n, int p2, int p3, int p4, int mode,
	  int block_size, int block_shift, int req_idx)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n128   = (D + 127) >> 7;
	const bfloat128 bzero = (bfloat128)0;

	if (mode == 0) {
		const int B_q          = tile_n;
		const int gqa          = p2;
		const int q_tile_off   = p3;
		const int q_len        = p4;
		const int q_head_major = block_size;
		const int gqa_bq       = gqa * B_q;

		for (int r = start[0]; r < end[0]; ++r) {
			const int h_kv   = go_idiv(r, gqa_bq);
			const int rem    = r - h_kv * gqa_bq;
			const int g      = go_idiv(rem, B_q);
			const int qb     = rem - g * B_q;
			const int h_q    = h_kv * gqa + g;
			const int q_tok  = q_tile_off + qb;
			const int d1     = q_head_major ? q_tok : h_q;
			const int d2     = q_head_major ? h_q   : q_tok;

			for (int c128 = 0; c128 < n128; ++c128) {
				const int col = c128 << 7;
				if (q_tok < q_len) {
					const float64 v0 = v_f32_ld_tnsr_b((int5){col,      d1, d2, 0, 0}, t0);
					const float64 v1 = v_f32_ld_tnsr_b((int5){col + 64, d1, d2, 0, 0}, t0);
					const float128 eo = go_lin128_to_eo(v0, v1);
					v_bf16_st_tnsr((int5){col, rem, h_kv, 0, 0}, t1, v_convert_f32_to_bf16_all_b(eo));
				} else {
					v_bf16_st_tnsr((int5){col, rem, h_kv, 0, 0}, t1, bzero);
				}
			}
		}
		return;
	}

	/* mode == 1: Pack K & V BF16 tile -> SRAM */
	const int B_kv        = tile_n;
	const int kv_tile_off = p2;
	const int kv_len      = p3;
	const int is_paged    = p4;
	const int blk_mask    = block_size - 1;

	for (int r = start[0]; r < end[0]; ++r) {
		const int h_kv  = go_idiv(r, B_kv);
		const int kb    = r - h_kv * B_kv;
		const int k_pos = kv_tile_off + kb;

		if (k_pos >= kv_len) {
			for (int c128 = 0; c128 < n128; ++c128) {
				const int col = c128 << 7;
				v_bf16_st_tnsr((int5){col, kb, h_kv, 0, 0}, t3, bzero);
				v_bf16_st_tnsr((int5){col, kb, h_kv, 0, 0}, t4, bzero);
			}
		} else if (is_paged) {
			const int log_blk = k_pos >> block_shift;
			const int blk_off = k_pos & blk_mask;
			const int __global *bt_p = (const int __global *)gen_addr((int5){log_blk, req_idx, 0, 0, 0}, t2);
			const int phys_blk = *bt_p;
			for (int c128 = 0; c128 < n128; ++c128) {
				const int col = c128 << 7;
				const bfloat128 kv = v_bf16_ld_tnsr_b((int5){col, blk_off, h_kv, phys_blk, 0}, t0);
				const bfloat128 vv = v_bf16_ld_tnsr_b((int5){col, blk_off, h_kv, phys_blk, 0}, t1);
				v_bf16_st_tnsr((int5){col, kb, h_kv, 0, 0}, t3, kv);
				v_bf16_st_tnsr((int5){col, kb, h_kv, 0, 0}, t4, vv);
			}
		} else {
			for (int c128 = 0; c128 < n128; ++c128) {
				const int col = c128 << 7;
				const bfloat128 kv = v_bf16_ld_tnsr_b((int5){col, k_pos, h_kv, 0, 0}, t0);
				const bfloat128 vv = v_bf16_ld_tnsr_b((int5){col, k_pos, h_kv, 0, 0}, t1);
				v_bf16_st_tnsr((int5){col, kb, h_kv, 0, 0}, t3, kv);
				v_bf16_st_tnsr((int5){col, kb, h_kv, 0, 0}, t4, vv);
			}
		}
	}
}
