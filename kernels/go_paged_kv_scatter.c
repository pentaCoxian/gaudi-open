#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_paged_kv_scatter.c — Batched 24-TPC K & V scatter from FP32 [D, n_kv, T] into
 *                         paged BF16 K_pool & V_pool [D, block_size, n_kv, num_blocks].
 *   in : k_in         f32 [D, n_kv, T]
 *        v_in         f32 [D, n_kv, T]
 *        slot_mapping i32 [T]  (slot = phys_block * block_size + block_offset; <0 skipped)
 *   out: k_pool       bf16 [D, block_size, n_kv, num_blocks]
 *        v_pool       bf16 [D, block_size, n_kv, num_blocks]
 *   srf[0]: D (head_dim, e.g. 64/128/256)
 *   srf[1]: n_kv
 *   srf[2]: T (total tokens in batch)
 *   srf[3]: block_size (power of 2, e.g. 16/32/64/128)
 *   srf[4]: block_shift (log2(block_size), e.g. 7 for 128)
 * Index space: [n_kv * T, 1]
 */
void main(tensor k_in, tensor v_in, tensor slot_mapping,
	  tensor k_pool, tensor v_pool,
	  int D, int n_kv, int T, int block_size, int block_shift)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int block_mask = block_size - 1;
	const int n128 = (D + 127) >> 7;
	(void)T;

	for (int work = start[0]; work < end[0]; ++work) {
		const int t = go_idiv(work, n_kv);
		const int h = work - t * n_kv;
		const int slot = *(int __global *)gen_addr((int5){t, 0, 0, 0, 0}, slot_mapping);
		if (slot < 0) continue;
		const int blk = slot >> block_shift;
		const int off = slot & block_mask;

		for (int c = 0; c < n128; ++c) {
			const int d0 = c << 7;
			const float64 k0 = v_f32_ld_tnsr_b((int5){d0, h, t, 0, 0}, k_in);
			const float64 k1 = (d0 + 64 < D)
				? v_f32_ld_tnsr_b((int5){d0 + 64, h, t, 0, 0}, k_in)
				: (float64)0.0f;
			const float128 keo = go_lin128_to_eo(k0, k1);
			v_bf16_st_tnsr((int5){d0, off, h, blk, 0}, k_pool, v_convert_f32_to_bf16_all_b(keo));

			const float64 v0 = v_f32_ld_tnsr_b((int5){d0, h, t, 0, 0}, v_in);
			const float64 v1 = (d0 + 64 < D)
				? v_f32_ld_tnsr_b((int5){d0 + 64, h, t, 0, 0}, v_in)
				: (float64)0.0f;
			const float128 veo = go_lin128_to_eo(v0, v1);
			v_bf16_st_tnsr((int5){d0, off, h, blk, 0}, v_pool, v_convert_f32_to_bf16_all_b(veo));
		}
	}
}
