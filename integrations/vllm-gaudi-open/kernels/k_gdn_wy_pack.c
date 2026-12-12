#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_gdn_wy_pack.c — Pack K and Q chunks [NC_cur, 16, 64, 128] into 48MB SRAM for MME Chunked WY-GDN,
 *   and initialize SRAM state s_S [32, 128, 128] on the first super-block (c0 == 0).
 *
 *   in : kq        bf16 [N, 16, 2, 128]        (TPC dims [128, 2, 16, N])
 *        ssm_state bf16 [slots, 32, 128, 128]  (TPC dims [128, 128, 32, slots])
 *        seq_slots i32  [B]                    (TPC dims [B])
 *   out: k_blk     bf16 [NC_cur, 16, 64, 128]  (TPC dims [128, 64, 16, NC_cur])
 *        q_blk     bf16 [NC_cur, 16, 64, 128]  (TPC dims [128, 64, 16, NC_cur])
 *        s_state   bf16 [32, 128, 128]         (TPC dims [128, 128, 32])
 *   srf[0]: row_base (b_idx * T + c0 * 64)
 *   srf[1]: b_idx
 *   srf[2]: init_state_mode (0 = keep s_state, 1 = zero s_state, 2 = load from ssm_state)
 * Index space: [16, NC_cur]
 */
void main(tensor kq, tensor ssm_state, tensor seq_slots,
	  tensor k_blk, tensor q_blk, tensor s_state,
	  int row_base, int b_idx, int init_state_mode)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const bfloat128 bzero = (bfloat128)0;
	const int slot = *(int __global *)gen_addr((int5){b_idx, 0, 0, 0, 0}, seq_slots);

	for (int c = start[1]; c < end[1]; ++c) {
		const int t0 = row_base + (c << 6);
		for (int kh = start[0]; kh < end[0]; ++kh) {
			for (int i = 0; i < 64; ++i) {
				const bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, 0, kh, t0 + i, 0}, kq);
				const bfloat128 qv = v_bf16_ld_tnsr_b((int5){0, 1, kh, t0 + i, 0}, kq);
				v_bf16_st_tnsr((int5){0, i, kh, c, 0}, k_blk, kv);
				v_bf16_st_tnsr((int5){0, i, kh, c, 0}, q_blk, qv);
			}
			if (c == 0 && init_state_mode != 0) {
				for (int rep = 0; rep < 2; ++rep) {
					const int h = (kh << 1) + rep;
					if (init_state_mode == 1) {
						for (int r = 0; r < 128; ++r)
							v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_state, bzero);
					} else {
						for (int r = 0; r < 128; ++r) {
							const bfloat128 sv = v_bf16_ld_tnsr_b((int5){0, r, h, slot, 0}, ssm_state);
							v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_state, sv);
						}
					}
				}
			}
		}
	}
}
