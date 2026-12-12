#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_mtp_select_row.c — Select row (b * T + n_acc[b]) from Hm_all [B*T, 8192] into Hm_sel [B, 8192].
 *   in : Hm_all bf16 [B*T, 8192]  (TPC dims [8192, B*T])
 *        n_acc  i32  [64]         (TPC dims [64], lane b = n_acc[b])
 *   out: Hm_sel bf16 [B, 8192]    (TPC dims [8192, B])
 *   srf[0]: T (K + 1, e.g. 4)
 * Index space: [64, B]
 */
void main(tensor Hm_all, tensor n_acc, tensor Hm_sel, int T)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();

	for (int b = start[1]; b < end[1]; ++b) {
		const int na = *(int __global *)gen_addr((int5){b, 0, 0, 0, 0}, n_acc);
		const int src_row = b * T + na;
		for (int c = start[0]; c < end[0]; ++c) {
			const int col = c << 7;
			const bfloat128 v = v_bf16_ld_tnsr_b((int5){col, src_row, 0, 0, 0}, Hm_all);
			v_bf16_st_tnsr((int5){col, b, 0, 0, 0}, Hm_sel, v);
		}
	}
}
