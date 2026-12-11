#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_moe_routed_gemv_bf16.c — Zero-shuffle Device-side Sparse-Routed BF16 Expert GEMV (O(K) BW, lookup=0).
 *
 * Dynamically indexes expert e = topk_ids[k_slot, t] directly on device from 3D BF16 weight tensor
 * w_3d [K_in, N_out, E] — ZERO host round-trip, 100% static persistent .gplan compatible!
 * Both x_bf16 and w_3d stay in native even/odd BF16-unpack lane order -> ZERO inner-loop shuffles!
 *
 *   t0: x_bf16   BF16  [K_in, T]          (if x_per_slot == 0) OR [K_in, K_top, T] (if x_per_slot == 1)
 *   t1: w_3d     BF16  [K_in, N_out, E]
 *   t2: topk_ids INT32 [K_top, T]
 *   t3: y_f32    FP32  [N_out, K_top, T]
 *
 *   srf[0]: K_in
 *   srf[1]: N_out
 *   srf[2]: K_top
 *   srf[3]: x_per_slot (0 for Gate/Up; 1 for Down)
 *
 * Index space: [(N_out + 63) / 64, T * K_top] (split_dim=0 across 24 TPCs)
 */
void main(tensor x_bf16, tensor w_3d, tensor topk_ids, tensor y_f32,
	  int K_in, int N_out, int K_top, int x_per_slot)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n128   = (K_in + 127) >> 7;
	const int64 lane = (int64)V_LANE_ID_32;
	const float64 fz = (float64)0.0f;

	for (int tk = start[1]; tk < end[1]; ++tk) {
		const int t = go_idiv(tk, K_top);
		const int k = tk - t * K_top;
		const int __global *ip = (const int __global *)gen_addr((int5){k, t, 0, 0, 0}, topk_ids);
		const int e = *ip;

		for (int nb = start[0]; nb < end[0]; ++nb) {
			const int n0 = nb << 6;
			const int n1 = (n0 + 64 < N_out) ? (n0 + 64) : N_out;
			float64 out = fz;
			for (int n = n0; n < n1; ++n) {
				float64 acc0 = fz, acc1 = fz;
				for (int c128 = 0; c128 < n128; ++c128) {
					const int col = c128 << 7;
					bfloat128 xb;
					if (x_per_slot) {
						xb = v_bf16_ld_tnsr_b((int5){col, k, t, 0, 0}, x_bf16);
					} else {
						xb = v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, x_bf16);
					}
					const bfloat128 wb = v_bf16_ld_tnsr_b((int5){col, n, e, 0, 0}, w_3d);
					const float128 xf = v_convert_bf16_to_f32_all_b(xb);
					const float128 wf = v_convert_bf16_to_f32_all_b(wb);
					acc0 = v_f32_mac_b(xf.v1, wf.v1, acc0);
					acc1 = v_f32_mac_b(xf.v2, wf.v2, acc1);
				}
				out = v_f32_sel_eq_i32_b(lane, n - n0, go_reduce_add(acc0 + acc1), out);
			}
			v_f32_st_tnsr((int5){n0, k, t, 0, 0}, y_f32, out);
		}
	}
}
