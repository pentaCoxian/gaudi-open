#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_moe_combine_f32.c — Device-side Fused MoE Weighted Combine + Residual Add (lookup=0).
 *
 * mode == 0 (Grouped-MME layout):
 *   t0: exp_out      FP32  [H, T, E]  (all E expert outputs from go_emit_mme_grouped)
 *   t1: topk_ids     INT32 [K, T]
 *   t2: topk_weights FP32  [K, T]
 *   t3: h_inout      FP32  [H, T]     (h += sum_k w[k,t] * exp_out[:, t, topk_ids[k,t]])
 *
 * mode == 1 (Sparse-Routed layout):
 *   t0: exp_out      FP32  [H, K, T]  (only K active expert outputs from go_moe_routed_gemv_bf16)
 *   t1: topk_ids     INT32 [K, T]     (unused)
 *   t2: topk_weights FP32  [K, T]
 *   t3: h_inout      FP32  [H, T]     (h += sum_k w[k,t] * exp_out[:, k, t])
 *
 * Index space: [T, 1]
 */
void main(tensor exp_out, tensor topk_ids, tensor topk_weights, tensor h_inout,
	  int H, int K, int mode)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n64    = (H + 63) >> 6;

	for (int t = start[0]; t < end[0]; ++t) {
		for (int c64 = 0; c64 < n64; ++c64) {
			const int col = c64 << 6;
			float64 acc = v_f32_ld_tnsr_b((int5){col, t, 0, 0, 0}, h_inout);
			for (int k = 0; k < K; ++k) {
				const float __global *wp = (const float __global *)gen_addr((int5){k, t, 0, 0, 0}, topk_weights);
				const float64 vw = (float64)(*wp);
				float64 ev;
				if (mode == 0) {
					const int __global *ip = (const int __global *)gen_addr((int5){k, t, 0, 0, 0}, topk_ids);
					const int e = *ip;
					ev = v_f32_ld_tnsr_b((int5){col, t, e, 0, 0}, exp_out);
				} else {
					ev = v_f32_ld_tnsr_b((int5){col, k, t, 0, 0}, exp_out);
				}
				acc = v_f32_mac_b(ev, vw, acc);
			}
			v_f32_st_tnsr((int5){col, t, 0, 0, 0}, h_inout, acc);
		}
	}
}
