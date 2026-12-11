#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_moe_topk_softmax.c — Device-side MoE router softmax + top-K selection + renormalization (lookup=0).
 *
 *   t0: router_logits FP32  [E, T] (in)
 *   t1: topk_ids      INT32 [K, T] (out)
 *   t2: topk_weights  FP32  [K, T] (out)
 *
 *   srf[0]: E (num_experts, <= 256)
 *   srf[1]: K (top_k, <= 16)
 *   srf[2]: norm_topk (1 = renormalize selected top-K probs to sum to 1.0)
 *
 * Index space: [T, 1]
 */
void main(tensor router_logits, tensor topk_ids, tensor topk_weights,
	  int E, int K, int norm_topk)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();

	float probs[256];
	int   sel_id[16];
	float sel_w[16];

	for (int t = start[0]; t < end[0]; ++t) {
		float mx = -1e30f;
		for (int e = 0; e < E; ++e) {
			const float __global *lp = (const float __global *)gen_addr((int5){e, t, 0, 0, 0}, router_logits);
			const float v = *lp;
			probs[e] = v;
			if (v > mx) mx = v;
		}
		float psum = 0.0f;
		for (int e = 0; e < E; ++e) {
			const float ev = go_exp_s(probs[e] - mx);
			probs[e] = ev;
			psum += ev;
		}
		const float inv_sum = (psum > 1e-30f) ? go_rcp_s(psum) : 0.0f;
		for (int e = 0; e < E; ++e) probs[e] *= inv_sum;

		float wsum = 0.0f;
		for (int k = 0; k < K; ++k) {
			int   best_e = 0;
			float best_p = -1.0f;
			for (int e = 0; e < E; ++e) {
				if (probs[e] > best_p) {
					best_p = probs[e];
					best_e = e;
				}
			}
			sel_id[k] = best_e;
			sel_w[k]  = best_p;
			wsum     += best_p;
			probs[best_e] = -2.0f;
		}

		const float inv_w = (norm_topk && wsum > 1e-30f) ? go_rcp_s(wsum) : 1.0f;
		for (int k = 0; k < K; ++k) {
			int   __global *ip = (int   __global *)gen_addr((int5){k, t, 0, 0, 0}, topk_ids);
			float __global *wp = (float __global *)gen_addr((int5){k, t, 0, 0, 0}, topk_weights);
			*ip = sel_id[k];
			*wp = sel_w[k] * inv_w;
		}
	}
}
