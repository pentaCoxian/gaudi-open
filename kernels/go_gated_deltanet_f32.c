#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_gated_deltanet_f32.c — VRF-Resident 24-TPC Gated DeltaNet Linear-Attention Recurrence
 * for Qwen4-35B-A3B-FP8 / Qwen3-Next hybrid MoE layers (lookup=0, indirect_st_l=0).
 *
 * Exact recurrence per token t = 0..T-1, value head h = 0..n_v-1 (kh = h / (n_v / n_k)), row r = 0..d_v-1:
 *   g_t     = exp(-exp(A_log[h]) * softplus(a[t, h] + dt_bias[h]))
 *   beta_t  = sigmoid(b[t, h])
 *   q_hat   = (l2_norm ? q / sqrt(||q||^2 + eps) : q) * q_scale
 *   k_hat   = (l2_norm ? k / sqrt(||k||^2 + eps) : k)
 *   S_decay = g_t * S[h, r, :]
 *   v_pred  = dot(S_decay, k_hat)
 *   delta   = beta_t * (v[t, h, r] - v_pred)
 *   S_new   = S_decay + delta * k_hat
 *   out[t, h, r] = dot(S_new, q_hat)
 *
 * State S[h, r, 0..d_k-1] (d_k <= 128) stays 100% in 2 VRF registers across ALL T tokens (ZERO per-token HBM state I/O!).
 *
 *   t0: q_in    FP32 [d_k, n_k, T]
 *   t1: k_in    FP32 [d_k, n_k, T]
 *   t2: v_in    FP32 [d_v, n_v, T]
 *   t3: a_in    FP32 [n_v, T]
 *   t4: b_in    FP32 [n_v, T]
 *   t5: params  FP32 [n_v, 2]           (row 0 = A_log[h], row 1 = dt_bias[h])
 *   t6: state   FP32 [d_k, d_v, n_v]    (inout recurrent state matrix)
 *   t7: out     FP32 [1, d_v, n_v, T]   (strides = [1, 1, d_v, n_v*d_v] -> contiguous [d_v, n_v, T]!)
 *
 *   srf[0]: d_k (<= 128, e.g. 64 or 128)
 *   srf[1]: d_v
 *   srf[2]: n_k
 *   srf[3]: n_v (multiple of n_k)
 *   srf[4]: T (sequence length >= 1)
 *   srf[5]: l2_norm (0 or 1)
 *   srf[6]: q_scale_bits (float, e.g. 1/sqrt(d_k))
 *   srf[7]: eps_bits (float, e.g. 1e-6)
 *
 * Index space: [n_v * d_v, 1]
 */
void main(tensor q_in, tensor k_in, tensor v_in, tensor a_in, tensor b_in,
	  tensor params, tensor state, tensor out,
	  int d_k, int d_v, int n_k, int n_v, int T,
	  int l2_norm, int q_scale_bits, int eps_bits)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int gqa    = go_idiv(n_v, n_k);
	const int has_hi = (d_k > 64);
	const int64 lane = (int64)V_LANE_ID_32;
	const float64 fz = (float64)0.0f;
	const float q_scale = go_u32_as_f32((unsigned int)q_scale_bits);
	const float eps     = go_u32_as_f32((unsigned int)eps_bits);
	const float64 vqscale = (float64)q_scale;
	const float64 veps    = (float64)eps;

	for (int work = start[0]; work < end[0]; ++work) {
		const int h  = go_idiv(work, d_v);
		const int r  = work - h * d_v;
		const int kh = go_idiv(h, gqa);

		const float A_log_h   = *(const float __global *)gen_addr((int5){h, 0, 0, 0, 0}, params);
		const float dt_bias_h = *(const float __global *)gen_addr((int5){h, 1, 0, 0, 0}, params);
		const float neg_A_h   = -go_exp_s(A_log_h);

		/* Load recurrent state row S[h, r, 0..d_k-1] ONCE into VRF registers */
		float64 s0 = v_f32_ld_tnsr_b((int5){0, r, h, 0, 0}, state);
		float64 s1 = has_hi ? v_f32_ld_tnsr_b((int5){64, r, h, 0, 0}, state) : fz;

		for (int t = 0; t < T; ++t) {
			const float a_val = *(const float __global *)gen_addr((int5){h, t, 0, 0, 0}, a_in);
			const float b_val = *(const float __global *)gen_addr((int5){h, t, 0, 0, 0}, b_in);
			const float v_val = *(const float __global *)gen_addr((int5){r, h, t, 0, 0}, v_in);

			/* g_t = exp(-exp(A_log) * softplus(a + dt_bias)), beta_t = sigmoid(b) */
			const float x_sp = a_val + dt_bias_h;
			const float sp   = (x_sp > 20.0f) ? x_sp : go_log_s(1.0f + go_exp_s(x_sp));
			const float g_t  = go_exp_s(neg_A_h * sp);
			float nb = -b_val;
			if (nb > 80.0f) nb = 80.0f;
			if (nb < -80.0f) nb = -80.0f;
			const float beta_t = go_rcp_s(1.0f + go_exp_s(nb));

			float64 q0 = v_f32_sel_less_i32_b(lane, d_k,
				v_f32_ld_tnsr_b((int5){0, kh, t, 0, 0}, q_in), fz);
			float64 k0 = v_f32_sel_less_i32_b(lane, d_k,
				v_f32_ld_tnsr_b((int5){0, kh, t, 0, 0}, k_in), fz);
			float64 q1 = has_hi ? v_f32_sel_less_i32_b(lane + (int64)64, d_k,
				v_f32_ld_tnsr_b((int5){64, kh, t, 0, 0}, q_in), fz) : fz;
			float64 k1 = has_hi ? v_f32_sel_less_i32_b(lane + (int64)64, d_k,
				v_f32_ld_tnsr_b((int5){64, kh, t, 0, 0}, k_in), fz) : fz;

			if (l2_norm) {
				const float64 qn = go_reduce_add(v_f32_mac_b(q0, q0, q1 * q1));
				const float64 kn = go_reduce_add(v_f32_mac_b(k0, k0, k1 * k1));
				const float64 iq = go_rsqrt(qn + veps) * vqscale;
				const float64 ik = go_rsqrt(kn + veps);
				q0 = q0 * iq; q1 = q1 * iq;
				k0 = k0 * ik; k1 = k1 * ik;
			} else {
				q0 = q0 * vqscale; q1 = q1 * vqscale;
			}

			/* 1. Decay state */
			const float64 vg = (float64)g_t;
			s0 = s0 * vg;
			if (has_hi) s1 = s1 * vg;

			/* 2. v_pred = dot(s_decay, k_hat) */
			const float64 vp_v = go_reduce_add(has_hi ? v_f32_mac_b(s0, k0, s1 * k1) : (s0 * k0));

			/* 3. delta = beta_t * (v_t - v_pred) */
			const float64 delta_v = (float64)beta_t * ((float64)v_val - vp_v);

			/* 4. Rank-1 state update: s += delta * k_hat */
			s0 = v_f32_mac_b(delta_v, k0, s0);
			if (has_hi) s1 = v_f32_mac_b(delta_v, k1, s1);

			/* 5. Output o_t = dot(s_new, q_hat) */
			const float64 o_v = go_reduce_add(has_hi ? v_f32_mac_b(s0, q0, s1 * q1) : (s0 * q0));
			v_f32_st_tnsr((int5){0, r, h, t, 0}, out, o_v);
		}

		/* Write final recurrent state row back to HBM ONCE */
		v_f32_st_tnsr((int5){0, r, h, 0, 0}, state, s0);
		if (has_hi) v_f32_st_tnsr((int5){64, r, h, 0, 0}, state, s1);
	}
}
