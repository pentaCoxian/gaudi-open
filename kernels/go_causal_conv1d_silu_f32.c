#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_causal_conv1d_silu_f32.c — Causal Depthwise 1D Conv (K <= 4, VRF shift-register!) + Fused SiLU
 * with persistent conv_state for Qwen4 / Qwen3-Next / Mamba linear-attention layers (lookup=0).
 *
 *   t0: x_in      FP32 [C, T]     (input sequence [T, C], C innermost)
 *   t1: weight    FP32 [C, K]     (depthwise weights transposed [K, C], tap 0 = oldest .. K-1 = newest)
 *   t2: bias      FP32 [C]        (optional bias, used when has_bias != 0)
 *   t3: state_in  FP32 [C, K-1]   (previous K-1 tokens; tap 0 = oldest .. K-2 = most recent)
 *   t4: y_out     FP32 [C, T]     (output [T, C])
 *   t5: state_out FP32 [C, K-1]   (updated trailing K-1 tokens; may alias state_in when T >= 1)
 *
 *   srf[0]: C (channels)
 *   srf[1]: T (sequence length >= 1)
 *   srf[2]: K (kernel width, 1..4; standard Qwen4/Mamba K=4)
 *   srf[3]: has_bias (0 or 1)
 *   srf[4]: apply_silu (0 or 1)
 *
 * Index space: [(C + 63) / 64, 1]
 */
void main(tensor x_in, tensor weight, tensor bias, tensor state_in, tensor y_out, tensor state_out,
	  int C, int T, int K, int has_bias, int apply_silu)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const float64 fz = (float64)0.0f;
	(void)C;

	for (int c64 = start[0]; c64 < end[0]; ++c64) {
		const int col = c64 << 6;
		const float64 w0 = (K >= 4) ? v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight) : fz;
		const float64 w1 = (K >= 3) ? v_f32_ld_tnsr_b((int5){col, K - 3, 0, 0, 0}, weight) : fz;
		const float64 w2 = (K >= 2) ? v_f32_ld_tnsr_b((int5){col, K - 2, 0, 0, 0}, weight) : fz;
		const float64 w3 = v_f32_ld_tnsr_b((int5){col, K - 1, 0, 0, 0}, weight);
		const float64 vb = has_bias ? v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, bias) : fz;

		/* Load K-1 shift-register taps into VRF registers (ZERO SLM!) */
		float64 s0 = (K >= 4) ? v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, state_in) : fz;
		float64 s1 = (K >= 3) ? v_f32_ld_tnsr_b((int5){col, K - 3, 0, 0, 0}, state_in) : fz;
		float64 s2 = (K >= 2) ? v_f32_ld_tnsr_b((int5){col, K - 2, 0, 0, 0}, state_in) : fz;

		for (int t = 0; t < T; ++t) {
			const float64 xt = v_f32_ld_tnsr_b((int5){col, t, 0, 0, 0}, x_in);
			float64 acc = vb;
			if (K >= 4) acc = v_f32_mac_b(s0, w0, acc);
			if (K >= 3) acc = v_f32_mac_b(s1, w1, acc);
			if (K >= 2) acc = v_f32_mac_b(s2, w2, acc);
			acc = v_f32_mac_b(xt, w3, acc);

			if (apply_silu)
				acc = acc * go_sigmoid(acc);

			v_f32_st_tnsr((int5){col, t, 0, 0, 0}, y_out, acc);

			/* Shift register */
			s0 = s1;
			s1 = s2;
			s2 = xt;
		}

		if (K >= 4) v_f32_st_tnsr((int5){col, 0, 0, 0, 0}, state_out, s0);
		if (K >= 3) v_f32_st_tnsr((int5){col, K - 3, 0, 0, 0}, state_out, s1);
		if (K >= 2) v_f32_st_tnsr((int5){col, K - 2, 0, 0, 0}, state_out, s2);
	}
}
