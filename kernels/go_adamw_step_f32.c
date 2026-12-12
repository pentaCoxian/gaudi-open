#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_adamw_step_f32.c — Fused 24-TPC Pure-ALU Decoupled AdamW Optimizer Step (lookup=0).
 *
 * Updates param, exp_avg (m), and exp_avg_sq (v) in-place in a single 24-TPC pass (zero temp HBM!):
 *   p = p * (1 - lr * wd)
 *   m = beta1 * m + (1 - beta1) * g
 *   v = beta2 * v + (1 - beta2) * g * g
 *   p = p - step_size * m / (sqrt(v) * inv_sqrt_bc2 + eps)
 *
 *   t0: param      FP32 [ne0, rows] (inout)
 *   t1: grad       FP32 [ne0, rows] (in)
 *   t2: exp_avg    FP32 [ne0, rows] (inout)
 *   t3: exp_avg_sq FP32 [ne0, rows] (inout)
 *
 *   srf[0]: ne0
 *   srf[1]: beta1          (float bits)
 *   srf[2]: beta2          (float bits)
 *   srf[3]: step_size      (lr / (1 - beta1^step), float bits)
 *   srf[4]: inv_sqrt_bc2   (1 / sqrt(1 - beta2^step), float bits)
 *   srf[5]: wd_factor      (1 - lr * weight_decay, float bits)
 *   srf[6]: eps            (float bits)
 *
 * Index space: [rows, 1]
 */
void main(tensor param, tensor grad, tensor exp_avg, tensor exp_avg_sq,
	  int ne0, int beta1_bits, int beta2_bits, int step_size_bits,
	  int inv_sqrt_bc2_bits, int wd_factor_bits, int eps_bits)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n64    = (ne0 + 63) >> 6;

	const float beta1        = go_u32_as_f32((unsigned int)beta1_bits);
	const float beta2        = go_u32_as_f32((unsigned int)beta2_bits);
	const float step_size    = go_u32_as_f32((unsigned int)step_size_bits);
	const float inv_sqrt_bc2 = go_u32_as_f32((unsigned int)inv_sqrt_bc2_bits);
	const float wd_factor    = go_u32_as_f32((unsigned int)wd_factor_bits);
	const float eps          = go_u32_as_f32((unsigned int)eps_bits);

	const float64 vb1    = (float64)beta1;
	const float64 v1mb1  = (float64)(1.0f - beta1);
	const float64 vb2    = (float64)beta2;
	const float64 v1mb2  = (float64)(1.0f - beta2);
	const float64 vstep  = (float64)step_size;
	const float64 vbc2   = (float64)inv_sqrt_bc2;
	const float64 vwd    = (float64)wd_factor;
	const float64 veps   = (float64)eps;

	for (int r = start[0]; r < end[0]; ++r) {
		for (int c64 = 0; c64 < n64; ++c64) {
			const int col = c64 << 6;
			const int5 coord = (int5){col, r, 0, 0, 0};

			float64 p = v_f32_ld_tnsr_b(coord, param);
			const float64 g = v_f32_ld_tnsr_b(coord, grad);
			float64 m = v_f32_ld_tnsr_b(coord, exp_avg);
			float64 v = v_f32_ld_tnsr_b(coord, exp_avg_sq);

			p = p * vwd;
			m = v_f32_mac_b(v1mb1, g, vb1 * m);
			v = v_f32_mac_b(v1mb2, g * g, vb2 * v);

			const float64 denom = v_f32_mac_b(go_sqrt(v), vbc2, veps);
			p = p - vstep * m * go_rcp(denom);

			v_f32_st_tnsr(coord, param,      p);
			v_f32_st_tnsr(coord, exp_avg,    m);
			v_f32_st_tnsr(coord, exp_avg_sq, v);
		}
	}
}
