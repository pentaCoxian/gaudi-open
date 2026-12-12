#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_fp8_blk_bf16.c — Vectorized 24-TPC 128x128 Block-Scaled FP8 (weight_scale_inv) -> BF16
 * Dequantizer for 4-DCORE MME Grouped Prefill MoE (Qwen4-35B-A3B-FP8, DeepSeek-V3/R1, lookup=0).
 *
 *   t0: w_fp8     UINT8 [K, N, E]     (native torch.float8_e4m3fn weights)
 *   t1: w_sc_blk  FP32  [kb, nb, E]   (native weight_scale_inv, block=[128, 128])
 *   t2: w_bf16    BF16  [K, N]        (output BF16 matrix in 48 MiB SRAM or HBM scratch for MME!)
 *
 *   srf[0]: K
 *   srf[1]: N
 *   srf[2]: expert_idx (slice along dim2 of w_fp8 & w_sc_blk; 0 for 2D weights)
 *
 * Index space: [N, 1]
 */
void main(tensor w_fp8, tensor w_sc_blk, tensor w_bf16, int K, int N, int expert_idx)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n256   = (K + 255) >> 8;
	const int kb_max = (K + 127) >> 7;
	const uint64 ln  = V_LANE_ID_32;
	const uint64 sh_u = ((ln >> 2) & 7u) | 0x80u;
	const uchar256 sh_div4 = *(uchar256 *)&sh_u;
	const float64 fz = (float64)0.0f;
	(void)N;

	for (int row = start[0]; row < end[0]; ++row) {
		const int nb_row = row >> 7;
		for (int c256 = 0; c256 < n256; ++c256) {
			const int col = c256 << 8;
			const int kb0 = c256 << 1;
			const int kb1 = (kb0 + 1 < kb_max) ? (kb0 + 1) : kb0;
			const float sc0 = *(const float __global *)gen_addr((int5){kb0, nb_row, expert_idx, 0, 0}, w_sc_blk);
			const float sc1 = *(const float __global *)gen_addr((int5){kb1, nb_row, expert_idx, 0, 0}, w_sc_blk);
			const float64 vsc0 = (float64)sc0;
			const float64 vsc1 = (float64)sc1;

			const uchar256 wb = v_u8_ld_tnsr_b((int5){col, row, expert_idx, 0, 0}, w_fp8);
			const uint64   wu = *(uint64 *)&wb;
			const float64  f0 = go_fp8_143_to_f32_v(wu & 0xFFu);
			const float64  f1 = go_fp8_143_to_f32_v((wu >> 8) & 0xFFu);
			const float64  f2 = go_fp8_143_to_f32_v((wu >> 16) & 0xFFu);
			const float64  f3 = go_fp8_143_to_f32_v((wu >> 24) & 0xFFu);

			/* First 128 elements [col .. col+127] use sc0 */
			const float64 l0 = go_unpack_s4_lane64(
				v_f32_mov_dual_group_all_b(f0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f2, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f3, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz),
				sh_div4, ln) * vsc0;
			const float64 l1 = go_unpack_s4_lane64(
				v_f32_mov_dual_group_all_b(f0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f1, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f2, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				v_f32_mov_dual_group_all_b(f3, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz),
				sh_div4, ln) * vsc0;
			v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, w_bf16, v_convert_f32_to_bf16_all_b(go_lin128_to_eo(l0, l1)));

			if (col + 128 < K) {
				/* Second 128 elements [col+128 .. col+255] use sc1 */
				const float64 l2 = go_unpack_s4_lane64(
					v_f32_mov_dual_group_all_b(f0, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(f1, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(f2, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(f3, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz),
					sh_div4, ln) * vsc1;
				const float64 l3 = go_unpack_s4_lane64(
					v_f32_mov_dual_group_all_b(f0, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(f1, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(f2, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					v_f32_mov_dual_group_all_b(f3, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz),
					sh_div4, ln) * vsc1;
				v_bf16_st_tnsr((int5){col + 128, row, 0, 0, 0}, w_bf16, v_convert_f32_to_bf16_all_b(go_lin128_to_eo(l2, l3)));
			}
		}
	}
}
