#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_moe_routed_gemv_fp8.c — Device-side Sparse-Routed FP8_143 (E4M3FN) Expert GEMV (O(K) BW, 2x smaller HBM, lookup=0).
 *
 * Dynamically indexes expert e = topk_ids[k_slot, t] directly on device from 3D FP8_143 weight tensor
 * w_3d [K_in, N_out, E] + per-row FP32 scale w_sc [N_out, E] — ZERO host round-trip, 100% persistent .gplan!
 *
 *   t0: x_f32    FP32  [K_in, T]          (if x_per_slot == 0) OR [K_in, K_top, T] (if x_per_slot == 1)
 *   t1: w_3d     UINT8 [K_in, N_out, E]   (FP8 E4M3FN bias=7 weights, 1 byte/weight!)
 *   t2: w_sc     FP32  [N_out, E]         (per-row dequant scale)
 *   t3: topk_ids INT32 [K_top, T]
 *   t4: y_f32    FP32  [N_out, K_top, T]
 *
 *   srf[0]: K_in
 *   srf[1]: N_out
 *   srf[2]: K_top
 *   srf[3]: x_per_slot (0 for Gate/Up; 1 for Down)
 *
 * Index space: [(N_out + 63) / 64, T * K_top] (split_dim=0 across 24 TPCs)
 */
static inline float64 go_fp8_143_to_f32(uint64 b)
{
	const uint64 sign    = (b & 0x80u) << 24;
	const uint64 exp4    = (b >> 3) & 0xFu;
	const uint64 mant    = b & 0x7u;
	const uint64 norm_u  = sign | ((exp4 + 120u) << 23) | (mant << 20);
	const float64 norm_f = *(float64 *)&norm_u;
	const float64 sub_m  = v_convert_u32_to_f32_b(mant) * (float64)(1.0f / 512.0f);
	const uint64 sub_u   = (*(uint64 *)&sub_m) | sign;
	const float64 sub_f  = *(float64 *)&sub_u;
	return v_f32_sel_eq_u32_b(exp4, 0u, sub_f, norm_f);
}

/* Compact v[4*j + r] (j=0..15) into dual-group 0 (lanes 0..15) */
static inline float64 go_compact_s4_dg0(float64 v, uchar256 sh_r, uint64 il, uint64 grp)
{
	const float64 fz = (float64)0.0f;
	const float64 v_sw = v_f32_mov_group_b(v, 0xffffffff, GO_GSWAP, fz);
	const float64 a    = v_f32_shuffle_b(v,    sh_r, 0, fz);
	const float64 a_sw = v_f32_shuffle_b(v_sw, sh_r, 0, fz);
	const float64 b    = v_f32_sel_less_u32_b(il & 3u, 2u, a, a_sw);
	const float64 d1   = v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
	const float64 c01  = v_f32_sel_less_u32_b(il, 4u, b, d1);
	const float64 d2   = v_f32_mov_dual_group_all_b(b, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
	const float64 d3   = v_f32_mov_dual_group_all_b(b, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
	const float64 c23g = v_f32_sel_less_u32_b(il, 4u, d2, d3);
	const float64 c23  = v_f32_mov_group_b(c23g, 0xffffffff, GO_GSWAP, fz);
	return v_f32_sel_eq_u32_b(grp, 0u, c01, c23);
}

static inline float64 go_pack4_lane(float64 x0, float64 x1, float64 x2, float64 x3,
				    uchar256 sh_r, uint64 il, uint64 grp)
{
	const float64 fz = (float64)0.0f;
	const float64 r0 = go_compact_s4_dg0(x0, sh_r, il, grp);
	const float64 r1 = go_compact_s4_dg0(x1, sh_r, il, grp);
	const float64 r2 = go_compact_s4_dg0(x2, sh_r, il, grp);
	const float64 r3 = go_compact_s4_dg0(x3, sh_r, il, grp);
	float64 out = v_f32_mov_dual_group_all_b(r0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
	out         = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), out);
	out         = v_f32_mov_dual_group_all_b(r2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), out);
	out         = v_f32_mov_dual_group_all_b(r3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), out);
	return out;
}

void main(tensor x_f32, tensor w_3d, tensor w_sc, tensor topk_ids, tensor y_f32,
	  int K_in, int N_out, int K_top, int x_per_slot)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n256   = (K_in + 255) >> 8;
	const int64 lane = (int64)V_LANE_ID_32;
	const uint64 ln  = V_LANE_ID_32;
	const uint64 il  = ln & 7u;
	const uint64 grp = (ln >> 3) & 1u;
	const uint64 base_sh = ((il & 1u) << 2) | 0x80u;
	const uint64 sh0_u = base_sh | 0u;
	const uint64 sh1_u = base_sh | 1u;
	const uint64 sh2_u = base_sh | 2u;
	const uint64 sh3_u = base_sh | 3u;
	const uchar256 sh0 = *(uchar256 *)&sh0_u;
	const uchar256 sh1 = *(uchar256 *)&sh1_u;
	const uchar256 sh2 = *(uchar256 *)&sh2_u;
	const uchar256 sh3 = *(uchar256 *)&sh3_u;
	const float64 fz   = (float64)0.0f;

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
				const float __global *sp = (const float __global *)gen_addr((int5){n, e, 0, 0, 0}, w_sc);
				const float64 vsc = (float64)(*sp);
				float64 acc0 = fz, acc1 = fz, acc2 = fz, acc3 = fz;
				for (int c256 = 0; c256 < n256; ++c256) {
					const int col = c256 << 8;
					float64 x0, x1, x2, x3;
					if (x_per_slot) {
						x0 = v_f32_ld_tnsr_b((int5){col,       k, t, 0, 0}, x_f32);
						x1 = v_f32_ld_tnsr_b((int5){col + 64,  k, t, 0, 0}, x_f32);
						x2 = v_f32_ld_tnsr_b((int5){col + 128, k, t, 0, 0}, x_f32);
						x3 = v_f32_ld_tnsr_b((int5){col + 192, k, t, 0, 0}, x_f32);
					} else {
						x0 = v_f32_ld_tnsr_b((int5){col,       t, 0, 0, 0}, x_f32);
						x1 = v_f32_ld_tnsr_b((int5){col + 64,  t, 0, 0, 0}, x_f32);
						x2 = v_f32_ld_tnsr_b((int5){col + 128, t, 0, 0, 0}, x_f32);
						x3 = v_f32_ld_tnsr_b((int5){col + 192, t, 0, 0, 0}, x_f32);
					}
					const float64 xe0 = go_pack4_lane(x0, x1, x2, x3, sh0, il, grp);
					const float64 xe1 = go_pack4_lane(x0, x1, x2, x3, sh1, il, grp);
					const float64 xe2 = go_pack4_lane(x0, x1, x2, x3, sh2, il, grp);
					const float64 xe3 = go_pack4_lane(x0, x1, x2, x3, sh3, il, grp);

					const uchar256 raw = v_u8_ld_tnsr_b((int5){col, n, e, 0, 0}, w_3d);
					const uint64 u = *(uint64 *)&raw;
					const float64 w0 = go_fp8_143_to_f32(u & 0xFFu);
					const float64 w1 = go_fp8_143_to_f32((u >> 8) & 0xFFu);
					const float64 w2 = go_fp8_143_to_f32((u >> 16) & 0xFFu);
					const float64 w3 = go_fp8_143_to_f32((u >> 24) & 0xFFu);

					acc0 = v_f32_mac_b(xe0, w0, acc0);
					acc1 = v_f32_mac_b(xe1, w1, acc1);
					acc2 = v_f32_mac_b(xe2, w2, acc2);
					acc3 = v_f32_mac_b(xe3, w3, acc3);
				}
				const float64 dot = go_reduce_add((acc0 + acc1) + (acc2 + acc3)) * vsc;
				out = v_f32_sel_eq_i32_b(lane, n - n0, dot, out);
			}
			v_f32_st_tnsr((int5){n0, k, t, 0, 0}, y_f32, out);
		}
	}
}
