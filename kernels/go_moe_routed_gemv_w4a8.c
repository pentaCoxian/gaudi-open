#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_moe_routed_gemv_w4a8.c — Native W4A8 (4-bit symmetric packed weights + group-128 scales, 0.5 B/wt)
 * Device-Side Sparse-Routed MoE GEMV (4x smaller HBM than BF16, 2x smaller than FP8, lookup=0).
 *
 * Packing layout for each 512-weight tile along K_in (256 bytes per tile):
 *   byte[j] (j = 0..255):
 *     low nibble  (byte[j] & 0x0F) - 8  -> signed INT4 weight at col + j       (group 0/1)
 *     high nibble (byte[j] >> 4)   - 8  -> signed INT4 weight at col + 256 + j (group 2/3)
 *   w_sc_grp FP32 [nb_k, N_out, E] where nb_k = ceil(K_in / 128) (1 FP32 scale per 128 weights).
 *
 *   t0: x_f32    FP32  [K_in, T]           (x_per_slot == 0) OR [K_in, K_top, T] (x_per_slot == 1)
 *   t1: w_u4_3d  UINT8 [K_in/2, N_out, E]  (packed W4 weights, 0.5 byte/weight!)
 *   t2: w_sc_grp FP32  [nb_k, N_out, E]    (per-128-group FP32 scale)
 *   t3: topk_ids INT32 [K_top, T]
 *   t4: y_f32    FP32  [N_out, K_top, T]
 *
 *   srf[0]: K_in (multiple of 256; 512-aligned fast path)
 *   srf[1]: N_out
 *   srf[2]: K_top
 *   srf[3]: x_per_slot (0 for Gate/Up; 1 for Down)
 *
 * Index space: [(N_out + 63) / 64, T * K_top]
 */
static inline float64 go_w4_compact_s4(float64 v, uchar256 sh_r, uint64 il, uint64 grp)
{
	const float64 fz   = (float64)0.0f;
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

static inline float64 go_w4_pack4(float64 x0, float64 x1, float64 x2, float64 x3,
				  uchar256 sh_r, uint64 il, uint64 grp)
{
	const float64 fz = (float64)0.0f;
	const float64 r0 = go_w4_compact_s4(x0, sh_r, il, grp);
	const float64 r1 = go_w4_compact_s4(x1, sh_r, il, grp);
	const float64 r2 = go_w4_compact_s4(x2, sh_r, il, grp);
	const float64 r3 = go_w4_compact_s4(x3, sh_r, il, grp);
	float64 out = v_f32_mov_dual_group_all_b(r0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
	out         = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), out);
	out         = v_f32_mov_dual_group_all_b(r2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), out);
	out         = v_f32_mov_dual_group_all_b(r3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), out);
	return out;
}

static inline float64 go_u4_to_f32(uint64 nib)
{
	return v_convert_i32_to_f32_b((int64)nib - (int64)8);
}

void main(tensor x_f32, tensor w_u4_3d, tensor w_sc_grp, tensor topk_ids, tensor y_f32,
	  int K_in, int N_out, int K_top, int x_per_slot)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const int n512   = (K_in + 511) >> 9;
	const int nb_k   = (K_in + 127) >> 7;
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
				float64 acc = fz;
				for (int c512 = 0; c512 < n512; ++c512) {
					const int col_lo = c512 << 9;
					const int col_hi = col_lo + 256;
					const int boff   = c512 << 8; /* 256 packed bytes = 512 INT4 weights! */

					const uchar256 raw = v_u8_ld_tnsr_b((int5){boff, n, e, 0, 0}, w_u4_3d);
					const uint64 u = *(uint64 *)&raw;

					/* Low 256 weights (groups g0, g1) */
					{
						const int g0 = c512 << 2;
						const int g1 = (g0 + 1 < nb_k) ? (g0 + 1) : g0;
						const float sc0 = *(const float __global *)gen_addr((int5){g0, n, e, 0, 0}, w_sc_grp);
						const float sc1 = *(const float __global *)gen_addr((int5){g1, n, e, 0, 0}, w_sc_grp);
						const float64 vsc = v_f32_sel_less_u32_b(ln, 32u, (float64)sc0, (float64)sc1);

						float64 x0, x1, x2, x3;
						if (x_per_slot) {
							x0 = v_f32_ld_tnsr_b((int5){col_lo,       k, t, 0, 0}, x_f32);
							x1 = v_f32_ld_tnsr_b((int5){col_lo + 64,  k, t, 0, 0}, x_f32);
							x2 = v_f32_ld_tnsr_b((int5){col_lo + 128, k, t, 0, 0}, x_f32);
							x3 = v_f32_ld_tnsr_b((int5){col_lo + 192, k, t, 0, 0}, x_f32);
						} else {
							x0 = v_f32_ld_tnsr_b((int5){col_lo,       t, 0, 0, 0}, x_f32);
							x1 = v_f32_ld_tnsr_b((int5){col_lo + 64,  t, 0, 0, 0}, x_f32);
							x2 = v_f32_ld_tnsr_b((int5){col_lo + 128, t, 0, 0, 0}, x_f32);
							x3 = v_f32_ld_tnsr_b((int5){col_lo + 192, t, 0, 0, 0}, x_f32);
						}
						const float64 xe0 = go_w4_pack4(x0, x1, x2, x3, sh0, il, grp);
						const float64 xe1 = go_w4_pack4(x0, x1, x2, x3, sh1, il, grp);
						const float64 xe2 = go_w4_pack4(x0, x1, x2, x3, sh2, il, grp);
						const float64 xe3 = go_w4_pack4(x0, x1, x2, x3, sh3, il, grp);

						const float64 w0 = go_u4_to_f32(u & 0xFu);
						const float64 w1 = go_u4_to_f32((u >> 8) & 0xFu);
						const float64 w2 = go_u4_to_f32((u >> 16) & 0xFu);
						const float64 w3 = go_u4_to_f32((u >> 24) & 0xFu);

						float64 p = xe0 * w0;
						p = v_f32_mac_b(xe1, w1, p);
						p = v_f32_mac_b(xe2, w2, p);
						p = v_f32_mac_b(xe3, w3, p);
						acc = v_f32_mac_b(p, vsc, acc);
					}

					/* High 256 weights (groups g2, g3) */
					if (col_hi < K_in) {
						const int g2 = (c512 << 2) + 2;
						const int g3 = (g2 + 1 < nb_k) ? (g2 + 1) : g2;
						const float sc2 = *(const float __global *)gen_addr((int5){g2, n, e, 0, 0}, w_sc_grp);
						const float sc3 = *(const float __global *)gen_addr((int5){g3, n, e, 0, 0}, w_sc_grp);
						const float64 vsc = v_f32_sel_less_u32_b(ln, 32u, (float64)sc2, (float64)sc3);

						float64 x0, x1, x2, x3;
						if (x_per_slot) {
							x0 = v_f32_ld_tnsr_b((int5){col_hi,       k, t, 0, 0}, x_f32);
							x1 = v_f32_ld_tnsr_b((int5){col_hi + 64,  k, t, 0, 0}, x_f32);
							x2 = v_f32_ld_tnsr_b((int5){col_hi + 128, k, t, 0, 0}, x_f32);
							x3 = v_f32_ld_tnsr_b((int5){col_hi + 192, k, t, 0, 0}, x_f32);
						} else {
							x0 = v_f32_ld_tnsr_b((int5){col_hi,       t, 0, 0, 0}, x_f32);
							x1 = v_f32_ld_tnsr_b((int5){col_hi + 64,  t, 0, 0, 0}, x_f32);
							x2 = v_f32_ld_tnsr_b((int5){col_hi + 128, t, 0, 0, 0}, x_f32);
							x3 = v_f32_ld_tnsr_b((int5){col_hi + 192, t, 0, 0, 0}, x_f32);
						}
						const float64 xe0 = go_w4_pack4(x0, x1, x2, x3, sh0, il, grp);
						const float64 xe1 = go_w4_pack4(x0, x1, x2, x3, sh1, il, grp);
						const float64 xe2 = go_w4_pack4(x0, x1, x2, x3, sh2, il, grp);
						const float64 xe3 = go_w4_pack4(x0, x1, x2, x3, sh3, il, grp);

						const float64 w0 = go_u4_to_f32((u >> 4) & 0xFu);
						const float64 w1 = go_u4_to_f32((u >> 12) & 0xFu);
						const float64 w2 = go_u4_to_f32((u >> 20) & 0xFu);
						const float64 w3 = go_u4_to_f32((u >> 28) & 0xFu);

						float64 p = xe0 * w0;
						p = v_f32_mac_b(xe1, w1, p);
						p = v_f32_mac_b(xe2, w2, p);
						p = v_f32_mac_b(xe3, w3, p);
						acc = v_f32_mac_b(p, vsc, acc);
					}
				}
				out = v_f32_sel_eq_i32_b(lane, n - n0, go_reduce_add(acc), out);
			}
			v_f32_st_tnsr((int5){n0, k, t, 0, 0}, y_f32, out);
		}
	}
}
