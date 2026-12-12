#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_paged_kv_scatter.c — Batched 24-TPC K & V scatter from FP32 [D, n_kv, T] into
 *                         paged BF16 or FP8_143 K_pool & V_pool [D, block_size, n_kv, num_blocks].
 *   in : k_in         f32 [D, n_kv, T]
 *        v_in         f32 [D, n_kv, T]
 *        slot_mapping i32 [T]  (slot = phys_block * block_size + block_offset; <0 skipped)
 *   out: k_pool       bf16 (kv_dt==0) or u8 FP8_143 (kv_dt==4) [D, block_size, n_kv, num_blocks]
 *        v_pool       bf16 (kv_dt==0) or u8 FP8_143 (kv_dt==4) [D, block_size, n_kv, num_blocks]
 *   srf[0]: D (head_dim, e.g. 64/128/256)
 *   srf[1]: n_kv
 *   srf[2]: T (total tokens in batch)
 *   srf[3]: block_size (power of 2, e.g. 16/32/64/128)
 *   srf[4]: block_shift (log2(block_size), e.g. 7 for 128)
 *   srf[5]: kv_dt (0=BF16 [default], 4=FP8_143 E4M3FN)
 *   srf[6]: k_inv_scale_bits (float bits of 1/k_scale; 0 -> 1.0f)
 *   srf[7]: v_inv_scale_bits (float bits of 1/v_scale; 0 -> 1.0f)
 * Index space: [n_kv * T, 1]
 */
void main(tensor k_in, tensor v_in, tensor slot_mapping,
	  tensor k_pool, tensor v_pool,
	  int D, int n_kv, int T, int block_size, int block_shift,
	  int kv_dt, int k_inv_scale_bits, int v_inv_scale_bits)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int block_mask = block_size - 1;
	const int n128 = (D + 127) >> 7;
	const int n256 = (D + 255) >> 8;
	const float64 fz = (float64)0.0f;
	(void)T;

	if (kv_dt == 4) {
		const float k_inv_s = k_inv_scale_bits ? go_u32_as_f32((unsigned int)k_inv_scale_bits) : 1.0f;
		const float v_inv_s = v_inv_scale_bits ? go_u32_as_f32((unsigned int)v_inv_scale_bits) : 1.0f;
		const float64 vki = (float64)k_inv_s;
		const float64 vvi = (float64)v_inv_s;
		const int64 lane  = (int64)V_LANE_ID_32;
		const uint64 ln   = V_LANE_ID_32;
		const uint64 il   = ln & 7u;
		const uint64 grp  = (ln >> 3) & 1u;
		const uint64 bsh  = ((il & 1u) << 2) | 0x80u;
		const uint64 s0u  = bsh | 0u, s1u = bsh | 1u, s2u = bsh | 2u, s3u = bsh | 3u;
		const uchar256 sh0 = *(uchar256 *)&s0u;
		const uchar256 sh1 = *(uchar256 *)&s1u;
		const uchar256 sh2 = *(uchar256 *)&s2u;
		const uchar256 sh3 = *(uchar256 *)&s3u;

		for (int work = start[0]; work < end[0]; ++work) {
			const int t = go_idiv(work, n_kv);
			const int h = work - t * n_kv;
			const int slot = *(int __global *)gen_addr((int5){t, 0, 0, 0, 0}, slot_mapping);
			if (slot < 0) continue;
			const int blk = slot >> block_shift;
			const int off = slot & block_mask;

			for (int c = 0; c < n256; ++c) {
				const int d0 = c << 8;
				const float64 k0 = v_f32_sel_less_i32_b(lane + (int64)d0,         D, v_f32_ld_tnsr_b((int5){d0,       h, t, 0, 0}, k_in), fz) * vki;
				const float64 k1 = (d0 + 64  < D) ? v_f32_sel_less_i32_b(lane + (int64)(d0 + 64),  D, v_f32_ld_tnsr_b((int5){d0 + 64,  h, t, 0, 0}, k_in), fz) * vki : fz;
				const float64 k2 = (d0 + 128 < D) ? v_f32_sel_less_i32_b(lane + (int64)(d0 + 128), D, v_f32_ld_tnsr_b((int5){d0 + 128, h, t, 0, 0}, k_in), fz) * vki : fz;
				const float64 k3 = (d0 + 192 < D) ? v_f32_sel_less_i32_b(lane + (int64)(d0 + 192), D, v_f32_ld_tnsr_b((int5){d0 + 192, h, t, 0, 0}, k_in), fz) * vki : fz;
				const uint64 kb0 = go_f32_to_fp8_143_v(go_pack_s4_from4(k0, k1, k2, k3, sh0, il, grp));
				const uint64 kb1 = go_f32_to_fp8_143_v(go_pack_s4_from4(k0, k1, k2, k3, sh1, il, grp));
				const uint64 kb2 = go_f32_to_fp8_143_v(go_pack_s4_from4(k0, k1, k2, k3, sh2, il, grp));
				const uint64 kb3 = go_f32_to_fp8_143_v(go_pack_s4_from4(k0, k1, k2, k3, sh3, il, grp));
				const uint64 kpk = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
				v_u8_st_tnsr((int5){d0, off, h, blk, 0}, k_pool, *(uchar256 *)&kpk);

				const float64 v0 = v_f32_sel_less_i32_b(lane + (int64)d0,         D, v_f32_ld_tnsr_b((int5){d0,       h, t, 0, 0}, v_in), fz) * vvi;
				const float64 v1 = (d0 + 64  < D) ? v_f32_sel_less_i32_b(lane + (int64)(d0 + 64),  D, v_f32_ld_tnsr_b((int5){d0 + 64,  h, t, 0, 0}, v_in), fz) * vvi : fz;
				const float64 v2 = (d0 + 128 < D) ? v_f32_sel_less_i32_b(lane + (int64)(d0 + 128), D, v_f32_ld_tnsr_b((int5){d0 + 128, h, t, 0, 0}, v_in), fz) * vvi : fz;
				const float64 v3 = (d0 + 192 < D) ? v_f32_sel_less_i32_b(lane + (int64)(d0 + 192), D, v_f32_ld_tnsr_b((int5){d0 + 192, h, t, 0, 0}, v_in), fz) * vvi : fz;
				const uint64 vb0 = go_f32_to_fp8_143_v(go_pack_s4_from4(v0, v1, v2, v3, sh0, il, grp));
				const uint64 vb1 = go_f32_to_fp8_143_v(go_pack_s4_from4(v0, v1, v2, v3, sh1, il, grp));
				const uint64 vb2 = go_f32_to_fp8_143_v(go_pack_s4_from4(v0, v1, v2, v3, sh2, il, grp));
				const uint64 vb3 = go_f32_to_fp8_143_v(go_pack_s4_from4(v0, v1, v2, v3, sh3, il, grp));
				const uint64 vpk = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
				v_u8_st_tnsr((int5){d0, off, h, blk, 0}, v_pool, *(uchar256 *)&vpk);
			}
		}
		return;
	}

	for (int work = start[0]; work < end[0]; ++work) {
		const int t = go_idiv(work, n_kv);
		const int h = work - t * n_kv;
		const int slot = *(int __global *)gen_addr((int5){t, 0, 0, 0, 0}, slot_mapping);
		if (slot < 0) continue;
		const int blk = slot >> block_shift;
		const int off = slot & block_mask;

		for (int c = 0; c < n128; ++c) {
			const int d0 = c << 7;
			const float64 k0 = v_f32_ld_tnsr_b((int5){d0, h, t, 0, 0}, k_in);
			const float64 k1 = (d0 + 64 < D)
				? v_f32_ld_tnsr_b((int5){d0 + 64, h, t, 0, 0}, k_in)
				: fz;
			const float128 keo = go_lin128_to_eo(k0, k1);
			v_bf16_st_tnsr((int5){d0, off, h, blk, 0}, k_pool, v_convert_f32_to_bf16_all_b(keo));

			const float64 v0 = v_f32_ld_tnsr_b((int5){d0, h, t, 0, 0}, v_in);
			const float64 v1 = (d0 + 64 < D)
				? v_f32_ld_tnsr_b((int5){d0 + 64, h, t, 0, 0}, v_in)
				: fz;
			const float128 veo = go_lin128_to_eo(v0, v1);
			v_bf16_st_tnsr((int5){d0, off, h, blk, 0}, v_pool, v_convert_f32_to_bf16_all_b(veo));
		}
	}
}
