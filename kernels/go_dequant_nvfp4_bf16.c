#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_dequant_nvfp4_bf16.c — Vectorized 24-TPC NVFP4 (E2M1 packed 2 nibbles/byte + E4M3 FP8_143
 * per-16 micro-scale + global float32 scale) -> BF16 Dequantizer for 4-DCORE MME GEMM (lookup=0).
 *
 *   t0: w_fp4   UINT8 [K_full/2, N_full]   (byte b holds lo=even col 2b, hi=odd col 2b+1)
 *   t1: w_sc    UINT8 [K_full/16, N_full]  (FP8_143 E4M3 micro-scale per 16 elements along K)
 *   t2: w_bf16  BF16  [K_tile, N_tile]     (output BF16 tile in 48 MiB SRAM or HBM)
 *
 *   srf[0]: K_tile      (multiple of 128)
 *   srf[1]: n0          (row offset into w_fp4 / w_sc)
 *   srf[2]: k0          (col offset into w_fp4 / w_sc, multiple of 128)
 *   srf[3]: gscale_bits (IEEE-754 float32 bits of global tensor scale)
 *
 * Index space: [N_tile, 1]
 */
static inline float64 go_interleave_eo64(float64 ev, float64 od, int hi_half,
					 uchar256 sh_half, uint64 ln)
{
	const float64 fz = (float64)0.0f;
	float64 ev_m, od_m;
	if (hi_half == 0) {
		ev_m = v_f32_mov_dual_group_all_b(ev, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), fz);
		od_m = v_f32_mov_dual_group_all_b(od, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), fz);
	} else {
		ev_m = v_f32_mov_dual_group_all_b(ev, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), fz);
		od_m = v_f32_mov_dual_group_all_b(od, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), fz);
	}
	const uint64 dg_odd = (ln >> 4) & 1u;
	const float64 ev_s = v_f32_sel_eq_u32_b(dg_odd, 0u, ev_m,
		v_f32_mov_group_b(ev_m, 0xffffffff, GO_GSWAP, fz));
	const float64 od_s = v_f32_sel_eq_u32_b(dg_odd, 0u, od_m,
		v_f32_mov_group_b(od_m, 0xffffffff, GO_GSWAP, fz));
	const float64 ev_sh = v_f32_shuffle_b(ev_s, sh_half, 0, fz);
	const float64 od_sh = v_f32_shuffle_b(od_s, sh_half, 0, fz);
	return v_f32_sel_eq_u32_b(ln & 1u, 0u, ev_sh, od_sh);
}

void main(tensor w_fp4, tensor w_sc, tensor w_bf16, int K_tile, int n0, int k0, int gscale_bits)
{
	const int5 start = get_index_space_offset();
	const int5 end   = start + get_index_space_size();
	const float gscale = go_u32_as_f32((unsigned int)gscale_bits);
	const uint64 ln    = V_LANE_ID_32;
	const uint64 grp8  = ln >> 3;
	const uint64 sh_u4 = ((ln >> 2) & 7u) | 0x80u;
	const uchar256 sh_div4 = *(uchar256 *)&sh_u4;
	const uint64 sh_uh = ((ln & 15u) >> 1) | 0x80u;
	const uchar256 sh_half = *(uchar256 *)&sh_uh;
	const float64 fz   = (float64)0.0f;

	for (int r = start[0]; r < end[0]; ++r) {
		const int row_in = n0 + r;
		for (int c = 0; c < K_tile; c += 512) {
			const int col_in = k0 + c;
			const uchar256 wb = v_u8_ld_tnsr_b((int5){col_in >> 1, row_in, 0, 0, 0}, w_fp4);
			const uint64   wu = *(uint64 *)&wb;

			const float64 e0 = go_fp4_e2m1_to_f32_v(wu & 0xFu);
			const float64 o0 = go_fp4_e2m1_to_f32_v((wu >> 4) & 0xFu);
			const float64 e1 = go_fp4_e2m1_to_f32_v((wu >> 8) & 0xFu);
			const float64 o1 = go_fp4_e2m1_to_f32_v((wu >> 12) & 0xFu);
			const float64 e2 = go_fp4_e2m1_to_f32_v((wu >> 16) & 0xFu);
			const float64 o2 = go_fp4_e2m1_to_f32_v((wu >> 20) & 0xFu);
			const float64 e3 = go_fp4_e2m1_to_f32_v((wu >> 24) & 0xFu);
			const float64 o3 = go_fp4_e2m1_to_f32_v((wu >> 28) & 0xFu);

			for (int dg = 0; dg < 4; ++dg) {
				const int c_off = c + (dg << 7);
				if (c_off >= K_tile) break;
				const int sc_base = (col_in + (dg << 7)) >> 4;
				float64 vsc = (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 0, row_in, 0, 0, 0}, w_sc))) * gscale);
				vsc = v_f32_sel_eq_u32_b(grp8, 1u, (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 1, row_in, 0, 0, 0}, w_sc))) * gscale), vsc);
				vsc = v_f32_sel_eq_u32_b(grp8, 2u, (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 2, row_in, 0, 0, 0}, w_sc))) * gscale), vsc);
				vsc = v_f32_sel_eq_u32_b(grp8, 3u, (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 3, row_in, 0, 0, 0}, w_sc))) * gscale), vsc);
				vsc = v_f32_sel_eq_u32_b(grp8, 4u, (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 4, row_in, 0, 0, 0}, w_sc))) * gscale), vsc);
				vsc = v_f32_sel_eq_u32_b(grp8, 5u, (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 5, row_in, 0, 0, 0}, w_sc))) * gscale), vsc);
				vsc = v_f32_sel_eq_u32_b(grp8, 6u, (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 6, row_in, 0, 0, 0}, w_sc))) * gscale), vsc);
				vsc = v_f32_sel_eq_u32_b(grp8, 7u, (float64)(go_fp8_143_to_f32_s(go_ld_u8(gen_addr((int5){sc_base + 7, row_in, 0, 0, 0}, w_sc))) * gscale), vsc);

				float64 ge0, ge1, ge2, ge3, go0, go1, go2, go3;
				if (dg == 0) {
					ge0 = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
					ge1 = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
					ge2 = v_f32_mov_dual_group_all_b(e2, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
					ge3 = v_f32_mov_dual_group_all_b(e3, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
					go0 = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
					go1 = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
					go2 = v_f32_mov_dual_group_all_b(o2, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
					go3 = v_f32_mov_dual_group_all_b(o3, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
				} else if (dg == 1) {
					ge0 = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
					ge1 = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
					ge2 = v_f32_mov_dual_group_all_b(e2, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
					ge3 = v_f32_mov_dual_group_all_b(e3, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
					go0 = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
					go1 = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
					go2 = v_f32_mov_dual_group_all_b(o2, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
					go3 = v_f32_mov_dual_group_all_b(o3, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), fz);
				} else if (dg == 2) {
					ge0 = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
					ge1 = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
					ge2 = v_f32_mov_dual_group_all_b(e2, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
					ge3 = v_f32_mov_dual_group_all_b(e3, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
					go0 = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
					go1 = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
					go2 = v_f32_mov_dual_group_all_b(o2, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
					go3 = v_f32_mov_dual_group_all_b(o3, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), fz);
				} else {
					ge0 = v_f32_mov_dual_group_all_b(e0, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
					ge1 = v_f32_mov_dual_group_all_b(e1, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
					ge2 = v_f32_mov_dual_group_all_b(e2, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
					ge3 = v_f32_mov_dual_group_all_b(e3, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
					go0 = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
					go1 = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
					go2 = v_f32_mov_dual_group_all_b(o2, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
					go3 = v_f32_mov_dual_group_all_b(o3, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), fz);
				}
				const float64 ev = go_unpack_s4_lane64(ge0, ge1, ge2, ge3, sh_div4, ln) * vsc;
				const float64 od = go_unpack_s4_lane64(go0, go1, go2, go3, sh_div4, ln) * vsc;
				const float64 l0 = go_interleave_eo64(ev, od, 0, sh_half, ln);
				const float64 l1 = go_interleave_eo64(ev, od, 1, sh_half, ln);
				v_bf16_st_tnsr((int5){c_off, r, 0, 0, 0}, w_bf16,
					v_convert_f32_to_bf16_all_b(go_lin128_to_eo(l0, l1)));
			}
		}
	}
}
