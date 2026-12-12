#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_hc_inject_scaled.c — Fused FP8 dequant scale + 4-stream hyper-connection inject (in-place safe).
 *   in : Hs     bf16 [N, 4*H]  (TPC dims [4*H, N])
 *        y      bf16 [N, H]    (TPC dims [H, N], raw MME FP8 or BF16 output)
 *        xsc    f32  [N]       (TPC dims [N], per-token activation scale; ignored if use_scale==0)
 *        ws_eo  f32  [H]       (TPC dims [H], per-channel weight scale pre-deinterleaved per 128 elems:
 *                               [even 0,2..126 | odd 1,3..127] matching v_convert_bf16_to_f32_all_b)
 *        ij     bf16 [N, 4]    (TPC dims [4, N])
 *   out: out    bf16 [N, 4*H]  (TPC dims [4*H, N]; may alias Hs)
 *   srf[0]: use_scale (1 = multiply y by xsc[n]*ws_eo, 0 = plain BF16 y)
 * Index space: [H / 128, N]
 */
void main(tensor Hs, tensor y, tensor xsc, tensor ws_eo, tensor ij, tensor out)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int H = get_dim_size(y, 0);
	const float64 fz = 0.0f;

	for (int n = start[1]; n < end[1]; ++n) {
		const float128 ij_f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, n, 0, 0, 0}, ij));
		const float64 w_ev = v_f32_mov_dual_group_all_b(
			2.0f * q4_sigmoid(ij_f.v1 * 0.25f), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
		const float64 w_od = v_f32_mov_dual_group_all_b(
			2.0f * q4_sigmoid(ij_f.v2 * 0.25f), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), fz);
		const float64 w0 = v_f32_shuffle_b(w_ev, (uchar256)(0 | 0x80), 0, fz);
		const float64 w1 = v_f32_shuffle_b(w_od, (uchar256)(0 | 0x80), 0, fz);
		const float64 w2 = v_f32_shuffle_b(w_ev, (uchar256)(1 | 0x80), 0, fz);
		const float64 w3 = v_f32_shuffle_b(w_od, (uchar256)(1 | 0x80), 0, fz);
		float64 ws_arr[4] = {w0, w1, w2, w3};

		const float xs = *(float __global *)gen_addr((int5){n, 0, 0, 0, 0}, xsc);
		const float64 xsv = (float64)xs;

		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			float128 yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, n, 0, 0, 0}, y));
			const float64 se = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, ws_eo);
			const float64 so = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, ws_eo);
			yf.v1 = (yf.v1 * xsv) * se;
			yf.v2 = (yf.v2 * xsv) * so;
			for (int s = 0; s < 4; ++s) {
				const int5 c = {s * H + col, n, 0, 0, 0};
				float128 hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, Hs));
				hf.v1 = v_f32_mac_b(yf.v1, ws_arr[s], hf.v1);
				hf.v2 = v_f32_mac_b(yf.v2, ws_arr[s], hf.v2);
				v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(hf));
			}
		}
	}
}
