#include "q4_math.h"
/* SPDX-License-Identifier: MIT
 * k_attn_prep_kv.c — Fused Attn FP8-dequant + Q/K RMSNorm (w1p) + Partial RoPE (rot=64) + KV cache store.
 *   in : raw       bf16 [N, 9216]            (TPC dims [9216, N]: qg[16 x 512 = 8192] | k[512] | v[512])
 *        xsc       f32  [N]                  (TPC dims [N])
 *        ws_eo     f32  [9216]               (TPC dims [9216], even/odd per 128)
 *        qn_w1p    bf16 [256]                (TPC dims [256])
 *        kn_w1p    bf16 [256]                (TPC dims [256])
 *        cos_tab   bf16 [max_pos, 64]        (TPC dims [64, max_pos])
 *        sin_tab   bf16 [max_pos, 64]        (TPC dims [64, max_pos])
 *        positions i32  [N]                  (TPC dims [N])
 *        seq_ids   i32  [N]                  (TPC dims [N])
 *   out: q_out     bf16 [N, 16, 256]         (TPC dims [256, 16, N])
 *        gate_out  bf16 [N, 16, 256]         (TPC dims [256, 16, N])
 *        k_cache   bf16 [seqs, max_len, 2, 256] (TPC dims [256, 2, max_len, seqs])
 *        v_cache   bf16 [seqs, max_len, 2, 256] (TPC dims [256, 2, max_len, seqs])
 *   srf[0]: use_scale (1 = apply xsc * ws_eo, 0 = plain BF16)
 * Index space: [18, N]  (0..15: Q head h + gate h; 16..17: KV head h-16)
 */
void main(tensor raw, tensor xsc, tensor ws_eo, tensor qn_w1p, tensor kn_w1p,
	  tensor cos_tab, tensor sin_tab, tensor positions, tensor seq_ids,
	  tensor q_out, tensor gate_out, tensor k_cache, tensor v_cache)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const float64 fz = 0.0f;
	const float64 inv256 = 1.0f / 256.0f;
	const float64 eps = 1e-6f;
	const uint64 ln = V_LANE_ID_32;

	const float128 qw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   0, 0, 0, 0}, qn_w1p));
	const float128 qw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, qn_w1p));
	const float128 kw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   0, 0, 0, 0}, kn_w1p));
	const float128 kw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, kn_w1p));

	for (int n = start[1]; n < end[1]; ++n) {
		const int pos = *(int __global *)gen_addr((int5){n, 0, 0, 0, 0}, positions);
		const int sid = *(int __global *)gen_addr((int5){n, 0, 0, 0, 0}, seq_ids);
		const float xs = *(float __global *)gen_addr((int5){n, 0, 0, 0, 0}, xsc);
		const float64 xsv = (float64)xs;

		/* Load cos/sin [0..63] into lanes 0..31 of v1 (even) and v2 (odd) */
		const float128 cosf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, pos, 0, 0, 0}, cos_tab));
		const float128 sinf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, pos, 0, 0, 0}, sin_tab));

		for (int h = start[0]; h < end[0]; ++h) {
			if (h < 16) {
				const int qbase = h << 9;
				float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){qbase,       n, 0, 0, 0}, raw));
				float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){qbase + 128, n, 0, 0, 0}, raw));
				x0.v1 = (x0.v1 * xsv) * v_f32_ld_tnsr_b((int5){qbase,       0, 0, 0, 0}, ws_eo);
				x0.v2 = (x0.v2 * xsv) * v_f32_ld_tnsr_b((int5){qbase + 64,  0, 0, 0, 0}, ws_eo);
				x1.v1 = (x1.v1 * xsv) * v_f32_ld_tnsr_b((int5){qbase + 128, 0, 0, 0, 0}, ws_eo);
				x1.v2 = (x1.v2 * xsv) * v_f32_ld_tnsr_b((int5){qbase + 192, 0, 0, 0, 0}, ws_eo);

				float64 ss = v_f32_mac_b(x0.v1, x0.v1, x0.v2 * x0.v2);
				ss = v_f32_mac_b(x1.v1, x1.v1, ss);
				ss = v_f32_mac_b(x1.v2, x1.v2, ss);
				const float64 ir = q4_rsqrt(v_f32_mac_b(q4_reduce_add(ss), inv256, eps));

				x0.v1 = (x0.v1 * ir) * qw0.v1;
				x0.v2 = (x0.v2 * ir) * qw0.v2;
				x1.v1 = (x1.v1 * ir) * qw1.v1;
				x1.v2 = (x1.v2 * ir) * qw1.v2;

				float64 h1 = v_f32_mov_dual_group_all_b(-x0.v1, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
				h1 = v_f32_mov_dual_group_all_b(x0.v1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), h1);
				float64 h2 = v_f32_mov_dual_group_all_b(-x0.v2, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
				h2 = v_f32_mov_dual_group_all_b(x0.v2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), h2);

				const float64 r1 = v_f32_mac_b(h1, sinf.v1, x0.v1 * cosf.v1);
				const float64 r2 = v_f32_mac_b(h2, sinf.v2, x0.v2 * cosf.v2);
				x0.v1 = v_f32_sel_less_u32_b(ln, 32u, r1, x0.v1);
				x0.v2 = v_f32_sel_less_u32_b(ln, 32u, r2, x0.v2);

				v_bf16_st_tnsr((int5){0,   h, n, 0, 0}, q_out, v_convert_f32_to_bf16_all_b(x0));
				v_bf16_st_tnsr((int5){128, h, n, 0, 0}, q_out, v_convert_f32_to_bf16_all_b(x1));

				const int gbase = qbase + 256;
				float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){gbase,       n, 0, 0, 0}, raw));
				float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){gbase + 128, n, 0, 0, 0}, raw));
				g0.v1 = (g0.v1 * xsv) * v_f32_ld_tnsr_b((int5){gbase,       0, 0, 0, 0}, ws_eo);
				g0.v2 = (g0.v2 * xsv) * v_f32_ld_tnsr_b((int5){gbase + 64,  0, 0, 0, 0}, ws_eo);
				g1.v1 = (g1.v1 * xsv) * v_f32_ld_tnsr_b((int5){gbase + 128, 0, 0, 0, 0}, ws_eo);
				g1.v2 = (g1.v2 * xsv) * v_f32_ld_tnsr_b((int5){gbase + 192, 0, 0, 0, 0}, ws_eo);
				v_bf16_st_tnsr((int5){0,   h, n, 0, 0}, gate_out, v_convert_f32_to_bf16_all_b(g0));
				v_bf16_st_tnsr((int5){128, h, n, 0, 0}, gate_out, v_convert_f32_to_bf16_all_b(g1));
			} else {
				const int kvh = h - 16;
				const int kbase = 8192 + (kvh << 8);
				const int vbase = 8704 + (kvh << 8);

				float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){kbase,       n, 0, 0, 0}, raw));
				float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){kbase + 128, n, 0, 0, 0}, raw));
				k0.v1 = (k0.v1 * xsv) * v_f32_ld_tnsr_b((int5){kbase,       0, 0, 0, 0}, ws_eo);
				k0.v2 = (k0.v2 * xsv) * v_f32_ld_tnsr_b((int5){kbase + 64,  0, 0, 0, 0}, ws_eo);
				k1.v1 = (k1.v1 * xsv) * v_f32_ld_tnsr_b((int5){kbase + 128, 0, 0, 0, 0}, ws_eo);
				k1.v2 = (k1.v2 * xsv) * v_f32_ld_tnsr_b((int5){kbase + 192, 0, 0, 0, 0}, ws_eo);

				float64 ss = v_f32_mac_b(k0.v1, k0.v1, k0.v2 * k0.v2);
				ss = v_f32_mac_b(k1.v1, k1.v1, ss);
				ss = v_f32_mac_b(k1.v2, k1.v2, ss);
				const float64 ir = q4_rsqrt(v_f32_mac_b(q4_reduce_add(ss), inv256, eps));

				k0.v1 = (k0.v1 * ir) * kw0.v1;
				k0.v2 = (k0.v2 * ir) * kw0.v2;
				k1.v1 = (k1.v1 * ir) * kw1.v1;
				k1.v2 = (k1.v2 * ir) * kw1.v2;

				float64 h1 = v_f32_mov_dual_group_all_b(-k0.v1, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
				h1 = v_f32_mov_dual_group_all_b(k0.v1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), h1);
				float64 h2 = v_f32_mov_dual_group_all_b(-k0.v2, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), fz);
				h2 = v_f32_mov_dual_group_all_b(k0.v2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), h2);

				const float64 r1 = v_f32_mac_b(h1, sinf.v1, k0.v1 * cosf.v1);
				const float64 r2 = v_f32_mac_b(h2, sinf.v2, k0.v2 * cosf.v2);
				k0.v1 = v_f32_sel_less_u32_b(ln, 32u, r1, k0.v1);
				k0.v2 = v_f32_sel_less_u32_b(ln, 32u, r2, k0.v2);

				v_bf16_st_tnsr((int5){0,   kvh, pos, sid, 0}, k_cache, v_convert_f32_to_bf16_all_b(k0));
				v_bf16_st_tnsr((int5){128, kvh, pos, sid, 0}, k_cache, v_convert_f32_to_bf16_all_b(k1));

				float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){vbase,       n, 0, 0, 0}, raw));
				float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){vbase + 128, n, 0, 0, 0}, raw));
				v0.v1 = (v0.v1 * xsv) * v_f32_ld_tnsr_b((int5){vbase,       0, 0, 0, 0}, ws_eo);
				v0.v2 = (v0.v2 * xsv) * v_f32_ld_tnsr_b((int5){vbase + 64,  0, 0, 0, 0}, ws_eo);
				v1.v1 = (v1.v1 * xsv) * v_f32_ld_tnsr_b((int5){vbase + 128, 0, 0, 0, 0}, ws_eo);
				v1.v2 = (v1.v2 * xsv) * v_f32_ld_tnsr_b((int5){vbase + 192, 0, 0, 0, 0}, ws_eo);
				v_bf16_st_tnsr((int5){0,   kvh, pos, sid, 0}, v_cache, v_convert_f32_to_bf16_all_b(v0));
				v_bf16_st_tnsr((int5){128, kvh, pos, sid, 0}, v_cache, v_convert_f32_to_bf16_all_b(v1));
			}
		}
	}
}
