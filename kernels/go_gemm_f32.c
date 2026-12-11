#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_gemm_f32.c — Exact 24-TPC FP32 Batched GEMM (NT: C[n, m, b2, b3] = sum_k A[k, n, j2, j3] * B[k, m, b2, b3]).
 *   Matches ggml GGML_OP_MUL_MAT(src0=A, src1=B) with full 3D/4D GQA broadcast (r2 = b2/a2, r3 = b3/a3)!
 *   Also supports F16/BF16 A (KV cache!) with F32 B directly in FP32 accumulation (zero extra cast!).
 *   in : A    f32/bf16/f16 [K, N, a2, a3]  (ggml src0: ne0=K, ne1=N, ne2=a2, ne3=a3)
 *        B    f32          [K, M, b2, b3]  (ggml src1: ne0=K, ne1=M, ne2=b2, ne3=b3)
 *   out: C    f32          [N, M, b2, b3]  (ggml dst : ne0=N, ne1=M, ne2=b2, ne3=b3)
 *   srf[0..2]: K, N, M
 *   srf[3..4]: a2, a3
 *   srf[5..6]: b2, b3
 *   srf[7]:    a_dt (0=F32, 1=BF16, 2=F16)
 * Index space: [N_blks * M * b2 * b3, 1] where N_blks = ceil(N / 64)
 */
void main(tensor A, tensor B, tensor C,
	  int K, int N, int M, int a2, int a3, int b2, int b3, int a_dt)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int nblks = (N + 63) >> 6;
	const int r2 = go_idiv(b2, a2);
	const int r3 = go_idiv(b3, a3);
	const int mb = M * nblks;
	const int b2mb = b2 * mb;
	const int nk = (K + 63) >> 6;
	const int64 lane = (int64)V_LANE_ID_32;
	(void)b3;

	for (int work = start[0]; work < end[0]; ++work) {
		const int i3 = go_idiv(work, b2mb);
		const int rem1 = work - i3 * b2mb;
		const int i2 = go_idiv(rem1, mb);
		const int rem2 = rem1 - i2 * mb;
		const int m = go_idiv(rem2, nblks);
		const int nb = rem2 - m * nblks;
		const int n0 = nb << 6;
		int n1 = n0 + 64;
		if (n1 > N) n1 = N;

		const int j2 = go_idiv(i2, r2);
		const int j3 = go_idiv(i3, r3);

		float64 out = 0.0f;
		for (int n = n0; n < n1; ++n) {
			float64 acc = 0.0f;
			for (int vk = 0; vk < nk; ++vk) {
				const int k0 = vk << 6;
				const float64 vb = v_f32_ld_tnsr_b((int5){k0, m, i2, i3, 0}, B);
				float64 va;
				if (a_dt == 0) {
					va = v_f32_ld_tnsr_b((int5){k0, n, j2, j3, 0}, A);
				} else {
					const int base128 = k0 & ~127;
					float128 eo;
					if (a_dt == 1)
						eo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){base128, n, j2, j3, 0}, A));
					else
						eo = v_convert_f16_to_f32_all_b(v_f16_ld_tnsr_b((int5){base128, n, j2, j3, 0}, A));
					const float128 lin = go_eo_to_lin128(eo);
					va = ((k0 & 64) == 0) ? lin.v1 : lin.v2;
				}
				const float64 prod = v_f32_sel_less_i32_b(k0 + lane, K, va * vb, (float64)0.0f);
				acc = acc + prod;
			}
			const float64 sum_v = go_reduce_add(acc);
			out = v_f32_sel_eq_i32_b(lane, n - n0, sum_v, out);
		}
		v_f32_st_tnsr((int5){n0, m, i2, i3, 0}, C, out);
	}
}
