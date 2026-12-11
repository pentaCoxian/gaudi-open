#include "open_math.h"
/* SPDX-License-Identifier: MIT
 * go_cpy_4d.c — General 4D strided copy + type cast (F32/F16/BF16 -> F32/F16/BF16, zero scalar stores!).
 *   dt codes: 0=F32, 1=BF16, 2=F16
 *   src tensor descriptor carries arbitrary 4D strides (in elements) matching ggml src->nb!
 *   dst tensor descriptor has contiguous dim0 (dims [d0, d1, d2, d3]) and arbitrary d1/d2/d3 strides.
 *   srf[0..3]: d0, d1, d2, d3
 *   srf[4]:    src_dt (0=F32, 1=BF16, 2=F16)
 *   srf[5]:    dst_dt (0=F32, 1=BF16, 2=F16)
 *   srf[6]:    src_contig0 (1 if src->nb[0] == elem_size, else 0 for transposed dim0)
 * Index space: [d1 * d2 * d3, 1]
 */
static inline float ld_src_scalar(tensor src, int src_dt, int off)
{
	const int5 coord = (int5){off & 65535, off >> 16, 0, 0, 0};
	if (src_dt == 0)
		return *(float __global *)gen_addr(coord, src);
	if (src_dt == 1)
		return go_bf16_to_f32_s(go_ld_u16(gen_addr(coord, src)));
	return go_fp16_to_f32_s(go_ld_u16(gen_addr(coord, src)));
}

static inline float64 ld_src_vec64(tensor src, int src_dt, int src_contig0, int d0,
				   int col, int i1, int i2, int i3,
				   int s_st0, int s_st1, int s_st2, int s_st3)
{
	const int64 lane = (int64)V_LANE_ID_32;
	if (src_contig0) {
		if (src_dt == 0)
			return v_f32_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src);
		const int base128 = col & ~127;
		float128 eo;
		if (src_dt == 1)
			eo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){base128, i1, i2, i3, 0}, src));
		else
			eo = v_convert_f16_to_f32_all_b(v_f16_ld_tnsr_b((int5){base128, i1, i2, i3, 0}, src));
		const float128 lin = go_eo_to_lin128(eo);
		return ((col & 64) == 0) ? lin.v1 : lin.v2;
	}
	float64 out = 0.0f;
	int end_c = col + 64;
	if (end_c > d0) end_c = d0;
	const int base_off = i1 * s_st1 + i2 * s_st2 + i3 * s_st3;
	for (int c = col; c < end_c; ++c) {
		const float val = ld_src_scalar(src, src_dt, base_off + c * s_st0);
		out = v_f32_sel_eq_i32_b(lane, c - col, (float64)val, out);
	}
	return out;
}

void main(tensor src, tensor dst,
	  int d0, int d1, int d2, int d3,
	  int src_dt, int dst_dt, int src_contig0,
	  int s_st0, int s_st1, int s_st2, int s_st3)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int d12 = d1 * d2;
	(void)d3;

	for (int row = start[0]; row < end[0]; ++row) {
		const int i3 = go_idiv(row, d12);
		const int rem = row - i3 * d12;
		const int i2 = go_idiv(rem, d1);
		const int i1 = rem - i2 * d1;

		if (dst_dt == 0) {
			const int n64 = (d0 + 63) >> 6;
			for (int v = 0; v < n64; ++v) {
				const int col = v << 6;
				const float64 x = ld_src_vec64(src, src_dt, src_contig0, d0, col, i1, i2, i3,
							       s_st0, s_st1, s_st2, s_st3);
				v_f32_st_tnsr((int5){col, i1, i2, i3, 0}, dst, x);
			}
		} else {
			const int n128 = (d0 + 127) >> 7;
			for (int t = 0; t < n128; ++t) {
				const int col = t << 7;
				if (src_contig0 && src_dt == dst_dt) {
					if (dst_dt == 1)
						v_bf16_st_tnsr((int5){col, i1, i2, i3, 0}, dst,
							       v_bf16_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src));
					else
						v_f16_st_tnsr((int5){col, i1, i2, i3, 0}, dst,
							      v_f16_ld_tnsr_b((int5){col, i1, i2, i3, 0}, src));
				} else {
					const float64 v0 = ld_src_vec64(src, src_dt, src_contig0, d0, col, i1, i2, i3,
									s_st0, s_st1, s_st2, s_st3);
					const float64 v1 = (col + 64 < d0)
						? ld_src_vec64(src, src_dt, src_contig0, d0, col + 64, i1, i2, i3,
							       s_st0, s_st1, s_st2, s_st3)
						: (float64)0.0f;
					const float128 eo = go_lin128_to_eo(v0, v1);
					if (dst_dt == 1)
						v_bf16_st_tnsr((int5){col, i1, i2, i3, 0}, dst, v_convert_f32_to_bf16_all_b(eo));
					else
						v_f16_st_tnsr((int5){col, i1, i2, i3, 0}, dst, v_convert_f32_to_f16_all_b(eo));
				}
			}
		}
	}
}
