/* SPDX-License-Identifier: MIT
 * k_fp8_moe_gemv.c — 256-wide native FP8 (v_f8_mac_acc32_b) indirect-expert MoE GEMV on Gaudi2.
 *   Zero expert-weight HBM copies! Reads directly from W_T[e, k, n] in HBM and writes FP32 to SRAM.
 *   Handles BOTH w13 (K=2048, N=1024, per_slot_x=0) and w2 (K=512, N=2048, per_slot_x=1),
 *   covering all 9 active slots per token (8 routed experts 0..255 + 1 shared expert 256).
 *
 *   in : ids  i32 [N_tok, 9]      (TPC dims [9, N_tok])
 *        xq   u8  [M_in, K]       (TPC dims [K, M_in], FP8 E4M3 natural order)
 *        xsc  f32 [M_in]          (TPC dims [M_in])
 *        w_T  u8  [E, K, N_out]   (TPC dims [N_out, K, E], E = 257, FP8 E4M3 natural order)
 *        ws   f32 [E, N_out]      (TPC dims [N_out, E], per-output-channel scales)
 *   out: y    f32 [S, N_out]      (TPC dims [N_out, S], S = N_tok * 9, natural FP32 in SRAM)
 *   srf[0]: per_slot_x (0 -> x_row = slot / 9; 1 -> x_row = slot)
 *
 * Index space: [N_out / 256, S]
 */
#define GSWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define F8V(V) (*(minifloat256 *)&(V))
#define F8S(W) (*(minifloat *)&(W))

#define NAT_C(K, ACC, IXL, IXH, OUT)                                                              \
	{                                                                                         \
		const float64 b_ = v_f32_mov_dual_group_all_b(ACC, 0xffffffff, K, K, K, K, MkWrA(3, 3, 3, 3), fz); \
		OUT = v_f32_shuffle_b(b_, IXL, 0, OUT);                                           \
		const float64 h_ = v_f32_mov_group_b(b_, 0xffffffff, GSWAP, fz);                  \
		OUT = v_f32_shuffle_b(h_, IXH, 0, OUT);                                           \
	}
#define NAT_REG(K, ACC, OUT)                                                                      \
	{                                                                                         \
		OUT = 0.0f;                                                                       \
		NAT_C(K, ACC.v1, xl0, xh0, OUT)                                                   \
		NAT_C(K, ACC.v2, xl1, xh1, OUT)                                                   \
		NAT_C(K, ACC.v3, xl2, xh2, OUT)                                                   \
		NAT_C(K, ACC.v4, xl3, xh3, OUT)                                                   \
	}

__local unsigned int xslm[520]; /* up to K = 2048 bytes (512 dwords) in scalar local memory */
__local__ uchar256 natix[8];

void main(tensor ids, tensor xq, tensor xsc, tensor w_T, tensor ws, tensor y, int per_slot_x)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();
	const int K = get_dim_size(xq, 0);
	const int N_out = get_dim_size(w_T, 0);
	const int n_blocks = N_out >> 8; /* 4 for w13 (1024), 8 for w2 (2048) */
	const int kw = K >> 2;
	const float64 fz = 0.0f;

	{
		const uint64 ln = V_LANE_ID_32;
		const uint64 bs = ((((ln >> 4) << 2) + ((ln & 15) >> 2)) & 7) | 0x80;
		const uint64 blo = v_u32_sel_less_u32_b(ln, 32, bs, 0);
		const uint64 bhi = v_u32_sel_less_u32_b(ln, 32, 0, bs);
		const uint64 c_ = ln & 3;
		for (int c = 0; c < 4; ++c) {
			const uint64 l = v_u32_sel_eq_u32_b(c_, c, blo, 0);
			const uint64 h = v_u32_sel_eq_u32_b(c_, c, bhi, 0);
			natix[c] = *(uchar256 *)&l;
			natix[4 + c] = *(uchar256 *)&h;
		}
	}
	const uchar256 xl0 = natix[0], xl1 = natix[1], xl2 = natix[2], xl3 = natix[3];
	const uchar256 xh0 = natix[4], xh1 = natix[5], xh2 = natix[6], xh3 = natix[7];

	/* 1D flattened index space: [S * n_blocks] so even B=1 (36 / 72 items) saturates all 24 TPCs! */
	int loaded_xrow = -1;
	for (int work = start[0]; work < end[0]; ++work) {
		const int slot = work / n_blocks;
		const int nb   = work - slot * n_blocks;
		const int tok  = slot / 9;
		const int kidx = slot - tok * 9;
		const int e = *(int __global *)gen_addr((int5){kidx, tok, 0, 0, 0}, ids);
		const int x_row = per_slot_x ? slot : tok;
		const float xs = *(float __global *)gen_addr((int5){x_row, 0, 0, 0, 0}, xsc);

		if (x_row != loaded_xrow) {
			for (int j = 0; j < kw; ++j)
				xslm[j] = *(unsigned int __global *)gen_addr((int5){j << 2, x_row, 0, 0, 0}, xq);
			loaded_xrow = x_row;
		}

		{
			const int col0 = nb << 8;
			float256 a0, a1;
			{
				const unsigned int xw = xslm[0];
				const unsigned int x0 = xw, x1 = xw >> 8, x2 = xw >> 16, x3 = xw >> 24;
				const uchar256 w0 = v_u8_ld_tnsr_b((int5){col0, 0, e, 0, 0}, w_T);
				const uchar256 w1 = v_u8_ld_tnsr_b((int5){col0, 1, e, 0, 0}, w_T);
				const uchar256 w2 = v_u8_ld_tnsr_b((int5){col0, 2, e, 0, 0}, w_T);
				const uchar256 w3 = v_u8_ld_tnsr_b((int5){col0, 3, e, 0, 0}, w_T);
				a0 = v_f8_mul_acc32_b(F8V(w0), F8S(x0));
				a1 = v_f8_mul_acc32_b(F8V(w1), F8S(x1));
				a0 = v_f8_mac_acc32_b(F8V(w2), F8S(x2), a0);
				a1 = v_f8_mac_acc32_b(F8V(w3), F8S(x3), a1);
			}
			for (int j = 1; j < kw; ++j) {
				const int k = j << 2;
				const unsigned int xw = xslm[j];
				const unsigned int x0 = xw, x1 = xw >> 8, x2 = xw >> 16, x3 = xw >> 24;
				const uchar256 w0 = v_u8_ld_tnsr_b((int5){col0, k,     e, 0, 0}, w_T);
				const uchar256 w1 = v_u8_ld_tnsr_b((int5){col0, k + 1, e, 0, 0}, w_T);
				const uchar256 w2 = v_u8_ld_tnsr_b((int5){col0, k + 2, e, 0, 0}, w_T);
				const uchar256 w3 = v_u8_ld_tnsr_b((int5){col0, k + 3, e, 0, 0}, w_T);
				a0 = v_f8_mac_acc32_b(F8V(w0), F8S(x0), a0);
				a1 = v_f8_mac_acc32_b(F8V(w1), F8S(x1), a1);
				a0 = v_f8_mac_acc32_b(F8V(w2), F8S(x2), a0);
				a1 = v_f8_mac_acc32_b(F8V(w3), F8S(x3), a1);
			}
			float256 acc;
			acc.v1 = a0.v1 + a1.v1;
			acc.v2 = a0.v2 + a1.v2;
			acc.v3 = a0.v3 + a1.v3;
			acc.v4 = a0.v4 + a1.v4;

			const float64 xsv = (float64)xs;
			float64 r0, r1, r2, r3;
			NAT_REG(0, acc, r0)
			NAT_REG(1, acc, r1)
			NAT_REG(2, acc, r2)
			NAT_REG(3, acc, r3)

			r0 = (r0 * xsv) * v_f32_ld_tnsr_b((int5){col0,       e, 0, 0, 0}, ws);
			r1 = (r1 * xsv) * v_f32_ld_tnsr_b((int5){col0 + 64,  e, 0, 0, 0}, ws);
			r2 = (r2 * xsv) * v_f32_ld_tnsr_b((int5){col0 + 128, e, 0, 0, 0}, ws);
			r3 = (r3 * xsv) * v_f32_ld_tnsr_b((int5){col0 + 192, e, 0, 0, 0}, ws);

			v_f32_st_tnsr((int5){col0,       slot, 0, 0, 0}, y, r0);
			v_f32_st_tnsr((int5){col0 + 64,  slot, 0, 0, 0}, y, r1);
			v_f32_st_tnsr((int5){col0 + 128, slot, 0, 0, 0}, y, r2);
			v_f32_st_tnsr((int5){col0 + 192, slot, 0, 0, 0}, y, r3);
		}
	}
}
