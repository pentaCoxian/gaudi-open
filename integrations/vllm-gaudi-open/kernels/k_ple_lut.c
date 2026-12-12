/* SPDX-License-Identifier: MIT
 * k_ple_lut.c — Decode raw uint8 OCP FP8 PLE codes via 256-entry BF16 LUT.
 *   in : codes  u8   [N, H]   (TPC dims [H, N], H = 2048)
 *        lut    u32  [256]    (TPC dims [256], each entry holds low 16-bit bf16 value)
 *   out: emb    bf16 [N, H]   (TPC dims [H, N])
 * Index space: [H / 128, N]
 */
__local unsigned int lut_slm[256];

void main(tensor codes, tensor lut, tensor emb)
{
	const int5 start = get_index_space_offset();
	const int5 end = start + get_index_space_size();

	for (int i = 0; i < 256; ++i)
		lut_slm[i] = *(unsigned int __global *)gen_addr((int5){i, 0, 0, 0, 0}, lut);

	for (int n = start[1]; n < end[1]; ++n) {
		for (int t = start[0]; t < end[0]; ++t) {
			const int col = t << 7;
			for (int i = 0; i < 128; i += 4) {
				const unsigned int w = *(unsigned int __global *)gen_addr((int5){col + i, n, 0, 0, 0}, codes);
				const unsigned int b0 = lut_slm[w & 0xFFu];
				const unsigned int b1 = lut_slm[(w >> 8) & 0xFFu];
				const unsigned int b2 = lut_slm[(w >> 16) & 0xFFu];
				const unsigned int b3 = lut_slm[(w >> 24) & 0xFFu];
				*(unsigned int __global *)gen_addr((int5){col + i,     n, 0, 0, 0}, emb) = b0 | (b1 << 16);
				*(unsigned int __global *)gen_addr((int5){col + i + 2, n, 0, 0, 0}, emb) = b2 | (b3 << 16);
			}
		}
	}
}
