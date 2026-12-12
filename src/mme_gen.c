/* SPDX-License-Identifier: MIT
 *
 * mme_gen.c — Clean-room Gaudi2 MME descriptor compiler (libgaudi-mme).
 *
 * Implements the hardware specification documented in docs/gaudi2-mme-spec.md.
 */
#include "mme_gen.h"
#include <stdio.h>
#include <string.h>

static inline uint32_t ceil_div(uint32_t a, uint32_t b)
{
	return (a + b - 1u) / b;
}

static inline uint32_t align_up(uint32_t a, uint32_t b)
{
	return ceil_div(a, b) * b;
}

static inline uint32_t loop_sel(uint32_t da, uint32_t db, uint32_t dc)
{
	return (da & 7u) | ((db & 7u) << 3) | ((dc & 7u) << 6);
}

static void fill_tensor_dims(struct gd2_mme_tensor *t,
			     uint32_t fcd, uint32_t total_2d, uint32_t total_3d,
			     uint32_t roi0, uint32_t roi1, uint32_t roi2,
			     uint32_t sp0,
			     uint32_t ls0, uint32_t ls1, uint32_t ls2)
{
	t->valid_elements[0] = fcd;
	t->valid_elements[1] = total_2d;
	t->valid_elements[2] = total_3d;
	t->valid_elements[3] = total_3d;
	t->valid_elements[4] = total_3d;

	t->loop_stride[0] = ls0;
	t->loop_stride[1] = ls1;
	t->loop_stride[2] = ls2;
	t->loop_stride[3] = total_3d;
	t->loop_stride[4] = total_3d;

	t->roi_size[0] = roi0;
	t->roi_size[1] = roi1;
	t->roi_size[2] = roi2;
	t->roi_size[3] = total_3d;

	t->spatial_strides[0] = sp0;
	t->spatial_strides[1] = total_2d;
	t->spatial_strides[2] = total_3d;
	t->spatial_strides[3] = total_3d;

	memset(t->start_offset, 0, sizeof(t->start_offset));
}

/* Build ONE descriptor covering a sub-box of a (possibly batched) GEMM.
 *
 * Supports:
 *  - Standard 1D tiling (L0=N with A-reuse, or L1=M with B-reuse)
 *  - 2D M-inner / N-outer macro-tiling (swap_mn=true: L0=M, L1=N, HEADER_HIGH=0x02010000)
 *    with B-SB reuse (k_bytes<=4096) or 2D dual A+B SB reuse (k_bytes<=2048, m<=4, n<=4)
 *  - On-chip K-chunked accumulation (accum_en=true adds onto EU accumulator; store_en=false
 *    suppresses COUT HBM write so intermediate K-chunks never touch HBM!)
 */
static int build_tile_desc(const struct mme_gemm_cfg *cfg,
			   enum mme_geom geom,
			   uint32_t m_off, uint32_t m_len,
			   uint32_t n_off, uint32_t n_len,
			   uint32_t k_off, uint32_t k_len,
			   uint32_t b_off, uint32_t b_len,
			   uint64_t base_c_override,
			   uint32_t sob_idx,
			   bool swap_mn, bool accum_en, bool store_en,
			   struct gd2_mme_desc *d)
{
	memset(d, 0, sizeof(*d));

	const uint32_t elem_in  = mme_dtype_bytes(cfg->dt_in);
	const uint32_t elem_out = mme_dtype_bytes(cfg->dt_out);
	const bool is_fp8_in    = (elem_in == 1);
	const bool tA           = cfg->trans_a;
	const bool tB           = cfg->trans_b;
	const uint32_t B_tot    = (cfg->batch > 1) ? cfg->batch : 1u;

	const uint32_t M_full = cfg->M;
	const uint32_t N_full = cfg->N;
	const uint32_t K_full = cfg->K;

	const uint32_t tile_m = (geom == MME_GEOM_1X4) ? 128u : 256u;
	const uint32_t tile_n = (geom == MME_GEOM_1X4) ? 512u : 256u;

	const uint32_t m_tiles = ceil_div(m_len, tile_m);
	const uint32_t n_tiles = ceil_div(n_len, tile_n);
	if (m_tiles == 0 || n_tiles == 0 || m_tiles > 256 || n_tiles > 256 || b_len == 0 || b_len > 256)
		return -1;
	if (!swap_mn && m_tiles > 1 && n_tiles > 1)
		return -2; /* 2D tiling requires swap_mn=true */

	/* Pad K to 16-byte transposer granularity (FP8: 16, BF16/FP16: 8, FP32: 4).
	 * VALID_ELEMENTS[0] holds exact unpadded k_len so OOB elements read as 0. */
	const uint32_t k_gran = 16u / elem_in;
	const uint32_t k_pad  = align_up(k_len, k_gran);

	/* Advance base pointers for b_off and k_off (and m_off when contiguous row-major). */
	uint64_t a_batch_elems = (uint64_t)M_full * K_full;
	uint64_t b_batch_elems = (uint64_t)K_full * N_full;
	uint64_t c_batch_elems = (uint64_t)M_full * N_full;

	uint64_t a_off_elems = (uint64_t)b_off * a_batch_elems;
	uint64_t b_off_elems = (uint64_t)b_off * b_batch_elems;
	uint64_t c_off_elems = (uint64_t)b_off * c_batch_elems;

	/* Apply k_off cleanly via base pointer shift */
	if (!tA) a_off_elems += k_off;
	else     a_off_elems += (uint64_t)k_off * M_full;
	if (!tB) b_off_elems += (uint64_t)k_off * N_full;
	else     b_off_elems += k_off;

	/* Apply m_off via base pointer shift when !tA (A is [M,K], C is [M,N]),
	 * keeping A/C bounds tightly clamped to m_len rows! */
	uint32_t m_eff_total = M_full;
	uint32_t m_agu_off   = m_off;
	if (!tA && B_tot == 1) {
		a_off_elems += (uint64_t)m_off * K_full;
		c_off_elems += (uint64_t)m_off * N_full;
		m_eff_total  = m_len;
		m_agu_off    = 0;
	}

	uint64_t va_a = cfg->base_a + a_off_elems * elem_in;
	uint64_t va_b = cfg->base_b + b_off_elems * elem_in;
	uint64_t va_c = (base_c_override ? base_c_override : cfg->base_c) + c_off_elems * elem_out;

	d->base_a_lo     = (uint32_t)(va_a & 0xFFFFFFFFu);
	d->base_a_hi     = (uint32_t)(va_a >> 32);
	d->base_b_lo     = (uint32_t)(va_b & 0xFFFFFFFFu);
	d->base_b_hi     = (uint32_t)(va_b >> 32);
	d->base_cout0_lo = (uint32_t)(va_c & 0xFFFFFFFFu);
	d->base_cout0_hi = (uint32_t)(va_c >> 32);
	d->base_cout1_lo = (uint32_t)(va_c & 0xFFFFFFFFu);
	d->base_cout1_hi = (uint32_t)(va_c >> 32);

	/* ---- Control words: HEADER, BRAINS, EUS ---- */
	uint32_t geom_bits = (geom == MME_GEOM_1X4) ? 0x007E0800u : 0x006C8800u;
	if (!store_en)
		geom_bits &= ~0x00400000u; /* clear storeEn0 bit 22 for intermediate K-chunks */
	uint32_t trans_bits = (tA ? 0u : 1u) | (tB ? 2u : 0u) | (accum_en ? 0x80u : 0u);
	d->header_lo = (((uint32_t)cfg->dt_out & 0xFu) << 28) |
		       (((uint32_t)cfg->dt_in  & 0xFu) << 24) |
		       geom_bits | trans_bits;
	d->header_hi = swap_mn ? 0x02010000u : 0x01020000u;

	if (geom == MME_GEOM_1X4) {
		d->eus_master = 0x10759C3Fu;
		d->eus_slave  = 0x10359CBFu;
	} else {
		d->eus_master = 0x6F8D807Du;
		d->eus_slave  = 0x6B0FC07Du;
	}

	/* Hardware SB (Shared Buffer) capacity guard & 2D dual SB reuse */
	const uint32_t k_bytes = k_pad * elem_in;
	uint32_t br_a = 0xC0u, br_b = 0xC0u;
	uint32_t sb_rep = 0u;
	if (swap_mn) {
		/* M-inner (L0 = m_tiles), N-outer (L1 = n_tiles)
		 * Hardware SB A-buffer holds m_tiles * k_bytes <= 4096 B (e.g., 4x1024B or 2x2048B). */
		bool reuse_b_l0 = (m_tiles > 1) && (k_bytes <= 4096u);
		bool reuse_a_l1 = (n_tiles > 1) && (m_tiles * k_bytes <= 4096u) &&
				  (m_tiles <= 4u) && (n_tiles <= 4u) && reuse_b_l0;
		if (reuse_b_l0) br_b |= 0x01u; /* B stays in SB across L0 (M-tiles) */
		if (reuse_a_l1) br_a |= 0x02u; /* A stays in SB across L1 (N-tiles) */
		if (reuse_a_l1) {
			/* 2D dual SB reuse (matches 0x01030302 / 0x01030101):
			 * byte0=n_tiles-1, byte1=m_tiles-1, byte2=0x03, byte3=0x01 */
			sb_rep = ((n_tiles - 1u) & 0xFFu) |
				 (((m_tiles - 1u) & 0xFFu) << 8) |
				 (0x03u << 16) | (0x01u << 24);
		} else if (reuse_b_l0) {
			sb_rep = ((m_tiles - 1u) & 0xFFu) << 8;
		}
	} else {
		bool reuse_a = (n_tiles > 1) && (k_bytes <= 2048u);
		bool reuse_b = (m_tiles > 1) && (k_bytes <= 4096u);
		if (reuse_a) br_a |= 0x01u; /* L0 skips A */
		if (reuse_b) br_b |= 0x02u; /* L1 skips B */
		sb_rep = (reuse_a ? ((n_tiles - 1u) & 0xFFu) : 0u) |
			 (reuse_b ? (((m_tiles - 1u) & 0xFFu) << 8) : 0u);
	}
	uint32_t br_out = store_en ? 0xC0C0u : 0x0000u;
	d->brains_lo  = br_a | (br_b << 8) | (br_out << 16);
	d->brains_hi  = tA ? 0x00C0C0C0u : 0x00C2C0C0u;

	/* ---- Tensor A & A AGUs ---- */
	uint32_t a_2d = m_eff_total * K_full;
	uint32_t a_3d = a_2d * b_len;
	uint32_t a_rows_this = (m_tiles > 1) ? tile_m : m_len;
	uint32_t m_padded_rows = a_rows_this;
	if (!tA) {
		/* A is [B, M, K] row-major; K is FCD (dim0), M is dim1.
		 * Note: valid_elements[0] = k_len (supports split-K cleanly while row stride stays K_full!). */
		if (geom == MME_GEOM_1X4) {
			/* 2-way row interleave: IN0_M (even rows), IN0_S (odd rows), max 64 each = 128 rows */
			uint32_t a_ss = ceil_div(a_rows_this, 2u);
			if (a_ss > 64u) a_ss = 64u;
			m_padded_rows = a_ss * 2u;
			uint32_t a_valid1 = (m_eff_total > 0) ? ((m_eff_total - 1u) * K_full + k_len) : 0u;
			uint32_t a_roi1 = (m_tiles > 1 ? m_eff_total : m_padded_rows) * K_full;
			fill_tensor_dims(&d->tensor_a,
					 k_len, a_valid1, a_3d,
					 k_pad, a_roi1, a_3d,
					 2u * K_full,
					 0u, tile_m * K_full, (uint32_t)a_batch_elems);
			d->agu_in0_master.roi_base_offset[1] = m_agu_off * K_full;
			d->agu_in0_slave.roi_base_offset[1]  = (m_agu_off + 1u) * K_full;
			d->a_ss = a_ss - 1u;
		} else {
			/* 2x2: 4-way row interleave across IN0_M, IN0_S, IN4_M, IN4_S (64 rows each = 256) */
			uint32_t a_ss = ceil_div(a_rows_this, 4u);
			if (a_ss > 64u) a_ss = 64u;
			m_padded_rows = a_ss * 4u;
			uint32_t a_valid1 = (m_eff_total > 0) ? ((m_eff_total - 1u) * K_full + k_len) : 0u;
			uint32_t a_roi1 = (m_tiles > 1 ? m_eff_total : m_padded_rows) * K_full;
			fill_tensor_dims(&d->tensor_a,
					 k_len, a_valid1, a_3d,
					 k_pad, a_roi1, a_3d,
					 4u * K_full,
					 0u, tile_m * K_full, (uint32_t)a_batch_elems);
			d->agu_in0_master.roi_base_offset[1] = (m_agu_off + 0u) * K_full;
			d->agu_in0_slave.roi_base_offset[1]  = (m_agu_off + 1u) * K_full;
			d->agu_in4_master.roi_base_offset[1] = (m_agu_off + 2u) * K_full;
			d->agu_in4_slave.roi_base_offset[1]  = (m_agu_off + 3u) * K_full;
			d->a_ss = a_ss - 1u;
		}
	} else {
		/* tA=1: A is [B, K, M] row-major; M is FCD (dim0), K is dim1. (2x2 geometry) */
		uint32_t a_valid1 = k_len * M_full;
		uint32_t a_roi1   = k_pad * M_full;
		fill_tensor_dims(&d->tensor_a,
				 M_full, a_valid1, a_3d,
				 64u, a_roi1, a_3d,
				 M_full,
				 tile_m, 0u, (uint32_t)a_batch_elems);
		d->agu_in0_master.roi_base_offset[0] = m_agu_off + 0u;
		d->agu_in4_master.roi_base_offset[0] = m_agu_off + 64u;
		d->agu_in0_slave.roi_base_offset[0]  = m_agu_off + 128u;
		d->agu_in4_slave.roi_base_offset[0]  = m_agu_off + 192u;
		d->a_ss = k_pad - 1u;
	}

	/* ---- Tensor B & B AGUs ---- */
	uint32_t b_2d = K_full * N_full;
	uint32_t b_3d = b_2d * b_len;
	if (!tB) {
		/* B is [B, K, N] row-major; N is FCD (dim0), K is dim1. */
		uint32_t b_valid1 = k_len * N_full;
		uint32_t b_roi1   = k_pad * N_full;
		if (geom == MME_GEOM_1X4) {
			/* 1x4 wide: 8 B AGUs (IN2/3/4/1 master + slave), 64 cols each = 512 cols */
			if (!is_fp8_in) {
				fill_tensor_dims(&d->tensor_b,
						 N_full, b_valid1, b_3d,
						 64u, b_roi1, b_3d,
						 N_full,
						 tile_n, 0u, (uint32_t)b_batch_elems);
				d->agu_in2_master.roi_base_offset[0] = n_off + 0u;
				d->agu_in3_master.roi_base_offset[0] = n_off + 64u;
				d->agu_in4_master.roi_base_offset[0] = n_off + 128u;
				d->agu_in1_master.roi_base_offset[0] = n_off + 192u;
				d->agu_in2_slave.roi_base_offset[0]  = n_off + 256u;
				d->agu_in3_slave.roi_base_offset[0]  = n_off + 320u;
				d->agu_in4_slave.roi_base_offset[0]  = n_off + 384u;
				d->agu_in1_slave.roi_base_offset[0]  = n_off + 448u;
				d->b_ss = k_pad - 1u;
			} else {
				/* FP8 NN in 1x4: 128B cacheline = 128 FP8 elems, 2-way K interleave per 128 cols */
				fill_tensor_dims(&d->tensor_b,
						 N_full, b_valid1, b_3d,
						 128u, b_roi1, b_3d,
						 2u * N_full,
						 tile_n, 0u, (uint32_t)b_batch_elems);
				d->agu_in2_master.roi_base_offset[0] = n_off + 0u;
				d->agu_in3_master.roi_base_offset[0] = n_off + 0u;
				d->agu_in3_master.roi_base_offset[1] = N_full;
				d->agu_in4_master.roi_base_offset[0] = n_off + 128u;
				d->agu_in1_master.roi_base_offset[0] = n_off + 128u;
				d->agu_in1_master.roi_base_offset[1] = N_full;
				d->agu_in2_slave.roi_base_offset[0]  = n_off + 256u;
				d->agu_in3_slave.roi_base_offset[0]  = n_off + 256u;
				d->agu_in3_slave.roi_base_offset[1]  = N_full;
				d->agu_in4_slave.roi_base_offset[0]  = n_off + 384u;
				d->agu_in1_slave.roi_base_offset[0]  = n_off + 384u;
				d->agu_in1_slave.roi_base_offset[1]  = N_full;
				d->b_ss = ceil_div(k_pad, 2u) - 1u;
			}
		} else {
			/* 2x2: 4 B AGUs (IN2_M, IN3_M, IN2_S, IN3_S) -> 256 cols */
			if (!is_fp8_in) {
				fill_tensor_dims(&d->tensor_b,
						 N_full, b_valid1, b_3d,
						 64u, b_roi1, b_3d,
						 N_full,
						 tile_n, 0u, (uint32_t)b_batch_elems);
				d->agu_in2_master.roi_base_offset[0] = n_off + 0u;
				d->agu_in3_master.roi_base_offset[0] = n_off + 64u;
				d->agu_in2_slave.roi_base_offset[0]  = n_off + 128u;
				d->agu_in3_slave.roi_base_offset[0]  = n_off + 192u;
				d->b_ss = k_pad - 1u;
			} else {
				/* FP8 NN in 2x2: 128 cols per AGU, IN2=even K rows, IN3=odd K rows */
				fill_tensor_dims(&d->tensor_b,
						 N_full, b_valid1, b_3d,
						 128u, b_roi1, b_3d,
						 2u * N_full,
						 tile_n, 0u, (uint32_t)b_batch_elems);
				d->agu_in2_master.roi_base_offset[0] = n_off + 0u;
				d->agu_in3_master.roi_base_offset[0] = n_off + 0u;
				d->agu_in3_master.roi_base_offset[1] = N_full;
				d->agu_in2_slave.roi_base_offset[0]  = n_off + 128u;
				d->agu_in3_slave.roi_base_offset[0]  = n_off + 128u;
				d->agu_in3_slave.roi_base_offset[1]  = N_full;
				d->b_ss = ceil_div(k_pad, 2u) - 1u;
			}
		}
	} else {
		/* tB=1: B is [B, N, K] row-major; K is FCD (dim0), N is dim1.
		 * Identical layout for ALL dtypes (FP8, BF16, FP16, FP32)! */
		uint32_t b_valid1 = (N_full > 0) ? ((N_full - 1u) * K_full + k_len) : 0u;
		fill_tensor_dims(&d->tensor_b,
				 k_len, b_valid1, b_3d,
				 k_pad, b_2d, b_3d,
				 K_full,
				 0u, tile_n * K_full, (uint32_t)b_batch_elems);
		if (geom == MME_GEOM_1X4) {
			d->agu_in2_master.roi_base_offset[1] = (n_off + 0u)   * K_full;
			d->agu_in3_master.roi_base_offset[1] = (n_off + 64u)  * K_full;
			d->agu_in4_master.roi_base_offset[1] = (n_off + 128u) * K_full;
			d->agu_in1_master.roi_base_offset[1] = (n_off + 192u) * K_full;
			d->agu_in2_slave.roi_base_offset[1]  = (n_off + 256u) * K_full;
			d->agu_in3_slave.roi_base_offset[1]  = (n_off + 320u) * K_full;
			d->agu_in4_slave.roi_base_offset[1]  = (n_off + 384u) * K_full;
			d->agu_in1_slave.roi_base_offset[1]  = (n_off + 448u) * K_full;
		} else {
			d->agu_in2_master.roi_base_offset[1] = (n_off + 0u)   * K_full;
			d->agu_in3_master.roi_base_offset[1] = (n_off + 64u)  * K_full;
			d->agu_in2_slave.roi_base_offset[1]  = (n_off + 128u) * K_full;
			d->agu_in3_slave.roi_base_offset[1]  = (n_off + 192u) * K_full;
		}
		d->b_ss = 63u;
	}

	/* ---- Tensor COUT & COUT AGUs ---- */
	uint32_t c_2d = m_eff_total * N_full;
	uint32_t c_3d = c_2d * b_len;
	/* Clamp valid_elements[0] to n_off + n_len so Pair 0 never overwrites Pair 1's columns! */
	uint32_t c_valid_n = n_off + n_len;
	if (c_valid_n > N_full) c_valid_n = N_full;
	uint32_t c_roi0 = (n_tiles == 1 && n_len < 256u) ? n_len : 256u;
	uint32_t c_roi1 = (m_tiles > 1 ? m_eff_total : m_padded_rows) * N_full;

	if (geom == MME_GEOM_1X4) {
		/* 1x4 wide: COUT drains all m_padded_rows = 2*(a_ss+1) rows produced by EU;
		 * VALID_ELEMENTS_1 masks off any extra padded row! */
		fill_tensor_dims(&d->tensor_cout,
				 c_valid_n, c_2d, c_3d,
				 c_roi0, c_roi1, c_3d,
				 N_full,
				 tile_n, tile_m * N_full, (uint32_t)c_batch_elems);
		d->agu_cout0_master.roi_base_offset[0] = n_off + 0u;
		d->agu_cout0_master.roi_base_offset[1] = m_agu_off * N_full;
		d->agu_cout1_master.roi_base_offset[0] = n_off + 128u;
		d->agu_cout1_master.roi_base_offset[1] = m_agu_off * N_full;
		d->agu_cout0_slave.roi_base_offset[0]  = n_off + 256u;
		d->agu_cout0_slave.roi_base_offset[1]  = m_agu_off * N_full;
		d->agu_cout1_slave.roi_base_offset[0]  = n_off + 384u;
		d->agu_cout1_slave.roi_base_offset[1]  = m_agu_off * N_full;
		d->cout_ss = m_padded_rows - 1u;
	} else if (!tA) {
		/* 2x2 with !tA: 2-way row interleave (master=even, slave=odd);
		 * EU produces m_padded_rows = 4*(a_ss+1), so COUT drains m_padded_rows/2 per AGU! */
		uint32_t c_ss = m_padded_rows / 2u;
		if (c_ss > 128u) c_ss = 128u;
		fill_tensor_dims(&d->tensor_cout,
				 c_valid_n, c_2d, c_3d,
				 c_roi0, c_roi1, c_3d,
				 2u * N_full,
				 tile_n, tile_m * N_full, (uint32_t)c_batch_elems);
		d->agu_cout0_master.roi_base_offset[0] = n_off + 0u;
		d->agu_cout0_master.roi_base_offset[1] = (m_agu_off + 0u) * N_full;
		d->agu_cout1_master.roi_base_offset[0] = n_off + 128u;
		d->agu_cout1_master.roi_base_offset[1] = (m_agu_off + 0u) * N_full;
		d->agu_cout0_slave.roi_base_offset[0]  = n_off + 0u;
		d->agu_cout0_slave.roi_base_offset[1]  = (m_agu_off + 1u) * N_full;
		d->agu_cout1_slave.roi_base_offset[0]  = n_off + 128u;
		d->agu_cout1_slave.roi_base_offset[1]  = (m_agu_off + 1u) * N_full;
		d->cout_ss = c_ss - 1u;
	} else {
		/* 2x2 with tA=1: non-interleaved (master=rows 0..127, slave=rows 128..255) */
		uint32_t c_ss = (a_rows_this > 128u) ? 128u : a_rows_this;
		fill_tensor_dims(&d->tensor_cout,
				 c_valid_n, c_2d, c_3d,
				 c_roi0, c_2d, c_3d,
				 N_full,
				 tile_n, tile_m * N_full, (uint32_t)c_batch_elems);
		d->agu_cout0_master.roi_base_offset[0] = n_off + 0u;
		d->agu_cout0_master.roi_base_offset[1] = m_agu_off * N_full;
		d->agu_cout1_master.roi_base_offset[0] = n_off + 128u;
		d->agu_cout1_master.roi_base_offset[1] = m_agu_off * N_full;
		d->agu_cout0_slave.roi_base_offset[0]  = n_off + 0u;
		d->agu_cout0_slave.roi_base_offset[1]  = (m_agu_off + 128u) * N_full;
		d->agu_cout1_slave.roi_base_offset[0]  = n_off + 128u;
		d->agu_cout1_slave.roi_base_offset[1]  = (m_agu_off + 128u) * N_full;
		d->cout_ss = c_ss - 1u;
	}

	/* ---- 5-level loop engine & SB_REPEAT ---- */
	uint32_t l_n = loop_sel(5u, tB ? 1u : 0u, 0u);  /* N-tile loop */
	uint32_t l_m = loop_sel(tA ? 0u : 1u, 5u, 1u);  /* M-tile loop */
	uint32_t l0  = swap_mn ? l_m : l_n;
	uint32_t l1  = swap_mn ? l_n : l_m;
	uint32_t c0  = swap_mn ? (m_tiles - 1u) : (n_tiles - 1u);
	uint32_t c1  = swap_mn ? (n_tiles - 1u) : (m_tiles - 1u);
	uint32_t l2  = (b_len > 1) ? loop_sel(2u, 2u, 2u) : loop_sel(5u, 5u, 2u);
	uint32_t l3  = loop_sel(5u, 5u, 3u);
	uint32_t l4  = loop_sel(5u, 5u, 4u);

	d->conv_kernel_size_minus_1 = (c0 & 0xFFu) |
				      ((c1 & 0xFFu) << 8) |
				      (((b_len - 1u) & 0xFFu) << 16);
	d->conv_lo  = l0 | (l1 << 16);
	d->conv_hi  = l2 | (l3 << 16);
	d->outer_loop = l4;
	d->num_iterations_minus_1 = 0u;
	d->sb_repeat = sb_rep;

	/* ---- FP8 / FP16 exponent bias & rate limiter ---- */
	uint32_t ba = (cfg->bias_a   >= 0) ? (uint32_t)cfg->bias_a   : mme_default_bias(cfg->dt_in);
	uint32_t bb = (cfg->bias_b   >= 0) ? (uint32_t)cfg->bias_b   : mme_default_bias(cfg->dt_in);
	uint32_t bc = (cfg->bias_out >= 0) ? (uint32_t)cfg->bias_out : mme_default_bias(cfg->dt_out);
	d->fp8_bias = (ba & 0xFu) | ((bb & 0xFu) << 4) | ((bc & 0xFu) << 8);
	d->rate_limiter = 0x00040404u;

	/* ---- Completion Sync Object (master waits slave, master signals SOB on store) ---- */
	uint32_t sob_off = (uint32_t)(GD2_SM0_CFG_OFF + 4u * sob_idx);
	d->sync_obj_dw0         = store_en ? 0x0001BF7Fu : 0x0001BF3Fu;
	d->sync_obj_addr0       = sob_off;
	d->sync_obj_val0        = GD2_SOB_INC(1);
	d->sync_obj_addr1       = sob_off;
	d->sync_obj_val1        = GD2_SOB_INC(1);
	d->slave_sync_obj0_addr = sob_off;
	d->slave_sync_obj1_addr = sob_off;

	return 0;
}

static int append_box_descs(const struct mme_gemm_cfg *cfg,
			    enum mme_geom geom,
			    struct mme_pair_prog *prog,
			    uint32_t m_off, uint32_t m_len,
			    uint32_t n_off, uint32_t n_len,
			    uint32_t k_off, uint32_t k_len,
			    uint32_t b_off, uint32_t b_len,
			    uint64_t base_c_override,
			    uint32_t sob_idx)
{
	const uint32_t tile_m = (geom == MME_GEOM_1X4) ? 128u : 256u;
	const uint32_t tile_n = (geom == MME_GEOM_1X4) ? 512u : 256u;
	const uint32_t elem_in = mme_dtype_bytes(cfg->dt_in);
	const uint32_t m_tiles = ceil_div(m_len, tile_m);
	const uint32_t n_tiles = ceil_div(n_len, tile_n);
	const uint32_t k_bytes = k_len * elem_in;

	/* 1. Single-tile or 1D tiling (fits cleanly in 1 descriptor) */
	if ((m_tiles == 1 || n_tiles == 1) && m_tiles <= 256 && n_tiles <= 256 && b_len <= 256) {
		if (prog->n_descs >= MME_MAX_DESCS_PER_PAIR) return -3;
		return build_tile_desc(cfg, geom, m_off, m_len, n_off, n_len,
				       k_off, k_len, b_off, b_len,
				       base_c_override, sob_idx,
				       false, false, true,
				       &prog->descs[prog->n_descs++]);
	}

	/* 2. Large compute-bound 2D tiling (2x2 geometry, !tA, B=1):
	 *    (a) If k_bytes > 4096 (e.g. 4096x4096x4096 BF16): K-chunked on-chip accumulation
	 *        over 2x2 macro-tiles (512x512 = 4 EU accumulators) with 2D dual SB reuse!
	 *    (b) If k_bytes <= 4096 (e.g. 4096x4096x4096 FP8 or K<=2048 BF16): M-inner 2D macro-tiles
	 *        (4 M-tiles x 4 N-tiles) with 4x B-SB reuse (and 2D dual SB reuse when k_bytes<=2048)! */
	if (geom == MME_GEOM_2X2 && !cfg->trans_a && b_len == 1 && m_tiles >= 2 && n_tiles >= 2) {
		if (k_bytes > 4096u || (elem_in == 1 && k_bytes > 2048u && m_len >= 1024u && n_len >= 1024u)) {
			/* K-chunked on-chip accumulation: 512x512 macro-tiles (2x2 tiles = 4 EU accumulators)
			 * with 2D dual A+B SB reuse (k_bytes_chunk = 2048 B -> m_tiles*2048 = 4096 B <= 4096 B)! */
			const uint32_t k_chunk = 2048u / elem_in; /* 1024 BF16, 2048 FP8 */
			const uint32_t macro_m = 2u * tile_m;     /* 512 */
			const uint32_t macro_n = 2u * tile_n;     /* 512 */
			for (uint32_t ms = 0; ms < m_len; ms += macro_m) {
				uint32_t ml = (m_len - ms < macro_m) ? (m_len - ms) : macro_m;
				for (uint32_t ns = 0; ns < n_len; ns += macro_n) {
					uint32_t nl = (n_len - ns < macro_n) ? (n_len - ns) : macro_n;
					for (uint32_t ks = 0; ks < k_len; ks += k_chunk) {
						uint32_t kl = (k_len - ks < k_chunk) ? (k_len - ks) : k_chunk;
						bool is_first = (ks == 0);
						bool is_last  = (ks + kl >= k_len);
						if (prog->n_descs >= MME_MAX_DESCS_PER_PAIR) return -3;
						int rc = build_tile_desc(cfg, geom,
									 m_off + ms, ml,
									 n_off + ns, nl,
									 k_off + ks, kl,
									 b_off, b_len,
									 base_c_override, sob_idx,
									 true, !is_first, is_last,
									 &prog->descs[prog->n_descs++]);
						if (rc) return rc;
					}
				}
			}
			return 0;
		} else {
			/* Single-pass K with 2D dual A+B SB reuse whenever m_tiles * k_bytes <= 4096 B:
			 *  - k_bytes <= 1024: 4 M-tiles (1024) x 4 N-tiles (1024) -> 4x A+B dual reuse
			 *  - k_bytes <= 2048: 2 M-tiles (512)  x 4 N-tiles (1024) -> 2x B + 4x A dual reuse!
			 *  - k_bytes <= 4096: 4 M-tiles (1024) x 8 N-tiles (2048) -> 4x B reuse */
			const uint32_t max_m_dual = (k_bytes > 0 && k_bytes <= 2048u) ? (4096u / k_bytes) : 4u;
			const uint32_t m_fac = (max_m_dual >= 4u) ? 4u : ((max_m_dual >= 2u) ? 2u : 4u);
			const uint32_t macro_m = m_fac * tile_m;
			const uint32_t macro_n = (k_bytes <= 2048u ? 4u : 8u) * tile_n;
			for (uint32_t ms = 0; ms < m_len; ms += macro_m) {
				uint32_t ml = (m_len - ms < macro_m) ? (m_len - ms) : macro_m;
				for (uint32_t ns = 0; ns < n_len; ns += macro_n) {
					uint32_t nl = (n_len - ns < macro_n) ? (n_len - ns) : macro_n;
					if (prog->n_descs >= MME_MAX_DESCS_PER_PAIR) return -3;
					int rc = build_tile_desc(cfg, geom,
								 m_off + ms, ml,
								 n_off + ns, nl,
								 k_off, k_len,
								 b_off, b_len,
								 base_c_override, sob_idx,
								 true, false, true,
								 &prog->descs[prog->n_descs++]);
					if (rc) return rc;
				}
			}
			return 0;
		}
	}

	/* 3. General 2D fallback: chain M-tiles as separate diff descriptors */
	for (uint32_t ms = 0; ms < m_len; ms += tile_m) {
		uint32_t ml = (m_len - ms < tile_m) ? (m_len - ms) : tile_m;
		for (uint32_t ns = 0; ns < n_len; ns += tile_n * 256u) {
			uint32_t nl = (n_len - ns < tile_n * 256u) ? (n_len - ns) : (tile_n * 256u);
			if (prog->n_descs >= MME_MAX_DESCS_PER_PAIR) return -3;
			int rc = build_tile_desc(cfg, geom,
						 m_off + ms, ml,
						 n_off + ns, nl,
						 k_off, k_len,
						 b_off, b_len,
						 base_c_override, sob_idx,
						 false, false, true,
						 &prog->descs[prog->n_descs++]);
			if (rc) return rc;
		}
	}
	return 0;
}

int mme_plan_gemm(const struct mme_gemm_cfg *cfg, struct mme_plan *plan)
{
	if (!cfg || !plan || cfg->M == 0 || cfg->N == 0 || cfg->K == 0)
		return -1;
	plan->n_pairs = 0;
	plan->actual_split_k = 1;
	plan->k_split_point = 0;
	plan->pair[0].n_descs = 0;
	plan->pair[1].n_descs = 0;

	const uint32_t B = (cfg->batch > 1) ? cfg->batch : 1u;

	/* Geometry brain: 1x4 wide shines for skinny/decode shapes (M <= 128, N > 256, !trans_a). */
	enum mme_geom geom = cfg->geom;
	if (geom == MME_GEOM_AUTO) {
		if (!cfg->trans_a && cfg->M <= 128u && cfg->N > 256u)
			geom = MME_GEOM_1X4;
		else
			geom = MME_GEOM_2X2;
	}
	if (geom == MME_GEOM_1X4 && cfg->trans_a)
		geom = MME_GEOM_2X2;
	plan->chosen_geom = geom;

	const uint32_t tile_m = (geom == MME_GEOM_1X4) ? 128u : 256u;
	const uint32_t tile_n = (geom == MME_GEOM_1X4) ? 512u : 256u;

	plan->pair[0].dcore    = 0;
	plan->pair[0].queue_id = gd2_mme_queue_id(0, 0);
	plan->pair[1].dcore    = 2;
	plan->pair[1].queue_id = gd2_mme_queue_id(2, 0);

	/* Split-K across Pair 0 & Pair 1 (for skinny decode GEMMs) */
	if (cfg->split_k == 2 && cfg->force_pairs != 1 && cfg->base_c_split != 0 && cfg->K >= 128u) {
		uint32_t k_gran = (mme_dtype_bytes(cfg->dt_in) == 1) ? 128u : 64u;
		uint32_t k0 = align_up(cfg->K / 2u, k_gran);
		if (k0 < cfg->K) {
			plan->n_pairs = 2;
			plan->actual_split_k = 2;
			plan->k_split_point = k0;
			int rc0 = append_box_descs(cfg, geom, &plan->pair[0],
						   0, cfg->M, 0, cfg->N, 0, k0, 0, B,
						   cfg->base_c, cfg->sob_pair0);
			int rc1 = append_box_descs(cfg, geom, &plan->pair[1],
						   0, cfg->M, 0, cfg->N, k0, cfg->K - k0, 0, B,
						   cfg->base_c_split, cfg->sob_pair1);
			return rc0 ? rc0 : rc1;
		}
	}

	plan->actual_split_k = 1;

	/* Decide whether to split across 2 MME pairs (all 4 DCOREs) */
	bool use_two = (cfg->force_pairs != 1);

	/* 1. Batch split */
	if (use_two && B >= 2u) {
		uint32_t b0 = B / 2u;
		plan->n_pairs = 2;
		int rc0 = append_box_descs(cfg, geom, &plan->pair[0],
					   0, cfg->M, 0, cfg->N, 0, cfg->K, 0, b0,
					   cfg->base_c, cfg->sob_pair0);
		int rc1 = append_box_descs(cfg, geom, &plan->pair[1],
					   0, cfg->M, 0, cfg->N, 0, cfg->K, b0, B - b0,
					   cfg->base_c, cfg->sob_pair1);
		return rc0 ? rc0 : rc1;
	}

	/* 2. Spatial N split (prefer when N > tile_n and N >= M, or in 1x4 wide when N > 256) */
	uint32_t n_split_thresh = (geom == MME_GEOM_1X4) ? 256u : tile_n;
	if (use_two && cfg->N > n_split_thresh && (cfg->N >= cfg->M || cfg->M <= tile_m)) {
		/* Align split point to 256 (or 128) cols for full AGU alignment */
		uint32_t n_align = (geom == MME_GEOM_1X4 && cfg->N >= 1024u) ? 512u : 256u;
		uint32_t n0 = align_up(cfg->N / 2u, n_align);
		if (n0 >= cfg->N) n0 = align_up(cfg->N / 2u, 128u);
		if (n0 < cfg->N) {
			plan->n_pairs = 2;
			int rc0 = append_box_descs(cfg, geom, &plan->pair[0],
						   0, cfg->M, 0, n0, 0, cfg->K, 0, B,
						   cfg->base_c, cfg->sob_pair0);
			int rc1 = append_box_descs(cfg, geom, &plan->pair[1],
						   0, cfg->M, n0, cfg->N - n0, 0, cfg->K, 0, B,
						   cfg->base_c, cfg->sob_pair1);
			return rc0 ? rc0 : rc1;
		}
	}

	/* 3. Spatial M split (when M > tile_m) */
	if (use_two && cfg->M > tile_m) {
		uint32_t m0 = align_up(cfg->M / 2u, tile_m);
		if (m0 >= cfg->M) m0 = tile_m;
		if (m0 < cfg->M) {
			plan->n_pairs = 2;
			int rc0 = append_box_descs(cfg, geom, &plan->pair[0],
						   0, m0, 0, cfg->N, 0, cfg->K, 0, B,
						   cfg->base_c, cfg->sob_pair0);
			int rc1 = append_box_descs(cfg, geom, &plan->pair[1],
						   m0, cfg->M - m0, 0, cfg->N, 0, cfg->K, 0, B,
						   cfg->base_c, cfg->sob_pair1);
			return rc0 ? rc0 : rc1;
		}
	}

	/* 4. Single-pair execution (fits in 1 tile on Pair 0) */
	plan->n_pairs = 1;
	return append_box_descs(cfg, geom, &plan->pair[0],
				0, cfg->M, 0, cfg->N, 0, cfg->K, 0, B,
				cfg->base_c, cfg->sob_pair0);
}

static void emit_mme_desc_diff(struct gd2_cb *cb,
			       const struct gd2_mme_desc *cur,
			       const struct gd2_mme_desc *prev)
{
	const uint32_t *v = (const uint32_t *)cur;
	const uint32_t *p = prev ? (const uint32_t *)prev : NULL;
	const unsigned npairs = GD2_MME_DESC_DWORDS / 2u; /* 91 qwords */

	if (!p) {
		gd2_pk_wreg_bulk(cb, GD2_MME_REG_DESC_BASE, v, npairs, true, false);
		return;
	}

	/* Emit minimal WREG_BULK runs over changed 64-bit register pairs */
	unsigned i = 0;
	while (i < npairs) {
		if (v[2 * i] == p[2 * i] && v[2 * i + 1] == p[2 * i + 1]) {
			i++;
			continue;
		}
		unsigned start = i;
		while (i < npairs && (v[2 * i] != p[2 * i] || v[2 * i + 1] != p[2 * i + 1]))
			i++;
		uint16_t reg_off = (uint16_t)(GD2_MME_REG_DESC_BASE + start * 8u);
		gd2_pk_wreg_bulk(cb, reg_off, &v[2 * start], i - start, true, false);
	}
}

uint32_t mme_emit_pair_cb(struct gd2_cb *cb, const struct mme_pair_prog *prog,
			  uint32_t sob_idx, bool zero_sob)
{
	if (!cb || !prog || prog->n_descs <= 0)
		return 0;

	uint32_t start_sz = gd2_cb_size(cb);
	if (zero_sob)
		gd2_pk_msg_long(cb, gd2_sob_addr(sob_idx), 0, true, false);

	for (int i = 0; i < prog->n_descs; i++) {
		emit_mme_desc_diff(cb, &prog->descs[i], i > 0 ? &prog->descs[i - 1] : NULL);
		/* COPY_AND_INC | all AGUs/EU/AP; engine barrier on last launch */
		bool last = (i == prog->n_descs - 1);
		gd2_pk_wreg32(cb, GD2_MME_REG_CMD, 0x000003FFu, true, last);
	}
	gd2_pk_nop(cb, true, true);
	return gd2_cb_size(cb) - start_sz;
}

uint32_t mme_emit_pair_cb_chained(struct gd2_cb *cb, const struct mme_pair_prog *prog,
				  struct gd2_mme_desc *prev_desc, bool *has_prev,
				  bool is_last)
{
	if (!cb || !prog || prog->n_descs <= 0)
		return 0;

	uint32_t start_sz = gd2_cb_size(cb);
	for (int i = 0; i < prog->n_descs; i++) {
		const struct gd2_mme_desc *prev = (has_prev && *has_prev) ? prev_desc : NULL;
		emit_mme_desc_diff(cb, &prog->descs[i], prev);
		bool last = is_last && (i == prog->n_descs - 1);
		gd2_pk_wreg32(cb, GD2_MME_REG_CMD, 0x000003FFu, true, last);
		if (prev_desc && has_prev) {
			*prev_desc = prog->descs[i];
			*has_prev = true;
		}
	}
	if (is_last)
		gd2_pk_nop(cb, true, true);
	return gd2_cb_size(cb) - start_sz;
}
