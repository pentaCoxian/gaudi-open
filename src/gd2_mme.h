/* SPDX-License-Identifier: MIT
 *
 * gd2_mme.h — Gaudi2 MME hardware register layout & 728-byte architectural descriptor.
 * Auto-generated from the open habanalabs kernel driver register headers
 * (/usr/src/habanalabs-1.24.1-482/drivers/accel/habanalabs/include/gaudi2/asic_reg/).
 */
#ifndef GD2_MME_H
#define GD2_MME_H

#include <stdint.h>

#ifndef GD2_CFG_BASE
#define GD2_CFG_BASE                    0x1000007FF8000000ull
#endif

/* 4 DCORE MMEs, spaced 0x200000 apart. Master/slave pairs: (0,1) and (2,3). */
#define GD2_NUM_MME                     4
#define GD2_MME0_QM_OFF                 0x40CA000ull
#define GD2_MME0_CTRL_LO_OFF            0x40CB000ull
#define GD2_MME_DCORE_STRIDE            0x200000ull
#define GD2_MME_QM_BASE(dcore)          (GD2_CFG_BASE + GD2_MME0_QM_OFF + (uint64_t)(dcore) * GD2_MME_DCORE_STRIDE)
#define GD2_MME_CTRL_LO_BASE(dcore)     (GD2_CFG_BASE + GD2_MME0_CTRL_LO_OFF + (uint64_t)(dcore) * GD2_MME_DCORE_STRIDE)

/* Proven on silicon (p_mme_tpc_sync): direct host hl_cs_chunk (Lower CP) polls fence slot 0;
 * device-resident HBM CB launched via CP_DMA (Upper CP) polls fence slot 4. */
#define GD2_QM_CP_FENCE_SLOT_LOWER      0u
#define GD2_QM_CP_FENCE_SLOT_UPPER      4u

/* WREG32 / WREG_BULK offsets inside the MME engine's 64 KB region (CTRL_LO at +0xB000). */
#define GD2_MME_REG_ARCH_STATUS         0xB000u
#define GD2_MME_REG_CMD                 0xB004u
#define GD2_MME_REG_DESC_BASE           0xB008u
#define GD2_MME_DESC_DWORDS             182u
#define GD2_MME_DESC_BYTES              728u

/* CMD register (0xB004) bits from dcore0_mme_ctrl_lo_masks.h */
#define GD2_MME_CMD_AGU_IN_MASK         0x001Fu
#define GD2_MME_CMD_EU                  (1u << 5)
#define GD2_MME_CMD_AP                  (1u << 6)
#define GD2_MME_CMD_AGU_COUT_MASK       (3u << 7)
#define GD2_MME_CMD_COPY_AND_INC        (1u << 9)
#define GD2_MME_CMD_DESC_SEL(s)         (((uint32_t)(s) & 3u) << 10)
#define GD2_MME_CMD_MASK_IDLE_IND       (1u << 12)
#define GD2_MME_CMD_AGU_OUT1_FROM_0_DW0 (1u << 13)
#define GD2_MME_CMD_AGU_OUT1_FROM_0_DW14 (1u << 14)
#define GD2_MME_CMD_NULL_DESC           (1u << 15)

/* ARCH_SYNC_OBJ_DW0 (0xB148) bits */
#define GD2_MME_SO_SIGNAL_MASK0(m)      ((uint32_t)(m) & 0x3Fu)
#define GD2_MME_SO_SIGNAL_EN0           (1u << 6)
#define GD2_MME_SO_SIGNAL_MASK1(m)      (((uint32_t)(m) & 0x3Fu) << 8)
#define GD2_MME_SO_SIGNAL_EN1           (1u << 14)
#define GD2_MME_SO_MASTER_WAIT_SLAVE    (1u << 15)
#define GD2_MME_SO_SLAVE_SEND_MASTER    (1u << 16)
#define GD2_MME_SO_SLAVE_SIGNAL_EN      (1u << 17)
#define GD2_MME_SO_SLAVE0_USE_SLV_ADR   (1u << 18)
#define GD2_MME_SO_SLAVE1_USE_SLV_ADR   (1u << 19)
#define GD2_MME_SO_SLAVE0_MSTR_PLUS4    (1u << 20)
#define GD2_MME_SO_SLAVE1_MSTR_PLUS4    (1u << 21)

struct gd2_mme_tensor {
	uint32_t valid_elements[5];
	uint32_t loop_stride[5];
	uint32_t roi_size[4];
	uint32_t spatial_strides[4];
	uint32_t start_offset[4];
};

struct gd2_mme_agu {
	uint32_t roi_base_offset[5];
};

/* Exact 728-byte hardware descriptor mapped at CTRL_LO + 0x008 .. + 0x2DC. */
struct gd2_mme_desc {
	/* +0x008: ARCH_BASE_ADDR (8 dwords) */
	uint32_t base_cout1_lo, base_cout1_hi;
	uint32_t base_cout0_lo, base_cout0_hi;
	uint32_t base_a_lo,     base_a_hi;
	uint32_t base_b_lo,     base_b_hi;

	/* +0x028: ARCH_NON_TENSOR_START (6 dwords) */
	uint32_t brains_lo;
	uint32_t brains_hi;
	uint32_t header_lo;
	uint32_t header_hi;
	uint32_t eus_master;
	uint32_t eus_slave;

	/* +0x040: ARCH_TENSOR_A / B / COUT (66 dwords) */
	struct gd2_mme_tensor tensor_a;
	struct gd2_mme_tensor tensor_b;
	struct gd2_mme_tensor tensor_cout;

	/* +0x148: ARCH_SYNC_OBJ (5 dwords) */
	uint32_t sync_obj_dw0;
	uint32_t sync_obj_addr0;
	uint32_t sync_obj_val0;
	uint32_t sync_obj_addr1;
	uint32_t sync_obj_val1;

	/* +0x15C: ARCH_AGU_IN0..4 master & slave (50 dwords) */
	struct gd2_mme_agu agu_in0_master;
	struct gd2_mme_agu agu_in0_slave;
	struct gd2_mme_agu agu_in1_master;
	struct gd2_mme_agu agu_in1_slave;
	struct gd2_mme_agu agu_in2_master;
	struct gd2_mme_agu agu_in2_slave;
	struct gd2_mme_agu agu_in3_master;
	struct gd2_mme_agu agu_in3_slave;
	struct gd2_mme_agu agu_in4_master;
	struct gd2_mme_agu agu_in4_slave;

	/* +0x224: ARCH_A_SS / ARCH_B_SS (2 dwords) */
	uint32_t a_ss;
	uint32_t b_ss;

	/* +0x22C: ARCH_AGU_COUT0..1 master & slave (20 dwords) */
	struct gd2_mme_agu agu_cout0_master;
	struct gd2_mme_agu agu_cout0_slave;
	struct gd2_mme_agu agu_cout1_master;
	struct gd2_mme_agu agu_cout1_slave;

	/* +0x27C: ARCH_COUT_SS (1 dword) */
	uint32_t cout_ss;

	/* +0x280: ARCH_NON_TENSOR_END (24 dwords) */
	uint32_t conv_kernel_size_minus_1;
	uint32_t conv_lo;
	uint32_t conv_hi;
	uint32_t outer_loop;
	uint32_t num_iterations_minus_1;
	uint32_t sb_repeat;
	uint32_t fp8_bias;
	uint32_t rate_limiter;
	uint32_t user_data;
	uint32_t perf_evt_in;
	uint32_t perf_evt_out;
	uint32_t pcu;
	uint32_t slave_sync_obj0_addr;
	uint32_t slave_sync_obj1_addr;
	uint32_t power_loop;
	uint32_t spare_master[4];
	uint32_t spare_slave[4];
	uint32_t wkl_id;
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct gd2_mme_tensor) == 88, "gd2_mme_tensor size");
_Static_assert(sizeof(struct gd2_mme_agu) == 20, "gd2_mme_agu size");
_Static_assert(sizeof(struct gd2_mme_desc) == 728, "gd2_mme_desc must be 728 bytes (182 dwords)");
#endif

static inline uint32_t gd2_mme_queue_id(int dcore, int stream)
{
	/* Matches GAUDI2_QUEUE_ID_DCORE{0..3}_MME_0_{0..3} in habanalabs_accel.h */
	static const uint32_t base[4] = { 16u, 56u, 92u, 128u };
	return base[dcore & 3] + (uint32_t)(stream & 3);
}

#endif /* GD2_MME_H */
