/* SPDX-License-Identifier: MIT
 * gd2_tpc_util.h — Clean multi-dimensional TPC tensor descriptor & 24-TPC + 4-DCORE MME sync helpers.
 */
#ifndef GD2_TPC_UTIL_H
#define GD2_TPC_UTIL_H

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "gd2.h"
#include "gd2_mme.h"

#define GD2_TPC_CFG_FP8_143_BIAS 0xD64u

static inline void gd2_tensor_nd(struct gd2_tpc_tensor *t, uint64_t base,
				 enum gd2_tensor_dtype dt,
				 uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3)
{
	memset(t, 0, sizeof(*t));
	t->base_addr_low  = (uint32_t)base;
	t->base_addr_high = (uint32_t)(base >> 32);
	t->tensor_config  = gd2_tensor_config(dt, 0xF, 3);
	uint32_t dims[5] = { d0 ? d0 : 1u, d1 ? d1 : 1u, d2 ? d2 : 1u, d3 ? d3 : 1u, 1u };
	uint64_t stride = 1;
	for (int i = 0; i < 5; i++) {
		t->dim[i].size   = dims[i];
		t->dim[i].stride = (uint32_t)stride;
		t->dim_size_stride_high[i] = (uint32_t)((stride >> 32) << 16);
		stride *= dims[i];
	}
}

/* Fence RDATA address for TPC core c or MME pair p (dcore = p*2), Lower CP (slot 0) or Upper CP (slot 4). */
static inline uint64_t gd2_tpc_fence_addr(unsigned core, unsigned fence_id, unsigned slot)
{
	return gd2_tpc_qm_base(core) + GD2_QM_CP_FENCE0_RDATA +
	       (uint64_t)fence_id * 0x14ull + (uint64_t)slot * 4ull;
}

static inline uint64_t gd2_mme_fence_addr(unsigned pair, unsigned fence_id, unsigned slot)
{
	return GD2_MME_QM_BASE(pair * 2u) + GD2_QM_CP_FENCE0_RDATA +
	       (uint64_t)fence_id * 0x14ull + (uint64_t)slot * 4ull;
}

/* Emit a TPC launch onto cb (assuming icache_base is already set on this core if !set_icache). */
static inline void gd2_emit_tpc_launch(struct gd2_cb *cb,
				       const struct gd2_tpc_desc *d,
				       const struct gd2_tpc_desc *prev,
				       uint64_t kernel_va,
				       bool set_icache,
				       bool inv_icache)
{
	if (set_icache) {
		gd2_pk_wreg32(cb, GD2_ENGINE_CFG_BLOCK_OFF + GD2_TPC_CFG_ICACHE_BASE_LO,
			      (uint32_t)(kernel_va & 0xFFFFFFFFu), false, false);
		gd2_pk_wreg32(cb, GD2_ENGINE_CFG_BLOCK_OFF + GD2_TPC_CFG_ICACHE_BASE_HI,
			      (uint32_t)(kernel_va >> 32), true, false);
	}
	if (!prev) {
		gd2_pk_tpc_desc(cb, d);
	} else {
		uint32_t nb = gd2_pk_tpc_desc_diff(cb, d, prev);
		if (nb)
			gd2_pk_nop(cb, true, true);
	}
	uint32_t cmd = GD2_TPC_CMD_DCACHE_INVALIDATE |
		       GD2_TPC_CMD_LCACHE_INVALIDATE |
		       GD2_TPC_CMD_TCACHE_INVALIDATE |
		       (inv_icache ? GD2_TPC_CMD_ICACHE_INVALIDATE : 0u);
	gd2_pk_wreg32(cb, GD2_ENGINE_CFG_BLOCK_OFF + GD2_TPC_CFG_TPC_CMD, cmd, false, true);
	gd2_pk_wreg32(cb, GD2_ENGINE_CFG_BLOCK_OFF + GD2_TPC_CFG_TPC_EXECUTE, 1u, false, false);
}

#endif /* GD2_TPC_UTIL_H */
