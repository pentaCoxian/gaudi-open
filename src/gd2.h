/* SPDX-License-Identifier: MIT
 *
 * gd2.h - minimal raw-ioctl access to a Gaudi2 through the habanalabs kernel
 * driver. No SynapseAI, no libscal, no hl-thunk library: only the uAPI header
 * and the public register/packet layout.
 *
 * Phase 0 spike code. Header-only on purpose.
 *
 * Layout facts come from:
 *   - /opt/habanalabs/src/hl-thunk/include (MIT): uAPI, packets, registers
 *   - third_party/SynapseAI_Core (MIT): Gaudi2 TPC descriptor and launch order
 */
#ifndef GD2_H
#define GD2_H

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>

#include <drm/habanalabs_accel.h>

/* ------------------------------------------------------------------ */
/* Address map                                                         */
/* ------------------------------------------------------------------ */

/* All mm* register offsets in the vendor headers are relative to this. */
#define GD2_CFG_BASE			0x1000007FF8000000ull

/* DCORE0 TPC0 blocks. TPCs are 0x10000 apart, DCOREs 0x200000 apart. */
#define GD2_TPC0_CFG_BASE		0x1000007FFC00B000ull
#define GD2_TPC_STRIDE			0x10000ull
#define GD2_DCORE_STRIDE		0x200000ull
#define GD2_TPCS_PER_DCORE		6
#define GD2_NUM_TPC			24

/* Offsets inside a TPC CFG block (from dcore0_tpc0_cfg_*regs.h). */
#define GD2_TPC_CFG_QM_TENSOR_0		0x5DC	/* 16 tensors x 0x50 */
#define GD2_TPC_CFG_QM_SYNC_OBJECT	0xADC	/* message, addr */
#define GD2_TPC_CFG_QM_KERNEL_BASE	0xAE4
#define GD2_TPC_CFG_QM_DESC_END		0xBB8
#define GD2_TPC_CFG_STATUS		0xD84
#define GD2_TPC_CFG_TPC_CMD		0xD94
#define GD2_TPC_CFG_TPC_EXECUTE		0xD98
#define GD2_TPC_CFG_ICACHE_BASE_LO	0xDA0
#define GD2_TPC_CFG_ICACHE_BASE_HI	0xDA4
#define GD2_TPC_CFG_INTR_CAUSE		0xDB4

/* WREG32/WREG_BULK offsets are 16-bit offsets inside the engine's 64 KB
 * region, which starts at the QM DCCM block (CFG block is at +0xB000). */
#define GD2_ENGINE_CFG_BLOCK_OFF	0xB000

/* DCORE0 sync manager objects. */
#define GD2_SM0_OBJS_BASE		0x1000007FFC100000ull
#define GD2_SM0_CFG_OFF			(GD2_SM0_OBJS_BASE - GD2_CFG_BASE)
#define GD2_SM_SOB_OBJ			0x0000	/* 8192 x 4 */
#define GD2_SM_MON_PAY_ADDRL		0x8000	/* 2048 x 4 */
#define GD2_SM_MON_PAY_ADDRH		0xA000
#define GD2_SM_MON_PAY_DATA		0xC000
#define GD2_SM_MON_ARM			0xE000
#define GD2_SM_MON_CONFIG		0x10000
#define GD2_SM_MON_STATUS		0x12000

/* TPC QM block (the CFG block above sits at +0x1000 in the same engine
 * region). QMAN packet offsets are relative to this base. */
#define GD2_TPC0_QM_BASE		0x1000007FFC00A000ull

/* PDMA QM blocks, same layout as the TPC QM (CFG_BASE-relative offsets
 * 0x4C8A000 / 0x4C9A000 from the kernel driver's register headers). */
#define GD2_PDMA0_QM_BASE		(GD2_CFG_BASE + 0x4C8A000ull)
#define GD2_PDMA1_QM_BASE		(GD2_CFG_BASE + 0x4C9A000ull)

/* CP fence registers of a QM, one register per CP (stream), 4 B apart, and
 * one pair per fence id (0..3), 0x14 apart. The kernel driver's wait-CB
 * builder pairs a monitor's payload write to CP_FENCE{n}_RDATA[stream] ("the
 * increment value for fence n": the write increments the counter) with a
 * fence packet of the same id, whose CP stalls until CP_FENCE{n}_CNT[stream]
 * reaches the packet's target and then subtracts the packet's dec (kernel
 * driver gaudi2_gen_wait_cb / gaudi2_add_fence_pkt, QM_FENCE2_OFFSET). Our
 * queues run stream 0, fence id 0.
 *
 * Which entry a fence packet actually polls is NOT the packet's stream
 * arithmetic: the fence bisect (probes/p_b1_fence3.c, card-20261203-222553)
 * released a stalled id-2 fence ONLY through the fifth entry — single writes
 * to CNT_2_4 / RDATA_2_4, columns all-CNT_*_4, rows all-CNT_2_*; streams
 * 0..3 stuck in 15+ runs across fresh queues and device sessions. The CP
 * that executes our stream-0 CSes fences on entry 4. PDMA_1_0's fence,
 * probed the same way, released through entry 0 (fence3 v21) — the slot is
 * a property of the queue type, not a stream we can choose. */
#define GD2_QM_CP_FENCE0_RDATA		0x290
#define GD2_QM_CP_FENCE0_CNT		0x2E0
#define GD2_QM_CP_FENCE_SLOT_TPC	4	/* polled entry of a TPC QM */
#define GD2_QM_CP_FENCE_SLOT_PDMA	0	/* probed: PDMA_1_0 */

/* TPC command bits. */
#define GD2_TPC_CMD_ICACHE_INVALIDATE	(1u << 0)
#define GD2_TPC_CMD_DCACHE_INVALIDATE	(1u << 1)
#define GD2_TPC_CMD_LCACHE_INVALIDATE	(1u << 2)
#define GD2_TPC_CMD_TCACHE_INVALIDATE	(1u << 3)
#define GD2_TPC_CMD_ICACHE_PREFETCH_64K	(1u << 4)
#define GD2_TPC_CMD_ICACHE_PREFETCH_32K	(1u << 5)

/* Sync-object write: bit 31 = increment, low 15 bits = value. */
#define GD2_SOB_INC(v)			(0x80000000u | ((v) & 0x7FFF))

/* ------------------------------------------------------------------ */
/* TPC descriptor (written as one block at QM_TENSOR_0)                */
/* ------------------------------------------------------------------ */

enum gd2_tensor_dtype {
	GD2_DT_INT8 = 0, GD2_DT_INT16 = 1, GD2_DT_INT32 = 2,
	GD2_DT_UINT8 = 3, GD2_DT_UINT16 = 4, GD2_DT_UINT32 = 5,
	GD2_DT_BF16 = 6, GD2_DT_FP32 = 7, GD2_DT_FP16 = 8,
};

struct gd2_tpc_tensor {			/* 0x50 bytes */
	uint32_t base_addr_low;
	uint32_t base_addr_high;
	uint32_t padding_value;
	uint32_t tensor_config;
	struct { uint32_t size, stride; } dim[5];
	uint32_t pref_stride;
	uint32_t dim_size_stride_high[5];
};

struct gd2_tpc_desc {			/* 0x5DC bytes = 375 dwords */
	struct gd2_tpc_tensor tensor[16];
	uint32_t so_message;
	uint32_t so_addr;
	uint32_t kernel_base_low;
	uint32_t kernel_base_high;
	struct { uint32_t base, size; } tid[5];
	uint32_t kernel_config;
	uint32_t kernel_id;
	uint32_t power_loop;
	uint32_t srf[32];
	uint32_t kernel_id_inc;
	uint32_t tid_base_size_high[5];
};

#ifdef __cplusplus
static_assert(sizeof(struct gd2_tpc_tensor) == 0x50, "tensor desc size");
static_assert(sizeof(struct gd2_tpc_desc) ==
	      GD2_TPC_CFG_QM_DESC_END - GD2_TPC_CFG_QM_TENSOR_0, "tpc desc size");
#else
_Static_assert(sizeof(struct gd2_tpc_tensor) == 0x50, "tensor desc size");
_Static_assert(sizeof(struct gd2_tpc_desc) ==
	       GD2_TPC_CFG_QM_DESC_END - GD2_TPC_CFG_QM_TENSOR_0, "tpc desc size");
#endif

static inline uint32_t gd2_tensor_config(enum gd2_tensor_dtype dt,
					 unsigned valid_dim_mask,
					 unsigned last_dim)
{
	return (dt & 0xF) | ((valid_dim_mask & 0x1F) << 8) |
	       ((last_dim & 0x7) << 16);
}

/* small_vlm:1 aso_evict_l0:1 num_valid_srfs:6 rd_rate:8 wr_rate:8 irf32:1 */
static inline uint32_t gd2_kernel_config(bool small_vlm)
{
	return (small_vlm ? 1u : 0u) | (1u << 1) | (32u << 2) |
	       (0x8u << 8) | (0x6u << 16) | (1u << 24);
}

static inline void gd2_tensor_1d(struct gd2_tpc_tensor *t, uint64_t base,
				 enum gd2_tensor_dtype dt, uint32_t elems)
{
	uint32_t stride = 1;

	memset(t, 0, sizeof(*t));
	t->base_addr_low = (uint32_t)base;
	t->base_addr_high = (uint32_t)(base >> 32);
	t->tensor_config = gd2_tensor_config(dt, 0xF, 3);
	for (int d = 0; d < 5; d++) {
		t->dim[d].size = d == 0 ? elems : 1;
		t->dim[d].stride = stride;
		stride *= t->dim[d].size;
	}
}

/* ------------------------------------------------------------------ */
/* QMAN packets                                                        */
/* ------------------------------------------------------------------ */

enum {
	GD2_PKT_WREG_32 = 0x1, GD2_PKT_WREG_BULK = 0x2, GD2_PKT_MSG_LONG = 0x3,
	GD2_PKT_MSG_SHORT = 0x4, GD2_PKT_CP_DMA = 0x5, GD2_PKT_FENCE = 0x8,
	GD2_PKT_LIN_DMA = 0x9, GD2_PKT_NOP = 0xA, GD2_PKT_STOP = 0xB,
};

#define GD2_CTL_OPCODE(op)	(((uint32_t)(op) & 0x1F) << 24)
#define GD2_CTL_EB		(1u << 29)	/* wait for engine idle */
#define GD2_CTL_MB		(1u << 31)	/* wait for messages to land */

static inline uint32_t gd2_ctl(unsigned op, bool mb, bool eb)
{
	return GD2_CTL_OPCODE(op) | (mb ? GD2_CTL_MB : 0) | (eb ? GD2_CTL_EB : 0);
}

struct gd2_cb {
	uint8_t *base, *cur, *end;
};

static inline void gd2_cb_init(struct gd2_cb *cb, void *buf, size_t size)
{
	cb->base = cb->cur = (uint8_t *)buf;
	cb->end = cb->base + size;
}

static inline uint32_t gd2_cb_size(const struct gd2_cb *cb)
{
	return (uint32_t)(cb->cur - cb->base);
}

static inline void *gd2_cb_put(struct gd2_cb *cb, size_t n)
{
	void *p = cb->cur;

	if (cb->cur + n > cb->end) {
		fprintf(stderr, "gd2: command buffer overflow\n");
		abort();
	}
	cb->cur += n;
	return p;
}

static inline void gd2_pk_nop(struct gd2_cb *cb, bool mb, bool eb)
{
	uint32_t *p = (uint32_t *)gd2_cb_put(cb, 8);

	p[0] = 0;
	p[1] = gd2_ctl(GD2_PKT_NOP, mb, eb);
}

/* Write one register by 16-bit offset inside the engine's own region. */
static inline void gd2_pk_wreg32(struct gd2_cb *cb, uint16_t reg_off,
				 uint32_t value, bool mb, bool eb)
{
	uint32_t *p = (uint32_t *)gd2_cb_put(cb, 8);

	p[0] = value;
	p[1] = gd2_ctl(GD2_PKT_WREG_32, mb, eb) | ((uint32_t)reg_off << 8);
}

/* Write n64 pairs of consecutive registers starting at reg_off. */
static inline void gd2_pk_wreg_bulk(struct gd2_cb *cb, uint16_t reg_off,
				    const uint32_t *vals, unsigned n64,
				    bool mb, bool eb)
{
	uint32_t *p = (uint32_t *)gd2_cb_put(cb, 8 + (size_t)n64 * 8);

	p[0] = n64 & 0xFFFF;
	p[1] = gd2_ctl(GD2_PKT_WREG_BULK, mb, eb) | ((uint32_t)reg_off << 8);
	memcpy(&p[2], vals, (size_t)n64 * 8);
}

/* Write a 32-bit value to any device address (register or memory). */
static inline void gd2_pk_msg_long(struct gd2_cb *cb, uint64_t addr,
				   uint32_t value, bool mb, bool eb)
{
	uint32_t *p = (uint32_t *)gd2_cb_put(cb, 16);

	p[0] = value;
	p[1] = gd2_ctl(GD2_PKT_MSG_LONG, mb, eb);
	memcpy(&p[2], &addr, 8);
}

static inline void gd2_pk_fence(struct gd2_cb *cb, unsigned id,
				unsigned target, unsigned dec, bool mb, bool eb)
{
	uint32_t *p = (uint32_t *)gd2_cb_put(cb, 8);

	p[0] = (dec & 0xF) | ((target & 0xFF) << 16) | ((id & 0x3) << 30);
	p[1] = gd2_ctl(GD2_PKT_FENCE, mb, eb);
}

#define GD2_LIN_DMA_WRCOMP	(1u << 0)
#define GD2_LIN_DMA_MEMSET	(1u << 4)

static inline void gd2_pk_lin_dma(struct gd2_cb *cb, uint64_t src, uint64_t dst,
				  uint32_t size, uint32_t dma_flags,
				  bool mb, bool eb)
{
	uint32_t *p = (uint32_t *)gd2_cb_put(cb, 24);

	p[0] = size;
	p[1] = gd2_ctl(GD2_PKT_LIN_DMA, mb, eb) | dma_flags;
	memcpy(&p[2], &src, 8);
	memcpy(&p[4], &dst, 8);
}

/* Hand the stream over to a command buffer that lives in device memory. */
static inline void gd2_pk_cp_dma(struct gd2_cb *cb, uint64_t src, uint32_t size,
				 bool mb)
{
	uint32_t *p = (uint32_t *)gd2_cb_put(cb, 16);

	p[0] = size;
	p[1] = gd2_ctl(GD2_PKT_CP_DMA, mb, false);
	memcpy(&p[2], &src, 8);
}

/* Emit the packets that load a whole TPC descriptor. The descriptor starts at
 * an offset that is not 8-byte aligned, so: one WREG32, then one bulk write.
 * Barrier bits match the reference runtime: none on the first write, message
 * and engine barriers on the bulk write. */
static inline void gd2_pk_tpc_desc(struct gd2_cb *cb,
				   const struct gd2_tpc_desc *d)
{
	const uint32_t *v = (const uint32_t *)d;
	const unsigned n = sizeof(*d) / 4;		/* 375 */
	const uint16_t off = GD2_ENGINE_CFG_BLOCK_OFF + GD2_TPC_CFG_QM_TENSOR_0;

	gd2_pk_wreg32(cb, off, v[0], false, false);
	gd2_pk_wreg_bulk(cb, off + 4, &v[1], (n - 1) / 2, true, true);
}

/* ------------------------------------------------------------------ */
/* Device                                                              */
/* ------------------------------------------------------------------ */

struct gd2_dev {
	int fd;
	struct hl_info_hw_ip_info ip;
	struct hl_info_sync_manager sm0;
};

static inline double gd2_now(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline int gd2_info(struct gd2_dev *d, uint32_t op, void *out,
			   uint32_t size, uint32_t arg)
{
	struct hl_info_args a;

	memset(&a, 0, sizeof(a));
	a.op = op;
	a.return_pointer = (uint64_t)(uintptr_t)out;
	a.return_size = size;
	a.dcore_id = arg;
	return ioctl(d->fd, DRM_IOCTL_HL_INFO, &a) ? -errno : 0;
}

static inline int gd2_open(struct gd2_dev *d, const char *path)
{
	int rc;

	memset(d, 0, sizeof(*d));
	d->fd = open(path ? path : "/dev/accel/accel0", O_RDWR | O_CLOEXEC);
	if (d->fd < 0)
		return -errno;

	rc = gd2_info(d, HL_INFO_HW_IP_INFO, &d->ip, sizeof(d->ip), 0);
	if (!rc)
		rc = gd2_info(d, HL_INFO_SYNC_MANAGER, &d->sm0, sizeof(d->sm0), 0);
	if (rc) {
		close(d->fd);
		d->fd = -1;
	}
	return rc;
}

static inline void gd2_close(struct gd2_dev *d)
{
	if (d->fd >= 0)
		close(d->fd);
	d->fd = -1;
}

/* Allocate device memory (rounded up by the driver to its page size). */
static inline int gd2_dram_alloc(struct gd2_dev *d, uint64_t size,
				 uint64_t *handle)
{
	union hl_mem_args a;

	memset(&a, 0, sizeof(a));
	a.in.op = HL_MEM_OP_ALLOC;
	a.in.alloc.mem_size = size;
	if (ioctl(d->fd, DRM_IOCTL_HL_MEMORY, &a))
		return -errno;
	*handle = a.out.handle;
	return 0;
}

static inline int gd2_dram_map(struct gd2_dev *d, uint64_t handle, uint64_t *va)
{
	union hl_mem_args a;

	memset(&a, 0, sizeof(a));
	a.in.op = HL_MEM_OP_MAP;
	a.in.map_device.handle = handle;
	if (ioctl(d->fd, DRM_IOCTL_HL_MEMORY, &a))
		return -errno;
	*va = a.out.device_virt_addr;
	return 0;
}

static inline int gd2_dram_free(struct gd2_dev *d, uint64_t handle)
{
	union hl_mem_args a;

	memset(&a, 0, sizeof(a));
	a.in.op = HL_MEM_OP_FREE;
	a.in.free.handle = handle;
	return ioctl(d->fd, DRM_IOCTL_HL_MEMORY, &a) ? -errno : 0;
}

/* Pin host memory and map it into the device address space. */
static inline int gd2_host_map(struct gd2_dev *d, void *ptr, uint64_t size,
			       uint64_t *va)
{
	union hl_mem_args a;

	memset(&a, 0, sizeof(a));
	a.in.op = HL_MEM_OP_MAP;
	a.in.flags = HL_MEM_USERPTR;
	a.in.map_host.host_virt_addr = (uint64_t)(uintptr_t)ptr;
	a.in.map_host.mem_size = size;
	if (ioctl(d->fd, DRM_IOCTL_HL_MEMORY, &a))
		return -errno;
	*va = a.out.device_virt_addr;
	return 0;
}

static inline int gd2_unmap(struct gd2_dev *d, uint64_t va)
{
	union hl_mem_args a;

	memset(&a, 0, sizeof(a));
	a.in.op = HL_MEM_OP_UNMAP;
	a.in.unmap.device_virt_addr = va;
	return ioctl(d->fd, DRM_IOCTL_HL_MEMORY, &a) ? -errno : 0;
}

static inline void gd2_chunk(struct hl_cs_chunk *c, uint32_t queue,
			     uint64_t cb_dev_va, uint32_t cb_size)
{
	memset(c, 0, sizeof(*c));
	c->cb_handle = cb_dev_va;
	c->queue_index = queue;
	c->cb_size = cb_size;
	c->cs_chunk_flags = HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
}

static inline int gd2_submit(struct gd2_dev *d, struct hl_cs_chunk *chunks,
			     unsigned n, uint32_t cs_flags, uint32_t timeout_s,
			     uint64_t *seq)
{
	union hl_cs_args a;

	memset(&a, 0, sizeof(a));
	a.in.chunks_execute = (uint64_t)(uintptr_t)chunks;
	a.in.num_chunks_execute = n;
	a.in.cs_flags = cs_flags;
	if (timeout_s) {
		a.in.cs_flags |= HL_CS_FLAGS_CUSTOM_TIMEOUT;
		a.in.timeout = timeout_s;
	}
	if (ioctl(d->fd, DRM_IOCTL_HL_CS, &a))
		return -errno;
	if (a.out.status != HL_CS_STATUS_SUCCESS)
		return -EIO;
	*seq = a.out.seq;
	return 0;
}

/* Returns 0 and fills *status (HL_WAIT_CS_STATUS_*), or -errno. */
static inline int gd2_wait(struct gd2_dev *d, uint64_t seq, uint64_t timeout_us,
			   uint32_t *status)
{
	union hl_wait_cs_args a;

	memset(&a, 0, sizeof(a));
	a.in.seq = seq;
	a.in.timeout_us = timeout_us;
	if (ioctl(d->fd, DRM_IOCTL_HL_WAIT_CS, &a))
		return -errno;
	*status = a.out.status;
	return 0;
}

/* Submit one command buffer on one queue and wait for it. */
static inline int gd2_run(struct gd2_dev *d, uint32_t queue, uint64_t cb_dev_va,
			  uint32_t cb_size, uint64_t timeout_us)
{
	struct hl_cs_chunk c;
	uint64_t seq = 0;
	uint32_t status = 0;
	int rc;

	gd2_chunk(&c, queue, cb_dev_va, cb_size);
	rc = gd2_submit(d, &c, 1, 0, 0, &seq);
	if (rc)
		return rc;
	rc = gd2_wait(d, seq, timeout_us, &status);
	if (rc)
		return rc;
	return status == HL_WAIT_CS_STATUS_COMPLETED ? 0 : -(1000 + (int)status);
}

/* Queue of TPC n (0..23), stream 0. */
static inline uint32_t gd2_tpc_queue(unsigned tpc)
{
	static const uint32_t dcore_first[4] = {
		GAUDI2_QUEUE_ID_DCORE0_TPC_0_0, GAUDI2_QUEUE_ID_DCORE1_TPC_0_0,
		GAUDI2_QUEUE_ID_DCORE2_TPC_0_0, GAUDI2_QUEUE_ID_DCORE3_TPC_0_0,
	};

	return dcore_first[tpc / GD2_TPCS_PER_DCORE] +
	       4 * (tpc % GD2_TPCS_PER_DCORE);
}

static inline uint64_t gd2_tpc_cfg_base(unsigned tpc)
{
	return GD2_TPC0_CFG_BASE +
	       (tpc / GD2_TPCS_PER_DCORE) * GD2_DCORE_STRIDE +
	       (tpc % GD2_TPCS_PER_DCORE) * GD2_TPC_STRIDE;
}

static inline uint64_t gd2_sob_addr(unsigned sob)
{
	return GD2_SM0_OBJS_BASE + GD2_SM_SOB_OBJ + 4ull * sob;
}

/* The sync object index of a SOB address written by a descriptor or an edge,
 * or (unsigned)-1 when the address is not one. */
static inline unsigned gd2_sob_index(uint64_t addr)
{
	if (addr < GD2_SM0_OBJS_BASE + GD2_SM_SOB_OBJ ||
	    addr >= GD2_SM0_OBJS_BASE + GD2_SM_SOB_OBJ + 4ull * 8192 ||
	    (addr & 3))
		return (unsigned)-1;
	return (unsigned)((addr - GD2_SM0_OBJS_BASE - GD2_SM_SOB_OBJ) / 4);
}

static inline uint64_t gd2_tpc_qm_base(unsigned tpc)
{
	return GD2_TPC0_QM_BASE +
	       (tpc / GD2_TPCS_PER_DCORE) * GD2_DCORE_STRIDE +
	       (tpc % GD2_TPCS_PER_DCORE) * GD2_TPC_STRIDE;
}

static inline uint64_t gd2_mon_addr(unsigned block_off, unsigned mon)
{
	return GD2_SM0_OBJS_BASE + block_off + 4ull * mon;
}

/* MON_CONFIG of one monitor (long_sob [0], cq_en [4], wr_num [6:5],
 * lbw_en [8], msb_sid [19:16], long_high_group [31]). Written separately
 * from the arm so a probe can also leave the reset default standing. */
static inline void gd2_pk_mon_config(struct gd2_cb *cb, unsigned mon,
				     uint32_t val)
{
	gd2_pk_msg_long(cb, gd2_mon_addr(GD2_SM_MON_CONFIG, mon), val, true, false);
}

/* Arm monitor `mon`: when sync object `sob` (index in the DCORE0 sync
 * manager block) reaches `target` (comparison: greater or equal), write
 * `payload` to the 64-bit device address `payload_addr`. The packet
 * encoding follows the kernel driver's wait-CB builder
 * (gaudi2_gen_wait_cb / gaudi2_add_arm_monitor_pkt): sid = sob/8 (the sync
 * objects go in groups of eight), a SET bit in mask marks a sync object of
 * the group as NOT watched (hl_gen_sob_mask: one watched object gives
 * ~(1 << (sob & 7))), sop 0 = greater-or-equal, sod = target. Every packet
 * carries the message barrier (mb), as the driver's do; the caller follows
 * with the fence packet that consumes the payload. */
static inline void gd2_pk_arm_monitor(struct gd2_cb *cb, unsigned mon,
				      uint64_t payload_addr, uint32_t payload,
				      unsigned sob, uint32_t target)
{
	uint32_t arm;

	arm = (sob / 8) |
	      ((uint32_t)~(1u << (sob & 7)) & 0xFF) << 8 |
	      ((target & 0x7FFF) << 17);		/* sop [16] = 0: >= */
	gd2_pk_msg_long(cb, gd2_mon_addr(GD2_SM_MON_PAY_ADDRL, mon),
			(uint32_t)payload_addr, true, false);
	gd2_pk_msg_long(cb, gd2_mon_addr(GD2_SM_MON_PAY_ADDRH, mon),
			(uint32_t)(payload_addr >> 32), true, false);
	gd2_pk_msg_long(cb, gd2_mon_addr(GD2_SM_MON_PAY_DATA, mon), payload,
			true, false);
	gd2_pk_msg_long(cb, gd2_mon_addr(GD2_SM_MON_ARM, mon), arm, true, false);
}

/* Emit the packets that bring a TPC descriptor from the state the engine
 * already holds (*last: what the same core's previous launch wrote) to *d:
 * only changed words go out, the bulk write keeping the one-8-byte-register
 * pair unit and segmentation of gd2_pk_tpc_desc. Returns the bytes appended.
 * Barrier structure: the packets here are barrier-free; when bytes > 0 the
 * caller must follow with one mb+eb packet (a nop does) in place of the
 * full write's trailing barrier. When bytes == 0 nothing is emitted and the
 * engine-idle wait before the following TPC_CMD is carried by the TPC_CMD
 * write itself (its eb bit), as in the full write.
 *
 * Soundness assumption (card-verified by the M5/M3s/M2 chains, payloads
 * exact over two passes): the TPC samples the descriptor when the launch's
 * TPC_CMD + TPC_EXECUTE are processed, so a mid-kernel register write of
 * the NEXT launch's descriptor (barrier-free, before that nop) does not
 * disturb the running kernel. */
static inline uint32_t gd2_pk_tpc_desc_diff(struct gd2_cb *cb,
					    const struct gd2_tpc_desc *d,
					    const struct gd2_tpc_desc *last)
{
	const uint32_t *v = (const uint32_t *)d, *p = (const uint32_t *)last;
	const uint16_t off = GD2_ENGINE_CFG_BLOCK_OFF + GD2_TPC_CFG_QM_TENSOR_0;
	const unsigned ndw = sizeof(*d) / 4;		/* 375 */
	const unsigned npair = (ndw - 1) / 2;		/* 187 */
	uint32_t bytes = 0;
	unsigned run = 0;	/* 1-based first pair of the changed run, 0: none */

	if (v[0] != p[0]) {
		gd2_pk_wreg32(cb, off, v[0], false, false);
		bytes += 8;
	}
	for (unsigned k = 0; k < npair; k++) {
		const bool ch = v[1 + 2 * k] != p[1 + 2 * k] ||
				v[2 + 2 * k] != p[2 + 2 * k];

		if (ch && !run)
			run = k + 1;
		if (!ch && run) {
			gd2_pk_wreg_bulk(cb, off + 4 + 8 * (run - 1),
					 &v[1 + 2 * (run - 1)], k - (run - 1),
					 false, false);
			bytes += 8 + (k - (run - 1)) * 8;
			run = 0;
		}
	}
	if (run) {
		gd2_pk_wreg_bulk(cb, off + 4 + 8 * (run - 1),
				 &v[1 + 2 * (run - 1)], npair - (run - 1),
				 false, false);
		bytes += 8 + (npair - (run - 1)) * 8;
	}
	return bytes;
}

#endif /* GD2_H */
