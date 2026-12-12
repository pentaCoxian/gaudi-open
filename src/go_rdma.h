/* SPDX-License-Identifier: MIT
 * go_rdma.h — Direct libibverbs RDMA_WRITE_WITH_IMM Ring AllReduce & Direct Neighbor TCP-Ring Transport.
 *
 * ZERO compile-time dependency on libibverbs-dev and ZERO closed libhcl/SynapseAI dependencies.
 * Loads standard open Linux libibverbs.so.1 dynamically at runtime when RoCEv2 links are active,
 * and falls back seamlessly to a bandwidth-optimal 2*(W-1)-step Direct-Neighbor TCP Ring.
 */
#ifndef GO_RDMA_H
#define GO_RDMA_H

#include <stddef.h>
#include <stdint.h>

struct go_roce_verbs_info;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct go_ring_comm go_ring_comm_t;

/* Create a multi-rank Ring communicator (try_rdma=1 attempts multi-port striped libibverbs RDMA_WRITE on hbl_N).
 * core_fd: optional open /dev/accel/accelN fd (or -1) for hbldv_open_device on Gaudi2 hbl_N. */
go_ring_comm_t *go_ring_create(int rank, int world_size, size_t max_bytes,
			       const char *master_addr, int master_port,
			       int roce_port, int try_rdma, int core_fd,
			       char *err_buf, size_t err_sz);

void go_ring_destroy(go_ring_comm_t *rc);

const char *go_ring_transport_name(const go_ring_comm_t *rc);
const char *go_ring_rdma_dev_name(const go_ring_comm_t *rc);
int         go_ring_rdma_is_active(const go_ring_comm_t *rc);
int         go_ring_dmabuf_is_active(const go_ring_comm_t *rc);
int         go_ring_gpudirect_is_ready(const go_ring_comm_t *rc);
int         go_ring_dmabuf_fd(const go_ring_comm_t *rc);
uint64_t    go_ring_dmabuf_hbm_va(const go_ring_comm_t *rc);
size_t      go_ring_dmabuf_bytes(const go_ring_comm_t *rc);
uint64_t    go_ring_ops_count(const go_ring_comm_t *rc);
uint64_t    go_ring_bytes_transferred(const go_ring_comm_t *rc);

/* Populate live RoCE Verbs / GPUDirect / multi-port striping diagnostics for `rc`. */
void go_ring_get_roce_info(const go_ring_comm_t *rc, struct go_roce_verbs_info *out);

/* Probe live libibverbs.so.1 / libibverbshl.so.1 Verbs stack on Gaudi2 hbl_N (and optional HBM DMA-BUF fd). */
int go_ring_probe_verbs(int core_fd, int dmabuf_fd, uint64_t hbm_va, size_t dmabuf_bytes,
			struct go_roce_verbs_info *out);

/* Attach an exported Gaudi2 HBM DMA-BUF fd to RDMA via ibv_reg_dmabuf_mr (and exchange peer RKeys). */
int go_ring_reg_dmabuf(go_ring_comm_t *rc, int core_fd, int dmabuf_fd, uint64_t hbm_va, size_t bytes);

/* Zero-copy HBM-to-HBM full-duplex ring exchange via striped IBV_WR_RDMA_WRITE_WITH_IMM.
 * Sends `tx_bytes` from local HBM `(dmabuf_va + local_tx_off)` to next peer's `(next_dmabuf_va + remote_rx_off)`
 * while receiving `rx_bytes` from prev peer into local HBM `(dmabuf_va + local_rx_off)`. */
int go_ring_exchange_hbm(go_ring_comm_t *rc,
			 size_t local_tx_off, size_t tx_bytes,
			 size_t remote_rx_off, size_t rx_bytes,
			 uint32_t step_tag);

/* 2*(W-1)-step Ring Reduce-Scatter + Ring AllGather (in-place host buffer `data[count]`). */
int go_ring_allreduce_f32(go_ring_comm_t *rc, float *data, size_t count);
int go_ring_allreduce_bf16(go_ring_comm_t *rc, uint16_t *data, size_t count);

/* (W-1)-step Ring AllGather (`dst[world_size * bytes_per_rank]`, `src[bytes_per_rank]`). */
int go_ring_allgather(go_ring_comm_t *rc, void *dst, const void *src, size_t bytes_per_rank);

/* Ring All-to-All (`dst[world_size * bytes_per_peer]`, `src[world_size * bytes_per_peer]`). */
int go_ring_alltoall(go_ring_comm_t *rc, void *dst, const void *src, size_t bytes_per_peer);

/* Broadcast from `root` to all ranks (`data[bytes]`). */
int go_ring_broadcast(go_ring_comm_t *rc, void *data, size_t bytes, int root);

/* Full ring barrier. */
int go_ring_barrier(go_ring_comm_t *rc);

#ifdef __cplusplus
}
#endif

#endif /* GO_RDMA_H */
