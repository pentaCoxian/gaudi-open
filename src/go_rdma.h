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

#ifdef __cplusplus
extern "C" {
#endif

typedef struct go_ring_comm go_ring_comm_t;

/* Create a multi-rank Ring communicator (try_rdma=1 attempts libibverbs RDMA_WRITE on hbl_N / RoCEv2). */
go_ring_comm_t *go_ring_create(int rank, int world_size, size_t max_bytes,
			       const char *master_addr, int master_port,
			       int roce_port, int try_rdma,
			       char *err_buf, size_t err_sz);

void go_ring_destroy(go_ring_comm_t *rc);

const char *go_ring_transport_name(const go_ring_comm_t *rc);
const char *go_ring_rdma_dev_name(const go_ring_comm_t *rc);
int         go_ring_rdma_is_active(const go_ring_comm_t *rc);
int         go_ring_dmabuf_is_active(const go_ring_comm_t *rc);
int         go_ring_dmabuf_fd(const go_ring_comm_t *rc);
uint64_t    go_ring_ops_count(const go_ring_comm_t *rc);
uint64_t    go_ring_bytes_transferred(const go_ring_comm_t *rc);

/* Attach an exported Gaudi2 HBM DMA-BUF fd to RDMA via ibv_reg_dmabuf_mr (takes ownership of fd on success). */
int go_ring_reg_dmabuf(go_ring_comm_t *rc, int dmabuf_fd, uint64_t hbm_va, size_t bytes);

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
