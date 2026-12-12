/* SPDX-License-Identifier: MIT
 * go_rdma.cpp — Direct libibverbs RDMA_WRITE_WITH_IMM Ring AllReduce & Direct-Neighbor TCP Ring.
 *
 * Implements:
 *   1. Direct libibverbs.so.1 RC QP transport (IBV_WR_RDMA_WRITE_WITH_IMM) over Gaudi2 hbl_N RoCEv2
 *      (or any active InfiniBand/RoCE NIC) with zero compile-time libibverbs-dev dependency.
 *   2. Bandwidth-optimal 2*(W-1)-step Ring Reduce-Scatter + Ring AllGather over direct neighbor
 *      (prev <-> rank <-> next) full-duplex channels (RDMA_WRITE_WITH_IMM or TCP ring fallback).
 */
#include "go_rdma.h"
#include "gaudi_open.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

/* ============================================================================
 * Minimal ABI-stable Linux rdma-core (libibverbs.so.1, x86_64) definitions
 * ============================================================================ */
enum {
	GO_IBV_QPT_RC                = 2,
	GO_IBV_PORT_ACTIVE           = 4,
	GO_IBV_ACCESS_LOCAL_WRITE    = 1,
	GO_IBV_ACCESS_REMOTE_WRITE   = 2,
	GO_IBV_ACCESS_REMOTE_READ    = 4,
	GO_IBV_QPS_RESET             = 0,
	GO_IBV_QPS_INIT              = 1,
	GO_IBV_QPS_RTR               = 2,
	GO_IBV_QPS_RTS               = 3,
	GO_IBV_QP_STATE              = 1 << 0,
	GO_IBV_QP_PKEY_INDEX         = 1 << 5,
	GO_IBV_QP_PORT               = 1 << 6,
	GO_IBV_QP_ACCESS_FLAGS       = 1 << 7,
	GO_IBV_QP_AV                 = 1 << 8,
	GO_IBV_QP_PATH_MTU           = 1 << 9,
	GO_IBV_QP_TIMEOUT            = 1 << 10,
	GO_IBV_QP_RETRY_CNT          = 1 << 11,
	GO_IBV_QP_RNR_RETRY          = 1 << 12,
	GO_IBV_QP_RQ_PSN             = 1 << 13,
	GO_IBV_QP_MAX_QP_RD_ATOMIC   = 1 << 14,
	GO_IBV_QP_MIN_RNR_TIMER      = 1 << 16,
	GO_IBV_QP_SQ_PSN             = 1 << 17,
	GO_IBV_QP_MAX_DEST_RD_ATOMIC = 1 << 18,
	GO_IBV_QP_DEST_QPN           = 1 << 20,
	GO_IBV_MTU_1024              = 3,
	GO_IBV_WR_RDMA_WRITE_WITH_IMM = 1,
	GO_IBV_SEND_SIGNALED         = 2,
	GO_IBV_WC_SUCCESS            = 0,
};

struct go_ibv_gid { uint8_t raw[16]; };

struct go_ibv_port_attr {
	int      state;
	int      max_mtu;
	int      active_mtu;
	int      gid_tbl_len;
	uint32_t port_cap_flags;
	uint32_t max_msg_sz;
	uint32_t bad_pkey_cntr;
	uint32_t qkey_viol_cntr;
	uint16_t pkey_tbl_len;
	uint16_t lid;
	uint16_t sm_lid;
	uint8_t  lmc;
	uint8_t  max_vl_num;
	uint8_t  sm_sl;
	uint8_t  subnet_timeout;
	uint8_t  init_type_reply;
	uint8_t  active_width;
	uint8_t  active_speed;
	uint8_t  phys_state;
	uint8_t  link_layer;
	uint8_t  flags;
	uint16_t port_cap_flags2;
	uint32_t active_speed_ex;
};

struct go_ibv_mr {
	void    *context;
	void    *pd;
	void    *addr;
	size_t   length;
	uint32_t handle;
	uint32_t lkey;
	uint32_t rkey;
};

struct go_ibv_qp_cap {
	uint32_t max_send_wr;
	uint32_t max_recv_wr;
	uint32_t max_send_sge;
	uint32_t max_recv_sge;
	uint32_t max_inline_data;
};

struct go_ibv_qp_init_attr {
	void              *qp_context;
	void              *send_cq;
	void              *recv_cq;
	void              *srq;
	struct go_ibv_qp_cap cap;
	int                qp_type;
	int                sq_sig_all;
};

struct go_ibv_qp {
	void    *context;
	void    *qp_context;
	void    *pd;
	void    *send_cq;
	void    *recv_cq;
	void    *srq;
	uint32_t handle;
	uint32_t qp_num;
};

struct go_ibv_global_route {
	struct go_ibv_gid dgid;
	uint32_t flow_label;
	uint8_t  sgid_index;
	uint8_t  hop_limit;
	uint8_t  traffic_class;
};

struct go_ibv_ah_attr {
	struct go_ibv_global_route grh;
	uint16_t dlid;
	uint8_t  sl;
	uint8_t  src_path_bits;
	uint8_t  static_rate;
	uint8_t  is_global;
	uint8_t  port_num;
};

struct go_ibv_qp_attr {
	int      qp_state;
	int      cur_qp_state;
	int      path_mtu;
	int      path_mig_state;
	uint32_t qkey;
	uint32_t rq_psn;
	uint32_t sq_psn;
	uint32_t dest_qp_num;
	unsigned int qp_access_flags;
	struct go_ibv_qp_cap cap;
	struct go_ibv_ah_attr ah_attr;
	struct go_ibv_ah_attr alt_ah_attr;
	uint16_t pkey_index;
	uint16_t alt_pkey_index;
	uint8_t  en_sqd_async_notify;
	uint8_t  sq_draining;
	uint8_t  max_rd_atomic;
	uint8_t  max_dest_rd_atomic;
	uint8_t  min_rnr_timer;
	uint8_t  port_num;
	uint8_t  timeout;
	uint8_t  retry_cnt;
	uint8_t  rnr_retry;
	uint8_t  alt_port_num;
	uint8_t  alt_timeout;
	uint32_t rate_limit;
};

struct go_ibv_sge {
	uint64_t addr;
	uint32_t length;
	uint32_t lkey;
};

struct go_ibv_send_wr {
	uint64_t            wr_id;
	struct go_ibv_send_wr *next;
	struct go_ibv_sge  *sg_list;
	int                 num_sge;
	int                 opcode;
	unsigned int        send_flags;
	uint32_t            imm_data;
	struct {
		uint64_t remote_addr;
		uint32_t rkey;
	} rdma;
	uint64_t            pad[8];
};

struct go_ibv_recv_wr {
	uint64_t            wr_id;
	struct go_ibv_recv_wr *next;
	struct go_ibv_sge  *sg_list;
	int                 num_sge;
};

struct go_ibv_wc {
	uint64_t wr_id;
	int      status;
	int      opcode;
	uint32_t vendor_err;
	uint32_t byte_len;
	uint32_t imm_data;
	uint32_t qp_num;
	uint32_t src_qp;
	unsigned int wc_flags;
	uint16_t pkey_index;
	uint16_t slid;
	uint8_t  sl;
	uint8_t  dlid_path_bits;
	uint64_t pad[2];
};

struct go_ibv_context_ops {
	void *unused_0[9];
	int (*poll_cq)(void *cq, int num_entries, struct go_ibv_wc *wc);
	void *unused_1[3];
	int (*post_send)(struct go_ibv_qp *qp, struct go_ibv_send_wr *wr, struct go_ibv_send_wr **bad_wr);
	int (*post_recv)(struct go_ibv_qp *qp, struct go_ibv_recv_wr *wr, struct go_ibv_recv_wr **bad_wr);
};

struct go_ibv_context {
	void *device;
	struct go_ibv_context_ops ops;
};

struct go_hbldv_ucontext_attr {
	uint64_t ports_mask;
	int      core_fd;
};

struct VerbsApi {
	void *dl = nullptr;
	void *dl_hbl = nullptr;
	void **(*get_device_list)(int *) = nullptr;
	void   (*free_device_list)(void **) = nullptr;
	const char *(*get_device_name)(void *) = nullptr;
	struct go_ibv_context *(*open_device)(void *) = nullptr;
	struct go_ibv_context *(*hbldv_open_device)(void *, struct go_hbldv_ucontext_attr *) = nullptr;
	int    (*close_device)(struct go_ibv_context *) = nullptr;
	void  *(*alloc_pd)(struct go_ibv_context *) = nullptr;
	int    (*dealloc_pd)(void *) = nullptr;
	void  *(*create_cq)(struct go_ibv_context *, int, void *, void *, int) = nullptr;
	int    (*destroy_cq)(void *) = nullptr;
	struct go_ibv_mr *(*reg_mr)(void *, void *, size_t, int) = nullptr;
	struct go_ibv_mr *(*reg_dmabuf_mr)(void *, uint64_t, size_t, uint64_t, int, int) = nullptr;
	int    (*dereg_mr)(struct go_ibv_mr *) = nullptr;
	struct go_ibv_qp *(*create_qp)(void *, struct go_ibv_qp_init_attr *) = nullptr;
	int    (*destroy_qp)(struct go_ibv_qp *) = nullptr;
	int    (*modify_qp)(struct go_ibv_qp *, struct go_ibv_qp_attr *, int) = nullptr;
	int    (*query_gid)(struct go_ibv_context *, uint8_t, int, struct go_ibv_gid *) = nullptr;
	int    (*query_port)(struct go_ibv_context *, uint8_t, struct go_ibv_port_attr *) = nullptr;

	struct go_ibv_context *open_dev(void *ibdev, int core_fd) {
		if (!ibdev) return nullptr;
		const char *nm = get_device_name ? get_device_name(ibdev) : nullptr;
		if (nm && strncmp(nm, "hbl_", 4) == 0 && core_fd >= 0 && hbldv_open_device) {
			uint64_t pmask = 0xFFFFFFull;
			char ppath[128];
			snprintf(ppath, sizeof(ppath), "/sys/class/infiniband/%s/ports_mask", nm);
			FILE *f = fopen(ppath, "r");
			if (f) {
				unsigned long long v = 0;
				if (fscanf(f, "%llx", &v) == 1 && v != 0) pmask = (uint64_t)v;
				fclose(f);
			}
			struct go_hbldv_ucontext_attr attr;
			memset(&attr, 0, sizeof(attr));
			attr.ports_mask = pmask;
			attr.core_fd = core_fd;
			struct go_ibv_context *ctx = hbldv_open_device(ibdev, &attr);
			if (ctx) return ctx;
		}
		return open_device ? open_device(ibdev) : nullptr;
	}

	bool load_from(const char *libpath, const char *prefix, const char *hbl_provider_path) {
		dl = dlopen(libpath, RTLD_LAZY | RTLD_GLOBAL);
		if (!dl) return false;
		if (hbl_provider_path) {
			dl_hbl = dlopen(hbl_provider_path, RTLD_LAZY | RTLD_GLOBAL);
			if (dl_hbl) {
				hbldv_open_device = (decltype(hbldv_open_device))dlsym(dl_hbl, "hbldv_open_device");
			}
		}
		auto sym = [&](const char *name) -> void * {
			char buf[96];
			snprintf(buf, sizeof(buf), "%s%s", prefix, name);
			return dlsym(dl, buf);
		};
		get_device_list  = (decltype(get_device_list)) sym("get_device_list");
		free_device_list = (decltype(free_device_list))sym("free_device_list");
		get_device_name  = (decltype(get_device_name)) sym("get_device_name");
		open_device      = (decltype(open_device))     sym("open_device");
		close_device     = (decltype(close_device))    sym("close_device");
		alloc_pd         = (decltype(alloc_pd))        sym("alloc_pd");
		dealloc_pd       = (decltype(dealloc_pd))      sym("dealloc_pd");
		create_cq        = (decltype(create_cq))       sym("create_cq");
		destroy_cq       = (decltype(destroy_cq))      sym("destroy_cq");
		reg_mr           = (decltype(reg_mr))          sym("reg_mr");
		reg_dmabuf_mr    = (decltype(reg_dmabuf_mr))   sym("reg_dmabuf_mr");
		dereg_mr         = (decltype(dereg_mr))        sym("dereg_mr");
		create_qp        = (decltype(create_qp))       sym("create_qp");
		destroy_qp       = (decltype(destroy_qp))      sym("destroy_qp");
		modify_qp        = (decltype(modify_qp))       sym("modify_qp");
		query_gid        = (decltype(query_gid))       sym("query_gid");
		query_port       = (decltype(query_port))      sym("query_port");
		if (!query_port) {
			char buf[96];
			snprintf(buf, sizeof(buf), "___%squery_port", prefix);
			query_port = (decltype(query_port))dlsym(dl, buf);
		}
		bool ok = get_device_list && open_device && alloc_pd && create_cq &&
			  reg_mr && create_qp && modify_qp && query_gid;
		if (!ok) unload();
		return ok;
	}

	bool load() {
		/* Prefer open-source rdma-core libibverbshl.so.1 + libhbl.so.1 (Gaudi2 hbl_* provider, zero SynapseAI),
		 * falling back cleanly to standard system libibverbs.so.1 for non-Gaudi RDMA NICs. */
		if (load_from("/opt/habanalabs/rdma-core/lib/libibverbshl.so.1", "hlibv_",
			      "/opt/habanalabs/rdma-core/lib/libhbl.so.1")) return true;
		if (load_from("libibverbshl.so.1", "hlibv_", "libhbl.so.1")) return true;
		return load_from("libibverbs.so.1", "ibv_", nullptr);
	}
	void unload() {
		if (dl_hbl) { dlclose(dl_hbl); dl_hbl = nullptr; hbldv_open_device = nullptr; }
		if (dl) { dlclose(dl); dl = nullptr; }
	}
};

enum {
	GO_MAX_STRIPE_PORTS = 24,
	GO_STRIPE_MIN_BYTES = 65536,
};

struct RdmaPeerPortInfo {
	uint32_t qpn;
	uint32_t psn;
	uint16_t lid;
	uint8_t  port_num;
	uint8_t  gid_idx;
	uint8_t  valid;
	uint8_t  pad0[3];
	uint8_t  gid[16];
};

struct RdmaPeerBundle {
	uint32_t count;
	uint32_t valid;
	uint64_t rx_addr;
	uint32_t rx_rkey;
	uint32_t pad;
	struct RdmaPeerPortInfo ports[GO_MAX_STRIPE_PORTS];
};

struct RdmaDmabufPeerInfo {
	uint64_t hbm_va;
	uint64_t bytes;
	uint32_t rkey;
	uint32_t valid;
};

struct RdmaPortQp {
	uint8_t           port_num = 1;
	uint8_t           gid_idx  = 0;
	struct go_ibv_qp *qp_next  = nullptr;
	struct go_ibv_qp *qp_prev  = nullptr;
};

static uint32_t port_speed_gbps(const struct go_ibv_port_attr &pat)
{
	/* Standard IB/RoCE active_speed / active_width decode (Gaudi2 hbl_0 = 100 Gbps 2X HDR) */
	uint32_t lanes = 1;
	if (pat.active_width == 2) lanes = 4;
	else if (pat.active_width == 4) lanes = 8;
	else if (pat.active_width == 8) lanes = 12;
	else if (pat.active_width == 16) lanes = 2;
	uint32_t per_lane = 25;
	if (pat.active_speed == 64 || pat.active_speed == 32) per_lane = 50;
	else if (pat.active_speed == 128) per_lane = 100;
	else if (pat.active_speed == 16) per_lane = 25;
	else if (pat.active_speed == 8) per_lane = 14;
	else if (pat.active_speed == 4) per_lane = 10;
	uint32_t gbps = lanes * per_lane;
	return gbps > 0 ? gbps : 100u;
}

static int send_all(int fd, const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;
	size_t off = 0;
	while (off < len) {
		ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
		if (n <= 0) {
			if (n < 0 && errno == EINTR) continue;
			return -1;
		}
		off += (size_t)n;
	}
	return 0;
}

static int recv_all(int fd, void *buf, size_t len)
{
	uint8_t *p = (uint8_t *)buf;
	size_t off = 0;
	while (off < len) {
		ssize_t n = recv(fd, p + off, len - off, 0);
		if (n <= 0) {
			if (n < 0 && errno == EINTR) continue;
			return -1;
		}
		off += (size_t)n;
	}
	return 0;
}

static inline float bf16_to_f32(uint16_t b)
{
	uint32_t u = (uint32_t)b << 16;
	float f;
	memcpy(&f, &u, 4);
	return f;
}

static inline uint16_t f32_to_bf16(float f)
{
	uint32_t u;
	memcpy(&u, &f, 4);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static bool gid_is_routable(const uint8_t g[16])
{
	bool all_zero = true, all_ff = true;
	for (int i = 0; i < 16; i++) {
		if (g[i] != 0x00) all_zero = false;
		if (g[i] != 0xFF) all_ff = false;
	}
	return !all_zero && !all_ff;
}

} /* namespace */

struct go_ring_comm {
	int         rank = 0;
	int         world_size = 1;
	size_t      max_bytes = 0;
	std::string transport_name = "tcp-ring";
	std::string rdma_dev_name;
	bool        rdma_active = false;
	uint64_t    ops_count = 0;
	uint64_t    bytes_transferred = 0;
	uint64_t    rdma_posts = 0;
	uint64_t    zero_copy_bytes = 0;

	/* Direct neighbor ring TCP sockets (always established for OOB + TCP-ring fallback) */
	int next_fd = -1; /* send to (rank + 1) % W */
	int prev_fd = -1; /* recv from (rank - 1 + W) % W */

	/* Optional Multi-Port Striped libibverbs RDMA_WRITE_WITH_IMM RC QPs */
	VerbsApi                ibv;
	struct go_ibv_context  *ctx = nullptr;
	void                   *pd  = nullptr;
	void                   *cq_send = nullptr;
	void                   *cq_recv = nullptr;
	std::vector<RdmaPortQp> stripes;
	struct go_ibv_mr       *mr_tx   = nullptr;
	struct go_ibv_mr       *mr_rx   = nullptr;
	struct go_ibv_mr       *mr_dmabuf = nullptr;
	int                     dmabuf_fd = -1;
	bool                    dmabuf_active = false;
	bool                    gpudirect_ready = false;
	uint64_t                dmabuf_hbm_va = 0;
	size_t                  dmabuf_bytes = 0;
	uint64_t                next_dmabuf_va = 0;
	size_t                  next_dmabuf_bytes = 0;
	uint32_t                next_dmabuf_rkey = 0;
	uint8_t                *tx_buf  = nullptr;
	uint8_t                *rx_buf  = nullptr;
	uint64_t                next_rx_addr = 0;
	uint32_t                next_rx_rkey = 0;
	uint32_t                num_ports = 0;
	uint32_t                active_ports = 0;
	uint32_t                aggregate_gbps = 0;
	bool                    verbs_opened = false;
	bool                    qp_init_ok = false;
	bool                    routable_gid = false;

	std::vector<uint8_t>    tmp_rx;
	std::vector<float>      tmp_f32;
};

static int connect_tcp(const char *ip, int port)
{
	struct sockaddr_in addr;
	memset(&addr, 0, sizeof(addr));
	addr.sin_family = AF_INET;
	addr.sin_port = htons((uint16_t)port);
	if (inet_pton(AF_INET, ip, &addr.sin_addr) != 1) {
		struct hostent *he = gethostbyname(ip);
		if (!he) return -1;
		memcpy(&addr.sin_addr, he->h_addr_list[0], sizeof(addr.sin_addr));
	}
	for (int attempt = 0; attempt < 200; attempt++) {
		int fd = socket(AF_INET, SOCK_STREAM, 0);
		if (fd < 0) return -1;
		if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
			int one = 1;
			setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
			return fd;
		}
		close(fd);
		usleep(20000);
	}
	return -1;
}

static int listen_ephemeral_tcp(int *port_out)
{
	int fd = socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0) return -1;
	int one = 1;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr;
	memset(&addr, 0, sizeof(addr));
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = INADDR_ANY;
	addr.sin_port = 0;
	if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 8) != 0) {
		close(fd);
		return -1;
	}
	socklen_t len = sizeof(addr);
	if (getsockname(fd, (struct sockaddr *)&addr, &len) != 0) {
		close(fd);
		return -1;
	}
	*port_out = ntohs(addr.sin_port);
	return fd;
}

static int setup_neighbor_ring_tcp(go_ring_comm_t *rc, const char *master_addr, int master_port)
{
	struct Endpoint {
		int32_t rank;
		int32_t listen_port;
		char    ip[64];
	};
	int my_listen_port = 0;
	int ring_lfd = listen_ephemeral_tcp(&my_listen_port);
	if (ring_lfd < 0) return -1;

	Endpoint my_ep;
	memset(&my_ep, 0, sizeof(my_ep));
	my_ep.rank = rc->rank;
	my_ep.listen_port = my_listen_port;
	snprintf(my_ep.ip, sizeof(my_ep.ip), "%s", (master_addr && master_addr[0]) ? master_addr : "127.0.0.1");

	std::vector<Endpoint> all_eps((size_t)rc->world_size);

	/* OOB rendezvous on master_addr:master_port to exchange direct ring listen endpoints */
	if (rc->rank == 0) {
		int mfd = socket(AF_INET, SOCK_STREAM, 0);
		if (mfd < 0) { close(ring_lfd); return -1; }
		int one = 1;
		setsockopt(mfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr;
		memset(&addr, 0, sizeof(addr));
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = INADDR_ANY;
		addr.sin_port = htons((uint16_t)master_port);
		if (bind(mfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
		    listen(mfd, rc->world_size) != 0) {
			close(mfd); close(ring_lfd);
			return -1;
		}
		all_eps[0] = my_ep;
		std::vector<int> oob_fds((size_t)rc->world_size, -1);
		for (int i = 1; i < rc->world_size; i++) {
			struct sockaddr_in paddr;
			socklen_t plen = sizeof(paddr);
			int cfd = accept(mfd, (struct sockaddr *)&paddr, &plen);
			if (cfd < 0) { close(mfd); close(ring_lfd); return -1; }
			Endpoint pep;
			if (recv_all(cfd, &pep, sizeof(pep)) != 0 || pep.rank <= 0 || pep.rank >= rc->world_size) {
				close(cfd); close(mfd); close(ring_lfd);
				return -1;
			}
			inet_ntop(AF_INET, &paddr.sin_addr, pep.ip, sizeof(pep.ip));
			all_eps[(size_t)pep.rank] = pep;
			oob_fds[(size_t)pep.rank] = cfd;
		}
		for (int i = 1; i < rc->world_size; i++) {
			send_all(oob_fds[(size_t)i], all_eps.data(), all_eps.size() * sizeof(Endpoint));
			close(oob_fds[(size_t)i]);
		}
		close(mfd);
	} else {
		int cfd = connect_tcp(master_addr, master_port);
		if (cfd < 0) { close(ring_lfd); return -1; }
		if (send_all(cfd, &my_ep, sizeof(my_ep)) != 0 ||
		    recv_all(cfd, all_eps.data(), all_eps.size() * sizeof(Endpoint)) != 0) {
			close(cfd); close(ring_lfd);
			return -1;
		}
		close(cfd);
	}

	/* Establish direct full-duplex neighbor ring links:
	 *   connect to next = (rank + 1) % W while accepting from prev = (rank - 1 + W) % W */
	int next_r = (rc->rank + 1) % rc->world_size;
	int accept_fd = -1;
	std::thread accept_th([&]() {
		accept_fd = accept(ring_lfd, nullptr, nullptr);
		if (accept_fd >= 0) {
			int one = 1;
			setsockopt(accept_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
		}
	});
	rc->next_fd = connect_tcp(all_eps[(size_t)next_r].ip, all_eps[(size_t)next_r].listen_port);
	accept_th.join();
	close(ring_lfd);
	rc->prev_fd = accept_fd;
	return (rc->next_fd >= 0 && rc->prev_fd >= 0) ? 0 : -1;
}

static bool qp_to_init(VerbsApi &ibv, struct go_ibv_qp *qp, uint8_t port)
{
	struct go_ibv_qp_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.qp_state = GO_IBV_QPS_INIT;
	attr.pkey_index = 0;
	attr.port_num = port;
	attr.qp_access_flags = GO_IBV_ACCESS_LOCAL_WRITE | GO_IBV_ACCESS_REMOTE_WRITE | GO_IBV_ACCESS_REMOTE_READ;
	return ibv.modify_qp(qp, &attr, GO_IBV_QP_STATE | GO_IBV_QP_PKEY_INDEX | GO_IBV_QP_PORT | GO_IBV_QP_ACCESS_FLAGS) == 0;
}

static bool qp_to_rtr_rts(VerbsApi &ibv, struct go_ibv_qp *qp, uint8_t port, uint8_t sgid_idx,
			  uint32_t local_psn, const RdmaPeerPortInfo &peer)
{
	struct go_ibv_qp_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.qp_state = GO_IBV_QPS_RTR;
	attr.path_mtu = GO_IBV_MTU_1024;
	attr.dest_qp_num = peer.qpn;
	attr.rq_psn = peer.psn;
	attr.max_dest_rd_atomic = 1;
	attr.min_rnr_timer = 12;
	attr.ah_attr.is_global = 1;
	memcpy(attr.ah_attr.grh.dgid.raw, peer.gid, 16);
	attr.ah_attr.grh.sgid_index = sgid_idx;
	attr.ah_attr.grh.hop_limit = 1;
	attr.ah_attr.dlid = peer.lid;
	attr.ah_attr.port_num = port;
	int rtr_mask = GO_IBV_QP_STATE | GO_IBV_QP_AV | GO_IBV_QP_PATH_MTU | GO_IBV_QP_DEST_QPN |
		       GO_IBV_QP_RQ_PSN | GO_IBV_QP_MAX_DEST_RD_ATOMIC | GO_IBV_QP_MIN_RNR_TIMER;
	if (ibv.modify_qp(qp, &attr, rtr_mask) != 0) return false;

	memset(&attr, 0, sizeof(attr));
	attr.qp_state = GO_IBV_QPS_RTS;
	attr.timeout = 14;
	attr.retry_cnt = 7;
	attr.rnr_retry = 7;
	attr.sq_psn = local_psn;
	attr.max_rd_atomic = 1;
	int rts_mask = GO_IBV_QP_STATE | GO_IBV_QP_TIMEOUT | GO_IBV_QP_RETRY_CNT |
		       GO_IBV_QP_RNR_RETRY | GO_IBV_QP_SQ_PSN | GO_IBV_QP_MAX_QP_RD_ATOMIC;
	return ibv.modify_qp(qp, &attr, rts_mask) == 0;
}

struct ProbedPort {
	uint8_t  port_num;
	uint8_t  gid_idx;
	uint16_t lid;
	uint32_t speed_gbps;
	struct go_ibv_gid gid;
};

static int max_stripe_ports_cfg()
{
	const char *env = getenv("GAUDI_OPEN_ROCE_PORTS");
	if (env && env[0]) {
		int v = atoi(env);
		if (v >= 1 && v <= GO_MAX_STRIPE_PORTS) return v;
	}
	return 8; /* stripe across up to 8 x 100 Gbps = 800 Gbps by default (up to 24 via env) */
}

static void scan_device_ports(VerbsApi &ibv, struct go_ibv_context *ctx, int pref_port,
			      uint32_t &num_ports_out, uint32_t &active_ports_out,
			      uint32_t &agg_gbps_out, std::vector<ProbedPort> &routable_out)
{
	num_ports_out = 0;
	active_ports_out = 0;
	agg_gbps_out = 0;
	routable_out.clear();
	if (!ibv.query_port) return;

	int max_p = (pref_port > 0 && pref_port <= GO_MAX_STRIPE_PORTS) ? pref_port : GO_MAX_STRIPE_PORTS;
	int min_p = (pref_port > 0 && pref_port <= GO_MAX_STRIPE_PORTS) ? pref_port : 1;

	for (int p = 1; p <= GO_MAX_STRIPE_PORTS; p++) {
		struct go_ibv_port_attr pat;
		memset(&pat, 0, sizeof(pat));
		if (ibv.query_port(ctx, (uint8_t)p, &pat) != 0) {
			if (p > 1) break;
			continue;
		}
		num_ports_out++;
		if (pat.state != GO_IBV_PORT_ACTIVE) continue;
		active_ports_out++;
		uint32_t spd = port_speed_gbps(pat);
		agg_gbps_out += spd;

		if (p < min_p || p > max_p) continue;
		int max_gid = pat.gid_tbl_len > 0 ? std::min(pat.gid_tbl_len, 8) : 4;
		for (int gi = 0; gi < max_gid; gi++) {
			struct go_ibv_gid g;
			memset(&g, 0, sizeof(g));
			if (ibv.query_gid(ctx, (uint8_t)p, gi, &g) == 0 && gid_is_routable(g.raw)) {
				ProbedPort pp;
				pp.port_num = (uint8_t)p;
				pp.gid_idx = (uint8_t)gi;
				pp.lid = pat.lid;
				pp.speed_gbps = spd;
				pp.gid = g;
				routable_out.push_back(pp);
				break;
			}
		}
	}
}

static std::mutex g_hbl_verbs_probe_mu;

static bool try_init_rdma_ring(go_ring_comm_t *rc, int pref_port, int core_fd)
{
	if (!rc->ibv.load()) return false;
	std::unique_lock<std::mutex> probe_lk(g_hbl_verbs_probe_mu);
	int n_dev = 0;
	void **list = rc->ibv.get_device_list(&n_dev);
	if (!list || n_dev <= 0) return false;

	/* Prefer Gaudi2 hbl_* RoCEv2 device, else any active RDMA device with routable GIDs */
	void *chosen = nullptr;
	std::vector<ProbedPort> chosen_ports;

	for (int pass = 0; pass < 2 && !chosen; pass++) {
		for (int i = 0; i < n_dev && !chosen; i++) {
			const char *nm = rc->ibv.get_device_name(list[i]);
			if (!nm) continue;
			bool is_hbl = (strncmp(nm, "hbl_", 4) == 0);
			if ((pass == 0 && !is_hbl) || (pass == 1 && is_hbl)) continue;

			struct go_ibv_context *ctx = rc->ibv.open_dev(list[i], core_fd);
			if (!ctx) continue;
			uint32_t np = 0, ap = 0, ag = 0;
			std::vector<ProbedPort> rports;
			scan_device_ports(rc->ibv, ctx, pref_port, np, ap, ag, rports);
			if (is_hbl && rc->rdma_dev_name.empty()) {
				rc->rdma_dev_name = nm;
				rc->num_ports = np;
				rc->active_ports = ap;
				rc->aggregate_gbps = ag;
				rc->verbs_opened = true;
			}
			if (!rports.empty()) {
				chosen = list[i];
				chosen_ports = std::move(rports);
				rc->rdma_dev_name = nm;
				rc->num_ports = np;
				rc->active_ports = ap;
				rc->aggregate_gbps = ag;
				rc->verbs_opened = true;
				rc->routable_gid = true;
			}
			rc->ibv.close_device(ctx);
		}
	}

	const int max_stripes = max_stripe_ports_cfg();
	if ((int)chosen_ports.size() > max_stripes) chosen_ports.resize((size_t)max_stripes);

	bool ok = false;
	RdmaPeerBundle my_to_next, my_to_prev, from_prev, from_next;
	memset(&my_to_next, 0, sizeof(my_to_next));
	memset(&my_to_prev, 0, sizeof(my_to_prev));
	memset(&from_prev, 0, sizeof(from_prev));
	memset(&from_next, 0, sizeof(from_next));

	if (chosen && !chosen_ports.empty()) {
		rc->ctx = rc->ibv.open_dev(chosen, core_fd);
		if (rc->ctx) rc->pd = rc->ibv.alloc_pd(rc->ctx);
		int cq_depth = std::max(128, (int)chosen_ports.size() * 32);
		if (rc->pd) {
			rc->cq_send = rc->ibv.create_cq(rc->ctx, cq_depth, nullptr, nullptr, 0);
			rc->cq_recv = rc->ibv.create_cq(rc->ctx, cq_depth, nullptr, nullptr, 0);
		}
		if (rc->cq_send && rc->cq_recv &&
		    posix_memalign((void **)&rc->tx_buf, 4096, rc->max_bytes) == 0 &&
		    posix_memalign((void **)&rc->rx_buf, 4096, rc->max_bytes) == 0) {
			int acc = GO_IBV_ACCESS_LOCAL_WRITE | GO_IBV_ACCESS_REMOTE_WRITE | GO_IBV_ACCESS_REMOTE_READ;
			rc->mr_tx = rc->ibv.reg_mr(rc->pd, rc->tx_buf, rc->max_bytes, acc);
			rc->mr_rx = rc->ibv.reg_mr(rc->pd, rc->rx_buf, rc->max_bytes, acc);
		}
		if (rc->mr_tx && rc->mr_rx) {
			struct go_ibv_qp_init_attr qa;
			memset(&qa, 0, sizeof(qa));
			qa.send_cq = rc->cq_send;
			qa.recv_cq = rc->cq_recv;
			qa.qp_type = GO_IBV_QPT_RC;
			qa.cap.max_send_wr = 64;
			qa.cap.max_recv_wr = 64;
			qa.cap.max_send_sge = 1;
			qa.cap.max_recv_sge = 1;

			for (size_t k = 0; k < chosen_ports.size(); k++) {
				const ProbedPort &pp = chosen_ports[k];
				struct go_ibv_qp *qn = rc->ibv.create_qp(rc->pd, &qa);
				struct go_ibv_qp *qp = rc->ibv.create_qp(rc->pd, &qa);
				if (qn && qp &&
				    qp_to_init(rc->ibv, qn, pp.port_num) &&
				    qp_to_init(rc->ibv, qp, pp.port_num)) {
					RdmaPortQp pq;
					pq.port_num = pp.port_num;
					pq.gid_idx = pp.gid_idx;
					pq.qp_next = qn;
					pq.qp_prev = qp;
					size_t idx = rc->stripes.size();
					rc->stripes.push_back(pq);
					rc->qp_init_ok = true;

					my_to_next.ports[idx].qpn = qn->qp_num;
					my_to_next.ports[idx].psn = (uint32_t)(0x1234u + (uint32_t)rc->rank * 64u + (uint32_t)idx);
					my_to_next.ports[idx].lid = pp.lid;
					my_to_next.ports[idx].port_num = pp.port_num;
					my_to_next.ports[idx].gid_idx = pp.gid_idx;
					my_to_next.ports[idx].valid = 1;
					memcpy(my_to_next.ports[idx].gid, pp.gid.raw, 16);

					my_to_prev.ports[idx] = my_to_next.ports[idx];
					my_to_prev.ports[idx].qpn = qp->qp_num;
					my_to_prev.ports[idx].psn = (uint32_t)(0x5678u + (uint32_t)rc->rank * 64u + (uint32_t)idx);
				} else {
					if (qn) rc->ibv.destroy_qp(qn);
					if (qp) rc->ibv.destroy_qp(qp);
				}
			}
			if (!rc->stripes.empty()) {
				my_to_next.count = (uint32_t)rc->stripes.size();
				my_to_next.valid = 1;
				my_to_next.rx_addr = (uint64_t)(uintptr_t)rc->rx_buf;
				my_to_next.rx_rkey = rc->mr_rx->rkey;
				my_to_prev.count = my_to_next.count;
				my_to_prev.valid = 1;
				my_to_prev.rx_addr = my_to_next.rx_addr;
				my_to_prev.rx_rkey = my_to_next.rx_rkey;
			}
		}
	}
	rc->ibv.free_device_list(list);
	probe_lk.unlock();

	/* Exchange multi-port RDMA QP metadata with prev & next over the direct neighbor TCP ring */
	int ex_rc = 0;
	std::thread rx_th([&]() {
		if (recv_all(rc->prev_fd, &from_prev, sizeof(from_prev)) != 0) ex_rc = -1;
	});
	if (send_all(rc->next_fd, &my_to_next, sizeof(my_to_next)) != 0) ex_rc = -1;
	rx_th.join();

	std::thread rx_th2([&]() {
		if (recv_all(rc->next_fd, &from_next, sizeof(from_next)) != 0) ex_rc = -1;
	});
	if (send_all(rc->prev_fd, &my_to_prev, sizeof(my_to_prev)) != 0) ex_rc = -1;
	rx_th2.join();

	if (ex_rc == 0 && my_to_next.valid && from_prev.valid && from_next.valid) {
		uint32_t common = std::min({my_to_next.count, from_prev.count, from_next.count});
		std::vector<RdmaPortQp> active_stripes;
		for (uint32_t k = 0; k < common; k++) {
			RdmaPortQp &pq = rc->stripes[k];
			if (qp_to_rtr_rts(rc->ibv, pq.qp_next, pq.port_num, pq.gid_idx,
					  my_to_next.ports[k].psn, from_next.ports[k]) &&
			    qp_to_rtr_rts(rc->ibv, pq.qp_prev, pq.port_num, pq.gid_idx,
					  my_to_prev.ports[k].psn, from_prev.ports[k])) {
				active_stripes.push_back(pq);
			} else {
				rc->ibv.destroy_qp(pq.qp_next);
				rc->ibv.destroy_qp(pq.qp_prev);
			}
		}
		for (size_t k = common; k < rc->stripes.size(); k++) {
			rc->ibv.destroy_qp(rc->stripes[k].qp_next);
			rc->ibv.destroy_qp(rc->stripes[k].qp_prev);
		}
		rc->stripes = std::move(active_stripes);
		if (!rc->stripes.empty()) {
			rc->next_rx_addr = from_next.rx_addr;
			rc->next_rx_rkey = from_next.rx_rkey;
			ok = true;
		}
	}

	if (!ok) {
		for (auto &pq : rc->stripes) {
			if (pq.qp_next) rc->ibv.destroy_qp(pq.qp_next);
			if (pq.qp_prev) rc->ibv.destroy_qp(pq.qp_prev);
		}
		rc->stripes.clear();
		if (rc->mr_tx)   { rc->ibv.dereg_mr(rc->mr_tx); rc->mr_tx = nullptr; }
		if (rc->mr_rx)   { rc->ibv.dereg_mr(rc->mr_rx); rc->mr_rx = nullptr; }
		if (rc->cq_send) { rc->ibv.destroy_cq(rc->cq_send); rc->cq_send = nullptr; }
		if (rc->cq_recv) { rc->ibv.destroy_cq(rc->cq_recv); rc->cq_recv = nullptr; }
		if (rc->pd)      { rc->ibv.dealloc_pd(rc->pd); rc->pd = nullptr; }
		if (rc->ctx)     { rc->ibv.close_device(rc->ctx); rc->ctx = nullptr; }
		free(rc->tx_buf); rc->tx_buf = nullptr;
		free(rc->rx_buf); rc->rx_buf = nullptr;
	}
	return ok;
}

/* Striped multi-port RDMA_WRITE_WITH_IMM over [1..stripes.size()] RC QPs in parallel.
 * Works identically for pinned host MR (mr_tx->lkey -> next_rx_addr) and GPUDirect HBM DMA-BUF MR
 * (mr_dmabuf->lkey -> next_dmabuf_va + remote_rx_off) with ZERO host copy! */
static int rdma_striped_exchange(go_ring_comm_t *rc,
				 uint64_t local_tx_addr, uint32_t local_lkey, size_t tx_bytes,
				 uint64_t remote_rx_addr, uint32_t remote_rkey, size_t rx_bytes,
				 uint32_t step_tag, bool is_zero_copy)
{
	if (!rc->rdma_active || rc->stripes.empty() || !rc->ctx ||
	    !rc->ctx->ops.post_send || !rc->ctx->ops.post_recv || !rc->ctx->ops.poll_cq) {
		return -1;
	}

	const size_t n_avail = rc->stripes.size();
	const size_t k_tx = (tx_bytes >= GO_STRIPE_MIN_BYTES && n_avail > 1) ? n_avail : 1;
	const size_t k_rx = (rx_bytes >= GO_STRIPE_MIN_BYTES && n_avail > 1) ? n_avail : 1;

	/* 1. Post empty Recv WRs on qp_prev for each incoming stripe */
	for (size_t k = 0; k < k_rx; k++) {
		struct go_ibv_recv_wr rwr, *bad_rwr = nullptr;
		memset(&rwr, 0, sizeof(rwr));
		rwr.wr_id = ((uint64_t)step_tag << 8) | (uint64_t)k;
		if (rc->ctx->ops.post_recv(rc->stripes[k].qp_prev, &rwr, &bad_rwr) != 0) return -1;
	}

	/* 2. Post striped IBV_WR_RDMA_WRITE_WITH_IMM WRs across k_tx active RoCE ports */
	size_t base_chunk = tx_bytes / k_tx;
	size_t rem = tx_bytes % k_tx;
	size_t cur_off = 0;
	for (size_t k = 0; k < k_tx; k++) {
		size_t seg_len = base_chunk + (k < rem ? 1u : 0u);
		struct go_ibv_sge sge;
		sge.addr = local_tx_addr + cur_off;
		sge.length = (uint32_t)seg_len;
		sge.lkey = local_lkey;

		struct go_ibv_send_wr swr, *bad_swr = nullptr;
		memset(&swr, 0, sizeof(swr));
		swr.wr_id = ((uint64_t)step_tag << 8) | (uint64_t)k;
		swr.sg_list = &sge;
		swr.num_sge = (seg_len > 0) ? 1 : 0;
		swr.opcode = GO_IBV_WR_RDMA_WRITE_WITH_IMM;
		swr.send_flags = GO_IBV_SEND_SIGNALED;
		swr.imm_data = htonl((step_tag << 8) | (uint32_t)k);
		swr.rdma.remote_addr = remote_rx_addr + cur_off;
		swr.rdma.rkey = remote_rkey;
		if (rc->ctx->ops.post_send(rc->stripes[k].qp_next, &swr, &bad_swr) != 0) return -1;
		cur_off += seg_len;
	}

	/* 3. Poll completions across all k_tx sends & k_rx recvs */
	struct go_ibv_wc wcs[GO_MAX_STRIPE_PORTS];
	size_t got_s = 0, got_r = 0;
	while (got_s < k_tx || got_r < k_rx) {
		if (got_s < k_tx) {
			int n = rc->ctx->ops.poll_cq(rc->cq_send, (int)(k_tx - got_s), wcs);
			if (n < 0) return -1;
			for (int i = 0; i < n; i++) {
				if (wcs[i].status != GO_IBV_WC_SUCCESS) return -1;
				got_s++;
			}
		}
		if (got_r < k_rx) {
			int n = rc->ctx->ops.poll_cq(rc->cq_recv, (int)(k_rx - got_r), wcs);
			if (n < 0) return -1;
			for (int i = 0; i < n; i++) {
				if (wcs[i].status != GO_IBV_WC_SUCCESS) return -1;
				got_r++;
			}
		}
	}

	rc->rdma_posts += k_tx;
	rc->bytes_transferred += tx_bytes;
	if (is_zero_copy) rc->zero_copy_bytes += tx_bytes;
	return 0;
}

/* Exchange 1 host-buffer chunk in full duplex: send `tx_bytes` to next, receive `rx_bytes` from prev */
static int ring_step_exchange(go_ring_comm_t *rc,
			      const void *tx_ptr, size_t tx_bytes,
			      void *rx_ptr, size_t rx_bytes, uint32_t step_tag)
{
	if (rc->rdma_active && !rc->stripes.empty()) {
		if (tx_bytes > 0) memcpy(rc->tx_buf, tx_ptr, tx_bytes);
		if (rdma_striped_exchange(rc,
					  (uint64_t)(uintptr_t)rc->tx_buf, rc->mr_tx->lkey, tx_bytes,
					  rc->next_rx_addr, rc->next_rx_rkey, rx_bytes,
					  step_tag, false) != 0) {
			return -1;
		}
		if (rx_bytes > 0) memcpy(rx_ptr, rc->rx_buf, rx_bytes);
		return 0;
	}

	/* Direct Neighbor TCP-Ring full-duplex exchange (concurrent send+recv -> never deadlocks!) */
	int rx_err = 0;
	std::thread rx_th([&]() {
		if (rx_bytes > 0 && recv_all(rc->prev_fd, rx_ptr, rx_bytes) != 0) rx_err = -1;
	});
	int tx_err = (tx_bytes > 0 && send_all(rc->next_fd, tx_ptr, tx_bytes) != 0) ? -1 : 0;
	rx_th.join();
	if (tx_err != 0 || rx_err != 0) return -1;
	rc->bytes_transferred += tx_bytes;
	return 0;
}

/* One-way RDMA-capable send/recv helpers for pipelined broadcast */
static int ring_send_next(go_ring_comm_t *rc, const void *tx_ptr, size_t tx_bytes, uint32_t step_tag)
{
	if (rc->rdma_active && !rc->stripes.empty() && rc->ctx && rc->ctx->ops.post_send && rc->ctx->ops.poll_cq) {
		const size_t n_avail = rc->stripes.size();
		const size_t k_tx = (tx_bytes >= GO_STRIPE_MIN_BYTES && n_avail > 1) ? n_avail : 1;
		if (tx_bytes > 0) memcpy(rc->tx_buf, tx_ptr, tx_bytes);
		size_t base_chunk = tx_bytes / k_tx;
		size_t rem = tx_bytes % k_tx;
		size_t cur_off = 0;
		for (size_t k = 0; k < k_tx; k++) {
			size_t seg_len = base_chunk + (k < rem ? 1u : 0u);
			struct go_ibv_sge sge;
			sge.addr = (uint64_t)(uintptr_t)rc->tx_buf + cur_off;
			sge.length = (uint32_t)seg_len;
			sge.lkey = rc->mr_tx->lkey;
			struct go_ibv_send_wr swr, *bad_swr = nullptr;
			memset(&swr, 0, sizeof(swr));
			swr.wr_id = ((uint64_t)step_tag << 8) | (uint64_t)k;
			swr.sg_list = &sge;
			swr.num_sge = (seg_len > 0) ? 1 : 0;
			swr.opcode = GO_IBV_WR_RDMA_WRITE_WITH_IMM;
			swr.send_flags = GO_IBV_SEND_SIGNALED;
			swr.imm_data = htonl((step_tag << 8) | (uint32_t)k);
			swr.rdma.remote_addr = rc->next_rx_addr + cur_off;
			swr.rdma.rkey = rc->next_rx_rkey;
			if (rc->ctx->ops.post_send(rc->stripes[k].qp_next, &swr, &bad_swr) != 0) return -1;
			cur_off += seg_len;
		}
		struct go_ibv_wc wcs[GO_MAX_STRIPE_PORTS];
		size_t got = 0;
		while (got < k_tx) {
			int n = rc->ctx->ops.poll_cq(rc->cq_send, (int)(k_tx - got), wcs);
			if (n < 0) return -1;
			for (int i = 0; i < n; i++) {
				if (wcs[i].status != GO_IBV_WC_SUCCESS) return -1;
				got++;
			}
		}
		rc->rdma_posts += k_tx;
		rc->bytes_transferred += tx_bytes;
		return 0;
	}
	if (tx_bytes > 0 && send_all(rc->next_fd, tx_ptr, tx_bytes) != 0) return -1;
	rc->bytes_transferred += tx_bytes;
	return 0;
}

static int ring_recv_prev(go_ring_comm_t *rc, void *rx_ptr, size_t rx_bytes, uint32_t step_tag)
{
	if (rc->rdma_active && !rc->stripes.empty() && rc->ctx && rc->ctx->ops.post_recv && rc->ctx->ops.poll_cq) {
		const size_t n_avail = rc->stripes.size();
		const size_t k_rx = (rx_bytes >= GO_STRIPE_MIN_BYTES && n_avail > 1) ? n_avail : 1;
		for (size_t k = 0; k < k_rx; k++) {
			struct go_ibv_recv_wr rwr, *bad_rwr = nullptr;
			memset(&rwr, 0, sizeof(rwr));
			rwr.wr_id = ((uint64_t)step_tag << 8) | (uint64_t)k;
			if (rc->ctx->ops.post_recv(rc->stripes[k].qp_prev, &rwr, &bad_rwr) != 0) return -1;
		}
		struct go_ibv_wc wcs[GO_MAX_STRIPE_PORTS];
		size_t got = 0;
		while (got < k_rx) {
			int n = rc->ctx->ops.poll_cq(rc->cq_recv, (int)(k_rx - got), wcs);
			if (n < 0) return -1;
			for (int i = 0; i < n; i++) {
				if (wcs[i].status != GO_IBV_WC_SUCCESS) return -1;
				got++;
			}
		}
		if (rx_bytes > 0) memcpy(rx_ptr, rc->rx_buf, rx_bytes);
		return 0;
	}
	if (rx_bytes > 0 && recv_all(rc->prev_fd, rx_ptr, rx_bytes) != 0) return -1;
	return 0;
}

extern "C" {

go_ring_comm_t *go_ring_create(int rank, int world_size, size_t max_bytes,
			       const char *master_addr, int master_port,
			       int roce_port, int try_rdma, int core_fd,
			       char *err_buf, size_t err_sz)
{
	if (err_buf && err_sz) err_buf[0] = '\0';
	go_ring_comm_t *rc = new go_ring_comm_t();
	rc->rank = rank;
	rc->world_size = world_size;
	rc->max_bytes = (max_bytes + 4095ull) & ~size_t(4095);
	rc->tmp_rx.resize(rc->max_bytes);
	rc->tmp_f32.resize(rc->max_bytes / sizeof(float));

	if (world_size <= 1) {
		rc->transport_name = try_rdma ? "roce-single" : "tcp-ring-single";
		return rc;
	}

	if (setup_neighbor_ring_tcp(rc, master_addr, master_port) != 0) {
		if (err_buf && err_sz)
			snprintf(err_buf, err_sz, "ring OOB/neighbor setup failed (%s:%d)",
				 master_addr ? master_addr : "127.0.0.1", master_port);
		go_ring_destroy(rc);
		return nullptr;
	}

	if (try_rdma) {
		rc->rdma_active = try_init_rdma_ring(rc, roce_port, core_fd);
		if (rc->rdma_active) {
			rc->transport_name = (rc->stripes.size() > 1) ? "roce-rdma-striped" : "roce-rdma-ring";
		} else {
			rc->transport_name = "roce-fallback-tcp-ring";
		}
	} else {
		rc->transport_name = "tcp-ring";
	}
	return rc;
}

void go_ring_destroy(go_ring_comm_t *rc)
{
	if (!rc) return;
	for (auto &pq : rc->stripes) {
		if (pq.qp_next) rc->ibv.destroy_qp(pq.qp_next);
		if (pq.qp_prev) rc->ibv.destroy_qp(pq.qp_prev);
	}
	rc->stripes.clear();
	if (rc->mr_dmabuf) rc->ibv.dereg_mr(rc->mr_dmabuf);
	if (rc->dmabuf_fd >= 0) close(rc->dmabuf_fd);
	if (rc->mr_tx)   rc->ibv.dereg_mr(rc->mr_tx);
	if (rc->mr_rx)   rc->ibv.dereg_mr(rc->mr_rx);
	if (rc->cq_send) rc->ibv.destroy_cq(rc->cq_send);
	if (rc->cq_recv) rc->ibv.destroy_cq(rc->cq_recv);
	if (rc->pd)      rc->ibv.dealloc_pd(rc->pd);
	if (rc->ctx)     rc->ibv.close_device(rc->ctx);
	rc->ibv.unload();
	free(rc->tx_buf);
	free(rc->rx_buf);
	if (rc->next_fd >= 0) close(rc->next_fd);
	if (rc->prev_fd >= 0) close(rc->prev_fd);
	delete rc;
}

const char *go_ring_transport_name(const go_ring_comm_t *rc) { return rc ? rc->transport_name.c_str() : "none"; }
const char *go_ring_rdma_dev_name(const go_ring_comm_t *rc)  { return rc ? rc->rdma_dev_name.c_str() : ""; }
int         go_ring_rdma_is_active(const go_ring_comm_t *rc) { return (rc && rc->rdma_active) ? 1 : 0; }
int         go_ring_dmabuf_is_active(const go_ring_comm_t *rc) { return (rc && rc->dmabuf_active) ? 1 : 0; }
int         go_ring_gpudirect_is_ready(const go_ring_comm_t *rc) { return (rc && rc->gpudirect_ready) ? 1 : 0; }
int         go_ring_dmabuf_fd(const go_ring_comm_t *rc)      { return rc ? rc->dmabuf_fd : -1; }
uint64_t    go_ring_dmabuf_hbm_va(const go_ring_comm_t *rc)  { return rc ? rc->dmabuf_hbm_va : 0; }
size_t      go_ring_dmabuf_bytes(const go_ring_comm_t *rc)   { return rc ? rc->dmabuf_bytes : 0; }
uint64_t    go_ring_ops_count(const go_ring_comm_t *rc)      { return rc ? rc->ops_count : 0; }
uint64_t    go_ring_bytes_transferred(const go_ring_comm_t *rc) { return rc ? rc->bytes_transferred : 0; }

void go_ring_get_roce_info(const go_ring_comm_t *rc, struct go_roce_verbs_info *out)
{
	if (!out) return;
	memset(out, 0, sizeof(*out));
	if (!rc) return;
	snprintf(out->dev_name, sizeof(out->dev_name), "%s", rc->rdma_dev_name.c_str());
	snprintf(out->transport, sizeof(out->transport), "%s", rc->transport_name.c_str());
	out->num_ports = rc->num_ports;
	out->active_ports = rc->active_ports;
	out->striped_ports = (uint32_t)rc->stripes.size();
	out->qp_count = (uint32_t)(rc->stripes.size() * 2u);
	out->aggregate_gbps = rc->aggregate_gbps;
	out->verbs_opened = rc->verbs_opened ? 1 : 0;
	out->qp_init_ok = rc->qp_init_ok ? 1 : 0;
	out->routable_gid = rc->routable_gid ? 1 : 0;
	out->rdma_active = rc->rdma_active ? 1 : 0;
	out->dmabuf_mr_active = rc->dmabuf_active ? 1 : 0;
	out->gpudirect_zero_copy = rc->gpudirect_ready ? 1 : 0;
	out->rdma_posts = rc->rdma_posts;
	out->zero_copy_bytes = rc->zero_copy_bytes;
}

int go_ring_probe_verbs(int core_fd, int dmabuf_fd, uint64_t hbm_va, size_t dmabuf_bytes,
			struct go_roce_verbs_info *out)
{
	if (!out) return -1;
	memset(out, 0, sizeof(*out));
	VerbsApi ibv;
	if (!ibv.load()) {
		snprintf(out->transport, sizeof(out->transport), "tcp-ring");
		return 0;
	}
	int n_dev = 0;
	void **list = ibv.get_device_list(&n_dev);
	if (!list || n_dev <= 0) {
		ibv.unload();
		snprintf(out->transport, sizeof(out->transport), "tcp-ring");
		return 0;
	}

	void *chosen = nullptr;
	const char *chosen_nm = nullptr;
	for (int i = 0; i < n_dev; i++) {
		const char *nm = ibv.get_device_name(list[i]);
		if (nm && strncmp(nm, "hbl_", 4) == 0) {
			chosen = list[i];
			chosen_nm = nm;
			break;
		}
	}
	if (!chosen) {
		chosen = list[0];
		chosen_nm = ibv.get_device_name(chosen);
	}
	if (chosen_nm) snprintf(out->dev_name, sizeof(out->dev_name), "%s", chosen_nm);

	struct go_ibv_context *ctx = ibv.open_dev(chosen, core_fd);
	if (ctx) {
		std::vector<ProbedPort> rports;
		scan_device_ports(ibv, ctx, 0, out->num_ports, out->active_ports, out->aggregate_gbps, rports);
		out->routable_gid = rports.empty() ? 0 : 1;

		void *pd = ibv.alloc_pd(ctx);
		void *cq = pd ? ibv.create_cq(ctx, 64, nullptr, nullptr, 0) : nullptr;
		if (pd) {
			out->verbs_opened = 1;
			/* Probe real RC QP creation + RESET->INIT state transition on first active port */
			if (cq) {
				struct go_ibv_qp_init_attr qa;
				memset(&qa, 0, sizeof(qa));
				qa.send_cq = cq;
				qa.recv_cq = cq;
				qa.qp_type = GO_IBV_QPT_RC;
				qa.cap.max_send_wr = 16;
				qa.cap.max_recv_wr = 16;
				qa.cap.max_send_sge = 1;
				qa.cap.max_recv_sge = 1;
				struct go_ibv_qp *qp = ibv.create_qp(pd, &qa);
				if (qp) {
					uint8_t probe_port = !rports.empty() ? rports[0].port_num : 1u;
					if (qp_to_init(ibv, qp, probe_port)) {
						out->qp_init_ok = 1;
						out->qp_count = 1;
					}
					ibv.destroy_qp(qp);
				}
			}
			/* Probe GPUDirect HBM DMA-BUF MR registration if caller supplied an exported HBM fd */
			if (dmabuf_fd >= 0 && dmabuf_bytes > 0 && ibv.reg_dmabuf_mr) {
				int acc = GO_IBV_ACCESS_LOCAL_WRITE | GO_IBV_ACCESS_REMOTE_WRITE | GO_IBV_ACCESS_REMOTE_READ;
				struct go_ibv_mr *mr = ibv.reg_dmabuf_mr(pd, 0, dmabuf_bytes, hbm_va, dmabuf_fd, acc);
				if (mr) {
					out->dmabuf_mr_active = 1;
					ibv.dereg_mr(mr);
				}
			}
		}
		if (cq) ibv.destroy_cq(cq);
		if (pd) ibv.dealloc_pd(pd);
		ibv.close_device(ctx);
	}
	ibv.free_device_list(list);
	ibv.unload();

	if (out->routable_gid && out->dmabuf_mr_active) {
		snprintf(out->transport, sizeof(out->transport), "roce-gpudirect-striped");
	} else if (out->routable_gid) {
		snprintf(out->transport, sizeof(out->transport), "roce-rdma-striped");
	} else {
		snprintf(out->transport, sizeof(out->transport), "roce-fallback-tcp-ring");
	}
	return 0;
}

int go_ring_reg_dmabuf(go_ring_comm_t *rc, int core_fd, int dmabuf_fd, uint64_t hbm_va, size_t bytes)
{
	if (!rc || dmabuf_fd < 0 || bytes == 0) return -1;
	if (rc->mr_dmabuf) {
		rc->ibv.dereg_mr(rc->mr_dmabuf);
		rc->mr_dmabuf = nullptr;
	}
	if (rc->dmabuf_fd >= 0) {
		close(rc->dmabuf_fd);
		rc->dmabuf_fd = -1;
	}
	rc->dmabuf_fd = dmabuf_fd;
	rc->dmabuf_hbm_va = hbm_va;
	rc->dmabuf_bytes = bytes;
	rc->dmabuf_active = false;
	rc->gpudirect_ready = false;

	/* Ensure Verbs API + Gaudi2 hbl_N PD are open even when probing DMA-BUF on a single-card node */
	if (!rc->ibv.dl) rc->ibv.load();
	if (!rc->ibv.reg_dmabuf_mr) return 1; /* DMA-BUF fd exported cleanly, no ibv_reg_dmabuf_mr symbol */

	if (!rc->pd && rc->ibv.get_device_list && rc->ibv.open_device && rc->ibv.alloc_pd) {
		int n_dev = 0;
		void **list = rc->ibv.get_device_list(&n_dev);
		if (list) {
			void *chosen = nullptr;
			for (int i = 0; i < n_dev; i++) {
				const char *nm = rc->ibv.get_device_name(list[i]);
				if (nm && strncmp(nm, "hbl_", 4) == 0) {
					chosen = list[i];
					rc->rdma_dev_name = nm;
					break;
				}
			}
			if (!chosen && n_dev > 0) {
				chosen = list[0];
				const char *nm = rc->ibv.get_device_name(chosen);
				if (nm) rc->rdma_dev_name = nm;
			}
			if (chosen) {
				rc->ctx = rc->ibv.open_dev(chosen, core_fd);
				if (rc->ctx) {
					rc->pd = rc->ibv.alloc_pd(rc->ctx);
					rc->verbs_opened = (rc->pd != nullptr);
				}
			}
			rc->ibv.free_device_list(list);
		}
	}
	if (!rc->pd) return 1;

	int access = GO_IBV_ACCESS_LOCAL_WRITE | GO_IBV_ACCESS_REMOTE_WRITE | GO_IBV_ACCESS_REMOTE_READ;
	rc->mr_dmabuf = rc->ibv.reg_dmabuf_mr(rc->pd, 0, bytes, hbm_va, dmabuf_fd, access);
	if (rc->mr_dmabuf) {
		rc->dmabuf_active = true;
		/* If RDMA ring is active across ranks, exchange remote HBM DMA-BUF {va, bytes, rkey}
		 * so collectives can issue zero-copy HBM-to-HBM IBV_WR_RDMA_WRITE_WITH_IMM! */
		if (rc->rdma_active && rc->world_size > 1 && rc->next_fd >= 0 && rc->prev_fd >= 0) {
			RdmaDmabufPeerInfo my_info, from_next;
			memset(&my_info, 0, sizeof(my_info));
			memset(&from_next, 0, sizeof(from_next));
			my_info.hbm_va = hbm_va;
			my_info.bytes = bytes;
			my_info.rkey = rc->mr_dmabuf->rkey;
			my_info.valid = 1;

			int ex_rc = 0;
			std::thread rx_th([&]() {
				if (recv_all(rc->next_fd, &from_next, sizeof(from_next)) != 0) ex_rc = -1;
			});
			if (send_all(rc->prev_fd, &my_info, sizeof(my_info)) != 0) ex_rc = -1;
			rx_th.join();

			if (ex_rc == 0 && from_next.valid) {
				rc->next_dmabuf_va = from_next.hbm_va;
				rc->next_dmabuf_bytes = (size_t)from_next.bytes;
				rc->next_dmabuf_rkey = from_next.rkey;
				rc->gpudirect_ready = true;
				rc->transport_name = (rc->stripes.size() > 1)
					? "roce-gpudirect-striped" : "roce-gpudirect-ring";
			}
		}
		return 0;
	}
	return 1; /* DMA-BUF exported, driver rejected MR (e.g. unrouted/unlinked NIC); graceful fallback */
}

int go_ring_exchange_hbm(go_ring_comm_t *rc,
			 size_t local_tx_off, size_t tx_bytes,
			 size_t remote_rx_off, size_t rx_bytes,
			 uint32_t step_tag)
{
	if (!rc || !rc->gpudirect_ready || !rc->mr_dmabuf) return -1;
	if (local_tx_off + tx_bytes > rc->dmabuf_bytes ||
	    remote_rx_off + tx_bytes > rc->next_dmabuf_bytes) {
		return -1;
	}
	return rdma_striped_exchange(rc,
				     rc->dmabuf_hbm_va + local_tx_off, rc->mr_dmabuf->lkey, tx_bytes,
				     rc->next_dmabuf_va + remote_rx_off, rc->next_dmabuf_rkey, rx_bytes,
				     step_tag, true);
}

int go_ring_barrier(go_ring_comm_t *rc)
{
	if (!rc || rc->world_size <= 1) return 0;
	uint32_t tok = 0x5A5A0000u | (uint32_t)rc->rank;
	uint32_t rx  = 0;
	for (int s = 0; s < rc->world_size - 1; s++) {
		if (ring_step_exchange(rc, &tok, sizeof(tok), &rx, sizeof(rx), (uint32_t)s) != 0)
			return -1;
	}
	rc->ops_count++;
	return 0;
}

int go_ring_allreduce_f32(go_ring_comm_t *rc, float *data, size_t count)
{
	if (!rc || !data || count == 0 || rc->world_size <= 1) return 0;
	const int W = rc->world_size;
	const int R = rc->rank;

	/* Partition `count` elements into W contiguous chunks */
	std::vector<size_t> off((size_t)W + 1, 0);
	for (int i = 0; i < W; i++) {
		size_t ch = count / (size_t)W + ((size_t)i < (count % (size_t)W) ? 1u : 0u);
		off[(size_t)i + 1] = off[(size_t)i] + ch;
	}

	float *rx_f32 = (float *)rc->tmp_rx.data();

	/* Phase 1: Reduce-Scatter (W - 1 ring steps) */
	for (int s = 0; s < W - 1; s++) {
		int send_c = (R - s + W) % W;
		int recv_c = (R - s - 1 + W) % W;
		size_t s_cnt = off[(size_t)send_c + 1] - off[(size_t)send_c];
		size_t r_cnt = off[(size_t)recv_c + 1] - off[(size_t)recv_c];
		if (ring_step_exchange(rc,
				       data + off[(size_t)send_c], s_cnt * sizeof(float),
				       rx_f32, r_cnt * sizeof(float),
				       (uint32_t)s) != 0)
			return -1;
		float *dst = data + off[(size_t)recv_c];
		for (size_t i = 0; i < r_cnt; i++) dst[i] += rx_f32[i];
	}

	/* Phase 2: AllGather (W - 1 ring steps) */
	for (int s = 0; s < W - 1; s++) {
		int send_c = (R - s + 1 + W) % W;
		int recv_c = (R - s + W) % W;
		size_t s_cnt = off[(size_t)send_c + 1] - off[(size_t)send_c];
		size_t r_cnt = off[(size_t)recv_c + 1] - off[(size_t)recv_c];
		if (ring_step_exchange(rc,
				       data + off[(size_t)send_c], s_cnt * sizeof(float),
				       data + off[(size_t)recv_c], r_cnt * sizeof(float),
				       (uint32_t)(W + s)) != 0)
			return -1;
	}

	rc->ops_count++;
	return 0;
}

int go_ring_allreduce_bf16(go_ring_comm_t *rc, uint16_t *data, size_t count)
{
	if (!rc || !data || count == 0 || rc->world_size <= 1) return 0;
	if (rc->tmp_f32.size() < count) rc->tmp_f32.resize(count);
	for (size_t i = 0; i < count; i++) rc->tmp_f32[i] = bf16_to_f32(data[i]);
	if (go_ring_allreduce_f32(rc, rc->tmp_f32.data(), count) != 0) return -1;
	for (size_t i = 0; i < count; i++) data[i] = f32_to_bf16(rc->tmp_f32[i]);
	return 0;
}

int go_ring_allgather(go_ring_comm_t *rc, void *dst_v, const void *src_v, size_t bytes_per_rank)
{
	if (!rc || !dst_v || !src_v || bytes_per_rank == 0) return 0;
	uint8_t *dst = (uint8_t *)dst_v;
	const int W = rc->world_size;
	const int R = rc->rank;
	memcpy(dst + (size_t)R * bytes_per_rank, src_v, bytes_per_rank);
	if (W <= 1) return 0;

	for (int s = 0; s < W - 1; s++) {
		int send_c = (R - s + W) % W;
		int recv_c = (R - s - 1 + W) % W;
		if (ring_step_exchange(rc,
				       dst + (size_t)send_c * bytes_per_rank, bytes_per_rank,
				       dst + (size_t)recv_c * bytes_per_rank, bytes_per_rank,
				       (uint32_t)s) != 0)
			return -1;
	}
	rc->ops_count++;
	return 0;
}

int go_ring_alltoall(go_ring_comm_t *rc, void *dst_v, const void *src_v, size_t bytes_per_peer)
{
	if (!rc || !dst_v || !src_v || bytes_per_peer == 0) return 0;
	const int W = rc->world_size;
	const int R = rc->rank;
	const uint8_t *src = (const uint8_t *)src_v;
	uint8_t *dst = (uint8_t *)dst_v;

	/* Local self-slice */
	memcpy(dst + (size_t)R * bytes_per_peer, src + (size_t)R * bytes_per_peer, bytes_per_peer);
	if (W <= 1) return 0;

	/* Relay clockwise in (W-1) ring steps: step s forwards (W-1-s) slices and delivers 1 slice to dst */
	std::vector<uint8_t> cur((size_t)(W - 1) * bytes_per_peer);
	std::vector<uint8_t> rx((size_t)(W - 1) * bytes_per_peer);
	for (int d = 1; d < W; d++) {
		int target = (R + d) % W;
		memcpy(cur.data() + (size_t)(d - 1) * bytes_per_peer,
		       src + (size_t)target * bytes_per_peer,
		       bytes_per_peer);
	}

	for (int s = 0; s < W - 1; s++) {
		size_t n_slices = (size_t)(W - 1 - s);
		size_t xfer = n_slices * bytes_per_peer;
		if (ring_step_exchange(rc, cur.data(), xfer, rx.data(), xfer, (uint32_t)(0xA2A0u + s)) != 0)
			return -1;
		int src_rank = (R - s - 1 + W) % W;
		memcpy(dst + (size_t)src_rank * bytes_per_peer, rx.data(), bytes_per_peer);
		if (n_slices > 1) {
			memcpy(cur.data(), rx.data() + bytes_per_peer, (n_slices - 1) * bytes_per_peer);
		}
	}
	rc->ops_count++;
	return 0;
}

int go_ring_broadcast(go_ring_comm_t *rc, void *data, size_t bytes, int root)
{
	if (!rc || !data || bytes == 0 || rc->world_size <= 1) return 0;
	const int W = rc->world_size;
	const int R = rc->rank;
	/* RDMA-capable pipelined broadcast along ring: root -> (root+1)%W -> ... -> (root-1)%W */
	int dist = (R - root + W) % W;
	if (dist > 0) {
		if (ring_recv_prev(rc, data, bytes, (uint32_t)(0xBC00u + dist)) != 0) return -1;
	}
	if (dist < W - 1) {
		if (ring_send_next(rc, data, bytes, (uint32_t)(0xBC00u + dist + 1)) != 0) return -1;
	}
	rc->ops_count++;
	return 0;
}

} /* extern "C" */
