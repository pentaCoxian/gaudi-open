/* SPDX-License-Identifier: MIT
 * go_test_v07.cpp — Hardware self-test for gaudi-open v0.7.0 features on Intel Gaudi2 (HL-225):
 *   1. Version & ABI 0x000700 ("0.7.0") + Zero-SynapseAI audit
 *   2. Live libibverbs.so.1 RoCE Verbs Stack Probe on Gaudi2 hbl_0 (go_roce_probe_verbs):
 *      open_device -> alloc_pd -> create_cq -> 24-port scan (2400 Gbps) -> RC QP create+INIT -> HBM DMA-BUF MR probe
 *   3. 8-Rank (W=8) Multi-Transport Ring Collectives (AllReduce-FP32, AllReduce-BF16, AllGather, EP=8 AllToAll,
 *      RDMA-capable Broadcast) + HBM DMA-BUF registration + go_comm_get_roce_info diagnostics
 */
#include "gaudi_open.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

static uint16_t f32_to_bf16(float x) {
	uint32_t u;
	memcpy(&u, &x, 4);
	return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
	uint32_t u = (uint32_t)b << 16;
	float f;
	memcpy(&f, &u, 4);
	return f;
}

/* 1. Version / ABI 0x000700 + Zero-SynapseAI */
static int test_version_v07(void) {
	printf("[1/3] Version / ABI (0.7.0 / 0x000700) + Zero-SynapseAI... ");
	if (strcmp(go_version_string(), "0.7.0") != 0 || go_abi_version() != 0x000700u) {
		printf("FAIL (got %s / 0x%06x)\n", go_version_string(), go_abi_version());
		return 1;
	}
	int bad = go_audit_zero_synapse(nullptr, 0);
	if (bad != 0) {
		printf("FAIL (synapse_libs=%d)\n", bad);
		return 1;
	}
	printf("PASS (v%s, ABI 0x%06x, 0 SynapseAI libs)\n", go_version_string(), go_abi_version());
	return 0;
}

/* 2. Live libibverbs.so.1 RoCE Verbs Stack Probe on Gaudi2 hbl_0 */
static int test_roce_verbs_probe(go_device_t *dev) {
	printf("[2/3] Live RoCE Verbs Stack Probe (hbl_0, RC QP INIT, HBM DMA-BUF)... ");
	struct go_roce_verbs_info vi;
	if (go_roce_probe_verbs(dev, &vi) != 0) {
		printf("FAIL (go_roce_probe_verbs returned error: %s)\n", go_last_error());
		return 1;
	}
	if (vi.dev_name[0] == '\0' || !vi.verbs_opened || vi.num_ports == 0) {
		printf("FAIL (dev='%s' opened=%d ports=%u)\n", vi.dev_name, vi.verbs_opened, vi.num_ports);
		return 1;
	}
	printf("PASS (dev=%s ports=%u/%u agg=%uGbps qp_init=%d routable_gid=%d dmabuf_mr=%d transport=%s)\n",
	       vi.dev_name, vi.active_ports, vi.num_ports, vi.aggregate_gbps,
	       vi.qp_init_ok, vi.routable_gid, vi.dmabuf_mr_active, vi.transport);
	return 0;
}

/* 3. 8-Rank (W=8) Multi-Transport Ring Collectives + DMA-BUF + go_comm_get_roce_info */
static int test_8rank_roce_ring(go_device_t *dev) {
	printf("[3/3] 8-Rank (W=8) RoCE-Ring Collectives (AR-F32/BF16, AG, EP=8 A2A, Bcast, DMA-BUF)... ");
	const int W = 8;
	const int base_port = 29770 + (getpid() % 100);
	const size_t N = 4096;
	const size_t max_bytes = 256u * 1024u;

	std::vector<uint64_t> va_ar(W), va_bf(W), va_ag_s(W), va_ag_d(W), va_a2a_s(W), va_a2a_d(W), va_bc(W);
	for (int r = 0; r < W; r++) {
		va_ar[r]    = go_malloc(dev, N * sizeof(float), 4096);
		va_bf[r]    = go_malloc(dev, N * sizeof(uint16_t), 4096);
		va_ag_s[r]  = go_malloc(dev, 512 * sizeof(float), 4096);
		va_ag_d[r]  = go_malloc(dev, (size_t)W * 512 * sizeof(float), 4096);
		va_a2a_s[r] = go_malloc(dev, (size_t)W * 256 * sizeof(float), 4096);
		va_a2a_d[r] = go_malloc(dev, (size_t)W * 256 * sizeof(float), 4096);
		va_bc[r]    = go_malloc(dev, 1024 * sizeof(float), 4096);
	}

	std::vector<int> errs(W, 0);
	std::vector<struct go_roce_verbs_info> rinfos(W);
	std::vector<struct go_comm_stats> cstats(W);

	std::vector<std::thread> ths;
	for (int r = 0; r < W; r++) {
		ths.emplace_back([&, r]() {
			struct go_comm_cfg cfg;
			memset(&cfg, 0, sizeof(cfg));
			cfg.group_name  = "go_v07_ring8";
			cfg.rank        = r;
			cfg.world_size  = W;
			cfg.max_bytes   = max_bytes;
			cfg.transport   = GO_COMM_ROCE;
			cfg.master_addr = "127.0.0.1";
			cfg.master_port = base_port;
			cfg.roce_port   = 0;

			go_comm_t *c = go_comm_create_ex(&cfg);
			if (!c) { errs[r] = 1; return; }

			/* Register HBM DMA-BUF on rank buffer */
			if (go_comm_reg_dmabuf(c, dev, va_ar[r], N * sizeof(float)) != 0) {
				errs[r] = 2;
				go_comm_destroy(c);
				return;
			}

			/* (a) AllReduce FP32: rank r holds (r+1) + 0.001*i -> sum = 36 + 0.008*i */
			std::vector<float> h_f32(N);
			for (size_t i = 0; i < N; i++) h_f32[i] = (float)(r + 1) + 0.001f * (float)i;
			go_memcpy_h2d(dev, va_ar[r], h_f32.data(), N * sizeof(float));
			if (go_comm_allreduce_f32(c, dev, va_ar[r], va_ar[r], N) != 0) { errs[r] = 3; go_comm_destroy(c); return; }
			go_memcpy_d2h(dev, h_f32.data(), va_ar[r], N * sizeof(float));
			for (size_t i = 0; i < N; i++) {
				float expv = 36.0f + 0.008f * (float)i;
				if (fabsf(h_f32[i] - expv) > 1e-3f) { errs[r] = 4; break; }
			}

			/* (b) AllReduce BF16 */
			std::vector<uint16_t> h_bf(N);
			for (size_t i = 0; i < N; i++) h_bf[i] = f32_to_bf16((float)(r + 1) * 0.25f);
			go_memcpy_h2d(dev, va_bf[r], h_bf.data(), N * sizeof(uint16_t));
			if (go_comm_allreduce_bf16(c, dev, va_bf[r], va_bf[r], N) != 0) { errs[r] = 5; go_comm_destroy(c); return; }
			go_memcpy_d2h(dev, h_bf.data(), va_bf[r], N * sizeof(uint16_t));
			for (size_t i = 0; i < N; i++) {
				if (fabsf(bf16_to_f32(h_bf[i]) - 9.0f) > 0.1f) { errs[r] = 6; break; }
			}

			/* (c) AllGather (512 floats/rank) */
			std::vector<float> ag_s(512, (float)(100 + r));
			std::vector<float> ag_d((size_t)W * 512, 0.0f);
			go_memcpy_h2d(dev, va_ag_s[r], ag_s.data(), ag_s.size() * sizeof(float));
			if (go_comm_allgather(c, dev, va_ag_d[r], va_ag_s[r], 512 * sizeof(float)) != 0) { errs[r] = 7; go_comm_destroy(c); return; }
			go_memcpy_d2h(dev, ag_d.data(), va_ag_d[r], ag_d.size() * sizeof(float));
			for (int k = 0; k < W; k++) {
				if (fabsf(ag_d[(size_t)k * 512 + 17] - (float)(100 + k)) > 1e-5f) { errs[r] = 8; break; }
			}

			/* (d) EP=8 AllToAll (256 floats/peer): src[peer] = rank*100 + peer -> dst[src_r] = src_r*100 + rank */
			std::vector<float> a2a_s((size_t)W * 256), a2a_d((size_t)W * 256, 0.0f);
			for (int p = 0; p < W; p++)
				for (size_t i = 0; i < 256; i++) a2a_s[(size_t)p * 256 + i] = (float)(r * 100 + p);
			go_memcpy_h2d(dev, va_a2a_s[r], a2a_s.data(), a2a_s.size() * sizeof(float));
			if (go_comm_alltoall(c, dev, va_a2a_d[r], va_a2a_s[r], 256 * sizeof(float)) != 0) { errs[r] = 9; go_comm_destroy(c); return; }
			go_memcpy_d2h(dev, a2a_d.data(), va_a2a_d[r], a2a_d.size() * sizeof(float));
			for (int sr = 0; sr < W; sr++) {
				if (fabsf(a2a_d[(size_t)sr * 256 + 9] - (float)(sr * 100 + r)) > 1e-5f) { errs[r] = 10; break; }
			}

			/* (e) RDMA-capable Broadcast from root=3 */
			std::vector<float> bc(1024, (r == 3) ? 42.5f : -1.0f);
			go_memcpy_h2d(dev, va_bc[r], bc.data(), bc.size() * sizeof(float));
			if (go_comm_broadcast(c, dev, va_bc[r], bc.size() * sizeof(float), 3) != 0) { errs[r] = 11; go_comm_destroy(c); return; }
			go_memcpy_d2h(dev, bc.data(), va_bc[r], bc.size() * sizeof(float));
			for (size_t i = 0; i < 1024; i++) {
				if (fabsf(bc[i] - 42.5f) > 1e-5f) { errs[r] = 12; break; }
			}

			go_comm_get_roce_info(c, &rinfos[r]);
			go_comm_get_stats(c, &cstats[r]);
			go_comm_barrier(c);
			go_comm_destroy(c);
		});
	}
	for (auto &t : ths) t.join();

	for (int r = 0; r < W; r++) {
		go_free(dev, va_ar[r]);
		go_free(dev, va_bf[r]);
		go_free(dev, va_ag_s[r]);
		go_free(dev, va_ag_d[r]);
		go_free(dev, va_a2a_s[r]);
		go_free(dev, va_a2a_d[r]);
		go_free(dev, va_bc[r]);
	}

	for (int r = 0; r < W; r++) {
		if (errs[r] != 0) {
			printf("FAIL (rank %d error code %d)\n", r, errs[r]);
			return 1;
		}
	}
	printf("PASS (W=%d, transport=%s, dev=%s %u/%u ports, ops=%llu, dmabuf_fd=%d, rdma_active=%d, zero_copy=%d)\n",
	       W, rinfos[0].transport, rinfos[0].dev_name, rinfos[0].active_ports, rinfos[0].num_ports,
	       (unsigned long long)cstats[0].ops_count, cstats[0].dmabuf_fd,
	       rinfos[0].rdma_active, rinfos[0].gpudirect_zero_copy);
	return 0;
}

int main(void) {
	printf("=== gaudi-open v0.7.0 Hardware Self-Test ===\n");
	go_device_t *dev = go_open(0, nullptr);
	if (!dev) {
		fprintf(stderr, "FATAL: go_open(0) failed: %s\n", go_last_error());
		return 1;
	}
	int fails = 0;
	fails += test_version_v07();
	fails += test_roce_verbs_probe(dev);
	fails += test_8rank_roce_ring(dev);
	go_close(dev);
	printf("============================================\n");
	printf("Summary: %d / 3 PASSED\n", 3 - fails);
	return fails ? 1 : 0;
}
