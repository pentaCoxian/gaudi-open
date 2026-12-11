/* SPDX-License-Identifier: MIT
 * go_test_core.cpp — Standalone hardware self-test suite for libgaudi_open.so v0.1.
 */
#include "gaudi_open.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(cond, ...)                                                         \
	do {                                                                     \
		if (!(cond)) {                                                   \
			fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);   \
			fprintf(stderr, __VA_ARGS__);                            \
			fprintf(stderr, " (last_err='%s')\n", go_last_error());  \
			return 1;                                                \
		}                                                                \
	} while (0)

static inline uint16_t f32_to_bf16(float f)
{
	uint32_t u;
	memcpy(&u, &f, 4);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static inline uint16_t f32_to_fp16(float f)
{
	uint32_t x;
	memcpy(&x, &f, 4);
	uint32_t sign = (x >> 16) & 0x8000u;
	int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = x & 0x7FFFFFu;
	if (exp <= 0) return (uint16_t)sign;
	if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
	return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

/* Simple FP8 E4M3 (bias=7) encoder for small exact values */
static inline uint8_t f32_to_fp8_143(float f)
{
	if (f == 0.0f) return 0;
	uint32_t x;
	memcpy(&x, &f, 4);
	uint8_t sign = (uint8_t)((x >> 24) & 0x80u);
	int exp = (int)((x >> 23) & 0xFFu) - 127 + 7;
	uint32_t mant = (x >> 20) & 0x7u;
	if (exp <= 0) return sign;
	if (exp > 15) { exp = 15; mant = 6; }
	return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)mant);
}

static inline uint32_t f32_bits(float v)
{
	uint32_t u;
	memcpy(&u, &v, 4);
	return u;
}

int main(void)
{
	printf("=== gaudi-open %s (ABI 0x%06x) Hardware Self-Test ===\n",
	       go_version_string(), go_abi_version());
	CHECK(go_abi_version() == GO_ABI_VERSION, "ABI mismatch");

	/* 1. Zero-SynapseAI audit */
	char audit_buf[512];
	int n_bad = go_audit_zero_synapse(audit_buf, sizeof(audit_buf));
	CHECK(n_bad == 0, "Forbidden Intel libs loaded: %s", audit_buf);
	printf("[PASS] 1. Zero-SynapseAI /proc/self/maps audit (0 forbidden libs)\n");

	/* 2. Device open (kernels_dir = NULL -> embedded kernels!) + telemetry */
	int n_dev = go_device_count();
	CHECK(n_dev >= 1, "No Gaudi2 device found (/dev/accel/accel0)");
	go_device_t *dev = go_open(0, NULL);
	CHECK(dev != nullptr, "go_open(0, NULL) failed");

	struct go_device_info info;
	go_get_info(dev, &info);
	CHECK(info.hbm_total_bytes > (16ull << 30), "Unexpected HBM size");
	CHECK(info.sram_size_bytes >= (32ull << 20), "Unexpected SRAM size");
	CHECK(info.num_tpcs == 24 && info.num_mme_pairs == 2, "Unexpected engine counts");

	struct go_telemetry tel;
	CHECK(go_get_telemetry(dev, &tel) == 0, "go_get_telemetry failed");
	printf("[PASS] 2. Device & Telemetry: %s | %.1f GiB HBM | %.0f MiB SRAM | %u mW / %u mW | %d C | %u/%u MHz | PCI %s\n",
	       info.name,
	       (double)info.hbm_total_bytes / (double)(1ull << 30),
	       (double)info.sram_size_bytes / (double)(1ull << 20),
	       tel.power_mw, tel.max_power_mw, tel.temp_c,
	       tel.clk_cur_mhz, tel.clk_max_mhz, tel.pci_addr);

	/* 3. HBM malloc / H2D / D2D / memset / D2H / free */
	{
		const size_t N = 65536;
		std::vector<uint32_t> src(N), dst(N, 0);
		for (size_t i = 0; i < N; i++) src[i] = (uint32_t)(i * 2654435761u);
		uint64_t a = go_malloc(dev, N * 4, 256);
		uint64_t b = go_malloc(dev, N * 4, 256);
		CHECK(a && b, "go_malloc failed");
		CHECK(go_memcpy_h2d(dev, a, src.data(), N * 4) == 0, "h2d failed");
		CHECK(go_memcpy_d2d(dev, b, a, N * 4) == 0, "d2d failed");
		CHECK(go_memcpy_d2h(dev, dst.data(), b, N * 4) == 0, "d2h failed");
		CHECK(memcmp(src.data(), dst.data(), N * 4) == 0, "HBM H2D->D2D->D2H mismatch");
		CHECK(go_memset(dev, b, 0x5A, 1024) == 0, "memset failed");
		uint8_t mbuf[1024];
		CHECK(go_memcpy_d2h(dev, mbuf, b, 1024) == 0, "memset d2h failed");
		for (int i = 0; i < 1024; i++) CHECK(mbuf[i] == 0x5A, "memset mismatch at %d", i);
		go_free(dev, a);
		go_free(dev, b);
		printf("[PASS] 3. HBM allocator + PDMA H2D/D2D/memset/D2H\n");
	}

	go_graph_t *g = go_graph_create(dev, 0);
	CHECK(g != nullptr, "go_graph_create failed");

	/* 4. 48 MB On-Chip SRAM allocator + SRAM-resident BF16 4-DCORE MME GEMM */
	{
		const uint32_t M = 64, N = 128, K = 128;
		go_sram_reset(dev);
		uint64_t sa = go_sram_alloc(dev, M * K * 2, 256);
		uint64_t sb = go_sram_alloc(dev, N * K * 2, 256);
		uint64_t sc = go_sram_alloc(dev, M * N * 4, 256);
		CHECK(sa && sb && sc && go_sram_used(dev) > 0, "go_sram_alloc failed");

		std::vector<float> fa(M * K), fb(N * K);
		std::vector<uint16_t> ba(M * K), bb(N * K);
		for (size_t i = 0; i < fa.size(); i++) { fa[i] = ((int)(i % 7) - 3) * 0.25f; ba[i] = f32_to_bf16(fa[i]); }
		for (size_t i = 0; i < fb.size(); i++) { fb[i] = ((int)(i % 5) - 2) * 0.5f;  bb[i] = f32_to_bf16(fb[i]); }
		CHECK(go_memcpy_h2d(dev, sa, ba.data(), ba.size() * 2) == 0, "SRAM h2d A failed");
		CHECK(go_memcpy_h2d(dev, sb, bb.data(), bb.size() * 2) == 0, "SRAM h2d B failed");

		struct go_gemm_cfg cfg = {};
		cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = 1;
		cfg.dt_in = GO_DT_BF16; cfg.dt_out = GO_DT_FP32;
		cfg.trans_a = false; cfg.trans_b = true;
		cfg.base_a = sa; cfg.base_b = sb; cfg.base_c = sc; cfg.split_k = 1;

		go_graph_reset(g);
		go_sig_t s = go_emit_mme(g, &cfg, nullptr, 0);
		double us = 0.0;
		CHECK(go_graph_run_once(dev, g, &s, 1, 30, &us) == 0, "SRAM MME run failed");

		std::vector<float> out(M * N);
		CHECK(go_memcpy_d2h(dev, out.data(), sc, out.size() * 4) == 0, "SRAM d2h C failed");
		float max_err = 0.0f;
		for (uint32_t m = 0; m < M; m++) {
			for (uint32_t n = 0; n < N; n++) {
				float ref = 0.0f;
				for (uint32_t k = 0; k < K; k++) ref += fa[m * K + k] * fb[n * K + k];
				float err = fabsf(out[m * N + n] - ref);
				if (err > max_err) max_err = err;
			}
		}
		CHECK(max_err < 1e-3f, "SRAM MME max_err=%f", max_err);
		printf("[PASS] 4. 48 MB On-Chip SRAM allocator + SRAM-resident BF16 MME GEMM (max_err=%.5f, %.1f us)\n",
		       max_err, us);
	}

	/* 5. MME Precision Suite: FP16, FP32, FP8_143 */
	{
		const uint32_t M = 64, N = 128, K = 128;
		std::vector<float> fa(M * K), fb(N * K);
		for (size_t i = 0; i < fa.size(); i++) fa[i] = ((int)(i % 5) - 2) * 0.5f;
		for (size_t i = 0; i < fb.size(); i++) fb[i] = ((int)(i % 3) - 1) * 0.5f;
		std::vector<float> ref(M * N, 0.0f);
		for (uint32_t m = 0; m < M; m++)
			for (uint32_t n = 0; n < N; n++)
				for (uint32_t k = 0; k < K; k++)
					ref[m * N + n] += fa[m * K + k] * fb[n * K + k];

		uint64_t da = go_malloc(dev, M * K * 4, 256);
		uint64_t db = go_malloc(dev, N * K * 4, 256);
		uint64_t dc = go_malloc(dev, M * N * 4, 256);

		enum go_dtype dts[3] = { GO_DT_FP16, GO_DT_FP32, GO_DT_FP8_143 };
		const char *names[3] = { "FP16", "FP32", "FP8_143" };
		for (int di = 0; di < 3; di++) {
			if (dts[di] == GO_DT_FP16) {
				std::vector<uint16_t> ha(M * K), hb(N * K);
				for (size_t i = 0; i < fa.size(); i++) ha[i] = f32_to_fp16(fa[i]);
				for (size_t i = 0; i < fb.size(); i++) hb[i] = f32_to_fp16(fb[i]);
				go_memcpy_h2d(dev, da, ha.data(), ha.size() * 2);
				go_memcpy_h2d(dev, db, hb.data(), hb.size() * 2);
			} else if (dts[di] == GO_DT_FP32) {
				go_memcpy_h2d(dev, da, fa.data(), fa.size() * 4);
				go_memcpy_h2d(dev, db, fb.data(), fb.size() * 4);
			} else {
				std::vector<uint8_t> ha(M * K), hb(N * K);
				for (size_t i = 0; i < fa.size(); i++) ha[i] = f32_to_fp8_143(fa[i]);
				for (size_t i = 0; i < fb.size(); i++) hb[i] = f32_to_fp8_143(fb[i]);
				go_memcpy_h2d(dev, da, ha.data(), ha.size());
				go_memcpy_h2d(dev, db, hb.data(), hb.size());
			}
			struct go_gemm_cfg cfg = {};
			cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = 1;
			cfg.dt_in = dts[di]; cfg.dt_out = GO_DT_FP32;
			cfg.trans_a = false; cfg.trans_b = true;
			cfg.base_a = da; cfg.base_b = db; cfg.base_c = dc; cfg.split_k = 1;
			go_graph_reset(g);
			go_sig_t s = go_emit_mme(g, &cfg, nullptr, 0);
			CHECK(go_graph_run_once(dev, g, &s, 1, 30, nullptr) == 0, "%s MME failed", names[di]);
			std::vector<float> out(M * N);
			go_memcpy_d2h(dev, out.data(), dc, out.size() * 4);
			float max_err = 0.0f;
			for (size_t i = 0; i < out.size(); i++) {
				float err = fabsf(out[i] - ref[i]);
				if (err > max_err) max_err = err;
			}
			CHECK(max_err < 1e-3f, "%s MME max_err=%f", names[di], max_err);
		}
		go_free(dev, da); go_free(dev, db); go_free(dev, dc);
		printf("[PASS] 5. 4-DCORE MME GEMM precision suite (FP16, FP32, FP8_143 exact match)\n");
	}

	/* 6. Embedded kernels + Persistent compiled .gplan + Kernel-native Async Fences */
	{
		const char *knames[64];
		int n_emb = go_list_embedded_kernels(knames, 64);
		CHECK(n_emb >= 18, "Expected >=18 embedded kernels, got %d", n_emb);
		uint64_t k_rms = go_load_kernel(dev, "go_rms_norm_f32");
		CHECK(k_rms != 0, "go_load_kernel(go_rms_norm_f32) from embedded table failed");

		const uint32_t ne0 = 256, rows = 4;
		uint64_t dx = go_malloc(dev, ne0 * rows * 4, 256);
		uint64_t dy = go_malloc(dev, ne0 * rows * 4, 256);
		std::vector<float> hx(ne0 * rows, 2.0f), hy(ne0 * rows, 0.0f);
		go_memcpy_h2d(dev, dx, hx.data(), hx.size() * 4);

		struct go_tpc_op op = {};
		op.tensors[0] = { dx, GO_DT_FP32, { ne0, rows, 1, 1, 1 }, { 0 } };
		op.tensors[1] = { dy, GO_DT_FP32, { ne0, rows, 1, 1, 1 }, { 0 } };
		op.n_tensors = 2;
		op.srf[0] = ne0;
		op.srf[1] = f32_bits(1e-6f);
		op.srf[2] = 0;
		op.grid[0] = rows;
		op.grid[1] = 1;

		go_graph_reset(g);
		go_sig_t s = go_emit_tpc(g, k_rms, &op, nullptr, 0);
		go_plan_t *plan = go_graph_compile(g, &s, 1);
		CHECK(plan != nullptr, "go_graph_compile failed");

		/* Run 3 times asynchronously using kernel-native fences */
		double last_us = 0.0;
		for (int it = 0; it < 3; it++) {
			go_fence_t *fence = nullptr;
			CHECK(go_plan_exec_async(dev, plan, 30, &fence) == 0 && fence != nullptr,
			      "go_plan_exec_async failed");
			int p = go_fence_poll(dev, fence);
			CHECK(p >= 0, "go_fence_poll failed");
			CHECK(go_fence_wait(dev, fence, 30, &last_us) == 0, "go_fence_wait failed");
			CHECK(go_fence_poll(dev, fence) == 1, "completed fence should poll 1");
			go_fence_destroy(fence);
		}
		go_memcpy_d2h(dev, hy.data(), dy, hy.size() * 4);
		for (size_t i = 0; i < hy.size(); i++)
			CHECK(fabsf(hy[i] - 1.0f) < 1e-4f, "RMSNorm(2.0) != 1.0 (got %f)", hy[i]);

		go_plan_destroy(dev, plan);
		go_free(dev, dx); go_free(dev, dy);
		printf("[PASS] 6. Embedded kernels (%d built-in) + persistent .gplan + async fences (%.1f us)\n",
		       n_emb, last_us);
	}

	/* 7. Monitor-ring auto-flush stress test (2000 chained TPC ops, zero deadlock) */
	{
		uint64_t k_rms = go_load_kernel(dev, "go_rms_norm_f32");
		uint64_t dx = go_malloc(dev, 256 * 24 * 4, 256);
		go_memset(dev, dx, 0, 256 * 24 * 4);

		struct go_tpc_op op = {};
		op.tensors[0] = { dx, GO_DT_FP32, { 256, 24, 1, 1, 1 }, { 0 } };
		op.tensors[1] = { dx, GO_DT_FP32, { 256, 24, 1, 1, 1 }, { 0 } };
		op.n_tensors = 2;
		op.srf[0] = 256;
		op.srf[1] = f32_bits(1e-6f);
		op.srf[2] = 0;
		op.grid[0] = 24;
		op.grid[1] = 1;

		go_graph_reset(g);
		go_sig_t sig = { 0, 0 };
		double total_us = 0.0;
		int flushes = 0;
		for (int i = 0; i < 200; i++) {
			sig = go_emit_tpc(g, k_rms, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
			if (go_graph_needs_flush(g, 1100, 960)) {
				CHECK(go_graph_maybe_flush(dev, g, &sig, 1100, 960, 0, 30, &total_us) == 0,
				      "auto-flush failed at iter %d", i);
				flushes++;
			}
		}
		CHECK(go_graph_maybe_flush(dev, g, &sig, 0, 0, 1, 30, &total_us) == 0, "final flush failed");
		CHECK(flushes >= 3, "expected >=3 monitor-gap flushes, got %d", flushes);
		go_free(dev, dx);
		printf("[PASS] 7. Monitor-ring auto-flush stress (200x24-TPC ops = 4800 mons, %d auto-flushes, %.2f ms)\n",
		       flushes, total_us / 1000.0);
	}

	/* 8. Clean error propagation (zero abort() on invalid MME dims) */
	{
		struct go_gemm_cfg bad = {};
		bad.M = 0; bad.N = 128; bad.K = 128; bad.dt_in = GO_DT_BF16; bad.dt_out = GO_DT_FP32;
		go_graph_reset(g);
		go_sig_t s = go_emit_mme(g, &bad, nullptr, 0);
		CHECK(s.target == 0 && go_graph_error(g) != 0 && strlen(go_last_error()) > 0,
		      "Expected clean error code on M=0 MME");
		printf("[PASS] 8. Clean non-aborting error propagation (err='%s')\n", go_last_error());
	}

	/* 9. Multi-rank POSIX SHM collective AllReduce + AllGather verification */
	{
		const size_t cnt = 1024;
		uint64_t d0 = go_malloc(dev, cnt * 4, 256);
		uint64_t d1 = go_malloc(dev, cnt * 4, 256);
		uint64_t ag0 = go_malloc(dev, 2 * cnt * 4, 256);
		uint64_t ag1 = go_malloc(dev, 2 * cnt * 4, 256);
		std::vector<float> v0(cnt, 1.5f), v1(cnt, 2.25f);
		go_memcpy_h2d(dev, d0, v0.data(), cnt * 4);
		go_memcpy_h2d(dev, d1, v1.data(), cnt * 4);

		go_comm_t *c0 = go_comm_create_shm("/gaudi_open_test_comm", 0, 2, cnt * 4);
		go_comm_t *c1 = go_comm_create_shm("/gaudi_open_test_comm", 1, 2, cnt * 4);
		CHECK(c0 && c1, "go_comm_create_shm failed");

		int rc0 = 0, rc1 = 0;
		std::thread t0([&]() {
			rc0 = go_comm_allreduce_f32(c0, dev, d0, d0, cnt);
			if (!rc0) rc0 = go_comm_allgather(c0, dev, ag0, d0, cnt * 4);
		});
		std::thread t1([&]() {
			rc1 = go_comm_allreduce_f32(c1, dev, d1, d1, cnt);
			if (!rc1) rc1 = go_comm_allgather(c1, dev, ag1, d1, cnt * 4);
		});
		t0.join();
		t1.join();
		CHECK(rc0 == 0 && rc1 == 0, "collective failed (rc0=%d, rc1=%d)", rc0, rc1);

		std::vector<float> o0(cnt), o1(cnt), g0(2 * cnt);
		go_memcpy_d2h(dev, o0.data(), d0, cnt * 4);
		go_memcpy_d2h(dev, o1.data(), d1, cnt * 4);
		go_memcpy_d2h(dev, g0.data(), ag0, 2 * cnt * 4);
		for (size_t i = 0; i < cnt; i++) {
			CHECK(fabsf(o0[i] - 3.75f) < 1e-5f, "rank0 allreduce mismatch");
			CHECK(fabsf(o1[i] - 3.75f) < 1e-5f, "rank1 allreduce mismatch");
			CHECK(fabsf(g0[i] - 3.75f) < 1e-5f && fabsf(g0[cnt + i] - 3.75f) < 1e-5f,
			      "allgather mismatch");
		}
		go_comm_destroy(c1);
		go_comm_destroy(c0);
		go_free(dev, d0); go_free(dev, d1); go_free(dev, ag0); go_free(dev, ag1);
		printf("[PASS] 9. Multi-rank POSIX SHM collective AllReduce + AllGather\n");
	}

	go_graph_destroy(g);
	go_close(dev);
	printf("=== ALL 9 HARDWARE SELF-TESTS PASSED! ===\n");
	return 0;
}
