/* SPDX-License-Identifier: MIT
 * go_test_v04.cpp — Hardware self-test for gaudi-open v0.4.0 features:
 *   1. HBM DMA-BUF Export (go_export_dmabuf_fd) + ibv_reg_dmabuf_mr Probe + go_comm_reg_dmabuf
 *   2. 4-Rank All-to-All Expert Dispatch (go_comm_alltoall) over SHM and TCP-Ring
 *   3. Native 128x128 Block-Scaled FP8 (weight_scale_inv) Sparse-Routed MoE GEMV
 *   4. Native W4A8 (Packed INT4 + Group-128 Scales) Sparse-Routed MoE GEMV
 *   5. Fused 24-TPC Decoupled AdamW Optimizer Step (go_adamw_step_f32)
 *   6. Version / ABI check (0.4.0 / 0x000400) + Zero-SynapseAI audit
 */
#include "gaudi_open.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static inline uint32_t f32_bits(float f) {
	uint32_t u;
	memcpy(&u, &f, 4);
	return u;
}

static inline uint8_t f32_to_fp8_143(float f) {
	if (f > 240.0f) f = 240.0f;
	if (f < -240.0f) f = -240.0f;
	uint32_t u;
	memcpy(&u, &f, 4);
	uint8_t s = (uint8_t)((u >> 24) & 0x80u);
	float a = fabsf(f);
	if (a < 1.0f / 1024.0f) return s;
	if (a < 1.0f / 64.0f) {
		int m = (int)lrintf(a * 512.0f);
		if (m > 7) m = 7;
		return (uint8_t)(s | (uint8_t)m);
	}
	int32_t e = (int32_t)((u >> 23) & 0xFFu) - 120;
	uint32_t m = ((u & 0x007FFFFFu) + 0x00080000u) >> 20;
	if (m >= 8u) { m = 0; e++; }
	if (e > 14) { e = 14; m = 7; }
	if (e < 1) { e = 1; m = 0; }
	return (uint8_t)(s | ((uint8_t)e << 3) | (uint8_t)m);
}

static inline double cosine_sim(const float *a, const float *b, size_t n) {
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0; i < n; i++) {
		dot += (double)a[i] * (double)b[i];
		na  += (double)a[i] * (double)a[i];
		nb  += (double)b[i] * (double)b[i];
	}
	return dot / (sqrt(na) * sqrt(nb) + 1e-12);
}

static bool test_hbm_dmabuf_export(go_device_t *dev)
{
	const size_t SZ = 2u * 1024u * 1024u;
	uint64_t va = go_malloc(dev, SZ, 4096);
	if (!va) {
		fprintf(stderr, "FAIL dmabuf: go_malloc failed\n");
		return false;
	}
	int fd = -1;
	int rc = go_export_dmabuf_fd(dev, va, SZ, &fd);
	if (rc != 0 || fd < 0) {
		fprintf(stderr, "FAIL dmabuf: go_export_dmabuf_fd rc=%d fd=%d (%s)\n", rc, fd, go_last_error());
		go_free(dev, va);
		return false;
	}
	struct stat st;
	memset(&st, 0, sizeof(st));
	if (fstat(fd, &st) != 0 || (size_t)st.st_size < SZ) {
		fprintf(stderr, "FAIL dmabuf: fstat size=%lld expected>=%zu\n", (long long)st.st_size, SZ);
		close(fd);
		go_free(dev, va);
		return false;
	}
	close(fd);

	struct go_roce_info ri;
	memset(&ri, 0, sizeof(ri));
	go_get_roce_info(dev, &ri);

	/* Also verify go_comm_reg_dmabuf succeeds cleanly on a 2-rank comm */
	std::atomic<int> failures{ 0 };
	std::thread t0([&]() {
		struct go_comm_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.rank = 0; cfg.world_size = 2; cfg.max_bytes = 65536;
		cfg.transport = GO_COMM_ROCE; cfg.master_addr = "127.0.0.1"; cfg.master_port = 29701;
		go_comm_t *c = go_comm_create_ex(&cfg);
		if (!c) { failures++; return; }
		if (go_comm_reg_dmabuf(c, dev, va, SZ) != 0) failures++;
		struct go_comm_stats cs;
		if (go_comm_get_stats(c, &cs) != 0 || cs.dmabuf_fd < 0) failures++;
		go_comm_destroy(c);
	});
	std::thread t1([&]() {
		struct go_comm_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.rank = 1; cfg.world_size = 2; cfg.max_bytes = 65536;
		cfg.transport = GO_COMM_ROCE; cfg.master_addr = "127.0.0.1"; cfg.master_port = 29701;
		go_comm_t *c = go_comm_create_ex(&cfg);
		if (!c) { failures++; return; }
		if (go_comm_reg_dmabuf(c, dev, va, SZ) != 0) failures++;
		go_comm_destroy(c);
	});
	t0.join();
	t1.join();
	go_free(dev, va);

	if (failures.load() != 0) {
		fprintf(stderr, "FAIL dmabuf: go_comm_reg_dmabuf failures=%d\n", failures.load());
		return false;
	}
	printf("[PASS] HBM DMA-BUF Export + RDMA Verbs Probe: size=%zu B, verbs=%d, dmabuf_mr_supported=%d, dev=%s\n",
	       (size_t)st.st_size, ri.verbs_available, ri.dmabuf_mr_supported, ri.dev_name);
	return true;
}

static bool test_alltoall_4rank(go_device_t *dev, enum go_comm_transport tr, int port)
{
	const int W = 4;
	const size_t CHUNK_U32 = 1024;
	const size_t CHUNK_B = CHUNK_U32 * 4;
	const size_t TOTAL_B = CHUNK_B * (size_t)W;
	std::atomic<int> failures{ 0 };
	std::string tr_name;

	std::vector<std::thread> ths;
	for (int r = 0; r < W; r++) {
		ths.emplace_back([&, r]() {
			struct go_comm_cfg cfg;
			memset(&cfg, 0, sizeof(cfg));
			cfg.rank = r;
			cfg.world_size = W;
			cfg.max_bytes = TOTAL_B * 2;
			cfg.transport = tr;
			cfg.group_name = "go_test_v04_a2a";
			cfg.master_addr = "127.0.0.1";
			cfg.master_port = port;
			go_comm_t *c = go_comm_create_ex(&cfg);
			if (!c) { failures++; return; }

			uint64_t src_va = go_malloc(dev, TOTAL_B, 256);
			uint64_t dst_va = go_malloc(dev, TOTAL_B, 256);
			std::vector<uint32_t> h_src(CHUNK_U32 * (size_t)W);
			std::vector<uint32_t> h_dst(CHUNK_U32 * (size_t)W, 0);
			for (int d = 0; d < W; d++) {
				for (size_t i = 0; i < CHUNK_U32; i++) {
					h_src[(size_t)d * CHUNK_U32 + i] =
						((uint32_t)r << 24) | ((uint32_t)d << 16) | (uint32_t)i;
				}
			}
			go_memcpy_h2d(dev, src_va, h_src.data(), TOTAL_B);
			if (go_comm_alltoall(c, dev, dst_va, src_va, CHUNK_B) != 0) failures++;
			go_memcpy_d2h(dev, h_dst.data(), dst_va, TOTAL_B);

			for (int s = 0; s < W; s++) {
				for (size_t i = 0; i < CHUNK_U32; i++) {
					uint32_t exp = ((uint32_t)s << 24) | ((uint32_t)r << 16) | (uint32_t)i;
					if (h_dst[(size_t)s * CHUNK_U32 + i] != exp) {
						failures++;
						goto done_rank;
					}
				}
			}
		done_rank:
			if (r == 0) {
				struct go_comm_stats st;
				if (go_comm_get_stats(c, &st) == 0) tr_name = st.transport;
			}
			go_free(dev, src_va);
			go_free(dev, dst_va);
			go_comm_destroy(c);
		});
	}
	for (auto &t : ths) t.join();
	if (failures.load() != 0) {
		fprintf(stderr, "FAIL alltoall(%d): failures=%d\n", (int)tr, failures.load());
		return false;
	}
	printf("[PASS] 4-Rank All-to-All Expert Dispatch (%s): %zu B/peer exact transpose\n",
	       tr_name.c_str(), CHUNK_B);
	return true;
}

static bool test_fp8_block_scaled_moe(go_device_t *dev, go_graph_t *g)
{
	const uint32_t K_in = 256, N_out = 256, E = 8, K_top = 2, T = 4;
	const uint32_t blk_n = 128, blk_k = 128;
	const uint32_t nb = (N_out + blk_n - 1) / blk_n;
	const uint32_t kb = (K_in + blk_k - 1) / blk_k;

	std::vector<float> x(T * K_in), w_ref((size_t)E * N_out * K_in);
	std::vector<float> w_sc((size_t)E * nb * kb);
	std::vector<uint8_t> w_q((size_t)E * N_out * K_in);
	std::vector<int32_t> topk(T * K_top);

	for (size_t i = 0; i < x.size(); i++) x[i] = sinf((float)i * 0.11f);
	for (uint32_t e = 0; e < E; e++) {
		for (uint32_t bn = 0; bn < nb; bn++) {
			for (uint32_t bk = 0; bk < kb; bk++) {
				float amax = 0.0f;
				for (uint32_t n = bn * blk_n; n < (bn + 1) * blk_n && n < N_out; n++) {
					for (uint32_t k = bk * blk_k; k < (bk + 1) * blk_k && k < K_in; k++) {
						float v = cosf((float)(e * 773 + n * 29 + k) * 0.05f) * 0.3f;
						w_ref[((size_t)e * N_out + n) * K_in + k] = v;
						amax = fmaxf(amax, fabsf(v));
					}
				}
				float sc = fmaxf(amax, 1e-8f) / 240.0f;
				w_sc[((size_t)e * nb + bn) * kb + bk] = sc;
				for (uint32_t n = bn * blk_n; n < (bn + 1) * blk_n && n < N_out; n++) {
					for (uint32_t k = bk * blk_k; k < (bk + 1) * blk_k && k < K_in; k++) {
						float v = w_ref[((size_t)e * N_out + n) * K_in + k];
						w_q[((size_t)e * N_out + n) * K_in + k] = f32_to_fp8_143(v / sc);
					}
				}
			}
		}
	}
	for (uint32_t t = 0; t < T; t++) {
		topk[t * K_top + 0] = (int32_t)((t * 3) % E);
		topk[t * K_top + 1] = (int32_t)((t * 3 + 5) % E);
	}

	std::vector<float> y_ref((size_t)T * K_top * N_out, 0.0f);
	for (uint32_t t = 0; t < T; t++) {
		for (uint32_t ki = 0; ki < K_top; ki++) {
			uint32_t e = (uint32_t)topk[t * K_top + ki];
			for (uint32_t n = 0; n < N_out; n++) {
				float acc = 0.0f;
				for (uint32_t k = 0; k < K_in; k++)
					acc += x[t * K_in + k] * w_ref[((size_t)e * N_out + n) * K_in + k];
				y_ref[(t * K_top + ki) * N_out + n] = acc;
			}
		}
	}

	uint64_t x_va = go_malloc(dev, x.size() * 4, 256);
	uint64_t w_va = go_malloc(dev, w_q.size(), 256);
	uint64_t s_va = go_malloc(dev, w_sc.size() * 4, 256);
	uint64_t i_va = go_malloc(dev, topk.size() * 4, 256);
	uint64_t y_va = go_malloc(dev, y_ref.size() * 4, 256);
	go_memcpy_h2d(dev, x_va, x.data(), x.size() * 4);
	go_memcpy_h2d(dev, w_va, w_q.data(), w_q.size());
	go_memcpy_h2d(dev, s_va, w_sc.data(), w_sc.size() * 4);
	go_memcpy_h2d(dev, i_va, topk.data(), topk.size() * 4);

	uint64_t k_blk = go_load_kernel(dev, "go_moe_routed_gemv_fp8_blk");
	go_graph_reset(g);
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0].va = x_va; op.tensors[0].dt = GO_DT_FP32;  op.tensors[0].dims[0] = K_in;  op.tensors[0].dims[1] = T;     op.tensors[0].dims[2] = 1;  op.tensors[0].dims[3] = 1; op.tensors[0].dims[4] = 1;
	op.tensors[1].va = w_va; op.tensors[1].dt = GO_DT_UINT8; op.tensors[1].dims[0] = K_in;  op.tensors[1].dims[1] = N_out; op.tensors[1].dims[2] = E;  op.tensors[1].dims[3] = 1; op.tensors[1].dims[4] = 1;
	op.tensors[2].va = s_va; op.tensors[2].dt = GO_DT_FP32;  op.tensors[2].dims[0] = kb;    op.tensors[2].dims[1] = nb;    op.tensors[2].dims[2] = E;  op.tensors[2].dims[3] = 1; op.tensors[2].dims[4] = 1;
	op.tensors[3].va = i_va; op.tensors[3].dt = GO_DT_INT32; op.tensors[3].dims[0] = K_top; op.tensors[3].dims[1] = T;     op.tensors[3].dims[2] = 1;  op.tensors[3].dims[3] = 1; op.tensors[3].dims[4] = 1;
	op.tensors[4].va = y_va; op.tensors[4].dt = GO_DT_FP32;  op.tensors[4].dims[0] = N_out; op.tensors[4].dims[1] = K_top; op.tensors[4].dims[2] = T;  op.tensors[4].dims[3] = 1; op.tensors[4].dims[4] = 1;
	op.n_tensors = 5;
	op.srf[0] = K_in; op.srf[1] = N_out; op.srf[2] = K_top; op.srf[3] = 0;
	op.srf[4] = blk_n; op.srf[5] = blk_k;
	op.grid[0] = (N_out + 63u) >> 6; op.grid[1] = T * K_top;
	go_sig_t sig = go_emit_tpc(g, k_blk, &op, nullptr, 0);
	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 30, &us);

	std::vector<float> y_got(y_ref.size());
	go_memcpy_d2h(dev, y_got.data(), y_va, y_got.size() * 4);
	double cos = cosine_sim(y_got.data(), y_ref.data(), y_ref.size());

	go_free(dev, x_va); go_free(dev, w_va); go_free(dev, s_va); go_free(dev, i_va); go_free(dev, y_va);
	if (rc != 0 || cos < 0.997) {
		fprintf(stderr, "FAIL FP8 Block-Scaled MoE: rc=%d cos=%.6f\n", rc, cos);
		return false;
	}
	printf("[PASS] Native 128x128 Block-Scaled FP8 (weight_scale_inv) MoE GEMV: cos=%.6f (%.1f us)\n", cos, us);
	return true;
}

static bool test_w4a8_moe(go_device_t *dev, go_graph_t *g)
{
	const uint32_t K_in = 512, N_out = 256, E = 8, K_top = 2, T = 4;
	const uint32_t grp_k = 128, n_grp = K_in / grp_k;

	std::vector<float> x(T * K_in), w_ref((size_t)E * N_out * K_in);
	std::vector<float> w_sc((size_t)E * N_out * n_grp);
	std::vector<uint8_t> w_q((size_t)E * N_out * (K_in / 2), 0);
	std::vector<int32_t> topk(T * K_top);

	for (size_t i = 0; i < x.size(); i++) x[i] = sinf((float)i * 0.17f);
	for (uint32_t e = 0; e < E; e++) {
		for (uint32_t n = 0; n < N_out; n++) {
			std::vector<uint8_t> u4_row(K_in, 8);
			for (uint32_t gp = 0; gp < n_grp; gp++) {
				float amax = 0.0f;
				for (uint32_t k = gp * grp_k; k < (gp + 1) * grp_k; k++) {
					float v = sinf((float)(e * 521 + n * 19 + k) * 0.09f) * 0.4f;
					w_ref[((size_t)e * N_out + n) * K_in + k] = v;
					amax = fmaxf(amax, fabsf(v));
				}
				float sc = fmaxf(amax, 1e-8f) / 7.0f;
				w_sc[((size_t)e * N_out + n) * n_grp + gp] = sc;
				for (uint32_t k = gp * grp_k; k < (gp + 1) * grp_k; k++) {
					int q = (int)lrintf(w_ref[((size_t)e * N_out + n) * K_in + k] / sc);
					if (q > 7) q = 7;
					if (q < -7) q = -7;
					u4_row[k] = (uint8_t)(q + 8);
				}
			}
			/* Pack 512-weight tiles: byte[j] = lo(col + j) | (hi(col + 256 + j) << 4) */
			uint8_t *dst_row = w_q.data() + ((size_t)e * N_out + n) * (K_in / 2);
			for (uint32_t tile = 0; tile < K_in; tile += 512) {
				for (uint32_t j = 0; j < 256; j++) {
					dst_row[(tile / 2) + j] = (uint8_t)((u4_row[tile + j] & 0xFu) |
									    ((u4_row[tile + 256 + j] & 0xFu) << 4));
				}
			}
		}
	}
	for (uint32_t t = 0; t < T; t++) {
		topk[t * K_top + 0] = (int32_t)((t * 2 + 1) % E);
		topk[t * K_top + 1] = (int32_t)((t * 2 + 4) % E);
	}

	std::vector<float> y_ref((size_t)T * K_top * N_out, 0.0f);
	for (uint32_t t = 0; t < T; t++) {
		for (uint32_t ki = 0; ki < K_top; ki++) {
			uint32_t e = (uint32_t)topk[t * K_top + ki];
			for (uint32_t n = 0; n < N_out; n++) {
				float acc = 0.0f;
				for (uint32_t k = 0; k < K_in; k++)
					acc += x[t * K_in + k] * w_ref[((size_t)e * N_out + n) * K_in + k];
				y_ref[(t * K_top + ki) * N_out + n] = acc;
			}
		}
	}

	uint64_t x_va = go_malloc(dev, x.size() * 4, 256);
	uint64_t w_va = go_malloc(dev, w_q.size(), 256);
	uint64_t s_va = go_malloc(dev, w_sc.size() * 4, 256);
	uint64_t i_va = go_malloc(dev, topk.size() * 4, 256);
	uint64_t y_va = go_malloc(dev, y_ref.size() * 4, 256);
	go_memcpy_h2d(dev, x_va, x.data(), x.size() * 4);
	go_memcpy_h2d(dev, w_va, w_q.data(), w_q.size());
	go_memcpy_h2d(dev, s_va, w_sc.data(), w_sc.size() * 4);
	go_memcpy_h2d(dev, i_va, topk.data(), topk.size() * 4);

	uint64_t k_w4 = go_load_kernel(dev, "go_moe_routed_gemv_w4a8");
	go_graph_reset(g);
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0].va = x_va; op.tensors[0].dt = GO_DT_FP32;  op.tensors[0].dims[0] = K_in;     op.tensors[0].dims[1] = T;     op.tensors[0].dims[2] = 1;  op.tensors[0].dims[3] = 1; op.tensors[0].dims[4] = 1;
	op.tensors[1].va = w_va; op.tensors[1].dt = GO_DT_UINT8; op.tensors[1].dims[0] = K_in / 2; op.tensors[1].dims[1] = N_out; op.tensors[1].dims[2] = E;  op.tensors[1].dims[3] = 1; op.tensors[1].dims[4] = 1;
	op.tensors[2].va = s_va; op.tensors[2].dt = GO_DT_FP32;  op.tensors[2].dims[0] = n_grp;    op.tensors[2].dims[1] = N_out; op.tensors[2].dims[2] = E;  op.tensors[2].dims[3] = 1; op.tensors[2].dims[4] = 1;
	op.tensors[3].va = i_va; op.tensors[3].dt = GO_DT_INT32; op.tensors[3].dims[0] = K_top;    op.tensors[3].dims[1] = T;     op.tensors[3].dims[2] = 1;  op.tensors[3].dims[3] = 1; op.tensors[3].dims[4] = 1;
	op.tensors[4].va = y_va; op.tensors[4].dt = GO_DT_FP32;  op.tensors[4].dims[0] = N_out;    op.tensors[4].dims[1] = K_top; op.tensors[4].dims[2] = T;  op.tensors[4].dims[3] = 1; op.tensors[4].dims[4] = 1;
	op.n_tensors = 5;
	op.srf[0] = K_in; op.srf[1] = N_out; op.srf[2] = K_top; op.srf[3] = 0; op.srf[4] = grp_k;
	op.grid[0] = (N_out + 63u) >> 6; op.grid[1] = T * K_top;
	go_sig_t sig = go_emit_tpc(g, k_w4, &op, nullptr, 0);
	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 30, &us);

	std::vector<float> y_got(y_ref.size());
	go_memcpy_d2h(dev, y_got.data(), y_va, y_got.size() * 4);
	double cos = cosine_sim(y_got.data(), y_ref.data(), y_ref.size());

	go_free(dev, x_va); go_free(dev, w_va); go_free(dev, s_va); go_free(dev, i_va); go_free(dev, y_va);
	if (rc != 0 || cos < 0.99) {
		fprintf(stderr, "FAIL W4A8 MoE: rc=%d cos=%.6f\n", rc, cos);
		return false;
	}
	printf("[PASS] Native W4A8 (0.5 B/wt Packed INT4) Sparse MoE GEMV: cos=%.6f (%.1f us)\n", cos, us);
	return true;
}

static bool test_fused_adamw(go_device_t *dev, go_graph_t *g)
{
	const uint32_t ne0 = 256, rows = 16, N = ne0 * rows;
	std::vector<float> p_ref(N), m_ref(N, 0.0f), v_ref(N, 0.0f), grad(N);
	for (uint32_t i = 0; i < N; i++) {
		p_ref[i] = sinf((float)i * 0.07f);
		grad[i]  = cosf((float)i * 0.13f) * 0.5f;
	}
	uint64_t p_va = go_malloc(dev, N * 4, 256);
	uint64_t g_va = go_malloc(dev, N * 4, 256);
	uint64_t m_va = go_malloc(dev, N * 4, 256);
	uint64_t v_va = go_malloc(dev, N * 4, 256);
	go_memcpy_h2d(dev, p_va, p_ref.data(), N * 4);
	go_memcpy_h2d(dev, g_va, grad.data(), N * 4);
	go_memcpy_h2d(dev, m_va, m_ref.data(), N * 4);
	go_memcpy_h2d(dev, v_va, v_ref.data(), N * 4);

	uint64_t k_adamw = go_load_kernel(dev, "go_adamw_step_f32");
	const float lr = 1e-2f, b1 = 0.9f, b2 = 0.999f, wd = 0.05f, eps = 1e-8f;
	double last_us = 0.0;
	for (int step = 1; step <= 3; step++) {
		float bc1 = 1.0f - powf(b1, (float)step);
		float bc2 = 1.0f - powf(b2, (float)step);
		float step_size = lr / bc1;
		float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);
		float wd_factor = 1.0f - lr * wd;

		for (uint32_t i = 0; i < N; i++) {
			p_ref[i] *= wd_factor;
			m_ref[i] = b1 * m_ref[i] + (1.0f - b1) * grad[i];
			v_ref[i] = b2 * v_ref[i] + (1.0f - b2) * grad[i] * grad[i];
			p_ref[i] -= step_size * m_ref[i] / (sqrtf(v_ref[i]) * inv_sqrt_bc2 + eps);
		}

		go_graph_reset(g);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0].va = p_va; op.tensors[0].dt = GO_DT_FP32; op.tensors[0].dims[0] = ne0; op.tensors[0].dims[1] = rows; op.tensors[0].dims[2] = 1; op.tensors[0].dims[3] = 1; op.tensors[0].dims[4] = 1;
		op.tensors[1].va = g_va; op.tensors[1].dt = GO_DT_FP32; op.tensors[1].dims[0] = ne0; op.tensors[1].dims[1] = rows; op.tensors[1].dims[2] = 1; op.tensors[1].dims[3] = 1; op.tensors[1].dims[4] = 1;
		op.tensors[2].va = m_va; op.tensors[2].dt = GO_DT_FP32; op.tensors[2].dims[0] = ne0; op.tensors[2].dims[1] = rows; op.tensors[2].dims[2] = 1; op.tensors[2].dims[3] = 1; op.tensors[2].dims[4] = 1;
		op.tensors[3].va = v_va; op.tensors[3].dt = GO_DT_FP32; op.tensors[3].dims[0] = ne0; op.tensors[3].dims[1] = rows; op.tensors[3].dims[2] = 1; op.tensors[3].dims[3] = 1; op.tensors[3].dims[4] = 1;
		op.n_tensors = 4;
		op.srf[0] = ne0;
		op.srf[1] = f32_bits(b1);
		op.srf[2] = f32_bits(b2);
		op.srf[3] = f32_bits(step_size);
		op.srf[4] = f32_bits(inv_sqrt_bc2);
		op.srf[5] = f32_bits(wd_factor);
		op.srf[6] = f32_bits(eps);
		op.grid[0] = rows; op.grid[1] = 1;
		go_sig_t sig = go_emit_tpc(g, k_adamw, &op, nullptr, 0);
		if (go_graph_run_once(dev, g, &sig, 1, 30, &last_us) != 0) {
			fprintf(stderr, "FAIL Fused AdamW exec: %s\n", go_last_error());
			go_free(dev, p_va); go_free(dev, g_va); go_free(dev, m_va); go_free(dev, v_va);
			return false;
		}
	}

	std::vector<float> p_got(N);
	go_memcpy_d2h(dev, p_got.data(), p_va, N * 4);
	float max_err = 0.0f;
	for (uint32_t i = 0; i < N; i++) max_err = fmaxf(max_err, fabsf(p_got[i] - p_ref[i]));

	go_free(dev, p_va); go_free(dev, g_va); go_free(dev, m_va); go_free(dev, v_va);
	if (max_err > 1e-5f) {
		fprintf(stderr, "FAIL Fused AdamW: max_err=%g\n", max_err);
		return false;
	}
	printf("[PASS] Fused 24-TPC Decoupled AdamW (3 steps): max_err=%.2e (%.1f us/step)\n", max_err, last_us);
	return true;
}

int main()
{
	printf("=== gaudi-open v%s Hardware Self-Test (v0.4 Suite) ===\n", go_version_string());
	if (strcmp(go_version_string(), "0.4.0") != 0 || go_abi_version() != 0x000400u) {
		fprintf(stderr, "Version/ABI mismatch: %s / 0x%x\n", go_version_string(), go_abi_version());
		return 1;
	}
	go_device_t *dev = go_open(0, nullptr);
	if (!dev) { fprintf(stderr, "go_open failed: %s\n", go_last_error()); return 1; }
	go_graph_t *g = go_graph_create(dev, 0);

	bool ok = true;
	ok &= test_hbm_dmabuf_export(dev);
	ok &= test_alltoall_4rank(dev, GO_COMM_SHM, 0);
	ok &= test_alltoall_4rank(dev, GO_COMM_TCP, 29711);
	ok &= test_fp8_block_scaled_moe(dev, g);
	ok &= test_w4a8_moe(dev, g);
	ok &= test_fused_adamw(dev, g);

	char bad[256] = "";
	int n_bad = go_audit_zero_synapse(bad, sizeof(bad));
	if (n_bad != 0) {
		fprintf(stderr, "FAIL zero-SynapseAI audit: %s\n", bad);
		ok = false;
	} else {
		printf("[PASS] Zero-SynapseAI audit: 0 closed Intel libraries loaded\n");
	}

	go_graph_destroy(g);
	go_close(dev);
	return ok ? 0 : 1;
}
