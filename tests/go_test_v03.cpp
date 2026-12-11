/* SPDX-License-Identifier: MIT
 * go_test_v03.cpp — Hardware self-test for gaudi-open v0.3.0 features:
 *   1. 4-Rank Direct-Neighbor Ring Collectives & RDMA Verbs Probe (GO_COMM_TCP + GO_COMM_ROCE, 2*(W-1)=6 steps)
 *   2. Vectorized 4D Q8_0 Dequantization + Head-Major Masked MME-Tiled SRAM FlashAttention-2
 *   3. Device-Side FP8_143 Sparse-Routed MoE GEMV (go_moe_routed_gemv_fp8)
 *   4. Version / ABI check + Zero-SynapseAI audit
 */
#include "gaudi_open.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static inline uint16_t f32_to_bf16(float f) {
	uint32_t u;
	memcpy(&u, &f, 4);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
	uint32_t u = (uint32_t)b << 16;
	float f;
	memcpy(&f, &u, 4);
	return f;
}
static inline uint16_t f32_to_fp16(float f) {
	uint32_t x;
	memcpy(&x, &f, 4);
	uint32_t s = (x >> 16) & 0x8000u;
	int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t m = x & 0x007FFFFFu;
	if (e <= 0) return (uint16_t)s;
	if (e >= 31) return (uint16_t)(s | 0x7C00u);
	return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}
static inline float fp16_to_f32(uint16_t h) {
	uint32_t s = ((uint32_t)h & 0x8000u) << 16;
	uint32_t e = (h >> 10) & 0x1Fu;
	uint32_t m = h & 0x3FFu;
	if (e == 0) {
		if (m == 0) { float z; memcpy(&z, &s, 4); return z; }
		float v = (float)m * (1.0f / 16777216.0f);
		return s ? -v : v;
	}
	if (e == 31) {
		uint32_t u = s | 0x7F800000u | (m << 13);
		float v; memcpy(&v, &u, 4); return v;
	}
	uint32_t u = s | ((e + 112u) << 23) | (m << 13);
	float v; memcpy(&v, &u, 4); return v;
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

static bool test_ring_collectives_4rank(go_device_t *dev, enum go_comm_transport tr, int port)
{
	const int W = 4;
	const size_t N_F32 = 4099; /* deliberately non-divisible by 4 to test tail ring chunking */
	const size_t N_BF16 = 4096;
	const size_t AG_B = 1024;
	const size_t MAX_B = 65536;

	std::atomic<int> failures{ 0 };
	std::string transport_seen;
	uint32_t steps_seen = 0;
	uint64_t ops_seen = 0;

	std::vector<std::thread> ths;
	for (int r = 0; r < W; r++) {
		ths.emplace_back([&, r]() {
			struct go_comm_cfg cfg;
			memset(&cfg, 0, sizeof(cfg));
			cfg.rank = r;
			cfg.world_size = W;
			cfg.max_bytes = MAX_B;
			cfg.transport = tr;
			cfg.master_addr = "127.0.0.1";
			cfg.master_port = port;
			go_comm_t *c = go_comm_create_ex(&cfg);
			if (!c) { failures++; return; }

			uint64_t va_f32  = go_malloc(dev, N_F32 * 4, 256);
			uint64_t va_bf16 = go_malloc(dev, N_BF16 * 2, 256);
			uint64_t va_ags  = go_malloc(dev, AG_B, 256);
			uint64_t va_agd  = go_malloc(dev, AG_B * W, 256);
			uint64_t va_bc   = go_malloc(dev, 2048, 256);

			/* 1. FP32 AllReduce (non-divisible 4099 elements) */
			std::vector<float> h_f32(N_F32);
			for (size_t i = 0; i < N_F32; i++) h_f32[i] = (float)(r + 1) * 0.25f + (float)(i % 17) * 0.01f;
			go_memcpy_h2d(dev, va_f32, h_f32.data(), N_F32 * 4);
			if (go_comm_allreduce_f32(c, dev, va_f32, va_f32, N_F32) != 0) failures++;
			go_memcpy_d2h(dev, h_f32.data(), va_f32, N_F32 * 4);
			for (size_t i = 0; i < N_F32; i++) {
				float exp = 10.0f * 0.25f + 4.0f * (float)(i % 17) * 0.01f;
				if (fabsf(h_f32[i] - exp) > 1e-4f) { failures++; break; }
			}

			/* 2. BF16 AllReduce */
			std::vector<uint16_t> h_bf(N_BF16);
			for (size_t i = 0; i < N_BF16; i++) h_bf[i] = f32_to_bf16((float)(r + 1) * 0.5f);
			go_memcpy_h2d(dev, va_bf16, h_bf.data(), N_BF16 * 2);
			if (go_comm_allreduce_bf16(c, dev, va_bf16, va_bf16, N_BF16) != 0) failures++;
			go_memcpy_d2h(dev, h_bf.data(), va_bf16, N_BF16 * 2);
			for (size_t i = 0; i < N_BF16; i++) {
				if (fabsf(bf16_to_f32(h_bf[i]) - 5.0f) > 0.05f) { failures++; break; }
			}

			/* 3. Ring AllGather */
			std::vector<uint8_t> ags(AG_B, (uint8_t)(0x30 + r));
			std::vector<uint8_t> agd(AG_B * W, 0);
			go_memcpy_h2d(dev, va_ags, ags.data(), AG_B);
			if (go_comm_allgather(c, dev, va_agd, va_ags, AG_B) != 0) failures++;
			go_memcpy_d2h(dev, agd.data(), va_agd, AG_B * W);
			for (int rr = 0; rr < W; rr++) {
				if (agd[(size_t)rr * AG_B] != (uint8_t)(0x30 + rr) ||
				    agd[(size_t)rr * AG_B + AG_B - 1] != (uint8_t)(0x30 + rr)) {
					failures++; break;
				}
			}

			/* 4. Broadcast from root=2 + Barrier */
			std::vector<uint32_t> bc(512, (r == 2) ? 0xCAFEBABEu : 0u);
			go_memcpy_h2d(dev, va_bc, bc.data(), 2048);
			if (go_comm_broadcast(c, dev, va_bc, 2048, 2) != 0) failures++;
			go_memcpy_d2h(dev, bc.data(), va_bc, 2048);
			if (bc[0] != 0xCAFEBABEu || bc[511] != 0xCAFEBABEu) failures++;
			if (go_comm_barrier(c) != 0) failures++;

			struct go_comm_stats st;
			if (go_comm_get_stats(c, &st) != 0) failures++;
			if (r == 0) {
				transport_seen = st.transport;
				steps_seen = st.ring_steps;
				ops_seen = st.ops_count;
			}

			go_free(dev, va_f32);
			go_free(dev, va_bf16);
			go_free(dev, va_ags);
			go_free(dev, va_agd);
			go_free(dev, va_bc);
			go_comm_destroy(c);
		});
	}
	for (auto &t : ths) t.join();
	if (failures.load() != 0 || steps_seen != 6u || ops_seen < 4u) {
		fprintf(stderr, "FAIL ring(%d): failures=%d steps=%u ops=%llu\n",
			(int)tr, failures.load(), steps_seen, (unsigned long long)ops_seen);
		return false;
	}
	printf("[PASS] 4-Rank Ring Collectives (%s): ring_steps=%u ops=%llu (FP32+BF16 AllReduce, AllGather, Bcast, Barrier)\n",
	       transport_seen.c_str(), steps_seen, (unsigned long long)ops_seen);
	return true;
}

static bool test_q8_0_4d_and_masked_mme_fa2(go_device_t *dev, go_graph_t *g)
{
	const uint32_t D = 64, S_q = 128, S_kv = 256, n_q = 4, n_kv = 2, gqa = n_q / n_kv;
	const uint32_t row_bytes = (D / 32) * 34; /* 68 bytes per Q8_0 row */
	const uint32_t stride_kv_bytes = row_bytes + 12; /* deliberate non-contiguous strided KV view! */
	const float scale = 1.0f / sqrtf((float)D);

	std::vector<float> q_h(n_q * S_q * D);
	std::vector<float> k_f(n_kv * S_kv * D), v_f(n_kv * S_kv * D);
	std::vector<uint8_t> k_q8((size_t)n_kv * S_kv * stride_kv_bytes, 0);
	std::vector<uint8_t> v_q8((size_t)n_kv * S_kv * stride_kv_bytes, 0);
	std::vector<uint16_t> mask_f16(S_q * S_kv);

	auto rng_f = [](uint32_t s) -> float {
		s ^= s << 13; s ^= s >> 17; s ^= s << 5;
		return ((float)(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
	};
	for (size_t i = 0; i < q_h.size(); i++) q_h[i] = rng_f((uint32_t)(i + 1));
	for (size_t i = 0; i < k_f.size(); i++) {
		k_f[i] = rng_f((uint32_t)(i + 100001));
		v_f[i] = rng_f((uint32_t)(i + 200001));
	}
	/* Quantize K and V into strided Q8_0 */
	auto quant_q8 = [&](const std::vector<float> &src, std::vector<uint8_t> &dst, std::vector<float> &deq_ref) {
		deq_ref.resize(src.size());
		for (uint32_t h = 0; h < n_kv; h++) {
			for (uint32_t s = 0; s < S_kv; s++) {
				const float *rp = src.data() + ((size_t)h * S_kv + s) * D;
				float *dp = deq_ref.data() + ((size_t)h * S_kv + s) * D;
				uint8_t *bp = dst.data() + ((size_t)h * S_kv + s) * stride_kv_bytes;
				for (uint32_t b = 0; b < D / 32; b++) {
					float amax = 0.0f;
					for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(rp[b * 32 + j]));
					float sc = amax / 127.0f;
					uint16_t sc16 = f32_to_fp16(sc);
					float sc_eff = fp16_to_f32(sc16);
					memcpy(bp + b * 34, &sc16, 2);
					for (int j = 0; j < 32; j++) {
						int qv = (sc_eff > 0.0f) ? (int)lrintf(rp[b * 32 + j] / sc_eff) : 0;
						if (qv > 127) qv = 127;
						if (qv < -127) qv = -127;
						bp[b * 34 + 2 + j] = (uint8_t)(int8_t)qv;
						dp[b * 32 + j] = (float)qv * sc_eff;
					}
				}
			}
		}
	};
	std::vector<float> k_ref, v_ref;
	quant_q8(k_f, k_q8, k_ref);
	quant_q8(v_f, v_q8, v_ref);

	/* Explicit FP16 sliding-window causal mask (attend to [q_pos - 63, q_pos]) */
	for (uint32_t q = 0; q < S_q; q++) {
		uint32_t q_pos = (S_kv - S_q) + q;
		for (uint32_t k = 0; k < S_kv; k++) {
			bool allow = (k <= q_pos && k + 64 > q_pos);
			mask_f16[q * S_kv + k] = allow ? f32_to_fp16(0.0f) : (uint16_t)0xFC00u; /* -inf in FP16 */
		}
	}

	/* CPU Reference */
	std::vector<float> o_ref(n_q * S_q * D, 0.0f);
	for (uint32_t hq = 0; hq < n_q; hq++) {
		uint32_t hkv = hq / gqa;
		for (uint32_t q = 0; q < S_q; q++) {
			const float *qp = q_h.data() + ((size_t)hq * S_q + q) * D;
			std::vector<float> sc(S_kv, -1e30f);
			float mx = -1e30f;
			for (uint32_t k = 0; k < S_kv; k++) {
				if (mask_f16[q * S_kv + k] == 0xFC00u) continue;
				const float *kp = k_ref.data() + ((size_t)hkv * S_kv + k) * D;
				float dot = 0.0f;
				for (uint32_t d = 0; d < D; d++) dot += qp[d] * kp[d];
				sc[k] = dot * scale;
				if (sc[k] > mx) mx = sc[k];
			}
			float sum = 0.0f;
			for (uint32_t k = 0; k < S_kv; k++) {
				sc[k] = (mask_f16[q * S_kv + k] == 0xFC00u) ? 0.0f : expf(sc[k] - mx);
				sum += sc[k];
			}
			float *op = o_ref.data() + ((size_t)hq * S_q + q) * D;
			for (uint32_t k = 0; k < S_kv; k++) {
				if (sc[k] == 0.0f) continue;
				const float *vp = v_ref.data() + ((size_t)hkv * S_kv + k) * D;
				float p = sc[k] / sum;
				for (uint32_t d = 0; d < D; d++) op[d] += p * vp[d];
			}
		}
	}

	uint64_t q_va  = go_malloc(dev, q_h.size() * 4, 256);
	uint64_t kq_va = go_malloc(dev, k_q8.size(), 256);
	uint64_t vq_va = go_malloc(dev, v_q8.size(), 256);
	uint64_t kb_va = go_malloc(dev, (size_t)n_kv * S_kv * D * 2, 256);
	uint64_t vb_va = go_malloc(dev, (size_t)n_kv * S_kv * D * 2, 256);
	uint64_t mk_va = go_malloc(dev, mask_f16.size() * 2, 256);
	uint64_t o_va  = go_malloc(dev, o_ref.size() * 4, 256);

	go_memcpy_h2d(dev, q_va, q_h.data(), q_h.size() * 4);
	go_memcpy_h2d(dev, kq_va, k_q8.data(), k_q8.size());
	go_memcpy_h2d(dev, vq_va, v_q8.data(), v_q8.size());
	go_memcpy_h2d(dev, mk_va, mask_f16.data(), mask_f16.size() * 2);

	uint64_t k_dq = go_load_kernel(dev, "go_dequant_q8_0_4d");
	go_scratch_reset(dev);
	go_graph_reset(g);

	struct go_tpc_op dq;
	memset(&dq, 0, sizeof(dq));
	dq.tensors[0].va = kq_va; dq.tensors[0].dt = GO_DT_UINT8;
	dq.tensors[0].dims[0] = row_bytes; dq.tensors[0].dims[1] = S_kv; dq.tensors[0].dims[2] = n_kv; dq.tensors[0].dims[3] = 1; dq.tensors[0].dims[4] = 1;
	dq.tensors[0].strides[0] = 1; dq.tensors[0].strides[1] = stride_kv_bytes;
	dq.tensors[0].strides[2] = (uint64_t)S_kv * stride_kv_bytes; dq.tensors[0].strides[3] = (uint64_t)n_kv * S_kv * stride_kv_bytes;
	dq.tensors[1].va = kb_va; dq.tensors[1].dt = GO_DT_BF16;
	dq.tensors[1].dims[0] = D; dq.tensors[1].dims[1] = S_kv; dq.tensors[1].dims[2] = n_kv; dq.tensors[1].dims[3] = 1; dq.tensors[1].dims[4] = 1;
	dq.n_tensors = 2;
	dq.srf[0] = D; dq.srf[1] = S_kv; dq.srf[2] = n_kv; dq.srf[3] = 1;
	dq.grid[0] = S_kv * n_kv; dq.grid[1] = 1;
	go_sig_t sig = go_emit_tpc(g, k_dq, &dq, nullptr, 0);

	dq.tensors[0].va = vq_va;
	dq.tensors[1].va = vb_va;
	sig = go_emit_tpc(g, k_dq, &dq, &sig, 1);

	struct go_fa2_prefill_cfg fc;
	memset(&fc, 0, sizeof(fc));
	fc.q_len = S_q; fc.kv_len = S_kv; fc.start_pos = 0;
	fc.n_q_heads = n_q; fc.n_kv_heads = n_kv; fc.head_dim = D;
	fc.scale = scale; fc.causal = false; fc.is_paged = false;
	fc.q_va = q_va; fc.k_va = kb_va; fc.v_va = vb_va; fc.o_va = o_va;
	fc.q_head_major = 1; fc.o_head_major = 1;
	fc.mask_mode = 2; fc.mask_va = mk_va; fc.mask_stride1 = S_kv;
	sig = go_emit_flash_attn_prefill_mme(dev, g, &fc, &sig, 1, nullptr);

	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 30, &us);
	std::vector<float> o_got(o_ref.size());
	go_memcpy_d2h(dev, o_got.data(), o_va, o_got.size() * 4);
	double cos = cosine_sim(o_got.data(), o_ref.data(), o_ref.size());

	go_free(dev, q_va); go_free(dev, kq_va); go_free(dev, vq_va);
	go_free(dev, kb_va); go_free(dev, vb_va); go_free(dev, mk_va); go_free(dev, o_va);

	if (rc != 0 || cos < 0.999) {
		fprintf(stderr, "FAIL Q8_0 4D + Masked MME-FA2: rc=%d cos=%.6f\n", rc, cos);
		return false;
	}
	printf("[PASS] Strided 4D Q8_0 Dequant + Head-Major FP16-Masked MME-FA2: cos=%.6f (%.1f us)\n", cos, us);
	return true;
}

static bool test_fp8_sparse_moe(go_device_t *dev, go_graph_t *g)
{
	const uint32_t K_in = 256, N_out = 256, E = 8, K_top = 2, T = 4;
	std::vector<float> x(T * K_in), w_ref((size_t)E * N_out * K_in), w_sc((size_t)E * N_out);
	std::vector<uint8_t> w_q((size_t)E * N_out * K_in);
	std::vector<int32_t> topk(T * K_top);
	for (size_t i = 0; i < x.size(); i++) x[i] = sinf((float)i * 0.13f);
	for (uint32_t e = 0; e < E; e++) {
		for (uint32_t n = 0; n < N_out; n++) {
			float amax = 0.0f;
			for (uint32_t k = 0; k < K_in; k++) {
				float v = cosf((float)(e * 997 + n * 31 + k) * 0.07f) * 0.25f;
				w_ref[((size_t)e * N_out + n) * K_in + k] = v;
				amax = fmaxf(amax, fabsf(v));
			}
			float sc = fmaxf(amax, 1e-8f) / 240.0f;
			w_sc[(size_t)e * N_out + n] = sc;
			for (uint32_t k = 0; k < K_in; k++)
				w_q[((size_t)e * N_out + n) * K_in + k] = f32_to_fp8_143(w_ref[((size_t)e * N_out + n) * K_in + k] / sc);
		}
	}
	for (uint32_t t = 0; t < T; t++) {
		topk[t * K_top + 0] = (int32_t)((t * 2) % E);
		topk[t * K_top + 1] = (int32_t)((t * 2 + 3) % E);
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

	uint64_t k_fp8 = go_load_kernel(dev, "go_moe_routed_gemv_fp8");
	go_graph_reset(g);
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0].va = x_va; op.tensors[0].dt = GO_DT_FP32;  op.tensors[0].dims[0] = K_in;  op.tensors[0].dims[1] = T;     op.tensors[0].dims[2] = 1; op.tensors[0].dims[3] = 1; op.tensors[0].dims[4] = 1;
	op.tensors[1].va = w_va; op.tensors[1].dt = GO_DT_UINT8; op.tensors[1].dims[0] = K_in;  op.tensors[1].dims[1] = N_out; op.tensors[1].dims[2] = E; op.tensors[1].dims[3] = 1; op.tensors[1].dims[4] = 1;
	op.tensors[2].va = s_va; op.tensors[2].dt = GO_DT_FP32;  op.tensors[2].dims[0] = N_out; op.tensors[2].dims[1] = E;     op.tensors[2].dims[2] = 1; op.tensors[2].dims[3] = 1; op.tensors[2].dims[4] = 1;
	op.tensors[3].va = i_va; op.tensors[3].dt = GO_DT_INT32; op.tensors[3].dims[0] = K_top; op.tensors[3].dims[1] = T;     op.tensors[3].dims[2] = 1; op.tensors[3].dims[3] = 1; op.tensors[3].dims[4] = 1;
	op.tensors[4].va = y_va; op.tensors[4].dt = GO_DT_FP32;  op.tensors[4].dims[0] = N_out; op.tensors[4].dims[1] = K_top; op.tensors[4].dims[2] = T; op.tensors[4].dims[3] = 1; op.tensors[4].dims[4] = 1;
	op.n_tensors = 5;
	op.srf[0] = K_in; op.srf[1] = N_out; op.srf[2] = K_top; op.srf[3] = 0;
	op.grid[0] = (N_out + 63u) >> 6; op.grid[1] = T * K_top;
	go_sig_t sig = go_emit_tpc(g, k_fp8, &op, nullptr, 0);
	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 30, &us);

	std::vector<float> y_got(y_ref.size());
	go_memcpy_d2h(dev, y_got.data(), y_va, y_got.size() * 4);
	double cos = cosine_sim(y_got.data(), y_ref.data(), y_ref.size());

	go_free(dev, x_va); go_free(dev, w_va); go_free(dev, s_va); go_free(dev, i_va); go_free(dev, y_va);
	if (rc != 0 || cos < 0.997) {
		fprintf(stderr, "FAIL FP8 Sparse MoE: rc=%d cos=%.6f\n", rc, cos);
		return false;
	}
	printf("[PASS] Device-Side FP8_143 Sparse-Routed MoE GEMV: cos=%.6f (%.1f us)\n", cos, us);
	return true;
}

int main()
{
	printf("=== gaudi-open v%s Hardware Self-Test ===\n", go_version_string());
	if (strcmp(go_version_string(), "0.3.0") != 0 || go_abi_version() != 0x000300u) {
		fprintf(stderr, "Version/ABI mismatch: %s / 0x%x\n", go_version_string(), go_abi_version());
		return 1;
	}
	go_device_t *dev = go_open(0, nullptr);
	if (!dev) { fprintf(stderr, "go_open failed: %s\n", go_last_error()); return 1; }
	go_graph_t *g = go_graph_create(dev, 0);

	bool ok = true;
	ok &= test_ring_collectives_4rank(dev, GO_COMM_TCP, 29631);
	ok &= test_ring_collectives_4rank(dev, GO_COMM_ROCE, 29641);
	ok &= test_q8_0_4d_and_masked_mme_fa2(dev, g);
	ok &= test_fp8_sparse_moe(dev, g);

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
