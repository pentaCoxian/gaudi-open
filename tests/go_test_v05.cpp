/* SPDX-License-Identifier: MIT
 * go_test_v05.cpp — Hardware self-test for gaudi-open v0.5.0 features:
 *   1. SRAM-Tiled 4-DCORE MME FlashAttention-2 Backward (go_emit_flash_attn_backward_mme, causal GQA)
 *   2. Grouped MME FP8 Block-Scaled Prefill MoE (go_emit_moe_prefill_fp8_blk_mme, 128x128 weight_scale_inv)
 *   3. Hybrid Linear-Attention / Gated-DeltaNet (go_causal_conv1d_silu_f32 + go_gated_deltanet_f32, prefill + stateful decode)
 *   4. Native Asynchronous Dual-Stream Compute/Comm/DMA Overlap (go_stream_t + go_event_t)
 *   5. FP8_143 Paged KV Cache (1 B/elem): go_paged_kv_scatter + MME-FA2 Prefill + FP8 Paged Decode
 *   6. Version / ABI check (0.5.0 / 0x000500) + Zero-SynapseAI audit
 */
#include "gaudi_open.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>

static inline uint32_t f32_bits(float f) {
	uint32_t u;
	memcpy(&u, &f, 4);
	return u;
}
static inline uint16_t f32_to_bf16(float f) {
	uint32_t u;
	memcpy(&u, &f, 4);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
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
static inline double now_ms() {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static bool test_sram_fa2_backward(go_device_t *dev, go_graph_t *g)
{
	const uint32_t S = 256, n_q = 4, n_kv = 2, gqa = n_q / n_kv, D = 64;
	const float scale = 1.0f / sqrtf((float)D);

	std::vector<float> q(n_q * S * D), k(n_kv * S * D), v(n_kv * S * D), dO(n_q * S * D);
	std::vector<uint16_t> k_bf(n_kv * S * D), v_bf(n_kv * S * D);
	for (size_t i = 0; i < q.size(); i++)  { q[i]  = sinf((float)i * 0.07f) * 0.5f; dO[i] = cosf((float)i * 0.11f) * 0.5f; }
	for (size_t i = 0; i < k.size(); i++)  { k[i]  = cosf((float)i * 0.09f) * 0.5f; v[i]  = sinf((float)i * 0.13f) * 0.5f; k_bf[i] = f32_to_bf16(k[i]); v_bf[i] = f32_to_bf16(v[i]); }

	/* CPU FP32 reference forward + backward (causal GQA) */
	std::vector<float> o_ref(n_q * S * D, 0.0f), dq_ref(n_q * S * D, 0.0f);
	std::vector<float> dk_ref(n_kv * S * D, 0.0f), dv_ref(n_kv * S * D, 0.0f);
	std::vector<float> P(S * S, 0.0f);

	for (uint32_t hq = 0; hq < n_q; hq++) {
		uint32_t hk = hq / gqa;
		for (uint32_t qi = 0; qi < S; qi++) {
			const float *qp = q.data() + ((size_t)hq * S + qi) * D;
			float mx = -1e30f;
			for (uint32_t ki = 0; ki <= qi; ki++) {
				const float *kp = k.data() + ((size_t)hk * S + ki) * D;
				float dot = 0.0f;
				for (uint32_t d = 0; d < D; d++) dot += qp[d] * kp[d];
				float s = dot * scale;
				P[qi * S + ki] = s;
				if (s > mx) mx = s;
			}
			float lsum = 0.0f;
			for (uint32_t ki = 0; ki <= qi; ki++) { P[qi * S + ki] = expf(P[qi * S + ki] - mx); lsum += P[qi * S + ki]; }
			for (uint32_t ki = 0; ki <= qi; ki++) P[qi * S + ki] /= lsum;
			for (uint32_t ki = qi + 1; ki < S; ki++) P[qi * S + ki] = 0.0f;

			float *op = o_ref.data() + ((size_t)hq * S + qi) * D;
			for (uint32_t ki = 0; ki <= qi; ki++) {
				const float *vp = v.data() + ((size_t)hk * S + ki) * D;
				float p = P[qi * S + ki];
				for (uint32_t d = 0; d < D; d++) op[d] += p * vp[d];
			}

			/* Backward */
			const float *dop = dO.data() + ((size_t)hq * S + qi) * D;
			float Di = 0.0f;
			for (uint32_t d = 0; d < D; d++) Di += dop[d] * op[d];

			float *dqp = dq_ref.data() + ((size_t)hq * S + qi) * D;
			for (uint32_t ki = 0; ki <= qi; ki++) {
				float p = P[qi * S + ki];
				const float *kp = k.data() + ((size_t)hk * S + ki) * D;
				const float *vp = v.data() + ((size_t)hk * S + ki) * D;
				float *dkp = dk_ref.data() + ((size_t)hk * S + ki) * D;
				float *dvp = dv_ref.data() + ((size_t)hk * S + ki) * D;
				float dp = 0.0f;
				for (uint32_t d = 0; d < D; d++) dp += dop[d] * vp[d];
				float ds = p * (dp - Di) * scale;
				for (uint32_t d = 0; d < D; d++) {
					dvp[d] += p * dop[d];
					dqp[d] += ds * kp[d];
					dkp[d] += ds * qp[d];
				}
			}
		}
	}

	uint64_t q_va  = go_malloc(dev, q.size() * 4, 256);
	uint64_t k_va  = go_malloc(dev, k_bf.size() * 2, 256);
	uint64_t v_va  = go_malloc(dev, v_bf.size() * 2, 256);
	uint64_t o_va  = go_malloc(dev, o_ref.size() * 4, 256);
	uint64_t do_va = go_malloc(dev, dO.size() * 4, 256);
	uint64_t dq_va = go_malloc(dev, dq_ref.size() * 4, 256);
	uint64_t dk_va = go_malloc(dev, dk_ref.size() * 4, 256);
	uint64_t dv_va = go_malloc(dev, dv_ref.size() * 4, 256);
	go_memcpy_h2d(dev, q_va,  q.data(),     q.size() * 4);
	go_memcpy_h2d(dev, k_va,  k_bf.data(),  k_bf.size() * 2);
	go_memcpy_h2d(dev, v_va,  v_bf.data(),  v_bf.size() * 2);
	go_memcpy_h2d(dev, o_va,  o_ref.data(), o_ref.size() * 4);
	go_memcpy_h2d(dev, do_va, dO.data(),    dO.size() * 4);

	go_graph_reset(g);
	struct go_fa2_backward_cfg bc;
	memset(&bc, 0, sizeof(bc));
	bc.q_len = S; bc.kv_len = S; bc.n_q_heads = n_q; bc.n_kv_heads = n_kv; bc.head_dim = D;
	bc.scale = scale; bc.causal = true;
	bc.q_va = q_va; bc.k_va = k_va; bc.v_va = v_va; bc.o_va = o_va; bc.do_va = do_va;
	bc.dq_va = dq_va; bc.dk_va = dk_va; bc.dv_va = dv_va;
	go_sig_t sig = go_emit_flash_attn_backward_mme(dev, g, &bc, nullptr, 0, nullptr);
	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 30, &us);

	std::vector<float> dq_got(dq_ref.size()), dk_got(dk_ref.size()), dv_got(dv_ref.size());
	go_memcpy_d2h(dev, dq_got.data(), dq_va, dq_got.size() * 4);
	go_memcpy_d2h(dev, dk_got.data(), dk_va, dk_got.size() * 4);
	go_memcpy_d2h(dev, dv_got.data(), dv_va, dv_got.size() * 4);
	double cq = cosine_sim(dq_got.data(), dq_ref.data(), dq_ref.size());
	double ck = cosine_sim(dk_got.data(), dk_ref.data(), dk_ref.size());
	double cv = cosine_sim(dv_got.data(), dv_ref.data(), dv_ref.size());

	go_free(dev, q_va); go_free(dev, k_va); go_free(dev, v_va); go_free(dev, o_va);
	go_free(dev, do_va); go_free(dev, dq_va); go_free(dev, dk_va); go_free(dev, dv_va);
	if (rc != 0 || cq < 0.999 || ck < 0.999 || cv < 0.999) {
		fprintf(stderr, "FAIL SRAM FA2 Backward: rc=%d dQ=%.6f dK=%.6f dV=%.6f\n", rc, cq, ck, cv);
		return false;
	}
	printf("[PASS] 1. SRAM-Tiled MME FA2 Backward (S=%u causal GQA): dQ=%.6f dK=%.6f dV=%.6f (%.1f us)\n",
	       S, cq, ck, cv, us);
	return true;
}

static bool test_grouped_mme_fp8_blk_prefill(go_device_t *dev, go_graph_t *g)
{
	const uint32_t M = 128, N = 512, K = 2048, E = 4, active_e = 2;
	const uint32_t nb = (N + 127u) >> 7, kb = (K + 127u) >> 7;

	auto rng_f = [](uint32_t s) -> float {
		s ^= s << 13; s ^= s >> 17; s ^= s << 5;
		return ((float)(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
	};
	std::vector<float> x_f(M * K);
	std::vector<uint16_t> x_bf(M * K);
	for (size_t i = 0; i < x_f.size(); i++) {
		x_f[i] = rng_f((uint32_t)(i + 101));
		x_bf[i] = f32_to_bf16(x_f[i]);
	}
	std::vector<uint8_t> w_q((size_t)E * N * K, 0);
	std::vector<float> w_sc((size_t)E * nb * kb, 1.0f);
	std::vector<float> w_ref((size_t)N * K);
	for (uint32_t bn = 0; bn < nb; bn++) {
		for (uint32_t bk = 0; bk < kb; bk++) {
			float amax = 0.0f;
			for (uint32_t n = bn * 128; n < (bn + 1) * 128 && n < N; n++) {
				for (uint32_t k = bk * 128; k < (bk + 1) * 128 && k < K; k++) {
					float v = rng_f((uint32_t)(n * 4099u + k * 131u + 777u)) * 0.5f;
					w_ref[(size_t)n * K + k] = v;
					amax = fmaxf(amax, fabsf(v));
				}
			}
			float sc = fmaxf(amax, 1e-8f) / 240.0f;
			w_sc[((size_t)active_e * nb + bn) * kb + bk] = sc;
			for (uint32_t n = bn * 128; n < (bn + 1) * 128 && n < N; n++) {
				for (uint32_t k = bk * 128; k < (bk + 1) * 128 && k < K; k++) {
					w_q[((size_t)active_e * N + n) * K + k] = f32_to_fp8_143(w_ref[(size_t)n * K + k] / sc);
				}
			}
		}
	}

	/* Spot-check CPU reference across 8 rows of M */
	std::vector<float> y_ref(8 * N, 0.0f);
	for (uint32_t m = 0; m < 8; m++) {
		for (uint32_t n = 0; n < N; n++) {
			float acc = 0.0f;
			for (uint32_t k = 0; k < K; k++) acc += x_f[(size_t)m * K + k] * w_ref[(size_t)n * K + k];
			y_ref[(size_t)m * N + n] = acc;
		}
	}

	uint64_t x_va = go_malloc(dev, x_bf.size() * 2, 256);
	uint64_t w_va = go_malloc(dev, w_q.size(), 256);
	uint64_t s_va = go_malloc(dev, w_sc.size() * 4, 256);
	uint64_t y_va = go_malloc(dev, (size_t)M * N * 4, 256);
	go_memcpy_h2d(dev, x_va, x_bf.data(), x_bf.size() * 2);
	go_memcpy_h2d(dev, w_va, w_q.data(),  w_q.size());
	go_memcpy_h2d(dev, s_va, w_sc.data(), w_sc.size() * 4);

	go_graph_reset(g);
	struct go_moe_prefill_fp8_blk_cfg mc;
	memset(&mc, 0, sizeof(mc));
	mc.M = M; mc.N = N; mc.K = K; mc.n_experts = E; mc.expert_idx = active_e;
	mc.dt_out = GO_DT_FP32;
	mc.x_bf16_va = x_va; mc.w_fp8_va = w_va; mc.w_sc_va = s_va; mc.out_va = y_va;
	go_sig_t sig = go_emit_moe_prefill_fp8_blk_mme(dev, g, &mc, nullptr, 0);
	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 30, &us);

	std::vector<float> y_got(8 * N);
	go_memcpy_d2h(dev, y_got.data(), y_va, y_got.size() * 4);
	double cos = cosine_sim(y_got.data(), y_ref.data(), y_ref.size());
	double tflops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);

	go_free(dev, x_va); go_free(dev, w_va); go_free(dev, s_va); go_free(dev, y_va);
	if (rc != 0 || cos < 0.998) {
		fprintf(stderr, "FAIL Grouped MME Block-FP8 Prefill: rc=%d cos=%.6f\n", rc, cos);
		return false;
	}
	printf("[PASS] 2. Grouped MME Block-FP8 Prefill MoE (%ux%ux%u SRAM-dequant+MME): cos=%.6f (%.1f us, %.1f TFLOPS)\n",
	       M, N, K, cos, us, tflops);
	return true;
}

static bool test_gated_deltanet_and_conv1d(go_device_t *dev, go_graph_t *g)
{
	/* 3a. Causal Conv1D (K=4) + SiLU: prefill T=32 + stateful decode T=1 vs single T=33 */
	const uint32_t C = 256, K_conv = 4, T_pre = 32, T_tot = 33;
	std::vector<float> x_c(T_tot * C), w_c(K_conv * C), b_c(C);
	for (size_t i = 0; i < x_c.size(); i++) x_c[i] = sinf((float)i * 0.07f);
	for (size_t i = 0; i < w_c.size(); i++) w_c[i] = cosf((float)i * 0.13f) * 0.3f;
	for (size_t i = 0; i < b_c.size(); i++) b_c[i] = 0.05f * sinf((float)i);

	std::vector<float> y_conv_ref(T_tot * C, 0.0f);
	for (uint32_t c = 0; c < C; c++) {
		float st[3] = {0, 0, 0};
		for (uint32_t t = 0; t < T_tot; t++) {
			float xt = x_c[t * C + c];
			float acc = b_c[c] + st[0] * w_c[0 * C + c] + st[1] * w_c[1 * C + c]
				  + st[2] * w_c[2 * C + c] + xt * w_c[3 * C + c];
			y_conv_ref[t * C + c] = acc / (1.0f + expf(-acc));
			st[0] = st[1]; st[1] = st[2]; st[2] = xt;
		}
	}

	uint64_t xc_va = go_malloc(dev, x_c.size() * 4, 256);
	uint64_t wc_va = go_malloc(dev, w_c.size() * 4, 256);
	uint64_t bc_va = go_malloc(dev, b_c.size() * 4, 256);
	uint64_t sc_va = go_malloc(dev, 3 * C * 4, 256);
	uint64_t yc_va = go_malloc(dev, y_conv_ref.size() * 4, 256);
	std::vector<float> z_st(3 * C, 0.0f);
	go_memcpy_h2d(dev, xc_va, x_c.data(), x_c.size() * 4);
	go_memcpy_h2d(dev, wc_va, w_c.data(), w_c.size() * 4);
	go_memcpy_h2d(dev, bc_va, b_c.data(), b_c.size() * 4);
	go_memcpy_h2d(dev, sc_va, z_st.data(), z_st.size() * 4);

	uint64_t k_conv = go_load_kernel(dev, "go_causal_conv1d_silu_f32");
	go_graph_reset(g);
	struct go_tpc_op cop;
	memset(&cop, 0, sizeof(cop));
	cop.tensors[0].va = xc_va; cop.tensors[0].dt = GO_DT_FP32; cop.tensors[0].dims[0] = C; cop.tensors[0].dims[1] = T_pre; cop.tensors[0].dims[2] = 1; cop.tensors[0].dims[3] = 1; cop.tensors[0].dims[4] = 1;
	cop.tensors[1].va = wc_va; cop.tensors[1].dt = GO_DT_FP32; cop.tensors[1].dims[0] = C; cop.tensors[1].dims[1] = K_conv; cop.tensors[1].dims[2] = 1; cop.tensors[1].dims[3] = 1; cop.tensors[1].dims[4] = 1;
	cop.tensors[2].va = bc_va; cop.tensors[2].dt = GO_DT_FP32; cop.tensors[2].dims[0] = C; cop.tensors[2].dims[1] = 1; cop.tensors[2].dims[2] = 1; cop.tensors[2].dims[3] = 1; cop.tensors[2].dims[4] = 1;
	cop.tensors[3].va = sc_va; cop.tensors[3].dt = GO_DT_FP32; cop.tensors[3].dims[0] = C; cop.tensors[3].dims[1] = K_conv - 1; cop.tensors[3].dims[2] = 1; cop.tensors[3].dims[3] = 1; cop.tensors[3].dims[4] = 1;
	cop.tensors[4].va = yc_va; cop.tensors[4].dt = GO_DT_FP32; cop.tensors[4].dims[0] = C; cop.tensors[4].dims[1] = T_pre; cop.tensors[4].dims[2] = 1; cop.tensors[4].dims[3] = 1; cop.tensors[4].dims[4] = 1;
	cop.tensors[5] = cop.tensors[3];
	cop.n_tensors = 6;
	cop.srf[0] = C; cop.srf[1] = T_pre; cop.srf[2] = K_conv; cop.srf[3] = 1; cop.srf[4] = 1;
	cop.grid[0] = (C + 63u) >> 6; cop.grid[1] = 1;
	go_sig_t csig = go_emit_tpc(g, k_conv, &cop, nullptr, 0);

	/* Stateful 1-token decode continuation using sc_va */
	cop.tensors[0].va = xc_va + (uint64_t)T_pre * C * 4ull; cop.tensors[0].dims[1] = 1;
	cop.tensors[4].va = yc_va + (uint64_t)T_pre * C * 4ull; cop.tensors[4].dims[1] = 1;
	cop.srf[1] = 1;
	csig = go_emit_tpc(g, k_conv, &cop, &csig, 1);
	double conv_us = 0.0;
	int rc_c = go_graph_run_once(dev, g, &csig, 1, 30, &conv_us);
	std::vector<float> y_conv_got(T_tot * C);
	go_memcpy_d2h(dev, y_conv_got.data(), yc_va, y_conv_got.size() * 4);
	float conv_err = 0.0f;
	for (size_t i = 0; i < y_conv_ref.size(); i++) conv_err = fmaxf(conv_err, fabsf(y_conv_got[i] - y_conv_ref[i]));
	go_free(dev, xc_va); go_free(dev, wc_va); go_free(dev, bc_va); go_free(dev, sc_va); go_free(dev, yc_va);

	/* 3b. VRF-Resident Gated DeltaNet Recurrence (Qwen4 head_dim=128, n_k=4, n_v=8, prefill T=64 + decode T=1!) */
	const uint32_t d_k = 128, d_v = 128, n_k = 4, n_v = 8, gqa = n_v / n_k, T_dn = 64, T_dn_tot = 65;
	const float q_scale = 1.0f / sqrtf((float)d_k), eps = 1e-6f;
	std::vector<float> q(T_dn_tot * n_k * d_k), k(T_dn_tot * n_k * d_k), v(T_dn_tot * n_v * d_v);
	std::vector<float> a_in(T_dn_tot * n_v), b_in(T_dn_tot * n_v), params(2 * n_v);
	for (size_t i = 0; i < q.size(); i++) { q[i] = sinf((float)i * 0.07f); k[i] = cosf((float)i * 0.11f); }
	for (size_t i = 0; i < v.size(); i++) v[i] = sinf((float)i * 0.05f) * 0.5f;
	for (size_t i = 0; i < a_in.size(); i++) { a_in[i] = -1.5f + 0.5f * sinf((float)i * 0.19f); b_in[i] = cosf((float)i * 0.23f); }
	for (uint32_t h = 0; h < n_v; h++) { params[0 * n_v + h] = -1.2f + 0.1f * (float)h; params[1 * n_v + h] = 0.3f; }

	std::vector<float> state_ref((size_t)n_v * d_v * d_k, 0.0f);
	std::vector<float> out_ref((size_t)T_dn_tot * n_v * d_v, 0.0f);
	for (uint32_t h = 0; h < n_v; h++) {
		uint32_t kh = h / gqa;
		float neg_A = -expf(params[0 * n_v + h]);
		float dt_b  = params[1 * n_v + h];
		for (uint32_t t = 0; t < T_dn_tot; t++) {
			float xsp = a_in[t * n_v + h] + dt_b;
			float sp  = (xsp > 20.0f) ? xsp : logf(1.0f + expf(xsp));
			float gt  = expf(neg_A * sp);
			float bt  = 1.0f / (1.0f + expf(-b_in[t * n_v + h]));

			const float *qp = q.data() + ((size_t)t * n_k + kh) * d_k;
			const float *kp = k.data() + ((size_t)t * n_k + kh) * d_k;
			float qn = 0.0f, kn = 0.0f;
			for (uint32_t j = 0; j < d_k; j++) { qn += qp[j] * qp[j]; kn += kp[j] * kp[j]; }
			float iq = q_scale / sqrtf(qn + eps), ik = 1.0f / sqrtf(kn + eps);

			for (uint32_t r = 0; r < d_v; r++) {
				float *sr = state_ref.data() + ((size_t)h * d_v + r) * d_k;
				float vp = 0.0f;
				for (uint32_t j = 0; j < d_k; j++) { sr[j] *= gt; vp += sr[j] * (kp[j] * ik); }
				float delta = bt * (v[((size_t)t * n_v + h) * d_v + r] - vp);
				float ov = 0.0f;
				for (uint32_t j = 0; j < d_k; j++) {
					sr[j] += delta * (kp[j] * ik);
					ov += sr[j] * (qp[j] * iq);
				}
				out_ref[((size_t)t * n_v + h) * d_v + r] = ov;
			}
		}
	}

	uint64_t q_va = go_malloc(dev, q.size() * 4, 256);
	uint64_t k_va = go_malloc(dev, k.size() * 4, 256);
	uint64_t v_va = go_malloc(dev, v.size() * 4, 256);
	uint64_t a_va = go_malloc(dev, a_in.size() * 4, 256);
	uint64_t b_va = go_malloc(dev, b_in.size() * 4, 256);
	uint64_t p_va = go_malloc(dev, params.size() * 4, 256);
	uint64_t st_va = go_malloc(dev, state_ref.size() * 4, 256);
	uint64_t o_va = go_malloc(dev, out_ref.size() * 4, 256);
	std::vector<float> z_dn(state_ref.size(), 0.0f);
	go_memcpy_h2d(dev, q_va, q.data(), q.size() * 4);
	go_memcpy_h2d(dev, k_va, k.data(), k.size() * 4);
	go_memcpy_h2d(dev, v_va, v.data(), v.size() * 4);
	go_memcpy_h2d(dev, a_va, a_in.data(), a_in.size() * 4);
	go_memcpy_h2d(dev, b_va, b_in.data(), b_in.size() * 4);
	go_memcpy_h2d(dev, p_va, params.data(), params.size() * 4);
	go_memcpy_h2d(dev, st_va, z_dn.data(), z_dn.size() * 4);

	uint64_t k_dn = go_load_kernel(dev, "go_gated_deltanet_f32");
	go_graph_reset(g);
	auto emit_dn = [&](uint32_t t_off, uint32_t t_len, go_sig_t dep) -> go_sig_t {
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0].va = q_va + (uint64_t)t_off * n_k * d_k * 4ull; op.tensors[0].dt = GO_DT_FP32; op.tensors[0].dims[0] = d_k; op.tensors[0].dims[1] = n_k; op.tensors[0].dims[2] = t_len; op.tensors[0].dims[3] = 1; op.tensors[0].dims[4] = 1;
		op.tensors[1].va = k_va + (uint64_t)t_off * n_k * d_k * 4ull; op.tensors[1].dt = GO_DT_FP32; op.tensors[1].dims[0] = d_k; op.tensors[1].dims[1] = n_k; op.tensors[1].dims[2] = t_len; op.tensors[1].dims[3] = 1; op.tensors[1].dims[4] = 1;
		op.tensors[2].va = v_va + (uint64_t)t_off * n_v * d_v * 4ull; op.tensors[2].dt = GO_DT_FP32; op.tensors[2].dims[0] = d_v; op.tensors[2].dims[1] = n_v; op.tensors[2].dims[2] = t_len; op.tensors[2].dims[3] = 1; op.tensors[2].dims[4] = 1;
		op.tensors[3].va = a_va + (uint64_t)t_off * n_v * 4ull;       op.tensors[3].dt = GO_DT_FP32; op.tensors[3].dims[0] = n_v; op.tensors[3].dims[1] = t_len; op.tensors[3].dims[2] = 1; op.tensors[3].dims[3] = 1; op.tensors[3].dims[4] = 1;
		op.tensors[4].va = b_va + (uint64_t)t_off * n_v * 4ull;       op.tensors[4].dt = GO_DT_FP32; op.tensors[4].dims[0] = n_v; op.tensors[4].dims[1] = t_len; op.tensors[4].dims[2] = 1; op.tensors[4].dims[3] = 1; op.tensors[4].dims[4] = 1;
		op.tensors[5].va = p_va;                                      op.tensors[5].dt = GO_DT_FP32; op.tensors[5].dims[0] = n_v; op.tensors[5].dims[1] = 2;     op.tensors[5].dims[2] = 1; op.tensors[5].dims[3] = 1; op.tensors[5].dims[4] = 1;
		op.tensors[6].va = st_va;                                     op.tensors[6].dt = GO_DT_FP32; op.tensors[6].dims[0] = d_k; op.tensors[6].dims[1] = d_v;   op.tensors[6].dims[2] = n_v; op.tensors[6].dims[3] = 1; op.tensors[6].dims[4] = 1;
		op.tensors[7].va = o_va + (uint64_t)t_off * n_v * d_v * 4ull; op.tensors[7].dt = GO_DT_FP32;
		op.tensors[7].dims[0] = 1; op.tensors[7].dims[1] = d_v; op.tensors[7].dims[2] = n_v; op.tensors[7].dims[3] = t_len; op.tensors[7].dims[4] = 1;
		op.tensors[7].strides[0] = 1; op.tensors[7].strides[1] = 1; op.tensors[7].strides[2] = d_v; op.tensors[7].strides[3] = (uint64_t)n_v * d_v;
		op.n_tensors = 8;
		op.srf[0] = d_k; op.srf[1] = d_v; op.srf[2] = n_k; op.srf[3] = n_v; op.srf[4] = t_len;
		op.srf[5] = 1u; op.srf[6] = f32_bits(q_scale); op.srf[7] = f32_bits(eps);
		op.grid[0] = n_v * d_v; op.grid[1] = 1;
		return go_emit_tpc(g, k_dn, &op, dep.target ? &dep : nullptr, dep.target ? 1 : 0);
	};
	go_sig_t dn_sig = emit_dn(0, T_dn, {0, 0});
	dn_sig = emit_dn(T_dn, 1, dn_sig); /* stateful decode continuation! */
	double dn_us = 0.0;
	int rc_dn = go_graph_run_once(dev, g, &dn_sig, 1, 30, &dn_us);

	std::vector<float> out_got(out_ref.size());
	go_memcpy_d2h(dev, out_got.data(), o_va, out_got.size() * 4);
	double dn_cos = cosine_sim(out_got.data(), out_ref.data(), out_ref.size());
	float dn_err = 0.0f;
	for (size_t i = 0; i < out_ref.size(); i++) dn_err = fmaxf(dn_err, fabsf(out_got[i] - out_ref[i]));

	go_free(dev, q_va); go_free(dev, k_va); go_free(dev, v_va); go_free(dev, a_va);
	go_free(dev, b_va); go_free(dev, p_va); go_free(dev, st_va); go_free(dev, o_va);

	if (rc_c != 0 || conv_err > 1e-4f || rc_dn != 0 || dn_cos < 0.9999 || dn_err > 1e-3f) {
		fprintf(stderr, "FAIL Conv1D/DeltaNet: rc_c=%d conv_err=%g rc_dn=%d dn_cos=%.6f dn_err=%g\n",
			rc_c, conv_err, rc_dn, dn_cos, dn_err);
		return false;
	}
	printf("[PASS] 3. Hybrid Linear-Attn: CausalConv1D+SiLU (err=%.2e, %.1f us) + Gated-DeltaNet VRF (T=64+1: cos=%.6f, err=%.2e, %.1f us)\n",
	       conv_err, conv_us, dn_cos, dn_err, dn_us);
	return true;
}

static bool test_dual_stream_overlap(go_device_t *dev, go_graph_t *g)
{
	/* Build a heavy 4-DCORE MME .gplan (4x 1024x1024 BF16 GEMMs) */
	const uint32_t M = 1024, N = 1024, K = 1024;
	uint64_t a_va = go_malloc(dev, (size_t)M * K * 2, 256);
	uint64_t b_va = go_malloc(dev, (size_t)K * N * 2, 256);
	uint64_t c_va = go_malloc(dev, (size_t)M * N * 4, 256);
	std::vector<uint16_t> ones(M * K, f32_to_bf16(0.01f));
	go_memcpy_h2d(dev, a_va, ones.data(), ones.size() * 2);
	go_memcpy_h2d(dev, b_va, ones.data(), ones.size() * 2);

	go_graph_reset(g);
	go_sig_t s = {0, 0};
	for (int rep = 0; rep < 8; rep++) {
		struct go_gemm_cfg mc;
		memset(&mc, 0, sizeof(mc));
		mc.M = M; mc.N = N; mc.K = K; mc.batch = 1;
		mc.dt_in = GO_DT_BF16; mc.dt_out = GO_DT_FP32;
		mc.base_a = a_va; mc.base_b = b_va; mc.base_c = c_va;
		mc.split_k = 1;
		s = go_emit_mme(g, &mc, s.target ? &s : nullptr, s.target ? 1 : 0);
	}
	go_plan_t *plan = go_graph_compile(g, &s, 1);

	/* 2-rank TCP-Ring comm for concurrent AllReduce + PDMA buffer for KV prefetch */
	const size_t AR_N = 131072; /* 512 KB FP32 */
	const size_t DMA_B = 2 * 1024 * 1024; /* 2 MB PDMA KV prefetch */
	uint64_t ar0_va = go_malloc(dev, AR_N * 4, 256);
	uint64_t ar1_va = go_malloc(dev, AR_N * 4, 256);
	uint64_t dma_va = go_malloc(dev, DMA_B, 256);
	std::vector<float> h_ar0(AR_N, 1.5f), h_ar1(AR_N, 2.5f);
	std::vector<uint8_t> h_dma(DMA_B, 0x5Au);
	go_memcpy_h2d(dev, ar0_va, h_ar0.data(), AR_N * 4);
	go_memcpy_h2d(dev, ar1_va, h_ar1.data(), AR_N * 4);

	go_comm_t *c0 = nullptr, *c1 = nullptr;
	std::thread t_c0([&]() {
		struct go_comm_cfg cfg; memset(&cfg, 0, sizeof(cfg));
		cfg.rank = 0; cfg.world_size = 2; cfg.max_bytes = AR_N * 4;
		cfg.transport = GO_COMM_TCP; cfg.master_addr = "127.0.0.1"; cfg.master_port = 29751;
		c0 = go_comm_create_ex(&cfg);
	});
	std::thread t_c1([&]() {
		struct go_comm_cfg cfg; memset(&cfg, 0, sizeof(cfg));
		cfg.rank = 1; cfg.world_size = 2; cfg.max_bytes = AR_N * 4;
		cfg.transport = GO_COMM_TCP; cfg.master_addr = "127.0.0.1"; cfg.master_port = 29751;
		c1 = go_comm_create_ex(&cfg);
	});
	t_c0.join(); t_c1.join();

	go_stream_t *s_comp = go_stream_create(dev, GO_STREAM_COMPUTE);
	go_stream_t *s_comm = go_stream_create(dev, GO_STREAM_COMM);
	go_stream_t *s_dma  = go_stream_create(dev, GO_STREAM_DMA);
	go_event_t  *ev0    = go_event_create();

	/* Warmup */
	go_plan_exec(dev, plan, 30, nullptr);

	/* Serial baseline: compute -> comm -> dma */
	double t_s0 = now_ms();
	go_plan_exec(dev, plan, 30, nullptr);
	std::thread r1_ser([&]() { go_comm_allreduce_f32(c1, dev, ar1_va, ar1_va, AR_N); });
	go_comm_allreduce_f32(c0, dev, ar0_va, ar0_va, AR_N);
	r1_ser.join();
	go_memcpy_h2d(dev, dma_va, h_dma.data(), DMA_B);
	double serial_ms = now_ms() - t_s0;

	/* Reset AR buffers */
	go_memcpy_h2d(dev, ar0_va, h_ar0.data(), AR_N * 4);
	go_memcpy_h2d(dev, ar1_va, h_ar1.data(), AR_N * 4);

	/* Overlapped: MME compute stream + RoCE/TCP AllReduce stream + PDMA prefetch stream concurrently! */
	double t_o0 = now_ms();
	go_stream_submit_plan(s_comp, plan, 30);
	go_stream_record_event(s_comp, ev0);
	std::thread r1_ov([&]() { go_comm_allreduce_f32(c1, dev, ar1_va, ar1_va, AR_N); });
	go_stream_submit_allreduce_f32(s_comm, c0, ar0_va, ar0_va, AR_N);
	go_stream_submit_pdma_h2d(s_dma, dma_va, h_dma.data(), DMA_B);
	go_stream_wait_event(s_comm, ev0);
	int rc0 = go_stream_sync(s_comp, nullptr);
	int rc1 = go_stream_sync(s_comm, nullptr);
	int rc2 = go_stream_sync(s_dma,  nullptr);
	r1_ov.join();
	double overlap_ms = now_ms() - t_o0;

	std::vector<float> ar_out(AR_N);
	go_memcpy_d2h(dev, ar_out.data(), ar0_va, AR_N * 4);
	bool ar_ok = (fabsf(ar_out[0] - 4.0f) < 1e-4f && fabsf(ar_out[AR_N - 1] - 4.0f) < 1e-4f);

	go_event_destroy(ev0);
	go_stream_destroy(s_comp); go_stream_destroy(s_comm); go_stream_destroy(s_dma);
	go_comm_destroy(c0); go_comm_destroy(c1);
	go_plan_destroy(dev, plan);
	go_free(dev, a_va); go_free(dev, b_va); go_free(dev, c_va);
	go_free(dev, ar0_va); go_free(dev, ar1_va); go_free(dev, dma_va);

	if (rc0 != 0 || rc1 != 0 || rc2 != 0 || !ar_ok) {
		fprintf(stderr, "FAIL Dual-Stream Overlap: rc=(%d,%d,%d) ar_ok=%d\n", rc0, rc1, rc2, (int)ar_ok);
		return false;
	}
	printf("[PASS] 4. Dual-Stream Async Compute/Comm/DMA Overlap: serial=%.2f ms vs overlapped=%.2f ms (%.2fx)\n",
	       serial_ms, overlap_ms, serial_ms / fmax(overlap_ms, 0.01));
	return true;
}

static bool test_fp8_paged_kv_cache(go_device_t *dev, go_graph_t *g)
{
	const uint32_t D = 128, n_q = 4, n_kv = 2, gqa = n_q / n_kv, S = 128, bs = 64, bsh = 6, n_blks = 4;
	const float scale = 1.0f / sqrtf((float)D);
	const float kv_scale = 0.05f; /* scales values in [-12, 12] cleanly into FP8_143 */

	std::vector<float> q(S * n_q * D), k(S * n_kv * D), v(S * n_kv * D);
	std::vector<int32_t> slot_map(S), bt = {2, 0, 3, 1};
	for (size_t i = 0; i < q.size(); i++) q[i] = sinf((float)i * 0.07f);
	for (size_t i = 0; i < k.size(); i++) { k[i] = cosf((float)i * 0.11f) * 2.0f; v[i] = sinf((float)i * 0.13f) * 2.0f; }
	for (uint32_t t = 0; t < S; t++) slot_map[t] = (bt[t >> bsh] << bsh) | (int32_t)(t & (bs - 1));

	/* CPU causal attention reference */
	std::vector<float> o_ref(S * n_q * D, 0.0f);
	for (uint32_t t = 0; t < S; t++) {
		for (uint32_t hq = 0; hq < n_q; hq++) {
			uint32_t hk = hq / gqa;
			const float *qp = q.data() + ((size_t)t * n_q + hq) * D;
			std::vector<float> sc(t + 1);
			float mx = -1e30f;
			for (uint32_t j = 0; j <= t; j++) {
				const float *kp = k.data() + ((size_t)j * n_kv + hk) * D;
				float dot = 0.0f;
				for (uint32_t d = 0; d < D; d++) dot += qp[d] * kp[d];
				sc[j] = dot * scale;
				if (sc[j] > mx) mx = sc[j];
			}
			float sum = 0.0f;
			for (uint32_t j = 0; j <= t; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
			float *op = o_ref.data() + ((size_t)t * n_q + hq) * D;
			for (uint32_t j = 0; j <= t; j++) {
				const float *vp = v.data() + ((size_t)j * n_kv + hk) * D;
				float p = sc[j] / sum;
				for (uint32_t d = 0; d < D; d++) op[d] += p * vp[d];
			}
		}
	}

	uint64_t q_va   = go_malloc(dev, q.size() * 4, 256);
	uint64_t k_va   = go_malloc(dev, k.size() * 4, 256);
	uint64_t v_va   = go_malloc(dev, v.size() * 4, 256);
	uint64_t sm_va  = go_malloc(dev, S * 4, 256);
	uint64_t bt_va  = go_malloc(dev, bt.size() * 4, 256);
	uint64_t kp_va  = go_malloc(dev, (size_t)n_blks * n_kv * bs * D * 1, 256); /* 1 B/elem FP8! */
	uint64_t vp_va  = go_malloc(dev, (size_t)n_blks * n_kv * bs * D * 1, 256);
	uint64_t om_va  = go_malloc(dev, o_ref.size() * 4, 256);
	uint64_t od_va  = go_malloc(dev, o_ref.size() * 4, 256);
	uint64_t am_va  = go_malloc(dev, 2 * S * 4, 256);
	std::vector<int32_t> attn_meta(2 * S, 0);
	for (uint32_t t = 0; t < S; t++) { attn_meta[t] = (int32_t)t; attn_meta[S + t] = 0; }

	go_memcpy_h2d(dev, q_va,  q.data(), q.size() * 4);
	go_memcpy_h2d(dev, k_va,  k.data(), k.size() * 4);
	go_memcpy_h2d(dev, v_va,  v.data(), v.size() * 4);
	go_memcpy_h2d(dev, sm_va, slot_map.data(), S * 4);
	go_memcpy_h2d(dev, bt_va, bt.data(), bt.size() * 4);
	go_memcpy_h2d(dev, am_va, attn_meta.data(), 2 * S * 4);

	uint64_t k_sc = go_load_kernel(dev, "go_paged_kv_scatter");
	uint64_t k_fa = go_load_kernel(dev, "go_flash_attn_f32");

	go_graph_reset(g);
	/* 5a. Scatter FP32 -> FP8_143 Paged KV Pool (1 byte/elem!) */
	struct go_tpc_op sc;
	memset(&sc, 0, sizeof(sc));
	sc.tensors[0].va = k_va;  sc.tensors[0].dt = GO_DT_FP32;  sc.tensors[0].dims[0] = D; sc.tensors[0].dims[1] = n_kv; sc.tensors[0].dims[2] = S; sc.tensors[0].dims[3] = 1; sc.tensors[0].dims[4] = 1;
	sc.tensors[1].va = v_va;  sc.tensors[1].dt = GO_DT_FP32;  sc.tensors[1].dims[0] = D; sc.tensors[1].dims[1] = n_kv; sc.tensors[1].dims[2] = S; sc.tensors[1].dims[3] = 1; sc.tensors[1].dims[4] = 1;
	sc.tensors[2].va = sm_va; sc.tensors[2].dt = GO_DT_INT32; sc.tensors[2].dims[0] = S; sc.tensors[2].dims[1] = 1;    sc.tensors[2].dims[2] = 1; sc.tensors[2].dims[3] = 1; sc.tensors[2].dims[4] = 1;
	sc.tensors[3].va = kp_va; sc.tensors[3].dt = GO_DT_UINT8; sc.tensors[3].dims[0] = D; sc.tensors[3].dims[1] = bs;   sc.tensors[3].dims[2] = n_kv; sc.tensors[3].dims[3] = n_blks; sc.tensors[3].dims[4] = 1;
	sc.tensors[4].va = vp_va; sc.tensors[4].dt = GO_DT_UINT8; sc.tensors[4].dims[0] = D; sc.tensors[4].dims[1] = bs;   sc.tensors[4].dims[2] = n_kv; sc.tensors[4].dims[3] = n_blks; sc.tensors[4].dims[4] = 1;
	sc.n_tensors = 5;
	sc.srf[0] = D; sc.srf[1] = n_kv; sc.srf[2] = S; sc.srf[3] = bs; sc.srf[4] = bsh;
	sc.srf[5] = 4u; sc.srf[6] = f32_bits(1.0f / kv_scale); sc.srf[7] = f32_bits(1.0f / kv_scale);
	sc.grid[0] = n_kv * S; sc.grid[1] = 1;
	go_sig_t sig = go_emit_tpc(g, k_sc, &sc, nullptr, 0);

	/* 5b. MME-Tiled SRAM FA2 Prefill reading FP8_143 Paged KV Pool */
	struct go_fa2_prefill_cfg fc;
	memset(&fc, 0, sizeof(fc));
	fc.q_len = S; fc.kv_len = S; fc.start_pos = 0; fc.n_q_heads = n_q; fc.n_kv_heads = n_kv; fc.head_dim = D;
	fc.scale = scale; fc.causal = true; fc.is_paged = true;
	fc.block_size = bs; fc.block_shift = bsh; fc.num_blocks = n_blks; fc.max_blocks_per_seq = 4; fc.req_idx = 0;
	fc.q_va = q_va; fc.k_va = kp_va; fc.v_va = vp_va; fc.block_table_va = bt_va; fc.o_va = om_va;
	fc.kv_dt = 4; fc.k_scale = kv_scale; fc.v_scale = kv_scale;
	sig = go_emit_flash_attn_prefill_mme(dev, g, &fc, &sig, 1, nullptr);

	/* 5c. Zero-Inner-Shuffle FP8_143 Paged Decode reading same FP8_143 Paged KV Pool */
	struct go_tpc_op fa;
	memset(&fa, 0, sizeof(fa));
	fa.tensors[0].va = q_va;  fa.tensors[0].dt = GO_DT_FP32;  fa.tensors[0].dims[0] = D; fa.tensors[0].dims[1] = n_q;  fa.tensors[0].dims[2] = S;    fa.tensors[0].dims[3] = 1;      fa.tensors[0].dims[4] = 1;
	fa.tensors[1].va = kp_va; fa.tensors[1].dt = GO_DT_UINT8; fa.tensors[1].dims[0] = D; fa.tensors[1].dims[1] = bs;   fa.tensors[1].dims[2] = n_kv; fa.tensors[1].dims[3] = n_blks; fa.tensors[1].dims[4] = 1;
	fa.tensors[2].va = vp_va; fa.tensors[2].dt = GO_DT_UINT8; fa.tensors[2].dims[0] = D; fa.tensors[2].dims[1] = bs;   fa.tensors[2].dims[2] = n_kv; fa.tensors[2].dims[3] = n_blks; fa.tensors[2].dims[4] = 1;
	fa.tensors[3].va = am_va; fa.tensors[3].dt = GO_DT_INT32; fa.tensors[3].dims[0] = S; fa.tensors[3].dims[1] = 2;    fa.tensors[3].dims[2] = 1;    fa.tensors[3].dims[3] = 1;      fa.tensors[3].dims[4] = 1;
	fa.tensors[4].va = bt_va; fa.tensors[4].dt = GO_DT_INT32; fa.tensors[4].dims[0] = 4; fa.tensors[4].dims[1] = 1;    fa.tensors[4].dims[2] = 1;    fa.tensors[4].dims[3] = 1;      fa.tensors[4].dims[4] = 1;
	fa.tensors[5].va = od_va; fa.tensors[5].dt = GO_DT_FP32;  fa.tensors[5].dims[0] = D; fa.tensors[5].dims[1] = n_q;  fa.tensors[5].dims[2] = S;    fa.tensors[5].dims[3] = 1;      fa.tensors[5].dims[4] = 1;
	fa.n_tensors = 6;
	fa.srf[0] = D; fa.srf[1] = S; fa.srf[2] = bs; fa.srf[3] = n_q; fa.srf[4] = n_kv; fa.srf[5] = bsh;
	fa.srf[6] = 1u; fa.srf[7] = 4u; fa.srf[11] = f32_bits(scale);
	fa.srf[17] = f32_bits(kv_scale); fa.srf[18] = f32_bits(kv_scale);
	fa.grid[0] = n_q * S; fa.grid[1] = 1;
	sig = go_emit_tpc(g, k_fa, &fa, &sig, 1);

	double us = 0.0;
	int rc = go_graph_run_once(dev, g, &sig, 1, 30, &us);

	std::vector<float> om_got(o_ref.size()), od_got(o_ref.size());
	go_memcpy_d2h(dev, om_got.data(), om_va, om_got.size() * 4);
	go_memcpy_d2h(dev, od_got.data(), od_va, od_got.size() * 4);
	double cm = cosine_sim(om_got.data(), o_ref.data(), o_ref.size());
	double cd = cosine_sim(od_got.data(), o_ref.data(), o_ref.size());

	go_free(dev, q_va); go_free(dev, k_va); go_free(dev, v_va); go_free(dev, sm_va);
	go_free(dev, bt_va); go_free(dev, kp_va); go_free(dev, vp_va);
	go_free(dev, om_va); go_free(dev, od_va); go_free(dev, am_va);
	if (rc != 0 || cm < 0.998 || cd < 0.998) {
		fprintf(stderr, "FAIL FP8 Paged KV Cache: rc=%d mme_cos=%.6f dec_cos=%.6f\n", rc, cm, cd);
		return false;
	}
	printf("[PASS] 5. FP8_143 Paged KV Cache (1 B/elem, 2x smaller): MME-FA2 cos=%.6f | Paged-Decode cos=%.6f (%.1f us)\n",
	       cm, cd, us);
	return true;
}

int main()
{
	printf("=== gaudi-open v%s Hardware Self-Test (v0.5 Suite) ===\n", go_version_string());
	if (strcmp(go_version_string(), "0.5.0") != 0 || go_abi_version() != 0x000500u) {
		fprintf(stderr, "Version/ABI mismatch: %s / 0x%x\n", go_version_string(), go_abi_version());
		return 1;
	}
	go_device_t *dev = go_open(0, nullptr);
	if (!dev) { fprintf(stderr, "go_open failed: %s\n", go_last_error()); return 1; }
	go_graph_t *g = go_graph_create(dev, 0);

	bool ok = true;
	ok &= test_sram_fa2_backward(dev, g);
	ok &= test_grouped_mme_fp8_blk_prefill(dev, g);
	ok &= test_gated_deltanet_and_conv1d(dev, g);
	ok &= test_dual_stream_overlap(dev, g);
	ok &= test_fp8_paged_kv_cache(dev, g);

	char bad[256] = "";
	int n_bad = go_audit_zero_synapse(bad, sizeof(bad));
	if (n_bad != 0) {
		fprintf(stderr, "FAIL zero-SynapseAI audit: %s\n", bad);
		ok = false;
	} else {
		printf("[PASS] 6. Zero-SynapseAI audit: 0 closed Intel libraries loaded\n");
	}

	go_graph_destroy(g);
	go_close(dev);
	return ok ? 0 : 1;
}
