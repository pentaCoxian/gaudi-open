/* SPDX-License-Identifier: MIT
 * go_test_kernels.cpp — Silicon numerical parity tests for v0.1 K-quant, FlashAttention,
 *                       Paged KV scatter, and dynamic FP8_143 kernels.
 */
#include "gaudi_open.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond, ...)                                                       \
	do {                                                                   \
		if (!(cond)) {                                                 \
			fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
			fprintf(stderr, __VA_ARGS__);                          \
			fprintf(stderr, "\n");                                 \
			return 1;                                              \
		}                                                              \
	} while (0)

static inline uint32_t f32_bits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }

static inline uint16_t f32_to_fp16(float f)
{
	uint32_t x; memcpy(&x, &f, 4);
	uint32_t sign = (x >> 16) & 0x8000u;
	int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = x & 0x7FFFFFu;
	if (exp <= 0) return (uint16_t)sign;
	if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
	return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float fp16_to_f32(uint16_t h)
{
	uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1Fu;
	uint32_t mant = h & 0x3FFu;
	if (exp == 0) return 0.0f;
	uint32_t u = sign | ((exp + 112u) << 23) | (mant << 13);
	float f; memcpy(&f, &u, 4); return f;
}

static inline float bf16_to_f32(uint16_t b)
{
	uint32_t u = (uint32_t)b << 16;
	float f; memcpy(&f, &u, 4); return f;
}

static inline uint16_t f32_to_bf16(float f)
{
	uint32_t u; memcpy(&u, &f, 4);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static inline void q4k_ref_dequant_block(const uint8_t *blk, float *out)
{
	uint16_t hd, hdm;
	memcpy(&hd, blk, 2); memcpy(&hdm, blk + 2, 2);
	float d = fp16_to_f32(hd), dmin = fp16_to_f32(hdm);
	const uint8_t *sc = blk + 4;
	const uint8_t *qs = blk + 16;
	auto get_sm = [&](int j, uint8_t &s, uint8_t &m) {
		if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
		else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
	};
	for (int c = 0; c < 4; c++) {
		uint8_t s0, m0, s1, m1;
		get_sm(2 * c, s0, m0); get_sm(2 * c + 1, s1, m1);
		for (int i = 0; i < 32; i++) {
			uint8_t q = qs[c * 32 + i];
			out[c * 64 + i]      = d * s0 * (q & 0xF) - dmin * m0;
			out[c * 64 + 32 + i] = d * s1 * (q >> 4)  - dmin * m1;
		}
	}
}

static inline void q6k_ref_dequant_block(const uint8_t *blk, float *out)
{
	const uint8_t *ql = blk;
	const uint8_t *qh = blk + 128;
	const int8_t  *sc = (const int8_t *)(blk + 192);
	uint16_t hd; memcpy(&hd, blk + 208, 2);
	float d = fp16_to_f32(hd);
	for (int h = 0; h < 2; h++) {
		const uint8_t *ql_h = ql + h * 64;
		const uint8_t *qh_h = qh + h * 32;
		const int8_t  *sc_h = sc + h * 8;
		for (int l = 0; l < 32; l++) {
			int is = l / 16;
			int q1 = (int)((ql_h[l]      & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) - 32;
			int q2 = (int)((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) - 32;
			int q3 = (int)((ql_h[l]      >> 4)  | (((qh_h[l] >> 4) & 3) << 4)) - 32;
			int q4 = (int)((ql_h[l + 32] >> 4)  | (((qh_h[l] >> 6) & 3) << 4)) - 32;
			out[h * 128 + l +  0] = d * sc_h[is + 0] * q1;
			out[h * 128 + l + 32] = d * sc_h[is + 2] * q2;
			out[h * 128 + l + 64] = d * sc_h[is + 4] * q3;
			out[h * 128 + l + 96] = d * sc_h[is + 6] * q4;
		}
	}
}

int main(void)
{
	go_device_t *dev = go_open(0, NULL);
	CHECK(dev != nullptr, "go_open failed");
	go_graph_t *g = go_graph_create(dev, 0);
	CHECK(g != nullptr, "go_graph_create failed");

	/* 1. Q4_K dequant + GEMV */
	{
		const int K = 512, N = 64, M = 2;
		const int nsb = K / 256;
		const int row_bytes = nsb * 144;
		std::vector<uint8_t> w_q4k(N * row_bytes);
		std::vector<float> w_ref(N * K), x(M * K);
		for (int n = 0; n < N; n++) {
			for (int b = 0; b < nsb; b++) {
				uint8_t *blk = &w_q4k[n * row_bytes + b * 144];
				uint16_t hd = f32_to_fp16(0.05f + 0.01f * ((n + b) % 5));
				uint16_t hdm = f32_to_fp16(0.02f + 0.005f * (n % 3));
				memcpy(blk, &hd, 2); memcpy(blk + 2, &hdm, 2);
				for (int i = 0; i < 12; i++) blk[4 + i] = (uint8_t)((n * 17 + b * 31 + i * 29) & 0xFF);
				for (int i = 0; i < 128; i++) blk[16 + i] = (uint8_t)((n * 13 + b * 7 + i * 5) & 0xFF);
				q4k_ref_dequant_block(blk, &w_ref[n * K + b * 256]);
			}
		}
		for (size_t i = 0; i < x.size(); i++) x[i] = ((int)(i % 9) - 4) * 0.125f;

		uint64_t dw = go_malloc(dev, w_q4k.size(), 256);
		uint64_t dbf = go_malloc(dev, N * K * 2, 256);
		uint64_t dx = go_malloc(dev, x.size() * 4, 256);
		uint64_t dy = go_malloc(dev, M * N * 4, 256);
		go_memcpy_h2d(dev, dw, w_q4k.data(), w_q4k.size());
		go_memcpy_h2d(dev, dx, x.data(), x.size() * 4);

		struct go_tpc_op dq = {};
		dq.tensors[0] = { dw,  GO_DT_UINT8, { (uint32_t)row_bytes, (uint32_t)N, 1, 1, 1 }, { 0 } };
		dq.tensors[1] = { dbf, GO_DT_BF16,  { (uint32_t)K, (uint32_t)N, 1, 1, 1 }, { 0 } };
		dq.n_tensors = 2; dq.srf[0] = K; dq.grid[0] = N; dq.grid[1] = 1;

		struct go_tpc_op gv = {};
		gv.tensors[0] = { dw, GO_DT_UINT8, { (uint32_t)row_bytes, (uint32_t)N, 1, 1, 1 }, { 0 } };
		gv.tensors[1] = { dx, GO_DT_FP32,  { (uint32_t)K, (uint32_t)M, 1, 1, 1 }, { 0 } };
		gv.tensors[2] = { dy, GO_DT_FP32,  { (uint32_t)N, (uint32_t)M, 1, 1, 1 }, { 0 } };
		gv.n_tensors = 3;
		gv.srf[0] = K; gv.srf[1] = N; gv.srf[2] = M;
		gv.srf[3] = 1; gv.srf[4] = 1; gv.srf[5] = 1; gv.srf[6] = 1;
		gv.grid[0] = ((N + 63) >> 6) * M; gv.grid[1] = 1;

		go_graph_reset(g);
		go_sig_t s = go_emit_tpc(g, go_load_kernel(dev, "go_dequant_q4_k"), &dq, nullptr, 0);
		s = go_emit_tpc(g, go_load_kernel(dev, "go_gemv_q4_k"), &gv, &s, 1);
		CHECK(go_graph_run_once(dev, g, &s, 1, 30, nullptr) == 0, "Q4_K run failed");

		std::vector<uint16_t> hbf(N * K);
		std::vector<float> hy(M * N);
		go_memcpy_d2h(dev, hbf.data(), dbf, hbf.size() * 2);
		go_memcpy_d2h(dev, hy.data(), dy, hy.size() * 4);
		float max_dq = 0.0f, max_gv = 0.0f;
		for (size_t i = 0; i < w_ref.size(); i++) {
			float e = fabsf(bf16_to_f32(hbf[i]) - bf16_to_f32(f32_to_bf16(w_ref[i])));
			if (e > max_dq) max_dq = e;
		}
		for (int m = 0; m < M; m++) {
			for (int n = 0; n < N; n++) {
				float ref = 0.0f;
				for (int k = 0; k < K; k++) ref += w_ref[n * K + k] * x[m * K + k];
				float e = fabsf(hy[m * N + n] - ref);
				if (e > max_gv) max_gv = e;
			}
		}
		CHECK(max_dq < 0.05f && max_gv < 1e-2f, "Q4_K mismatch: max_dq=%f max_gv=%f", max_dq, max_gv);
		go_free(dev, dw); go_free(dev, dbf); go_free(dev, dx); go_free(dev, dy);
		printf("[PASS] 1. Q4_K dequant + GEMV (max_dq=%.5f, max_gv=%.5f)\n", max_dq, max_gv);
	}

	/* 2. Q6_K dequant + GEMV */
	{
		const int K = 512, N = 64, M = 2;
		const int nsb = K / 256;
		const int row_bytes = nsb * 210;
		std::vector<uint8_t> w_q6k(N * row_bytes);
		std::vector<float> w_ref(N * K), x(M * K);
		for (int n = 0; n < N; n++) {
			for (int b = 0; b < nsb; b++) {
				uint8_t *blk = &w_q6k[n * row_bytes + b * 210];
				for (int i = 0; i < 208; i++) blk[i] = (uint8_t)((n * 19 + b * 11 + i * 7) & 0xFF);
				uint16_t hd = f32_to_fp16(0.01f + 0.002f * (n % 5));
				memcpy(blk + 208, &hd, 2);
				q6k_ref_dequant_block(blk, &w_ref[n * K + b * 256]);
			}
		}
		for (size_t i = 0; i < x.size(); i++) x[i] = ((int)(i % 7) - 3) * 0.25f;

		uint64_t dw = go_malloc(dev, w_q6k.size(), 256);
		uint64_t dbf = go_malloc(dev, N * K * 2, 256);
		uint64_t dx = go_malloc(dev, x.size() * 4, 256);
		uint64_t dy = go_malloc(dev, M * N * 4, 256);
		go_memcpy_h2d(dev, dw, w_q6k.data(), w_q6k.size());
		go_memcpy_h2d(dev, dx, x.data(), x.size() * 4);

		struct go_tpc_op dq = {};
		dq.tensors[0] = { dw,  GO_DT_UINT8, { (uint32_t)row_bytes, (uint32_t)N, 1, 1, 1 }, { 0 } };
		dq.tensors[1] = { dbf, GO_DT_BF16,  { (uint32_t)K, (uint32_t)N, 1, 1, 1 }, { 0 } };
		dq.n_tensors = 2; dq.srf[0] = K; dq.grid[0] = N; dq.grid[1] = 1;

		struct go_tpc_op gv = {};
		gv.tensors[0] = { dw, GO_DT_UINT8, { (uint32_t)row_bytes, (uint32_t)N, 1, 1, 1 }, { 0 } };
		gv.tensors[1] = { dx, GO_DT_FP32,  { (uint32_t)K, (uint32_t)M, 1, 1, 1 }, { 0 } };
		gv.tensors[2] = { dy, GO_DT_FP32,  { (uint32_t)N, (uint32_t)M, 1, 1, 1 }, { 0 } };
		gv.n_tensors = 3;
		gv.srf[0] = K; gv.srf[1] = N; gv.srf[2] = M;
		gv.srf[3] = 1; gv.srf[4] = 1; gv.srf[5] = 1; gv.srf[6] = 1;
		gv.grid[0] = ((N + 63) >> 6) * M; gv.grid[1] = 1;

		go_graph_reset(g);
		go_sig_t s = go_emit_tpc(g, go_load_kernel(dev, "go_dequant_q6_k"), &dq, nullptr, 0);
		s = go_emit_tpc(g, go_load_kernel(dev, "go_gemv_q6_k"), &gv, &s, 1);
		CHECK(go_graph_run_once(dev, g, &s, 1, 30, nullptr) == 0, "Q6_K run failed");

		std::vector<uint16_t> hbf(N * K);
		std::vector<float> hy(M * N);
		go_memcpy_d2h(dev, hbf.data(), dbf, hbf.size() * 2);
		go_memcpy_d2h(dev, hy.data(), dy, hy.size() * 4);
		float max_dq = 0.0f, max_gv = 0.0f;
		for (size_t i = 0; i < w_ref.size(); i++) {
			float e = fabsf(bf16_to_f32(hbf[i]) - bf16_to_f32(f32_to_bf16(w_ref[i])));
			if (e > max_dq) max_dq = e;
		}
		for (int m = 0; m < M; m++) {
			for (int n = 0; n < N; n++) {
				float ref = 0.0f;
				for (int k = 0; k < K; k++) ref += w_ref[n * K + k] * x[m * K + k];
				float e = fabsf(hy[m * N + n] - ref);
				if (e > max_gv) max_gv = e;
			}
		}
		CHECK(max_dq < 0.05f && max_gv < 1e-2f, "Q6_K mismatch: max_dq=%f max_gv=%f", max_dq, max_gv);
		go_free(dev, dw); go_free(dev, dbf); go_free(dev, dx); go_free(dev, dy);
		printf("[PASS] 2. Q6_K dequant + GEMV (max_dq=%.5f, max_gv=%.5f)\n", max_dq, max_gv);
	}

	/* 3. Paged KV Scatter + Mode-1 Paged Causal FlashAttention (2 requests, non-contiguous blocks!) */
	{
		const int D = 128, n_q = 8, n_kv = 2, bs = 16, bshift = 4, num_blks = 8;
		const int T = 40; /* req 0: 25 tokens (blks 5, 2), req 1: 15 tokens (blk 7) */
		std::vector<float> hq(T * n_q * D), hk(T * n_kv * D), hv(T * n_kv * D);
		for (size_t i = 0; i < hq.size(); i++) hq[i] = sinf((float)i * 0.13f) * 0.5f;
		for (size_t i = 0; i < hk.size(); i++) hk[i] = cosf((float)i * 0.17f) * 0.5f;
		for (size_t i = 0; i < hv.size(); i++) hv[i] = sinf((float)i * 0.07f + 1.0f) * 0.5f;

		int32_t bt[2 * 4] = { 5, 2, 0, 0,  7, 0, 0, 0 }; /* [max_blocks=4, B=2] */
		std::vector<int32_t> slot_map(T), meta(2 * T);   /* meta[0..T-1]=q_pos, meta[T..2T-1]=req_slot */
		for (int t = 0; t < 25; t++) {
			int blk = (t < 16) ? 5 : 2;
			slot_map[t] = blk * bs + (t & 15);
			meta[t] = t;
			meta[T + t] = 0;
		}
		for (int t = 0; t < 15; t++) {
			slot_map[25 + t] = 7 * bs + t;
			meta[25 + t] = t;
			meta[T + 25 + t] = 1;
		}

		uint64_t dq = go_malloc(dev, hq.size() * 4, 256);
		uint64_t dk = go_malloc(dev, hk.size() * 4, 256);
		uint64_t dv = go_malloc(dev, hv.size() * 4, 256);
		uint64_t dkp = go_malloc(dev, (size_t)num_blks * n_kv * bs * D * 2, 256);
		uint64_t dvp = go_malloc(dev, (size_t)num_blks * n_kv * bs * D * 2, 256);
		uint64_t dsm = go_malloc(dev, T * 4, 256);
		uint64_t dmt = go_malloc(dev, 2 * T * 4, 256);
		uint64_t dbt = go_malloc(dev, sizeof(bt), 256);
		uint64_t dout = go_malloc(dev, hq.size() * 4, 256);

		go_memcpy_h2d(dev, dq, hq.data(), hq.size() * 4);
		go_memcpy_h2d(dev, dk, hk.data(), hk.size() * 4);
		go_memcpy_h2d(dev, dv, hv.data(), hv.size() * 4);
		go_memcpy_h2d(dev, dsm, slot_map.data(), T * 4);
		go_memcpy_h2d(dev, dmt, meta.data(), 2 * T * 4);
		go_memcpy_h2d(dev, dbt, bt, sizeof(bt));

		struct go_tpc_op sc = {};
		sc.tensors[0] = { dk,  GO_DT_FP32,  { (uint32_t)D, (uint32_t)n_kv, (uint32_t)T, 1, 1 }, { 0 } };
		sc.tensors[1] = { dv,  GO_DT_FP32,  { (uint32_t)D, (uint32_t)n_kv, (uint32_t)T, 1, 1 }, { 0 } };
		sc.tensors[2] = { dsm, GO_DT_INT32, { (uint32_t)T, 1, 1, 1, 1 }, { 0 } };
		sc.tensors[3] = { dkp, GO_DT_BF16,  { (uint32_t)D, (uint32_t)bs, (uint32_t)n_kv, (uint32_t)num_blks, 1 }, { 0 } };
		sc.tensors[4] = { dvp, GO_DT_BF16,  { (uint32_t)D, (uint32_t)bs, (uint32_t)n_kv, (uint32_t)num_blks, 1 }, { 0 } };
		sc.n_tensors = 5;
		sc.srf[0] = D; sc.srf[1] = n_kv; sc.srf[2] = T; sc.srf[3] = bs; sc.srf[4] = bshift;
		sc.grid[0] = n_kv * T; sc.grid[1] = 1;

		struct go_tpc_op fa = {};
		fa.tensors[0] = { dq,   GO_DT_FP32,  { (uint32_t)D, (uint32_t)n_q, (uint32_t)T, 1, 1 }, { 0 } };
		fa.tensors[1] = { dkp,  GO_DT_BF16,  { (uint32_t)D, (uint32_t)bs, (uint32_t)n_kv, (uint32_t)num_blks, 1 }, { 0 } };
		fa.tensors[2] = { dvp,  GO_DT_BF16,  { (uint32_t)D, (uint32_t)bs, (uint32_t)n_kv, (uint32_t)num_blks, 1 }, { 0 } };
		fa.tensors[3] = { dmt,  GO_DT_INT32, { (uint32_t)T, 2, 1, 1, 1 }, { 0 } };
		fa.tensors[4] = { dbt,  GO_DT_INT32, { 4, 2, 1, 1, 1 }, { 0 } };
		fa.tensors[5] = { dout, GO_DT_FP32,  { (uint32_t)D, (uint32_t)n_q, (uint32_t)T, 1, 1 }, { 0 } };
		fa.n_tensors = 6;
		fa.srf[0] = D; fa.srf[1] = T; fa.srf[2] = bs; fa.srf[3] = n_q; fa.srf[4] = n_kv; fa.srf[5] = bshift;
		fa.srf[6] = 1; /* paged causal */
		fa.srf[7] = 1; /* BF16 */
		fa.srf[11] = f32_bits(1.0f / sqrtf((float)D));
		fa.grid[0] = n_q * T; fa.grid[1] = 1;

		go_graph_reset(g);
		go_sig_t s = go_emit_tpc(g, go_load_kernel(dev, "go_paged_kv_scatter"), &sc, nullptr, 0);
		s = go_emit_tpc(g, go_load_kernel(dev, "go_flash_attn_f32"), &fa, &s, 1);
		CHECK(go_graph_run_once(dev, g, &s, 1, 30, nullptr) == 0, "Paged FlashAttn run failed");

		std::vector<float> hout(hq.size());
		go_memcpy_d2h(dev, hout.data(), dout, hout.size() * 4);

		/* CPU reference for both requests */
		float max_err = 0.0f;
		float scale = 1.0f / sqrtf((float)D);
		for (int t = 0; t < T; t++) {
			int rbase = (t < 25) ? 0 : 25;
			int qpos = t - rbase;
			for (int qh = 0; qh < n_q; qh++) {
				int kvh = qh / (n_q / n_kv);
				std::vector<float> scv(qpos + 1);
				float mx = -1e30f;
				for (int j = 0; j <= qpos; j++) {
					float dot = 0.0f;
					for (int d = 0; d < D; d++)
						dot += hq[(t * n_q + qh) * D + d] * hk[((rbase + j) * n_kv + kvh) * D + d];
					scv[j] = dot * scale;
					if (scv[j] > mx) mx = scv[j];
				}
				float lsum = 0.0f;
				for (int j = 0; j <= qpos; j++) { scv[j] = expf(scv[j] - mx); lsum += scv[j]; }
				for (int d = 0; d < D; d++) {
					float ref = 0.0f;
					for (int j = 0; j <= qpos; j++)
						ref += (scv[j] / lsum) * hv[((rbase + j) * n_kv + kvh) * D + d];
					float e = fabsf(hout[(t * n_q + qh) * D + d] - ref);
					if (e > max_err) max_err = e;
				}
			}
		}
		CHECK(max_err < 3e-3f, "Paged FlashAttn max_err=%f", max_err);
		go_free(dev, dq); go_free(dev, dk); go_free(dev, dv);
		go_free(dev, dkp); go_free(dev, dvp); go_free(dev, dsm);
		go_free(dev, dmt); go_free(dev, dbt); go_free(dev, dout);
		printf("[PASS] 3. Paged KV Scatter + Mode-1 Paged Causal FlashAttention (max_err=%.5f)\n", max_err);
	}

	/* 4. Dynamic FP32 -> FP8_143 Quantization + 4-DCORE FP8_143 MME GEMM */
	{
		const int M = 8, N = 64, K = 256;
		std::vector<float> ha(M * K), hb(N * K);
		for (size_t i = 0; i < ha.size(); i++) ha[i] = sinf((float)i * 0.11f) * 3.0f;
		for (size_t i = 0; i < hb.size(); i++) hb[i] = cosf((float)i * 0.19f) * 2.0f;

		uint64_t da_f32 = go_malloc(dev, ha.size() * 4, 256);
		uint64_t db_f32 = go_malloc(dev, hb.size() * 4, 256);
		uint64_t da_fp8 = go_malloc(dev, ha.size(), 256);
		uint64_t db_fp8 = go_malloc(dev, hb.size(), 256);
		uint64_t dsa    = go_malloc(dev, M * 4, 256);
		uint64_t dsb    = go_malloc(dev, N * 4, 256);
		uint64_t dc     = go_malloc(dev, M * N * 4, 256);
		go_memcpy_h2d(dev, da_f32, ha.data(), ha.size() * 4);
		go_memcpy_h2d(dev, db_f32, hb.data(), hb.size() * 4);

		struct go_tpc_op qa = {}, qb = {};
		qa.tensors[0] = { da_f32, GO_DT_FP32,  { (uint32_t)K, (uint32_t)M, 1, 1, 1 }, { 0 } };
		qa.tensors[1] = { da_fp8, GO_DT_UINT8, { (uint32_t)K, (uint32_t)M, 1, 1, 1 }, { 0 } };
		qa.tensors[2] = { dsa,    GO_DT_FP32,  { 1, (uint32_t)M, 1, 1, 1 }, { 0 } };
		qa.n_tensors = 3; qa.srf[0] = K; qa.grid[0] = M; qa.grid[1] = 1;

		qb.tensors[0] = { db_f32, GO_DT_FP32,  { (uint32_t)K, (uint32_t)N, 1, 1, 1 }, { 0 } };
		qb.tensors[1] = { db_fp8, GO_DT_UINT8, { (uint32_t)K, (uint32_t)N, 1, 1, 1 }, { 0 } };
		qb.tensors[2] = { dsb,    GO_DT_FP32,  { 1, (uint32_t)N, 1, 1, 1 }, { 0 } };
		qb.n_tensors = 3; qb.srf[0] = K; qb.grid[0] = N; qb.grid[1] = 1;

		struct go_gemm_cfg mc = {};
		mc.M = M; mc.N = N; mc.K = K; mc.batch = 1;
		mc.dt_in = GO_DT_FP8_143; mc.dt_out = GO_DT_FP32;
		mc.trans_a = false; mc.trans_b = true;
		mc.base_a = da_fp8; mc.base_b = db_fp8; mc.base_c = dc; mc.split_k = 1;

		uint64_t k_fp8 = go_load_kernel(dev, "go_cast_f32_fp8_143");
		go_graph_reset(g);
		go_sig_t s = go_emit_tpc(g, k_fp8, &qa, nullptr, 0);
		s = go_emit_tpc(g, k_fp8, &qb, &s, 1);
		s = go_emit_mme(g, &mc, &s, 1);
		CHECK(go_graph_run_once(dev, g, &s, 1, 30, nullptr) == 0, "FP8 dynamic quant + MME failed");

		std::vector<float> hc(M * N), hsa(M), hsb(N);
		go_memcpy_d2h(dev, hc.data(), dc, hc.size() * 4);
		go_memcpy_d2h(dev, hsa.data(), dsa, hsa.size() * 4);
		go_memcpy_d2h(dev, hsb.data(), dsb, hsb.size() * 4);

		double dot = 0.0, na = 0.0, nb = 0.0;
		for (int m = 0; m < M; m++) {
			for (int n = 0; n < N; n++) {
				float got = hc[m * N + n] * hsa[m] * hsb[n];
				float ref = 0.0f;
				for (int k = 0; k < K; k++) ref += ha[m * K + k] * hb[n * K + k];
				dot += (double)got * ref; na += (double)got * got; nb += (double)ref * ref;
			}
		}
		double cos = dot / sqrt(na * nb);
		CHECK(cos > 0.998, "Dynamic FP8_143 MME cos=%.6f < 0.998", cos);
		go_free(dev, da_f32); go_free(dev, db_f32); go_free(dev, da_fp8); go_free(dev, db_fp8);
		go_free(dev, dsa); go_free(dev, dsb); go_free(dev, dc);
		printf("[PASS] 4. Dynamic FP32->FP8_143 Quant + 4-DCORE FP8 MME GEMM (cos=%.6f)\n", cos);
	}

	go_graph_destroy(g);
	go_close(dev);
	printf("=== ALL 4 NEW KERNEL PARITY TESTS PASSED! ===\n");
	return 0;
}
