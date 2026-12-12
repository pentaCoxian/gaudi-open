/* SPDX-License-Identifier: MIT
 * go_test_v06.cpp — Hardware self-test for gaudi-open v0.6.0 features on Intel Gaudi2 (HL-225):
 *   1. Native 4-DCORE Hardware FP8_143 MME GEMM (go_emit_gemm_fp8_mme)
 *   2. NVFP4 (E2M1 + per-16 E4M3 micro-scales) SRAM-Tiled MME GEMM (go_emit_gemm_nvfp4_mme)
 *   3. 3D Multimodal RoPE (go_emit_mrope_3d: Qwen4-VL interleaved + Qwen2.5-VL contiguous)
 *   4. Vision-Encoder ViT Block (go_emit_vit_block) + SpatialMerge2x2 (Qwen4-VL dimensions)
 *   5. Hybrid Qwen4 Layer Helpers (go_hybrid_ops: hc_mix_mean, hc_inject, gdn_l2_norm, gdn_norm_silu_gate, attn_sigmoid_gate)
 *   6. Version / ABI check (0.6.0 / 0x000600) + 50 Embedded Kernels + Zero-SynapseAI audit
 */
#include "gaudi_open.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
static uint32_t f32_bits(float x) {
	uint32_t u;
	memcpy(&u, &x, 4);
	return u;
}

static uint8_t f32_to_fp8_143(float x) {
	if (x > 240.0f) x = 240.0f;
	if (x < -240.0f) x = -240.0f;
	uint8_t sgn = (x < 0.0f) ? 0x80u : 0u;
	float ax = fabsf(x);
	if (ax < 0.015625f) {
		int m = (int)lrintf(ax * 512.0f);
		if (m > 7) m = 7;
		return (uint8_t)(sgn | (uint8_t)m);
	}
	int e = 0;
	float f = frexpf(ax, &e); /* ax = f * 2^e, f in [0.5, 1) */
	int eb = (e - 1) + 7;
	int m = (int)lrintf((f * 2.0f - 1.0f) * 8.0f);
	if (m == 8) { m = 0; eb++; }
	if (eb > 14) { eb = 14; m = 7; }
	if (eb < 1)  { eb = 1;  m = 0; }
	return (uint8_t)(sgn | ((uint8_t)eb << 3) | (uint8_t)m);
}
static float fp8_143_to_f32(uint8_t b) {
	float sgn = (b & 0x80u) ? -1.0f : 1.0f;
	int e = (b >> 3) & 0xF;
	int m = b & 0x7;
	if (e == 0) return sgn * (float)m / 512.0f;
	return sgn * (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
}
static float fp4_e2m1_to_f32(uint8_t nib) {
	static const float lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
	float v = lut[nib & 7u];
	return (nib & 8u) ? -v : v;
}

static uint32_t g_rng = 0x13579BDFu;
static float rng_f(float scale = 1.0f) {
	g_rng ^= g_rng << 13;
	g_rng ^= g_rng >> 17;
	g_rng ^= g_rng << 5;
	return (((float)(g_rng & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, float *max_err_out = nullptr) {
	double dot = 0.0, na = 0.0, nb = 0.0;
	float me = 0.0f;
	for (size_t i = 0; i < a.size(); ++i) {
		dot += (double)a[i] * (double)b[i];
		na  += (double)a[i] * (double)a[i];
		nb  += (double)b[i] * (double)b[i];
		float e = fabsf(a[i] - b[i]);
		if (e > me) me = e;
	}
	if (max_err_out) *max_err_out = me;
	return (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
}

/* 1. Native 4-DCORE Hardware FP8_143 MME GEMM */
static int test_gemm_fp8_mme(go_device_t *dev, go_graph_t *g) {
	printf("[1/6] Native 4-DCORE Hardware FP8_143 MME GEMM (go_emit_gemm_fp8_mme)... ");
	const uint32_t M = 128, N = 512, K = 1024;
	std::vector<uint16_t> x_bf16(M * K);
	std::vector<float> x_f32(M * K), w_f32(N * K), w_sc(N);
	std::vector<uint8_t> w_fp8(N * K);

	for (uint32_t i = 0; i < M * K; ++i) {
		float v = rng_f(1.5f);
		x_bf16[i] = f32_to_bf16(v);
		x_f32[i]  = bf16_to_f32(x_bf16[i]);
	}
	for (uint32_t n = 0; n < N; ++n) {
		float amax = 0.0f;
		for (uint32_t k = 0; k < K; ++k) {
			float v = rng_f(0.8f);
			w_f32[n * K + k] = v;
			if (fabsf(v) > amax) amax = fabsf(v);
		}
		w_sc[n] = (amax > 1e-6f) ? (amax / 240.0f) : 1e-6f;
		for (uint32_t k = 0; k < K; ++k) {
			w_fp8[n * K + k] = f32_to_fp8_143(w_f32[n * K + k] / w_sc[n]);
			w_f32[n * K + k] = fp8_143_to_f32(w_fp8[n * K + k]) * w_sc[n];
		}
	}

	std::vector<float> ref(M * N, 0.0f);
	for (uint32_t m = 0; m < M; ++m)
		for (uint32_t n = 0; n < N; ++n) {
			double acc = 0.0;
			for (uint32_t k = 0; k < K; ++k) acc += (double)x_f32[m * K + k] * (double)w_f32[n * K + k];
			ref[m * N + n] = (float)acc;
		}

	uint64_t dx  = go_malloc(dev, M * K * 2, 256);
	uint64_t dw  = go_malloc(dev, N * K,     256);
	uint64_t dws = go_malloc(dev, N * 4,     256);
	uint64_t dout = go_malloc(dev, M * N * 2, 256);
	go_memcpy_h2d(dev, dx,  x_bf16.data(), M * K * 2);
	go_memcpy_h2d(dev, dw,  w_fp8.data(),  N * K);
	go_memcpy_h2d(dev, dws, w_sc.data(),   N * 4);

	go_scratch_reset(dev);
	go_graph_reset(g);
	struct go_gemm_fp8_cfg cfg = {};
	cfg.M = M; cfg.N = N; cfg.K = K;
	cfg.dt_x = GO_DT_BF16; cfg.dt_out = GO_DT_BF16;
	cfg.w_per_channel = 1;
	cfg.x_va = dx; cfg.w_fp8_va = dw; cfg.w_scale_va = dws; cfg.out_va = dout;
	go_sig_t s = go_emit_gemm_fp8_mme(dev, g, &cfg, nullptr, 0);
	double hw_us = 0.0;
	int rc = go_graph_run_once(dev, g, &s, 1, 10, &hw_us);
	if (rc != 0) { printf("FAIL (rc=%d: %s)\n", rc, go_last_error()); return 1; }

	std::vector<uint16_t> out_bf16(M * N);
	go_memcpy_d2h(dev, out_bf16.data(), dout, M * N * 2);
	std::vector<float> got(M * N);
	for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(out_bf16[i]);

	float me = 0.0f;
	double cos = cosine_sim(got, ref, &me);
	go_free(dev, dx); go_free(dev, dw); go_free(dev, dws); go_free(dev, dout);
	if (cos < 0.997) { printf("FAIL (cos=%.6f max_err=%.4f)\n", cos, me); return 1; }
	printf("PASS (cos=%.6f, hw=%.1f us)\n", cos, hw_us);
	return 0;
}

/* 2. NVFP4 (E2M1 + per-16 E4M3 micro-scales) SRAM-Tiled MME GEMM */
static int test_gemm_nvfp4_mme(go_device_t *dev, go_graph_t *g) {
	printf("[2/6] NVFP4 (E2M1 + E4M3 micro-scale) SRAM-Tiled MME GEMM... ");
	const uint32_t M = 128, N = 512, K = 1024;
	const float gscale = 0.375f;
	std::vector<uint16_t> x_bf16(M * K);
	std::vector<float> x_f32(M * K), w_f32(N * K);
	std::vector<uint8_t> w_fp4(N * (K / 2)), w_sc(N * (K / 16));

	for (uint32_t i = 0; i < M * K; ++i) {
		float v = rng_f(1.0f);
		x_bf16[i] = f32_to_bf16(v);
		x_f32[i]  = bf16_to_f32(x_bf16[i]);
	}
	for (uint32_t n = 0; n < N; ++n) {
		for (uint32_t g16 = 0; g16 < K / 16; ++g16) {
			uint8_t sb = f32_to_fp8_143(0.25f + fabsf(rng_f(1.5f)));
			w_sc[n * (K / 16) + g16] = sb;
			float sc = fp8_143_to_f32(sb) * gscale;
			for (uint32_t j = 0; j < 16; j += 2) {
				uint32_t k0 = g16 * 16 + j;
				uint8_t lo = (uint8_t)((n * 7 + k0 * 3 + 1) & 15u);
				uint8_t hi = (uint8_t)((n * 11 + k0 * 5 + 2) & 15u);
				w_fp4[n * (K / 2) + (k0 / 2)] = (uint8_t)(lo | (hi << 4));
				w_f32[n * K + k0]     = bf16_to_f32(f32_to_bf16(fp4_e2m1_to_f32(lo) * sc));
				w_f32[n * K + k0 + 1] = bf16_to_f32(f32_to_bf16(fp4_e2m1_to_f32(hi) * sc));
			}
		}
	}

	std::vector<float> ref(M * N, 0.0f);
	for (uint32_t m = 0; m < M; ++m)
		for (uint32_t n = 0; n < N; ++n) {
			double acc = 0.0;
			for (uint32_t k = 0; k < K; ++k) acc += (double)x_f32[m * K + k] * (double)w_f32[n * K + k];
			ref[m * N + n] = (float)acc;
		}

	uint64_t dx   = go_malloc(dev, M * K * 2,    256);
	uint64_t dw   = go_malloc(dev, N * (K / 2),  256);
	uint64_t dws  = go_malloc(dev, N * (K / 16), 256);
	uint64_t dout = go_malloc(dev, M * N * 4,    256);
	go_memcpy_h2d(dev, dx,  x_bf16.data(), M * K * 2);
	go_memcpy_h2d(dev, dw,  w_fp4.data(),  N * (K / 2));
	go_memcpy_h2d(dev, dws, w_sc.data(),   N * (K / 16));

	go_scratch_reset(dev);
	go_graph_reset(g);
	struct go_gemm_nvfp4_cfg cfg = {};
	cfg.M = M; cfg.N = N; cfg.K = K; cfg.dt_out = GO_DT_FP32;
	cfg.global_scale = gscale;
	cfg.x_bf16_va = dx; cfg.w_fp4_va = dw; cfg.w_scale_va = dws; cfg.out_va = dout;
	go_sig_t s = go_emit_gemm_nvfp4_mme(dev, g, &cfg, nullptr, 0);
	double hw_us = 0.0;
	int rc = go_graph_run_once(dev, g, &s, 1, 10, &hw_us);
	if (rc != 0) { printf("FAIL (rc=%d: %s)\n", rc, go_last_error()); return 1; }

	std::vector<float> got(M * N);
	go_memcpy_d2h(dev, got.data(), dout, M * N * 4);
	float me = 0.0f;
	double cos = cosine_sim(got, ref, &me);
	go_free(dev, dx); go_free(dev, dw); go_free(dev, dws); go_free(dev, dout);
	if (cos < 0.9999) { printf("FAIL (cos=%.6f max_err=%.4f)\n", cos, me); return 1; }
	printf("PASS (cos=%.6f, 4x smaller HBM, hw=%.1f us)\n", cos, hw_us);
	return 0;
}

/* 3. 3D Multimodal RoPE (Qwen4-VL interleaved + Qwen2.5-VL contiguous) */
static int test_mrope_3d(go_device_t *dev, go_graph_t *g) {
	printf("[3/6] 3D Multimodal RoPE (Qwen4-VL interleaved & Qwen2.5-VL contiguous)... ");
	const uint32_t S = 16, H = 8, D = 256, rot_dim = 64;
	const float theta = 1e7f;
	std::vector<float> x(S * H * D), ref_inter(S * H * D), ref_cont(S * H * D);
	std::vector<int32_t> pos3d(3 * S);
	for (auto &v : x) v = rng_f(1.0f);
	for (uint32_t s = 0; s < S; ++s) {
		pos3d[0 * S + s] = (int32_t)(s / 4);     /* T */
		pos3d[1 * S + s] = (int32_t)((s / 2) % 4); /* H */
		pos3d[2 * S + s] = (int32_t)(s % 2 + 3); /* W */
	}
	auto run_ref = [&](std::vector<float> &out, int interleaved, uint8_t s0, uint8_t s1, uint8_t s2) {
		out = x;
		uint32_t half = rot_dim / 2;
		for (uint32_t s = 0; s < S; ++s) {
			for (uint32_t h = 0; h < H; ++h) {
				for (uint32_t j = 0; j < half; ++j) {
					int axis = 0;
					if (interleaved) {
						if (j % 3 == 1 && j < 3u * s1) axis = 1;
						else if (j % 3 == 2 && j < 3u * s2) axis = 2;
						else axis = 0;
					} else {
						if (j < s0) axis = 0;
						else if (j < (uint32_t)s0 + s1) axis = 1;
						else axis = 2;
					}
					double pos = (double)pos3d[axis * S + s];
					double freq = pow((double)theta, -2.0 * (double)j / (double)rot_dim);
					double cs = cos(pos * freq), sn = sin(pos * freq);
					size_t i0 = ((size_t)s * H + h) * D + j;
					size_t i1 = i0 + half;
					out[i0] = (float)(x[i0] * cs - x[i1] * sn);
					out[i1] = (float)(x[i0] * sn + x[i1] * cs);
				}
			}
		}
	};
	run_ref(ref_inter, 1, 11, 11, 10);
	run_ref(ref_cont,  0, 11, 11, 10);

	uint64_t dx   = go_malloc(dev, S * H * D * 4, 256);
	uint64_t dy   = go_malloc(dev, S * H * D * 4, 256);
	uint64_t dpos = go_malloc(dev, 3 * S * 4,     256);
	go_memcpy_h2d(dev, dx, x.data(), S * H * D * 4);
	go_memcpy_h2d(dev, dpos, pos3d.data(), 3 * S * 4);

	struct go_mrope_3d_cfg cfg = {};
	cfg.seq_len = S; cfg.n_heads = H; cfg.head_dim = D; cfg.rot_dim = rot_dim;
	cfg.rope_theta = theta; cfg.section[0] = 11; cfg.section[1] = 11; cfg.section[2] = 10;
	cfg.dt = GO_DT_FP32; cfg.x_va = dx; cfg.pos3d_va = dpos; cfg.y_va = dy;

	/* Interleaved (Qwen4-VL) */
	cfg.interleaved = 1;
	go_graph_reset(g);
	go_sig_t s = go_emit_mrope_3d(dev, g, &cfg, nullptr, 0);
	double us1 = 0.0;
	if (go_graph_run_once(dev, g, &s, 1, 10, &us1) != 0) { printf("FAIL inter\n"); return 1; }
	std::vector<float> got1(S * H * D);
	go_memcpy_d2h(dev, got1.data(), dy, S * H * D * 4);
	float me1 = 0.0f;
	double cos1 = cosine_sim(got1, ref_inter, &me1);

	/* Contiguous (Qwen2.5-VL) */
	cfg.interleaved = 0;
	go_graph_reset(g);
	s = go_emit_mrope_3d(dev, g, &cfg, nullptr, 0);
	double us2 = 0.0;
	if (go_graph_run_once(dev, g, &s, 1, 10, &us2) != 0) { printf("FAIL cont\n"); return 1; }
	std::vector<float> got2(S * H * D);
	go_memcpy_d2h(dev, got2.data(), dy, S * H * D * 4);
	float me2 = 0.0f;
	double cos2 = cosine_sim(got2, ref_cont, &me2);

	go_free(dev, dx); go_free(dev, dy); go_free(dev, dpos);
	if (me1 > 1e-4f || me2 > 1e-4f || cos1 < 0.99999 || cos2 < 0.99999) {
		printf("FAIL (inter_err=%.2e cos=%.6f cont_err=%.2e cos=%.6f)\n", me1, cos1, me2, cos2);
		return 1;
	}
	printf("PASS (inter=%.2e cos=%.6f, cont=%.2e cos=%.6f, %.1f us)\n", me1, cos1, me2, cos2, us1);
	return 0;
}

/* 4. Vision-Encoder ViT Block (Qwen4-VL dims: C=1152, H=16, D=72, M=4304) + SpatialMerge2x2 */
static int test_vit_block_and_merge(go_device_t *dev, go_graph_t *g) {
	printf("[4/6] Vision-Encoder ViT Block (C=1152, H=16, D=72, M=4304) + SpatialMerge2x2... ");
	const uint32_t N = 32, C = 1152, H = 16, D = 72, M = 4304;
	const float eps = 1e-6f;
	auto make_bf16 = [&](size_t sz, float sc, std::vector<float> &f32_out, std::vector<uint16_t> &bf_out) {
		f32_out.resize(sz); bf_out.resize(sz);
		for (size_t i = 0; i < sz; ++i) {
			bf_out[i] = f32_to_bf16(rng_f(sc));
			f32_out[i] = bf16_to_f32(bf_out[i]);
		}
	};

	std::vector<float> x, n1w, n1b, qkvw, qkvb, prjw, prjb, n2w, n2b, fc1w, fc1b, fc2w, fc2b;
	std::vector<uint16_t> x_b, n1w_b, n1b_b, qkvw_b, qkvb_b, prjw_b, prjb_b, n2w_b, n2b_b, fc1w_b, fc1b_b, fc2w_b, fc2b_b;
	make_bf16(N * C,     0.5f,  x,    x_b);
	make_bf16(C,         1.0f,  n1w,  n1w_b);
	make_bf16(C,         0.1f,  n1b,  n1b_b);
	make_bf16(3 * C * C, 0.05f, qkvw, qkvw_b);
	make_bf16(3 * C,     0.05f, qkvb, qkvb_b);
	make_bf16(C * C,     0.05f, prjw, prjw_b);
	make_bf16(C,         0.05f, prjb, prjb_b);
	make_bf16(C,         1.0f,  n2w,  n2w_b);
	make_bf16(C,         0.1f,  n2b,  n2b_b);
	make_bf16(M * C,     0.05f, fc1w, fc1w_b);
	make_bf16(M,         0.05f, fc1b, fc1b_b);
	make_bf16(C * M,     0.05f, fc2w, fc2w_b);
	make_bf16(C,         0.05f, fc2b, fc2b_b);

	/* CPU FP32 reference */
	auto layernorm = [&](const std::vector<float> &in, const std::vector<float> &w, const std::vector<float> &b) {
		std::vector<float> out(N * C);
		for (uint32_t r = 0; r < N; ++r) {
			double mean = 0.0, ex2 = 0.0;
			for (uint32_t c = 0; c < C; ++c) { double v = in[r * C + c]; mean += v; ex2 += v * v; }
			mean /= C; ex2 /= C;
			double inv = 1.0 / sqrt(fmax(ex2 - mean * mean, 0.0) + eps);
			for (uint32_t c = 0; c < C; ++c)
				out[r * C + c] = (float)((in[r * C + c] - mean) * inv * w[c] + b[c]);
		}
		return out;
	};
	auto linear = [&](const std::vector<float> &in, uint32_t rows, uint32_t in_d, uint32_t out_d,
			  const std::vector<float> &w, const std::vector<float> &b) {
		std::vector<float> out(rows * out_d);
		for (uint32_t r = 0; r < rows; ++r)
			for (uint32_t o = 0; o < out_d; ++o) {
				double acc = b[o];
				for (uint32_t k = 0; k < in_d; ++k) acc += (double)in[r * in_d + k] * (double)w[o * in_d + k];
				out[r * out_d + o] = (float)acc;
			}
		return out;
	};

	auto ln1 = layernorm(x, n1w, n1b);
	auto qkv = linear(ln1, N, C, 3 * C, qkvw, qkvb);
	std::vector<float> attn_o(N * C, 0.0f);
	float sc = 1.0f / sqrtf((float)D);
	for (uint32_t h = 0; h < H; ++h) {
		for (uint32_t qi = 0; qi < N; ++qi) {
			std::vector<float> scores(N);
			float mx = -1e30f;
			for (uint32_t ki = 0; ki < N; ++ki) {
				double dot = 0.0;
				for (uint32_t d = 0; d < D; ++d)
					dot += (double)qkv[qi * 3 * C + h * D + d] * (double)qkv[ki * 3 * C + C + h * D + d];
				scores[ki] = (float)(dot * sc);
				if (scores[ki] > mx) mx = scores[ki];
			}
			double sum = 0.0;
			for (uint32_t ki = 0; ki < N; ++ki) { scores[ki] = expf(scores[ki] - mx); sum += scores[ki]; }
			for (uint32_t d = 0; d < D; ++d) {
				double acc = 0.0;
				for (uint32_t ki = 0; ki < N; ++ki)
					acc += (scores[ki] / sum) * (double)qkv[ki * 3 * C + 2 * C + h * D + d];
				attn_o[qi * C + h * D + d] = (float)acc;
			}
		}
	}
	auto h1 = linear(attn_o, N, C, C, prjw, prjb);
	for (size_t i = 0; i < h1.size(); ++i) h1[i] += x[i];
	auto ln2 = layernorm(h1, n2w, n2b);
	auto fc1 = linear(ln2, N, C, M, fc1w, fc1b);
	for (auto &v : fc1) {
		double t = tanh(0.7978845608028654 * (v + 0.044715 * v * v * v));
		v = (float)(0.5 * v * (1.0 + t));
	}
	auto ref_out = linear(fc1, N, M, C, fc2w, fc2b);
	for (size_t i = 0; i < ref_out.size(); ++i) ref_out[i] += h1[i];

	auto up = [&](const std::vector<uint16_t> &v) {
		uint64_t va = go_malloc(dev, v.size() * 2, 256);
		go_memcpy_h2d(dev, va, v.data(), v.size() * 2);
		return va;
	};
	uint64_t dx = up(x_b), dn1w = up(n1w_b), dn1b = up(n1b_b);
	uint64_t dqkvw = up(qkvw_b), dqkvb = up(qkvb_b), dprjw = up(prjw_b), dprjb = up(prjb_b);
	uint64_t dn2w = up(n2w_b), dn2b = up(n2b_b), dfc1w = up(fc1w_b), dfc1b = up(fc1b_b), dfc2w = up(fc2w_b), dfc2b = up(fc2b_b);
	uint64_t dout = go_malloc(dev, N * C * 2, 256);
	uint64_t dmerge = go_malloc(dev, (N / 4) * (4 * C) * 2, 256);

	go_scratch_reset(dev);
	go_graph_reset(g);
	struct go_vit_block_cfg vc = {};
	vc.n_tokens = N; vc.hidden_size = C; vc.n_heads = H; vc.mlp_dim = M; vc.eps = eps;
	vc.x_va = dx; vc.out_va = dout;
	vc.norm1_w_va = dn1w; vc.norm1_b_va = dn1b;
	vc.qkv_w_va = dqkvw; vc.qkv_b_va = dqkvb;
	vc.proj_w_va = dprjw; vc.proj_b_va = dprjb;
	vc.norm2_w_va = dn2w; vc.norm2_b_va = dn2b;
	vc.fc1_w_va = dfc1w; vc.fc1_b_va = dfc1b;
	vc.fc2_w_va = dfc2w; vc.fc2_b_va = dfc2b;
	double flush_us = 0.0;
	go_sig_t s = go_emit_vit_block(dev, g, &vc, nullptr, 0, &flush_us);

	/* Also emit SpatialMerge2x2 (N=32 -> 8 tokens of 4*1152=4608) */
	uint64_t k_vit = go_load_kernel(dev, "go_vit_ops");
	struct go_tpc_op mop = {};
	mop.tensors[0] = { dout,   GO_DT_BF16, { C,     N,     1, 1, 1 }, { 0 } };
	mop.tensors[1] = mop.tensors[0];
	mop.tensors[2] = mop.tensors[0];
	mop.tensors[3] = { dmerge, GO_DT_BF16, { 4 * C, N / 4, 1, 1, 1 }, { 0 } };
	mop.n_tensors = 4; mop.srf[0] = C; mop.srf[1] = 0; mop.srf[2] = 3u | (1u << 4);
	mop.grid[0] = N / 4; mop.grid[1] = 1;
	s = go_emit_tpc(g, k_vit, &mop, &s, 1);

	double hw_us = 0.0;
	int rc = go_graph_run_once(dev, g, &s, 1, 10, &hw_us);
	if (rc != 0) { printf("FAIL (rc=%d: %s)\n", rc, go_last_error()); return 1; }

	std::vector<uint16_t> out_b(N * C), mrg_b(N * C);
	go_memcpy_d2h(dev, out_b.data(), dout, N * C * 2);
	go_memcpy_d2h(dev, mrg_b.data(), dmerge, N * C * 2);
	std::vector<float> got(N * C);
	int merge_diffs = 0;
	for (size_t i = 0; i < got.size(); ++i) {
		got[i] = bf16_to_f32(out_b[i]);
		if (out_b[i] != mrg_b[i]) merge_diffs++;
	}
	float me = 0.0f;
	double cos = cosine_sim(got, ref_out, &me);

	uint64_t vas[] = { dx, dn1w, dn1b, dqkvw, dqkvb, dprjw, dprjb, dn2w, dn2b, dfc1w, dfc1b, dfc2w, dfc2b, dout, dmerge };
	for (uint64_t v : vas) go_free(dev, v);

	if (cos < 0.999 || merge_diffs != 0) {
		printf("FAIL (cos=%.6f max_err=%.4f merge_diffs=%d)\n", cos, me, merge_diffs);
		return 1;
	}
	printf("PASS (cos=%.6f, merge_diffs=0, hw=%.1f us)\n", cos, hw_us + flush_us);
	return 0;
}

/* 5. Hybrid Qwen4 Layer Helpers (go_hybrid_ops) */
static int test_hybrid_ops(go_device_t *dev, go_graph_t *g) {
	printf("[5/6] Hybrid Qwen4 Helpers (hc_mix, hc_inject, gdn_l2, gdn_norm_silu, attn_gate)... ");
	uint64_t k_hyb = go_load_kernel(dev, "go_hybrid_ops");
	if (!k_hyb) { printf("FAIL load\n"); return 1; }

	const uint32_t N = 8, H = 256, HC = 4, D = 128, NH = 4;
	std::vector<uint16_t> up_b(N * HC * H), hn_b(N * HC * H), y_b(N * H), ij_b(N * HC);
	std::vector<float> up_f(N * HC * H), hn_f(N * HC * H), y_f(N * H), ij_f(N * HC);
	for (size_t i = 0; i < up_b.size(); ++i) { up_b[i] = f32_to_bf16(rng_f(2.0f)); up_f[i] = bf16_to_f32(up_b[i]); }
	for (size_t i = 0; i < hn_b.size(); ++i) { hn_b[i] = f32_to_bf16(rng_f(1.0f)); hn_f[i] = bf16_to_f32(hn_b[i]); }
	for (size_t i = 0; i < y_b.size();  ++i) { y_b[i]  = f32_to_bf16(rng_f(1.0f)); y_f[i]  = bf16_to_f32(y_b[i]); }
	for (size_t i = 0; i < ij_b.size(); ++i) { ij_b[i] = f32_to_bf16(rng_f(2.0f)); ij_f[i] = bf16_to_f32(ij_b[i]); }

	/* Ref hc_mix_mean */
	std::vector<float> ref_mix(N * H, 0.0f);
	for (uint32_t n = 0; n < N; ++n)
		for (uint32_t c = 0; c < H; ++c) {
			float acc = 0.0f;
			for (uint32_t s = 0; s < HC; ++s) {
				float u = up_f[n * HC * H + s * H + c];
				float h = hn_f[n * HC * H + s * H + c];
				acc += (1.0f / (1.0f + expf(-u))) * h;
			}
			ref_mix[n * H + c] = acc / (float)HC;
		}
	/* Ref hc_inject */
	std::vector<float> ref_inj(N * HC * H);
	for (uint32_t n = 0; n < N; ++n)
		for (uint32_t s = 0; s < HC; ++s) {
			float w = 2.0f / (1.0f + expf(-0.25f * ij_f[n * HC + s]));
			for (uint32_t c = 0; c < H; ++c)
				ref_inj[n * HC * H + s * H + c] = hn_f[n * HC * H + s * H + c] + w * y_f[n * H + c];
		}

	/* GDN L2 + GDN norm_silu_gate */
	std::vector<float> gdn_o(N * NH * D), ref_l2(N * NH * D), ref_nsg(N * NH * D);
	std::vector<uint16_t> gdn_z_b(N * NH * D), gdn_w_b(D);
	std::vector<float> gdn_z(N * NH * D), gdn_w(D);
	for (auto &v : gdn_o) v = rng_f(1.5f);
	for (size_t i = 0; i < gdn_z.size(); ++i) { gdn_z_b[i] = f32_to_bf16(rng_f(1.5f)); gdn_z[i] = bf16_to_f32(gdn_z_b[i]); }
	for (size_t i = 0; i < gdn_w.size(); ++i) { gdn_w_b[i] = f32_to_bf16(0.5f + fabsf(rng_f(1.0f))); gdn_w[i] = bf16_to_f32(gdn_w_b[i]); }
	const float qscale = 1.0f / sqrtf((float)D);
	for (uint32_t n = 0; n < N; ++n)
		for (uint32_t h = 0; h < NH; ++h) {
			double ss = 0.0;
			for (uint32_t d = 0; d < D; ++d) { double v = gdn_o[(n * NH + h) * D + d]; ss += v * v; }
			float inv_l2  = (float)(qscale / sqrt(ss + 1e-6));
			float inv_rms = (float)(1.0 / sqrt(ss / D + 1e-6));
			for (uint32_t d = 0; d < D; ++d) {
				size_t idx = (n * NH + h) * D + d;
				ref_l2[idx]  = gdn_o[idx] * inv_l2;
				float z = gdn_z[idx];
				ref_nsg[idx] = gdn_o[idx] * inv_rms * gdn_w[d] * (z / (1.0f + expf(-z)));
			}
		}

	uint64_t dup = go_malloc(dev, up_b.size() * 2, 256), dhn = go_malloc(dev, hn_b.size() * 2, 256);
	uint64_t dmix = go_malloc(dev, N * H * 2, 256), dy = go_malloc(dev, y_b.size() * 2, 256);
	uint64_t dij = go_malloc(dev, ij_b.size() * 2, 256), dinj = go_malloc(dev, hn_b.size() * 2, 256);
	uint64_t do_f = go_malloc(dev, gdn_o.size() * 4, 256), dl2 = go_malloc(dev, gdn_o.size() * 4, 256);
	uint64_t dz = go_malloc(dev, gdn_z_b.size() * 2, 256), dw = go_malloc(dev, D * 2, 256), dnsg = go_malloc(dev, gdn_z_b.size() * 2, 256);

	go_memcpy_h2d(dev, dup, up_b.data(), up_b.size() * 2);
	go_memcpy_h2d(dev, dhn, hn_b.data(), hn_b.size() * 2);
	go_memcpy_h2d(dev, dy,  y_b.data(),  y_b.size() * 2);
	go_memcpy_h2d(dev, dij, ij_b.data(), ij_b.size() * 2);
	go_memcpy_h2d(dev, do_f, gdn_o.data(), gdn_o.size() * 4);
	go_memcpy_h2d(dev, dz, gdn_z_b.data(), gdn_z_b.size() * 2);
	go_memcpy_h2d(dev, dw, gdn_w_b.data(), D * 2);

	go_graph_reset(g);
	struct go_tpc_op op = {};
	/* mode 0: hc_mix_mean */
	op.tensors[0] = { dup,  GO_DT_BF16, { HC * H, N, 1, 1, 1 }, { 0 } };
	op.tensors[1] = { dhn,  GO_DT_BF16, { HC * H, N, 1, 1, 1 }, { 0 } };
	op.tensors[2] = { dmix, GO_DT_BF16, { H,      N, 1, 1, 1 }, { 0 } };
	op.tensors[3] = op.tensors[2];
	op.n_tensors = 4; op.srf[0] = H; op.srf[1] = HC; op.srf[2] = 0; op.grid[0] = N; op.grid[1] = 1;
	go_sig_t s0 = go_emit_tpc(g, k_hyb, &op, nullptr, 0);

	/* mode 1: hc_inject */
	op = {};
	op.tensors[0] = { dhn,  GO_DT_BF16, { HC * H, N, 1, 1, 1 }, { 0 } };
	op.tensors[1] = { dy,   GO_DT_BF16, { H,      N, 1, 1, 1 }, { 0 } };
	op.tensors[2] = { dij,  GO_DT_BF16, { HC,     N, 1, 1, 1 }, { 0 } };
	op.tensors[3] = { dinj, GO_DT_BF16, { HC * H, N, 1, 1, 1 }, { 0 } };
	op.n_tensors = 4; op.srf[0] = H; op.srf[1] = HC; op.srf[2] = 1; op.grid[0] = N; op.grid[1] = 1;
	go_sig_t s1 = go_emit_tpc(g, k_hyb, &op, &s0, 1);

	/* mode 2: gdn_l2_norm */
	op = {};
	op.tensors[0] = { do_f, GO_DT_FP32, { D, NH, N, 1, 1 }, { 0 } };
	op.tensors[1] = { dl2,  GO_DT_FP32, { D, NH, N, 1, 1 }, { 0 } };
	op.tensors[2] = op.tensors[0]; op.tensors[3] = op.tensors[0];
	op.n_tensors = 4; op.srf[0] = D; op.srf[1] = f32_bits(qscale); op.srf[2] = 2; op.grid[0] = NH; op.grid[1] = N;
	go_sig_t s2 = go_emit_tpc(g, k_hyb, &op, &s1, 1);

	/* mode 3: gdn_norm_silu_gate */
	op = {};
	op.tensors[0] = { do_f, GO_DT_FP32, { D, NH, N, 1, 1 }, { 0 } };
	op.tensors[1] = { dz,   GO_DT_BF16, { D, NH, N, 1, 1 }, { 0 } };
	op.tensors[2] = { dw,   GO_DT_BF16, { D, 1,  1, 1, 1 }, { 0 } };
	op.tensors[3] = { dnsg, GO_DT_BF16, { D, NH, N, 1, 1 }, { 0 } };
	op.n_tensors = 4; op.srf[0] = D; op.srf[1] = f32_bits(1e-6f); op.srf[2] = 3; op.grid[0] = NH; op.grid[1] = N;
	go_sig_t s3 = go_emit_tpc(g, k_hyb, &op, &s2, 1);

	double hw_us = 0.0;
	if (go_graph_run_once(dev, g, &s3, 1, 10, &hw_us) != 0) { printf("FAIL exec\n"); return 1; }

	std::vector<uint16_t> got_mix_b(N * H), got_inj_b(N * HC * H), got_nsg_b(N * NH * D);
	std::vector<float> got_l2(N * NH * D), got_mix(N * H), got_inj(N * HC * H), got_nsg(N * NH * D);
	go_memcpy_d2h(dev, got_mix_b.data(), dmix, N * H * 2);
	go_memcpy_d2h(dev, got_inj_b.data(), dinj, N * HC * H * 2);
	go_memcpy_d2h(dev, got_l2.data(),    dl2,  N * NH * D * 4);
	go_memcpy_d2h(dev, got_nsg_b.data(), dnsg, N * NH * D * 2);
	for (size_t i = 0; i < got_mix.size(); ++i) got_mix[i] = bf16_to_f32(got_mix_b[i]);
	for (size_t i = 0; i < got_inj.size(); ++i) got_inj[i] = bf16_to_f32(got_inj_b[i]);
	for (size_t i = 0; i < got_nsg.size(); ++i) got_nsg[i] = bf16_to_f32(got_nsg_b[i]);

	double c_mix = cosine_sim(got_mix, ref_mix);
	double c_inj = cosine_sim(got_inj, ref_inj);
	double c_l2  = cosine_sim(got_l2,  ref_l2);
	double c_nsg = cosine_sim(got_nsg, ref_nsg);

	uint64_t vas[] = { dup, dhn, dmix, dy, dij, dinj, do_f, dl2, dz, dw, dnsg };
	for (uint64_t v : vas) go_free(dev, v);

	if (c_mix < 0.9999 || c_inj < 0.9999 || c_l2 < 0.99999 || c_nsg < 0.9999) {
		printf("FAIL (mix=%.6f inj=%.6f l2=%.6f nsg=%.6f)\n", c_mix, c_inj, c_l2, c_nsg);
		return 1;
	}
	printf("PASS (mix=%.6f inj=%.6f l2=%.6f nsg=%.6f, %.1f us)\n", c_mix, c_inj, c_l2, c_nsg, hw_us);
	return 0;
}

/* 6. Version / ABI / Embedded Kernels / Zero-SynapseAI Audit */
static int test_version_and_audit(void) {
	printf("[6/6] Version / ABI (0.6.0 / 0x000600) + 50 Embedded Kernels + Zero-SynapseAI... ");
	if (strcmp(go_version_string(), "0.6.0") != 0 || go_abi_version() != 0x000600u) {
		printf("FAIL (got %s / 0x%06x)\n", go_version_string(), go_abi_version());
		return 1;
	}
	const char *names[128];
	int nk = go_list_embedded_kernels(names, 128);
	int bad = go_audit_zero_synapse(nullptr, 0);
	if (nk < 50 || bad != 0) {
		printf("FAIL (kernels=%d, synapse_libs=%d)\n", nk, bad);
		return 1;
	}
	printf("PASS (v%s, %d kernels, %d SynapseAI libs)\n", go_version_string(), nk, bad);
	return 0;
}

int main(void) {
	printf("=== gaudi-open v0.6.0 Hardware Self-Test ===\n");
	go_device_t *dev = go_open(0, nullptr);
	if (!dev) {
		fprintf(stderr, "FATAL: go_open(0) failed: %s\n", go_last_error());
		return 1;
	}
	go_graph_t *g = go_graph_create(dev, 0);
	int fails = 0;
	fails += test_gemm_fp8_mme(dev, g);
	fails += test_gemm_nvfp4_mme(dev, g);
	fails += test_mrope_3d(dev, g);
	fails += test_vit_block_and_merge(dev, g);
	fails += test_hybrid_ops(dev, g);
	fails += test_version_and_audit();
	go_graph_destroy(g);
	go_close(dev);
	printf("============================================\n");
	printf("Summary: %d / 6 PASSED\n", 6 - fails);
	return fails ? 1 : 0;
}
