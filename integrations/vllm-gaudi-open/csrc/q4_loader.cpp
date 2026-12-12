/* SPDX-License-Identifier: MIT
 * q4_loader.cpp — Direct Multi-Threaded C++ Safetensors -> Gaudi2 HBM Loader + Zero-Copy mmap PLE Table.
 */
#include "q4_loader.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct TensorLoc {
	int file_idx;
	uint64_t byte_off;
	uint64_t byte_len;
	std::string dtype;
	std::vector<int64_t> shape;
};

struct MappedFile {
	void *ptr = nullptr;
	size_t size = 0;
	uint64_t data_base = 0;
};

static float g_ocp_e4m3_lut[256];
static bool g_lut_init = false;

static void init_ocp_lut()
{
	if (g_lut_init) return;
	for (int b = 0; b < 256; b++) {
		if ((b & 0x7F) == 0x7F) {
			g_ocp_e4m3_lut[b] = 0.0f;
			continue;
		}
		int s = (b >> 7) & 1;
		int e = (b >> 3) & 15;
		int m = b & 7;
		float mag = (e > 0) ? ((float)(m + 8) * ldexpf(1.0f, e - 10))
				    : ((float)m * ldexpf(1.0f, -9));
		g_ocp_e4m3_lut[b] = s ? -mag : mag;
	}
	g_lut_init = true;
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

/* Fast exact Gaudi2 FP8 E4M3 (bias=7, max=240.0, RNE) converter */
static inline uint8_t f32_to_gd2_fp8(float x)
{
	uint32_t u;
	memcpy(&u, &x, 4);
	uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
	uint32_t au = u & 0x7FFFFFFFu;
	if (au >= 0x43700000u) /* >= 240.0f (or NaN/Inf) */
		return (uint8_t)(sign | 0x77u); /* e=14, m=7 => 1.875 * 2^7 = 240.0 */
	if (au < 0x3A000000u) { /* < 2^-11 (underflow to 0) */
		/* Handle exact midpoint 2^-10 = 0x3A800000 -> rounds to 0 (even) */
		return sign;
	}
	int exp_f32 = (int)(au >> 23) - 127;
	uint32_t mant = au & 0x007FFFFFu;
	if (exp_f32 >= -6) {
		/* Normal E4M3: exp_f8 = exp_f32 + 7 in [1..14] */
		uint32_t e8 = (uint32_t)(exp_f32 + 7);
		uint32_t top = mant >> 20;      /* 3 bits */
		uint32_t rem = mant & 0xFFFFFu; /* 20 bits */
		uint32_t half = 0x80000u;
		if (rem > half || (rem == half && (top & 1u))) {
			top++;
			if (top == 8u) { top = 0; e8++; }
		}
		if (e8 >= 15u || (e8 == 14u && top > 7u))
			return (uint8_t)(sign | 0x77u);
		return (uint8_t)(sign | (e8 << 3) | top);
	} else {
		/* Subnormal E4M3: value = m * 2^-9, m in 0..7 */
		int shift = -6 - exp_f32; /* 1..4 */
		uint32_t full = (0x800000u | mant);
		int rshift = 20 + shift;
		uint32_t top = full >> rshift;
		uint32_t mask = (1u << rshift) - 1u;
		uint32_t rem = full & mask;
		uint32_t half = 1u << (rshift - 1);
		if (rem > half || (rem == half && (top & 1u)))
			top++;
		if (top >= 8u)
			return (uint8_t)(sign | (1u << 3)); /* smallest normal 2^-6 */
		return (uint8_t)(sign | top);
	}
}

/* Deinterleave per-128-element chunks: [0,2..126 | 1,3..127] matching TPC v_convert_bf16_to_f32_all_b */
static void make_eo_scales(const float *src, int n, float *dst, int n_pad)
{
	memset(dst, 0, (size_t)n_pad * sizeof(float));
	for (int base = 0; base < n_pad; base += 128) {
		for (int i = 0; i < 64; i++) {
			int ie = base + 2 * i;
			int io = base + 2 * i + 1;
			dst[base + i]      = (ie < n) ? src[ie] : 1.0f;
			dst[base + 64 + i] = (io < n) ? src[io] : 1.0f;
		}
	}
}

/* Minimal, fast safetensors JSON header parser (extracts key -> dtype, shape, data_offsets) */
static void skip_ws(const char *s, size_t n, size_t &p)
{
	while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
}

static std::string parse_str(const char *s, size_t n, size_t &p)
{
	skip_ws(s, n, p);
	if (p >= n || s[p] != '"') return "";
	p++;
	size_t start = p;
	while (p < n && s[p] != '"') {
		if (s[p] == '\\' && p + 1 < n) p += 2;
		else p++;
	}
	std::string res(s + start, p - start);
	if (p < n) p++;
	return res;
}

static int64_t parse_int(const char *s, size_t n, size_t &p)
{
	skip_ws(s, n, p);
	int64_t sign = 1;
	if (p < n && s[p] == '-') { sign = -1; p++; }
	int64_t v = 0;
	while (p < n && s[p] >= '0' && s[p] <= '9') {
		v = v * 10 + (s[p] - '0');
		p++;
	}
	return v * sign;
}

static void skip_val(const char *s, size_t n, size_t &p);
static void skip_obj(const char *s, size_t n, size_t &p)
{
	p++;
	while (p < n) {
		skip_ws(s, n, p);
		if (p < n && s[p] == '}') { p++; return; }
		parse_str(s, n, p);
		skip_ws(s, n, p);
		if (p < n && s[p] == ':') p++;
		skip_val(s, n, p);
		skip_ws(s, n, p);
		if (p < n && s[p] == ',') p++;
	}
}
static void skip_arr(const char *s, size_t n, size_t &p)
{
	p++;
	while (p < n) {
		skip_ws(s, n, p);
		if (p < n && s[p] == ']') { p++; return; }
		skip_val(s, n, p);
		skip_ws(s, n, p);
		if (p < n && s[p] == ',') p++;
	}
}
static void skip_val(const char *s, size_t n, size_t &p)
{
	skip_ws(s, n, p);
	if (p >= n) return;
	if (s[p] == '"') { parse_str(s, n, p); return; }
	if (s[p] == '{') { skip_obj(s, n, p); return; }
	if (s[p] == '[') { skip_arr(s, n, p); return; }
	while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' && s[p] != '\n') p++;
}

static void parse_safetensors_hdr(const char *hdr, size_t hdr_len, int fidx,
				  std::unordered_map<std::string, TensorLoc> &tmap)
{
	size_t p = 0;
	skip_ws(hdr, hdr_len, p);
	if (p >= hdr_len || hdr[p] != '{') return;
	p++;
	while (p < hdr_len) {
		skip_ws(hdr, hdr_len, p);
		if (p >= hdr_len || hdr[p] == '}') break;
		std::string key = parse_str(hdr, hdr_len, p);
		skip_ws(hdr, hdr_len, p);
		if (p < hdr_len && hdr[p] == ':') p++;
		skip_ws(hdr, hdr_len, p);
		if (key == "__metadata__" || hdr[p] != '{') {
			skip_val(hdr, hdr_len, p);
		} else {
			TensorLoc loc;
			loc.file_idx = fidx;
			loc.byte_off = 0;
			loc.byte_len = 0;
			p++; /* '{' */
			while (p < hdr_len) {
				skip_ws(hdr, hdr_len, p);
				if (p >= hdr_len || hdr[p] == '}') { p++; break; }
				std::string f = parse_str(hdr, hdr_len, p);
				skip_ws(hdr, hdr_len, p);
				if (p < hdr_len && hdr[p] == ':') p++;
				skip_ws(hdr, hdr_len, p);
				if (f == "dtype") {
					loc.dtype = parse_str(hdr, hdr_len, p);
				} else if (f == "shape" && hdr[p] == '[') {
					p++;
					while (p < hdr_len) {
						skip_ws(hdr, hdr_len, p);
						if (hdr[p] == ']') { p++; break; }
						loc.shape.push_back(parse_int(hdr, hdr_len, p));
						skip_ws(hdr, hdr_len, p);
						if (hdr[p] == ',') p++;
					}
				} else if (f == "data_offsets" && hdr[p] == '[') {
					p++;
					uint64_t o0 = (uint64_t)parse_int(hdr, hdr_len, p);
					skip_ws(hdr, hdr_len, p);
					if (hdr[p] == ',') p++;
					uint64_t o1 = (uint64_t)parse_int(hdr, hdr_len, p);
					skip_ws(hdr, hdr_len, p);
					if (hdr[p] == ']') p++;
					loc.byte_off = o0;
					loc.byte_len = o1 - o0;
				} else {
					skip_val(hdr, hdr_len, p);
				}
				skip_ws(hdr, hdr_len, p);
				if (p < hdr_len && hdr[p] == ',') p++;
			}
			if (key.rfind("model.visual.", 0) != 0)
				tmap.emplace(std::move(key), std::move(loc));
		}
		skip_ws(hdr, hdr_len, p);
		if (p < hdr_len && hdr[p] == ',') p++;
	}
}

struct HbmUploader {
	struct gd2_dev *dev;
	uint64_t base;
	uint64_t cur;
	uint64_t cap;
	void    *cb_host;
	uint64_t cb_va;
	void    *stage_host;
	uint64_t stage_va;
	size_t   stage_sz;

	uint64_t alloc_va(size_t bytes)
	{
		uint64_t a = (cur + 255ull) & ~255ull;
		if (a + bytes > base + cap) {
			fprintf(stderr, "q4_loader: HBM OOM! need %zu at off %llu MB (cap %llu MB)\n",
				bytes, (unsigned long long)((a - base) >> 20), (unsigned long long)(cap >> 20));
			abort();
		}
		cur = a + bytes;
		return a;
	}

	int upload_raw(const void *src, size_t bytes, uint64_t *va_out)
	{
		uint64_t dst = alloc_va(bytes);
		const uint8_t *p = (const uint8_t *)src;
		size_t off = 0;
		while (off < bytes) {
			size_t ch = bytes - off;
			if (ch > stage_sz) ch = stage_sz;
			size_t ach = (ch + 63u) & ~63u;
			memcpy(stage_host, p + off, ch);
			if (ach > ch) memset((uint8_t *)stage_host + ch, 0, ach - ch);
			struct gd2_cb cb;
			gd2_cb_init(&cb, cb_host, 4096);
			gd2_pk_lin_dma(&cb, stage_va, dst + off, (uint32_t)ach, 0, true, true);
			if (gd2_run(dev, GAUDI2_QUEUE_ID_PDMA_0_0, cb_va, gd2_cb_size(&cb), 10000000)) {
				fprintf(stderr, "q4_loader: PDMA upload failed at dst=0x%lx sz=%zu\n", dst + off, ach);
				return -1;
			}
			off += ch;
		}
		*va_out = dst;
		return 0;
	}
};

/* Quantize BF16 [R, C] -> Gaudi2 FP8 [R, C] + per-row scale [R] (parallelized) */
static void quantize_bf16_rows_to_fp8(const uint16_t *w_bf16, int R, int C,
				      uint8_t *out_fp8, float *out_sc, int nthreads)
{
	auto worker = [&](int tid) {
		int r0 = tid * R / nthreads;
		int r1 = (tid + 1) * R / nthreads;
		for (int r = r0; r < r1; r++) {
			const uint16_t *row = w_bf16 + (size_t)r * C;
			float amax = 0.0f;
			for (int c = 0; c < C; c++) {
				float a = fabsf(bf16_to_f32(row[c]));
				if (a > amax) amax = a;
			}
			float sc = (amax > 1e-8f ? amax : 1e-8f) / 240.0f;
			float inv = 1.0f / sc;
			out_sc[r] = sc;
			uint8_t *dst = out_fp8 + (size_t)r * C;
			for (int c = 0; c < C; c++)
				dst[c] = f32_to_gd2_fp8(bf16_to_f32(row[c]) * inv);
		}
	};
	if (nthreads <= 1 || R < 64) {
		worker(0);
		return;
	}
	std::vector<std::thread> th;
	th.reserve(nthreads);
	for (int t = 0; t < nthreads; t++) th.emplace_back(worker, t);
	for (auto &t : th) t.join();
}

/* Convert one expert's OCP FP8 [R, C] + block-128 scale_inv [R/128, C/128]
 * into transposed Gaudi2 FP8 [C, R] + per-row scale [R]. */
static void convert_expert_block_fp8_T(const uint8_t *w_u8, const float *s_inv,
				       int R, int C,
				       uint8_t *out_T, float *out_sc,
				       int r_offset, int R_total)
{
	const int nbc = C / 128;
	std::vector<float> row_f(C);
	for (int r = 0; r < R; r++) {
		int br = r >> 7;
		const uint8_t *src = w_u8 + (size_t)r * C;
		const float *srow = s_inv + (size_t)br * nbc;
		float amax = 0.0f;
		for (int bc = 0; bc < nbc; bc++) {
			float s = srow[bc];
			const int c0 = bc << 7;
			for (int j = 0; j < 128; j++) {
				float v = g_ocp_e4m3_lut[src[c0 + j]] * s;
				row_f[c0 + j] = v;
				float a = fabsf(v);
				if (a > amax) amax = a;
			}
		}
		float sc = (amax > 1e-12f ? amax : 1e-12f) / 240.0f;
		float inv = 1.0f / sc;
		out_sc[r_offset + r] = sc;
		for (int c = 0; c < C; c++)
			out_T[(size_t)c * R_total + (r_offset + r)] = f32_to_gd2_fp8(row_f[c] * inv);
	}
}

static void convert_bf16_expert_T(const uint16_t *w_bf16, int R, int C,
				  uint8_t *out_T, float *out_sc,
				  int r_offset, int R_total)
{
	for (int r = 0; r < R; r++) {
		const uint16_t *row = w_bf16 + (size_t)r * C;
		float amax = 0.0f;
		for (int c = 0; c < C; c++) {
			float a = fabsf(bf16_to_f32(row[c]));
			if (a > amax) amax = a;
		}
		float sc = (amax > 1e-12f ? amax : 1e-12f) / 240.0f;
		float inv = 1.0f / sc;
		out_sc[r_offset + r] = sc;
		for (int c = 0; c < C; c++)
			out_T[(size_t)c * R_total + (r_offset + r)] = f32_to_gd2_fp8(bf16_to_f32(row[c]) * inv);
	}
}

} /* namespace */

int q4_load_weights(struct gd2_dev *dev,
		    const char *model_dir,
		    uint64_t hbm_base,
		    uint64_t hbm_capacity,
		    void *pdma_cb_host, uint64_t pdma_cb_va,
		    void *dma_stage_host, uint64_t dma_stage_va, size_t dma_stage_sz,
		    struct q4_weights *out,
		    double *load_sec_out)
{
	double t0 = gd2_now();
	init_ocp_lut();
	memset(out, 0, sizeof(*out));
	int nthreads = (int)std::thread::hardware_concurrency();
	if (nthreads < 1) nthreads = 1;
	if (nthreads > 16) nthreads = 16;

	/* 1. Discover and mmap all 33 safetensors files */
	std::vector<MappedFile> files;
	std::unordered_map<std::string, TensorLoc> tmap;
	tmap.reserve(70000);

	for (int fi = 1; fi <= 99; fi++) {
		char path[512];
		snprintf(path, sizeof(path), "%s/model-%05d-of-00033.safetensors", model_dir, fi);
		int fd = open(path, O_RDONLY);
		if (fd < 0) {
			if (fi == 1) { perror(path); return -1; }
			break;
		}
		struct stat st;
		if (fstat(fd, &st) != 0) { close(fd); return -1; }
		void *p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
		close(fd);
		if (p == MAP_FAILED) { perror("mmap"); return -1; }
		uint64_t hlen = 0;
		memcpy(&hlen, p, 8);
		MappedFile mf;
		mf.ptr = p;
		mf.size = (size_t)st.st_size;
		mf.data_base = 8 + hlen;
		int idx = (int)files.size();
		files.push_back(mf);
		parse_safetensors_hdr((const char *)p + 8, (size_t)hlen, idx, tmap);
	}
	printf("[q4_loader] Parsed %zu tensors across %zu safetensors files in %.2fs\n",
	       tmap.size(), files.size(), gd2_now() - t0);

	auto get_ptr = [&](const std::string &name) -> const void * {
		auto it = tmap.find(name);
		if (it == tmap.end()) {
			fprintf(stderr, "q4_loader: MISSING tensor '%s'\n", name.c_str());
			abort();
		}
		const MappedFile &mf = files[it->second.file_idx];
		return (const uint8_t *)mf.ptr + mf.data_base + it->second.byte_off;
	};
	auto get_loc = [&](const std::string &name) -> const TensorLoc & {
		auto it = tmap.find(name);
		if (it == tmap.end()) {
			fprintf(stderr, "q4_loader: MISSING tensor '%s'\n", name.c_str());
			abort();
		}
		return it->second;
	};

	HbmUploader up = { dev, hbm_base, hbm_base, hbm_capacity,
			   pdma_cb_host, pdma_cb_va, dma_stage_host, dma_stage_va, dma_stage_sz };

	auto upload_w1p = [&](const std::string &name, int len, uint64_t *va) -> int {
		const uint16_t *src = (const uint16_t *)get_ptr(name);
		std::vector<uint16_t> buf(len);
		for (int i = 0; i < len; i++)
			buf[i] = f32_to_bf16(1.0f + bf16_to_f32(src[i]));
		return up.upload_raw(buf.data(), buf.size() * 2, va);
	};

	auto upload_hc = [&](const std::string &prefix, bool has_inject, struct q4_hc_weights *hc) -> int {
		if (upload_w1p(prefix + ".hc_norm.weight", Q4_4H, &hc->norm_w1p)) return -1;
		if (has_inject) {
			std::vector<uint16_t> di((Q4_HC_LOWRANK + Q4_HC_COUNT) * Q4_4H);
			memcpy(di.data(), get_ptr(prefix + ".input_mix_weight_down.weight"),
			       (size_t)Q4_HC_LOWRANK * Q4_4H * 2);
			memcpy(di.data() + (size_t)Q4_HC_LOWRANK * Q4_4H,
			       get_ptr(prefix + ".block_inject_weight.weight"),
			       (size_t)Q4_HC_COUNT * Q4_4H * 2);
			if (up.upload_raw(di.data(), di.size() * 2, &hc->di)) return -1;
		} else {
			if (up.upload_raw(get_ptr(prefix + ".input_mix_weight_down.weight"),
					  (size_t)Q4_HC_LOWRANK * Q4_4H * 2, &hc->di)) return -1;
		}
		if (up.upload_raw(get_ptr(prefix + ".input_mix_weight_up.weight"),
				  (size_t)Q4_4H * Q4_HC_LOWRANK * 2, &hc->up)) return -1;
		return 0;
	};

	/* 2. Top-level weights: embed_tokens, lm_head, hyper_connection_mixer */
	if (up.upload_raw(get_ptr("model.language_model.embed_tokens.weight"),
			  (size_t)Q4_VOCAB * Q4_HIDDEN * 2, &out->embed_tokens)) return -1;
	if (up.upload_raw(get_ptr("lm_head.weight"),
			  (size_t)Q4_VOCAB * Q4_HIDDEN * 2, &out->lm_head)) return -1;
	if (upload_hc("model.language_model.hyper_connection_mixer", false, &out->mixer)) return -1;

	/* 3. Layer 1 PLE host mmap table + device projections */
	{
		std::string pp = "model.language_model.layers.1.ple.";
		struct q4_ple_host *ph = &out->ple_host;
		ph->eos_id = Q4_EOS_TOKEN_ID;
		ph->heads = 16;
		memcpy(ph->multipliers, get_ptr(pp + "ple_embedding.layer_multipliers"), 3 * sizeof(int64_t));
		memcpy(ph->vocab_sizes, get_ptr(pp + "ple_embedding.ngram_heads_vocab_sizes"), 16 * sizeof(int64_t));
		memcpy(ph->offsets,     get_ptr(pp + "ple_embedding.ngram_heads_offsets"),     16 * sizeof(int64_t));
		const TensorLoc &sloc = get_loc(pp + "ple_embedding.ngram_embedding.weight_scale");
		if (sloc.dtype == "BF16")
			ph->scale = bf16_to_f32(*(const uint16_t *)get_ptr(pp + "ple_embedding.ngram_embedding.weight_scale"));
		else
			ph->scale = *(const float *)get_ptr(pp + "ple_embedding.ngram_embedding.weight_scale");

		for (int s = 0; s < Q4_PLE_SHARDS; s++) {
			std::string sk = pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
			const TensorLoc &loc = get_loc(sk);
			if (s == 0) {
				ph->rows_per_shard = loc.shape[0];
				ph->dim = (int)loc.shape[1];
			}
			ph->shards[s] = (const uint8_t *)get_ptr(sk);
		}
		ph->n_mmaps = (int)files.size();
		ph->mmaps = (void **)malloc((size_t)ph->n_mmaps * sizeof(void *));
		ph->mmap_sizes = (size_t *)malloc((size_t)ph->n_mmaps * sizeof(size_t));
		for (int i = 0; i < ph->n_mmaps; i++) {
			ph->mmaps[i] = files[i].ptr;
			ph->mmap_sizes[i] = files[i].size;
		}

		/* Upload 256-entry PLE LUT (u32 with low 16b = bf16) + projections */
		uint32_t lut[256];
		for (int i = 0; i < 256; i++)
			lut[i] = (uint32_t)f32_to_bf16(g_ocp_e4m3_lut[i] * ph->scale);
		if (up.upload_raw(lut, sizeof(lut), &out->ple.lut_u32)) return -1;
		if (up.upload_raw(get_ptr(pp + "key_proj.weight"), (size_t)Q4_4H * Q4_HIDDEN * 2, &out->ple.key_proj)) return -1;
		if (up.upload_raw(get_ptr(pp + "value_proj.weight"), (size_t)Q4_HIDDEN * Q4_HIDDEN * 2, &out->ple.value_proj)) return -1;
		if (upload_w1p(pp + "norm_key.weight", Q4_4H, &out->ple.nk_w1p)) return -1;
		if (upload_w1p(pp + "norm_query.weight", Q4_4H, &out->ple.nq_w1p)) return -1;
		if (upload_w1p(pp + "norm_conv.weight", Q4_4H, &out->ple.nc_w1p)) return -1;

		/* Transpose conv1d.weight [8192, 1, 4] -> [4, 8192] */
		const uint16_t *cw = (const uint16_t *)get_ptr(pp + "conv1d.weight");
		std::vector<uint16_t> cw_T(4 * Q4_4H);
		for (int c = 0; c < Q4_4H; c++)
			for (int k = 0; k < 4; k++)
				cw_T[k * Q4_4H + c] = cw[c * 4 + k];
		if (up.upload_raw(cw_T.data(), cw_T.size() * 2, &out->ple.conv_w_T)) return -1;
	}

	/* Reusable staging buffers for per-layer expert conversion (no repeated malloc/free!) */
	std::vector<uint8_t> w13_T((size_t)Q4_E_ALL * Q4_HIDDEN * (2 * Q4_MOE_INTER));
	std::vector<float>   s13((size_t)Q4_E_ALL * (2 * Q4_MOE_INTER));
	std::vector<float>   s13_eo((size_t)Q4_E_ALL * (2 * Q4_MOE_INTER));
	std::vector<uint8_t> w2_T((size_t)Q4_E_ALL * Q4_MOE_INTER * Q4_HIDDEN);
	std::vector<float>   s2((size_t)Q4_E_ALL * Q4_HIDDEN);
	std::vector<float>   s2_eo((size_t)Q4_E_ALL * Q4_HIDDEN);

	int gdn_idx = 0, attn_idx = 0;
	for (int l = 0; l < Q4_NUM_LAYERS; l++) {
		std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
		struct q4_layer_weights *lw = &out->layer[l];
		lw->is_full_attn = ((l % 4) == 3);
		lw->type_idx = lw->is_full_attn ? attn_idx++ : gdn_idx++;

		if (upload_hc(lp + "attn_hyper_connection", true, &lw->hc_a)) return -1;
		if (upload_hc(lp + "mlp_hyper_connection",  true, &lw->hc_m)) return -1;

		if (!lw->is_full_attn) {
			/* GDN in_proj: cat [qkv(8192) | z(4096) | b(32) | a(32)] -> FP8 [12352, 2048] */
			std::vector<uint16_t> cat_bf16((size_t)Q4_GDN_IN_DIM * Q4_HIDDEN);
			size_t off = 0;
			auto app = [&](const std::string &k, size_t rows) {
				memcpy(cat_bf16.data() + off * Q4_HIDDEN, get_ptr(k), rows * Q4_HIDDEN * 2);
				off += rows;
			};
			app(lp + "linear_attn.in_proj_qkv.weight", 8192);
			app(lp + "linear_attn.in_proj_z.weight",   4096);
			app(lp + "linear_attn.in_proj_b.weight",   32);
			app(lp + "linear_attn.in_proj_a.weight",   32);

			std::vector<uint8_t> in_w8((size_t)Q4_GDN_IN_DIM * Q4_HIDDEN);
			std::vector<float>   in_sc(Q4_GDN_IN_DIM), in_sc_eo(12416);
			quantize_bf16_rows_to_fp8(cat_bf16.data(), Q4_GDN_IN_DIM, Q4_HIDDEN,
						  in_w8.data(), in_sc.data(), nthreads);
			make_eo_scales(in_sc.data(), Q4_GDN_IN_DIM, in_sc_eo.data(), 12416);
			if (up.upload_raw(in_w8.data(), in_w8.size(), &lw->gdn_in_w8)) return -1;
			if (up.upload_raw(in_sc_eo.data(), in_sc_eo.size() * 4, &lw->gdn_in_ws_eo)) return -1;

			/* GDN out_proj [2048, 4096] -> FP8 */
			std::vector<uint8_t> out_w8((size_t)Q4_HIDDEN * Q4_GDN_VAL_DIM);
			std::vector<float>   out_sc(Q4_HIDDEN), out_sc_eo(Q4_HIDDEN);
			quantize_bf16_rows_to_fp8((const uint16_t *)get_ptr(lp + "linear_attn.out_proj.weight"),
						  Q4_HIDDEN, Q4_GDN_VAL_DIM, out_w8.data(), out_sc.data(), nthreads);
			make_eo_scales(out_sc.data(), Q4_HIDDEN, out_sc_eo.data(), Q4_HIDDEN);
			if (up.upload_raw(out_w8.data(), out_w8.size(), &lw->gdn_out_w8)) return -1;
			if (up.upload_raw(out_sc_eo.data(), out_sc_eo.size() * 4, &lw->gdn_out_ws_eo)) return -1;

			/* conv1d.weight [8192, 1, 4] -> [4, 8192] */
			const uint16_t *cw = (const uint16_t *)get_ptr(lp + "linear_attn.conv1d.weight");
			std::vector<uint16_t> cw_T(4 * Q4_GDN_CONV_DIM);
			for (int c = 0; c < Q4_GDN_CONV_DIM; c++)
				for (int k = 0; k < 4; k++)
					cw_T[k * Q4_GDN_CONV_DIM + c] = cw[c * 4 + k];
			if (up.upload_raw(cw_T.data(), cw_T.size() * 2, &lw->gdn_conv_w_T)) return -1;

			/* A_log & dt_bias -> even/odd [32] f32 */
			auto load_f32_32 = [&](const std::string &k, float *eo) {
				const TensorLoc &loc = get_loc(k);
				const void *ptr = get_ptr(k);
				for (int h = 0; h < 32; h++) {
					float v = (loc.dtype == "BF16")
						? bf16_to_f32(((const uint16_t *)ptr)[h])
						: ((const float *)ptr)[h];
					eo[((h & 1) << 4) + (h >> 1)] = v;
				}
			};
			float al_eo[32], dt_eo[32];
			load_f32_32(lp + "linear_attn.A_log", al_eo);
			load_f32_32(lp + "linear_attn.dt_bias", dt_eo);
			if (up.upload_raw(al_eo, sizeof(al_eo), &lw->gdn_A_log_eo)) return -1;
			if (up.upload_raw(dt_eo, sizeof(dt_eo), &lw->gdn_dt_bias_eo)) return -1;
			/* norm.weight [128] bf16 (raw weight, NOT 1+w!) */
			if (up.upload_raw(get_ptr(lp + "linear_attn.norm.weight"), 128 * 2, &lw->gdn_norm_w)) return -1;
		} else {
			/* Full Attn in_proj: cat [q_proj(8192) | k_proj(512) | v_proj(512)] -> FP8 [9216, 2048] */
			std::vector<uint16_t> cat_bf16((size_t)Q4_ATTN_IN_DIM * Q4_HIDDEN);
			memcpy(cat_bf16.data(), get_ptr(lp + "self_attn.q_proj.weight"), 8192ull * Q4_HIDDEN * 2);
			memcpy(cat_bf16.data() + 8192ull * Q4_HIDDEN, get_ptr(lp + "self_attn.k_proj.weight"), 512ull * Q4_HIDDEN * 2);
			memcpy(cat_bf16.data() + 8704ull * Q4_HIDDEN, get_ptr(lp + "self_attn.v_proj.weight"), 512ull * Q4_HIDDEN * 2);

			std::vector<uint8_t> in_w8((size_t)Q4_ATTN_IN_DIM * Q4_HIDDEN);
			std::vector<float>   in_sc(Q4_ATTN_IN_DIM), in_sc_eo(Q4_ATTN_IN_DIM);
			quantize_bf16_rows_to_fp8(cat_bf16.data(), Q4_ATTN_IN_DIM, Q4_HIDDEN,
						  in_w8.data(), in_sc.data(), nthreads);
			make_eo_scales(in_sc.data(), Q4_ATTN_IN_DIM, in_sc_eo.data(), Q4_ATTN_IN_DIM);
			if (up.upload_raw(in_w8.data(), in_w8.size(), &lw->attn_in_w8)) return -1;
			if (up.upload_raw(in_sc_eo.data(), in_sc_eo.size() * 4, &lw->attn_in_ws_eo)) return -1;

			/* Attn o_proj [2048, 4096] -> FP8 */
			std::vector<uint8_t> o_w8((size_t)Q4_HIDDEN * 4096);
			std::vector<float>   o_sc(Q4_HIDDEN), o_sc_eo(Q4_HIDDEN);
			quantize_bf16_rows_to_fp8((const uint16_t *)get_ptr(lp + "self_attn.o_proj.weight"),
						  Q4_HIDDEN, 4096, o_w8.data(), o_sc.data(), nthreads);
			make_eo_scales(o_sc.data(), Q4_HIDDEN, o_sc_eo.data(), Q4_HIDDEN);
			if (up.upload_raw(o_w8.data(), o_w8.size(), &lw->attn_o_w8)) return -1;
			if (up.upload_raw(o_sc_eo.data(), o_sc_eo.size() * 4, &lw->attn_o_ws_eo)) return -1;

			if (upload_w1p(lp + "self_attn.q_norm.weight", Q4_ATTN_HD, &lw->attn_qn_w1p)) return -1;
			if (upload_w1p(lp + "self_attn.k_norm.weight", Q4_ATTN_HD, &lw->attn_kn_w1p)) return -1;
		}

		/* MoE router + shared gate [257, 2048] bf16 */
		{
			std::vector<uint16_t> rsg((size_t)Q4_E_ALL * Q4_HIDDEN);
			memcpy(rsg.data(), get_ptr(lp + "mlp.gate.weight"), (size_t)Q4_NUM_EXPERTS * Q4_HIDDEN * 2);
			memcpy(rsg.data() + (size_t)Q4_NUM_EXPERTS * Q4_HIDDEN,
			       get_ptr(lp + "mlp.shared_expert_gate.weight"), (size_t)Q4_HIDDEN * 2);
			if (up.upload_raw(rsg.data(), rsg.size() * 2, &lw->moe_rsg)) return -1;
		}

		/* MoE 256 routed experts (OCP FP8 block-128 -> Gaudi2 FP8 transposed [E, K, N]) + shared expert (e=256) */
		auto exp_worker = [&](int tid) {
			int e0 = tid * Q4_NUM_EXPERTS / nthreads;
			int e1 = (tid + 1) * Q4_NUM_EXPERTS / nthreads;
			for (int e = e0; e < e1; e++) {
				std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
				uint8_t *dst13 = w13_T.data() + (size_t)e * Q4_HIDDEN * (2 * Q4_MOE_INTER);
				float   *dsc13 = s13.data()   + (size_t)e * (2 * Q4_MOE_INTER);
				convert_expert_block_fp8_T((const uint8_t *)get_ptr(ep + "gate_proj.weight"),
							   (const float *)get_ptr(ep + "gate_proj.weight_scale_inv"),
							   Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, 0, 2 * Q4_MOE_INTER);
				convert_expert_block_fp8_T((const uint8_t *)get_ptr(ep + "up_proj.weight"),
							   (const float *)get_ptr(ep + "up_proj.weight_scale_inv"),
							   Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, Q4_MOE_INTER, 2 * Q4_MOE_INTER);
				make_eo_scales(dsc13, 2 * Q4_MOE_INTER,
					       s13_eo.data() + (size_t)e * (2 * Q4_MOE_INTER), 2 * Q4_MOE_INTER);

				uint8_t *dst2 = w2_T.data() + (size_t)e * Q4_MOE_INTER * Q4_HIDDEN;
				float   *dsc2 = s2.data()   + (size_t)e * Q4_HIDDEN;
				convert_expert_block_fp8_T((const uint8_t *)get_ptr(ep + "down_proj.weight"),
							   (const float *)get_ptr(ep + "down_proj.weight_scale_inv"),
							   Q4_HIDDEN, Q4_MOE_INTER, dst2, dsc2, 0, Q4_HIDDEN);
				make_eo_scales(dsc2, Q4_HIDDEN,
					       s2_eo.data() + (size_t)e * Q4_HIDDEN, Q4_HIDDEN);
			}
		};
		std::vector<std::thread> th;
		th.reserve(nthreads);
		for (int t = 0; t < nthreads; t++) th.emplace_back(exp_worker, t);
		/* Shared expert e = 256 on main thread while workers run */
		{
			const int e = Q4_NUM_EXPERTS;
			uint8_t *dst13 = w13_T.data() + (size_t)e * Q4_HIDDEN * (2 * Q4_MOE_INTER);
			float   *dsc13 = s13.data()   + (size_t)e * (2 * Q4_MOE_INTER);
			convert_bf16_expert_T((const uint16_t *)get_ptr(lp + "mlp.shared_expert.gate_proj.weight"),
					      Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, 0, 2 * Q4_MOE_INTER);
			convert_bf16_expert_T((const uint16_t *)get_ptr(lp + "mlp.shared_expert.up_proj.weight"),
					      Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, Q4_MOE_INTER, 2 * Q4_MOE_INTER);
			make_eo_scales(dsc13, 2 * Q4_MOE_INTER,
				       s13_eo.data() + (size_t)e * (2 * Q4_MOE_INTER), 2 * Q4_MOE_INTER);

			uint8_t *dst2 = w2_T.data() + (size_t)e * Q4_MOE_INTER * Q4_HIDDEN;
			float   *dsc2 = s2.data()   + (size_t)e * Q4_HIDDEN;
			convert_bf16_expert_T((const uint16_t *)get_ptr(lp + "mlp.shared_expert.down_proj.weight"),
					      Q4_HIDDEN, Q4_MOE_INTER, dst2, dsc2, 0, Q4_HIDDEN);
			make_eo_scales(dsc2, Q4_HIDDEN,
				       s2_eo.data() + (size_t)e * Q4_HIDDEN, Q4_HIDDEN);
		}
		for (auto &t : th) t.join();

		if (up.upload_raw(w13_T.data(),  w13_T.size(),      &lw->moe_w13_T))  return -1;
		if (up.upload_raw(s13.data(),    s13.size() * 4,    &lw->moe_s13))    return -1;
		if (up.upload_raw(s13_eo.data(), s13_eo.size() * 4, &lw->moe_s13_eo)) return -1;
		if (up.upload_raw(w2_T.data(),   w2_T.size(),       &lw->moe_w2_T))   return -1;
		if (up.upload_raw(s2.data(),     s2.size() * 4,     &lw->moe_s2))     return -1;
		if (up.upload_raw(s2_eo.data(),  s2_eo.size() * 4,  &lw->moe_s2_eo))  return -1;

		if ((l + 1) % 10 == 0)
			printf("[q4_loader] Loaded %d/40 layers (%.2f GB HBM, %.1fs)\n",
			       l + 1, (double)(up.cur - up.base) / 1e9, gd2_now() - t0);
	}

	/* 4. Optional MTP (Multi-Token Prediction) drafter layer + FP8 shared lm_head */
	if (tmap.count("mtp.fc_embedding.weight")) {
		double tm0 = gd2_now();
		struct q4_mtp_weights *mw = &out->mtp;
		if (upload_w1p("mtp.pre_fc_norm_embedding.weight", Q4_HIDDEN, &mw->pre_e_w1p)) return -1;
		if (upload_w1p("mtp.pre_fc_norm_hidden.weight",    Q4_4H,     &mw->pre_h_w1p)) return -1;
		if (up.upload_raw(get_ptr("mtp.fc_embedding.weight"), (size_t)Q4_HIDDEN * Q4_HIDDEN * 2, &mw->fc_e)) return -1;
		if (up.upload_raw(get_ptr("mtp.fc_hidden.weight"),    (size_t)Q4_HIDDEN * Q4_HIDDEN * 2, &mw->fc_h)) return -1;
		if (upload_hc("mtp.hyper_connection_mixer", false, &mw->mixer)) return -1;

		std::string lp = "mtp.layers.0.";
		struct q4_layer_weights *lw = &mw->layer0;
		lw->is_full_attn = true;
		lw->type_idx = 0;
		if (upload_hc(lp + "attn_hyper_connection", true, &lw->hc_a)) return -1;
		if (upload_hc(lp + "mlp_hyper_connection",  true, &lw->hc_m)) return -1;

		/* MTP Full Attn in_proj [9216, 2048] -> FP8 */
		{
			std::vector<uint16_t> cat_bf16((size_t)Q4_ATTN_IN_DIM * Q4_HIDDEN);
			memcpy(cat_bf16.data(), get_ptr(lp + "self_attn.q_proj.weight"), 8192ull * Q4_HIDDEN * 2);
			memcpy(cat_bf16.data() + 8192ull * Q4_HIDDEN, get_ptr(lp + "self_attn.k_proj.weight"), 512ull * Q4_HIDDEN * 2);
			memcpy(cat_bf16.data() + 8704ull * Q4_HIDDEN, get_ptr(lp + "self_attn.v_proj.weight"), 512ull * Q4_HIDDEN * 2);
			std::vector<uint8_t> in_w8((size_t)Q4_ATTN_IN_DIM * Q4_HIDDEN);
			std::vector<float>   in_sc(Q4_ATTN_IN_DIM), in_sc_eo(Q4_ATTN_IN_DIM);
			quantize_bf16_rows_to_fp8(cat_bf16.data(), Q4_ATTN_IN_DIM, Q4_HIDDEN,
						  in_w8.data(), in_sc.data(), nthreads);
			make_eo_scales(in_sc.data(), Q4_ATTN_IN_DIM, in_sc_eo.data(), Q4_ATTN_IN_DIM);
			if (up.upload_raw(in_w8.data(), in_w8.size(), &lw->attn_in_w8)) return -1;
			if (up.upload_raw(in_sc_eo.data(), in_sc_eo.size() * 4, &lw->attn_in_ws_eo)) return -1;
		}
		/* MTP Attn o_proj [2048, 4096] -> FP8 */
		{
			std::vector<uint8_t> o_w8((size_t)Q4_HIDDEN * 4096);
			std::vector<float>   o_sc(Q4_HIDDEN), o_sc_eo(Q4_HIDDEN);
			quantize_bf16_rows_to_fp8((const uint16_t *)get_ptr(lp + "self_attn.o_proj.weight"),
						  Q4_HIDDEN, 4096, o_w8.data(), o_sc.data(), nthreads);
			make_eo_scales(o_sc.data(), Q4_HIDDEN, o_sc_eo.data(), Q4_HIDDEN);
			if (up.upload_raw(o_w8.data(), o_w8.size(), &lw->attn_o_w8)) return -1;
			if (up.upload_raw(o_sc_eo.data(), o_sc_eo.size() * 4, &lw->attn_o_ws_eo)) return -1;
		}
		if (upload_w1p(lp + "self_attn.q_norm.weight", Q4_ATTN_HD, &lw->attn_qn_w1p)) return -1;
		if (upload_w1p(lp + "self_attn.k_norm.weight", Q4_ATTN_HD, &lw->attn_kn_w1p)) return -1;

		/* MTP MoE router + shared gate [257, 2048] bf16 */
		{
			std::vector<uint16_t> rsg((size_t)Q4_E_ALL * Q4_HIDDEN);
			memcpy(rsg.data(), get_ptr(lp + "mlp.gate.weight"), (size_t)Q4_NUM_EXPERTS * Q4_HIDDEN * 2);
			memcpy(rsg.data() + (size_t)Q4_NUM_EXPERTS * Q4_HIDDEN,
			       get_ptr(lp + "mlp.shared_expert_gate.weight"), (size_t)Q4_HIDDEN * 2);
			if (up.upload_raw(rsg.data(), rsg.size() * 2, &lw->moe_rsg)) return -1;
		}
		/* MTP 256 routed + 1 shared expert */
		{
			auto exp_worker = [&](int tid) {
				int e0 = tid * Q4_NUM_EXPERTS / nthreads;
				int e1 = (tid + 1) * Q4_NUM_EXPERTS / nthreads;
				for (int e = e0; e < e1; e++) {
					std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
					uint8_t *dst13 = w13_T.data() + (size_t)e * Q4_HIDDEN * (2 * Q4_MOE_INTER);
					float   *dsc13 = s13.data()   + (size_t)e * (2 * Q4_MOE_INTER);
					convert_expert_block_fp8_T((const uint8_t *)get_ptr(ep + "gate_proj.weight"),
								   (const float *)get_ptr(ep + "gate_proj.weight_scale_inv"),
								   Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, 0, 2 * Q4_MOE_INTER);
					convert_expert_block_fp8_T((const uint8_t *)get_ptr(ep + "up_proj.weight"),
								   (const float *)get_ptr(ep + "up_proj.weight_scale_inv"),
								   Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, Q4_MOE_INTER, 2 * Q4_MOE_INTER);
					make_eo_scales(dsc13, 2 * Q4_MOE_INTER,
						       s13_eo.data() + (size_t)e * (2 * Q4_MOE_INTER), 2 * Q4_MOE_INTER);
					uint8_t *dst2 = w2_T.data() + (size_t)e * Q4_MOE_INTER * Q4_HIDDEN;
					float   *dsc2 = s2.data()   + (size_t)e * Q4_HIDDEN;
					convert_expert_block_fp8_T((const uint8_t *)get_ptr(ep + "down_proj.weight"),
								   (const float *)get_ptr(ep + "down_proj.weight_scale_inv"),
								   Q4_HIDDEN, Q4_MOE_INTER, dst2, dsc2, 0, Q4_HIDDEN);
					make_eo_scales(dsc2, Q4_HIDDEN,
						       s2_eo.data() + (size_t)e * Q4_HIDDEN, Q4_HIDDEN);
				}
			};
			std::vector<std::thread> th;
			th.reserve(nthreads);
			for (int t = 0; t < nthreads; t++) th.emplace_back(exp_worker, t);
			const int e = Q4_NUM_EXPERTS;
			uint8_t *dst13 = w13_T.data() + (size_t)e * Q4_HIDDEN * (2 * Q4_MOE_INTER);
			float   *dsc13 = s13.data()   + (size_t)e * (2 * Q4_MOE_INTER);
			convert_bf16_expert_T((const uint16_t *)get_ptr(lp + "mlp.shared_expert.gate_proj.weight"),
					      Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, 0, 2 * Q4_MOE_INTER);
			convert_bf16_expert_T((const uint16_t *)get_ptr(lp + "mlp.shared_expert.up_proj.weight"),
					      Q4_MOE_INTER, Q4_HIDDEN, dst13, dsc13, Q4_MOE_INTER, 2 * Q4_MOE_INTER);
			make_eo_scales(dsc13, 2 * Q4_MOE_INTER,
				       s13_eo.data() + (size_t)e * (2 * Q4_MOE_INTER), 2 * Q4_MOE_INTER);
			uint8_t *dst2 = w2_T.data() + (size_t)e * Q4_MOE_INTER * Q4_HIDDEN;
			float   *dsc2 = s2.data()   + (size_t)e * Q4_HIDDEN;
			convert_bf16_expert_T((const uint16_t *)get_ptr(lp + "mlp.shared_expert.down_proj.weight"),
					      Q4_HIDDEN, Q4_MOE_INTER, dst2, dsc2, 0, Q4_HIDDEN);
			make_eo_scales(dsc2, Q4_HIDDEN,
				       s2_eo.data() + (size_t)e * Q4_HIDDEN, Q4_HIDDEN);
			for (auto &t : th) t.join();
			if (up.upload_raw(w13_T.data(),  w13_T.size(),      &lw->moe_w13_T))  return -1;
			if (up.upload_raw(s13.data(),    s13.size() * 4,    &lw->moe_s13))    return -1;
			if (up.upload_raw(s13_eo.data(), s13_eo.size() * 4, &lw->moe_s13_eo)) return -1;
			if (up.upload_raw(w2_T.data(),   w2_T.size(),       &lw->moe_w2_T))   return -1;
			if (up.upload_raw(s2.data(),     s2.size() * 4,     &lw->moe_s2))     return -1;
			if (up.upload_raw(s2_eo.data(),  s2_eo.size() * 4,  &lw->moe_s2_eo))  return -1;
		}
		/* Quantize shared target lm_head [248320, 2048] BF16 -> FP8 for 2x faster draft logits! */
		{
			std::vector<uint8_t> lh_w8((size_t)Q4_VOCAB * Q4_HIDDEN);
			std::vector<float>   lh_sc(Q4_VOCAB), lh_sc_eo(Q4_VOCAB);
			quantize_bf16_rows_to_fp8((const uint16_t *)get_ptr("lm_head.weight"),
						  Q4_VOCAB, Q4_HIDDEN, lh_w8.data(), lh_sc.data(), nthreads);
			make_eo_scales(lh_sc.data(), Q4_VOCAB, lh_sc_eo.data(), Q4_VOCAB);
			if (up.upload_raw(lh_w8.data(), lh_w8.size(), &mw->lm_head_w8)) return -1;
			if (up.upload_raw(lh_sc_eo.data(), lh_sc_eo.size() * 4, &mw->lm_head_ws_eo)) return -1;
		}
		mw->loaded = true;
		printf("[q4_loader] Loaded MTP layer + FP8 draft lm_head in %.2fs (total %.2f GB HBM)\n",
		       gd2_now() - tm0, (double)(up.cur - up.base) / 1e9);
	}

	out->hbm_used_bytes = up.cur - up.base;
	double dt = gd2_now() - t0;
	if (load_sec_out) *load_sec_out = dt;
	printf("[q4_loader] READY: 40 layers + mmap PLE loaded (%.2f GB HBM) in %.2fs!\n",
	       (double)out->hbm_used_bytes / 1e9, dt);
	return 0;
}

void q4_weights_destroy(struct q4_weights *w)
{
	if (!w) return;
	for (int i = 0; i < w->ple_host.n_mmaps; i++) {
		if (w->ple_host.mmaps[i])
			munmap(w->ple_host.mmaps[i], w->ple_host.mmap_sizes[i]);
	}
	free(w->ple_host.mmaps);
	free(w->ple_host.mmap_sizes);
	memset(w, 0, sizeof(*w));
}

void q4_ple_gather(const struct q4_ple_host *ple,
		   const int64_t *tokens, int T,
		   const int64_t *prev, int n_prev,
		   uint8_t *out_u8)
{
	const int64_t eos = ple->eos_id;
	const int hp = ple->heads / 2; /* 8 */
	const int64_t rps = ple->rows_per_shard;
	const int dim = ple->dim; /* 128 */
	const int64_t m0 = ple->multipliers[0];
	const int64_t m1 = ple->multipliers[1];
	const int64_t m2 = ple->multipliers[2];

	int64_t h0 = eos, h1 = eos;
	if (n_prev == 1) { h1 = prev[0]; }
	else if (n_prev >= 2) { h0 = prev[n_prev - 2]; h1 = prev[n_prev - 1]; }

	for (int t = 0; t < T; t++) {
		int64_t f_m2 = (t == 0) ? h0 : ((t == 1) ? h1 : tokens[t - 2]);
		int64_t f_m1 = (t == 0) ? h1 : tokens[t - 1];
		int64_t s0   = tokens[t];
		bool b1 = (f_m1 == eos);
		int64_t s1 = b1 ? eos : f_m1;
		bool b2 = b1 || (f_m2 == eos);
		int64_t s2 = b2 ? eos : f_m2;

		/* Exact signed 64-bit wrapping multiplication matching numpy int64 overflow */
		uint64_t x2u = ((uint64_t)s0 * (uint64_t)m0) ^ ((uint64_t)s1 * (uint64_t)m1);
		uint64_t x3u = x2u ^ ((uint64_t)s2 * (uint64_t)m2);
		int64_t x2 = (int64_t)x2u;
		int64_t x3 = (int64_t)x3u;

		uint8_t *dst = out_u8 + (size_t)t * (ple->heads * dim);
		for (int h = 0; h < hp; h++) {
			int64_t vs = ple->vocab_sizes[h];
			int64_t r = x2 % vs; if (r < 0) r += vs;
			int64_t row = r + ple->offsets[h];
			memcpy(dst + (size_t)h * dim,
			       ple->shards[row / rps] + (size_t)(row % rps) * dim,
			       (size_t)dim);
		}
		for (int h = 0; h < hp; h++) {
			int64_t vs = ple->vocab_sizes[hp + h];
			int64_t r = x3 % vs; if (r < 0) r += vs;
			int64_t row = r + ple->offsets[hp + h];
			memcpy(dst + (size_t)(hp + h) * dim,
			       ple->shards[row / rps] + (size_t)(row % rps) * dim,
			       (size_t)dim);
		}
	}
}
