/* SPDX-License-Identifier: MIT
 * ggml-gaudi.cpp — Open-Source, Zero-SynapseAI Intel Gaudi2 Backend for ggml / llama.cpp.
 *
 * Powered by libgaudi_open.so (direct /dev/accel/accelN habanalabs driver + 4-DCORE MME +
 * 24-TPC pure-ALU open tpc_llvm kernels + 26-queue Upper-CP .gplan single-CS graph execution).
 */
#include "ggml-gaudi.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include "gaudi_open.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

enum GaudiKernelId {
	GK_CAST_F32_BF16 = 0,
	GK_CAST_BF16_F32,
	GK_CAST_F32_F16,
	GK_CAST_F16_F32,
	GK_CPY_4D,
	GK_BINOP_F32,
	GK_UNARY_F32,
	GK_RMS_NORM_F32,
	GK_SOFTMAX_F32,
	GK_ROPE_F32,
	GK_GET_ROWS,
	GK_SET_ROWS,
	GK_GEMM_F32,
	GK_DEQUANT_Q8_0,
	GK_DEQUANT_Q8_0_4D,
	GK_GEMV_Q8_0,
	GK_DEQUANT_Q4_0,
	GK_GEMV_Q4_0,
	GK_DEQUANT_Q4_K,
	GK_GEMV_Q4_K,
	GK_DEQUANT_Q6_K,
	GK_GEMV_Q6_K,
	GK_DEQUANT_Q5_K,
	GK_GEMV_Q5_K,
	GK_DEQUANT_IQ4_XS,
	GK_GEMV_IQ4_XS,
	GK_QUANT_F32_Q8_0,
	GK_FLASH_ATTN_F32,
	GK_REPEAT_CONCAT_F32,
	GK_COUNT
};

static const char * kKernelNames[GK_COUNT] = {
	"go_cast_f32_bf16",
	"go_cast_bf16_f32",
	"go_cast_f32_f16",
	"go_cast_f16_f32",
	"go_cpy_4d",
	"go_binop_f32",
	"go_unary_f32",
	"go_rms_norm_f32",
	"go_softmax_f32",
	"go_rope_f32",
	"go_get_rows",
	"go_set_rows",
	"go_gemm_f32",
	"go_dequant_q8_0",
	"go_dequant_q8_0_4d",
	"go_gemv_q8_0",
	"go_dequant_q4_0",
	"go_gemv_q4_0",
	"go_dequant_q4_k",
	"go_gemv_q4_k",
	"go_dequant_q6_k",
	"go_gemv_q6_k",
	"go_dequant_q5_k",
	"go_gemv_q5_k",
	"go_dequant_iq4_xs",
	"go_gemv_iq4_xs",
	"go_quant_f32_q8_0",
	"go_flash_attn_f32",
	"go_repeat_concat_f32",
};

struct ggml_gaudi_device_ctx {
	int                  dev_idx = 0;
	std::string          name;
	std::string          desc;
	std::mutex           init_mu;
	go_device_t *        dev = nullptr;
	uint64_t             k_va[GK_COUNT] = { 0 };
	ggml_backend_buffer_type buft;

	go_device_t * ensure_open() {
		std::lock_guard<std::mutex> lk(init_mu);
		if (dev) return dev;
		const char * kdir = getenv("GAUDI_OPEN_KERNELS_DIR");
		dev = go_open(dev_idx, (kdir && kdir[0]) ? kdir : nullptr);
		if (!dev) {
			fprintf(stderr, "ggml-gaudi: go_open(%d) failed: %s\n", dev_idx, go_last_error());
			return nullptr;
		}
		for (int i = 0; i < GK_COUNT; i++) {
			k_va[i] = go_load_kernel(dev, kKernelNames[i]);
			if (!k_va[i]) {
				fprintf(stderr, "ggml-gaudi: failed to load kernel %s: %s\n", kKernelNames[i], go_last_error());
				go_close(dev);
				dev = nullptr;
				return nullptr;
			}
		}
		struct go_device_info info;
		go_get_info(dev, &info);
		desc = info.name;
		return dev;
	}
};

struct ggml_gaudi_buffer_ctx {
	ggml_gaudi_device_ctx * dev_ctx;
	uint64_t                va;
	size_t                  size;
};

struct ggml_gaudi_backend_ctx {
	ggml_gaudi_device_ctx * dev_ctx;
	go_device_t *           dev;
	go_graph_t *            graph;
};

static inline uint32_t f32_bits(float f) {
	uint32_t u;
	memcpy(&u, &f, 4);
	return u;
}

static inline int ggml_to_go_dt_code(enum ggml_type t) {
	switch (t) {
	case GGML_TYPE_F32:  return 0;
	case GGML_TYPE_BF16: return 1;
	case GGML_TYPE_F16:  return 2;
	default:             return -1;
	}
}

static inline enum go_dtype ggml_to_go_dtype(enum ggml_type t) {
	switch (t) {
	case GGML_TYPE_F32:  return GO_DT_FP32;
	case GGML_TYPE_BF16: return GO_DT_BF16;
	case GGML_TYPE_F16:  return GO_DT_FP16;
	case GGML_TYPE_I32:  return GO_DT_INT32;
	case GGML_TYPE_I64:  return GO_DT_INT32;
	default:             return GO_DT_UINT8;
	}
}

static inline size_t ggml_elem_bytes(enum ggml_type t) {
	switch (t) {
	case GGML_TYPE_F32:  return 4;
	case GGML_TYPE_BF16: return 2;
	case GGML_TYPE_F16:  return 2;
	case GGML_TYPE_I32:  return 4;
	default:             return 1;
	}
}

static struct go_tensor_desc td_4d(const ggml_tensor * t) {
	struct go_tensor_desc d;
	memset(&d, 0, sizeof(d));
	d.va = (uint64_t)(uintptr_t)t->data;
	if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0 ||
	    t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q6_K ||
	    t->type == GGML_TYPE_Q5_K || t->type == GGML_TYPE_IQ4_XS) {
		d.dt = GO_DT_UINT8;
		d.dims[0] = (uint32_t)ggml_row_size(t->type, t->ne[0]);
		d.dims[1] = (uint32_t)t->ne[1];
		d.dims[2] = (uint32_t)t->ne[2];
		d.dims[3] = (uint32_t)t->ne[3];
		d.dims[4] = 1;
		d.strides[0] = 1;
		d.strides[1] = (uint64_t)t->nb[1];
		d.strides[2] = (uint64_t)t->nb[2];
		d.strides[3] = (uint64_t)t->nb[3];
		d.strides[4] = d.strides[3] * d.dims[3];
		return d;
	}
	size_t eb = ggml_elem_bytes(t->type);
	d.dt = ggml_to_go_dtype(t->type);
	d.dims[0] = (uint32_t)t->ne[0];
	d.dims[1] = (uint32_t)t->ne[1];
	d.dims[2] = (uint32_t)t->ne[2];
	d.dims[3] = (uint32_t)t->ne[3];
	d.dims[4] = 1;
	d.strides[0] = (uint64_t)(t->nb[0] / eb);
	d.strides[1] = (uint64_t)(t->nb[1] / eb);
	d.strides[2] = (uint64_t)(t->nb[2] / eb);
	d.strides[3] = (uint64_t)(t->nb[3] / eb);
	d.strides[4] = d.strides[3] * d.dims[3];
	return d;
}

static struct go_tensor_desc td_2d(uint64_t va, enum go_dtype dt, uint32_t d0, uint32_t d1) {
	struct go_tensor_desc d;
	memset(&d, 0, sizeof(d));
	d.va = va;
	d.dt = dt;
	d.dims[0] = d0;
	d.dims[1] = d1;
	d.dims[2] = 1;
	d.dims[3] = 1;
	d.dims[4] = 1;
	return d;
}

static struct go_tensor_desc td_4d_contig(uint64_t va, enum go_dtype dt,
					  uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
	struct go_tensor_desc d;
	memset(&d, 0, sizeof(d));
	d.va = va;
	d.dt = dt;
	d.dims[0] = d0;
	d.dims[1] = d1;
	d.dims[2] = d2;
	d.dims[3] = d3;
	d.dims[4] = 1;
	return d;
}

/* ============================================================================
 * Buffer & Buffer Type Implementation
 * ============================================================================ */

static void gaudi_buf_free(ggml_backend_buffer_t buf) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	if (ctx) {
		if (ctx->dev_ctx && ctx->dev_ctx->dev && ctx->va)
			go_free(ctx->dev_ctx->dev, ctx->va);
		delete ctx;
	}
}

static void * gaudi_buf_get_base(ggml_backend_buffer_t buf) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	return (void *)(uintptr_t)ctx->va;
}

static void gaudi_buf_memset_tensor(ggml_backend_buffer_t buf, struct ggml_tensor * tensor,
				    uint8_t value, size_t offset, size_t size) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	uint64_t va = (uint64_t)(uintptr_t)tensor->data + offset;
	go_memset(ctx->dev_ctx->dev, va, value, size);
}

static void gaudi_buf_set_tensor(ggml_backend_buffer_t buf, struct ggml_tensor * tensor,
				 const void * data, size_t offset, size_t size) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	uint64_t va = (uint64_t)(uintptr_t)tensor->data + offset;
	go_memcpy_h2d(ctx->dev_ctx->dev, va, data, size);
}

static void gaudi_buf_get_tensor(ggml_backend_buffer_t buf, const struct ggml_tensor * tensor,
				 void * data, size_t offset, size_t size) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	uint64_t va = (uint64_t)(uintptr_t)tensor->data + offset;
	go_memcpy_d2h(ctx->dev_ctx->dev, data, va, size);
}

static void gaudi_buf_set_tensor_2d(ggml_backend_buffer_t buf, struct ggml_tensor * tensor,
				    const void * data, size_t offset, size_t size,
				    size_t n_copies, size_t stride_tensor, size_t stride_data) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	uint64_t base_va = (uint64_t)(uintptr_t)tensor->data + offset;
	const uint8_t * p = (const uint8_t *)data;
	if (stride_tensor == size && stride_data == size) {
		go_memcpy_h2d(ctx->dev_ctx->dev, base_va, p, size * n_copies);
		return;
	}
	for (size_t i = 0; i < n_copies; i++)
		go_memcpy_h2d(ctx->dev_ctx->dev, base_va + i * stride_tensor, p + i * stride_data, size);
}

static void gaudi_buf_get_tensor_2d(ggml_backend_buffer_t buf, const struct ggml_tensor * tensor,
				    void * data, size_t offset, size_t size,
				    size_t n_copies, size_t stride_tensor, size_t stride_data) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	uint64_t base_va = (uint64_t)(uintptr_t)tensor->data + offset;
	uint8_t * p = (uint8_t *)data;
	if (stride_tensor == size && stride_data == size) {
		go_memcpy_d2h(ctx->dev_ctx->dev, p, base_va, size * n_copies);
		return;
	}
	for (size_t i = 0; i < n_copies; i++)
		go_memcpy_d2h(ctx->dev_ctx->dev, p + i * stride_data, base_va + i * stride_tensor, size);
}

static bool gaudi_buf_cpy_tensor(ggml_backend_buffer_t buf, const struct ggml_tensor * src,
				 struct ggml_tensor * dst) {
	if (!src->buffer || !dst->buffer) return false;
	if (src->buffer->buft != dst->buffer->buft) return false;
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	go_memcpy_d2d(ctx->dev_ctx->dev,
		      (uint64_t)(uintptr_t)dst->data,
		      (uint64_t)(uintptr_t)src->data,
		      ggml_nbytes(src));
	return true;
}

static void gaudi_buf_clear(ggml_backend_buffer_t buf, uint8_t value) {
	auto * ctx = (ggml_gaudi_buffer_ctx *)buf->context;
	go_memset(ctx->dev_ctx->dev, ctx->va, value, ctx->size);
}

static const struct ggml_backend_buffer_i kGaudiBufIface = {
	/* .free_buffer   = */ gaudi_buf_free,
	/* .get_base      = */ gaudi_buf_get_base,
	/* .init_tensor   = */ nullptr,
	/* .memset_tensor = */ gaudi_buf_memset_tensor,
	/* .set_tensor    = */ gaudi_buf_set_tensor,
	/* .get_tensor    = */ gaudi_buf_get_tensor,
	/* .set_tensor_2d = */ gaudi_buf_set_tensor_2d,
	/* .get_tensor_2d = */ gaudi_buf_get_tensor_2d,
	/* .cpy_tensor    = */ gaudi_buf_cpy_tensor,
	/* .clear         = */ gaudi_buf_clear,
	/* .reset         = */ nullptr,
};

static const char * gaudi_buft_get_name(ggml_backend_buffer_type_t buft) {
	auto * dev_ctx = (ggml_gaudi_device_ctx *)buft->context;
	return dev_ctx->name.c_str();
}

static ggml_backend_buffer_t gaudi_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
	auto * dev_ctx = (ggml_gaudi_device_ctx *)buft->context;
	go_device_t * dev = dev_ctx->ensure_open();
	if (!dev) return nullptr;
	uint64_t va = go_malloc(dev, size, 256);
	if (!va) return nullptr;
	auto * ctx = new ggml_gaudi_buffer_ctx{ dev_ctx, va, size };
	return ggml_backend_buffer_init(buft, kGaudiBufIface, ctx, size);
}

static size_t gaudi_buft_get_alignment(ggml_backend_buffer_type_t) { return 256; }
static size_t gaudi_buft_get_max_size(ggml_backend_buffer_type_t)  { return 64ull << 30; }
static bool   gaudi_buft_is_host(ggml_backend_buffer_type_t)       { return false; }

/* ============================================================================
 * Op Support Check & Graph Emitters
 * ============================================================================ */

static bool is_f32_bf16_f16(enum ggml_type t) {
	return t == GGML_TYPE_F32 || t == GGML_TYPE_BF16 || t == GGML_TYPE_F16;
}

static bool is_contig_dim0(const ggml_tensor * t) {
	if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0)
		return t->nb[0] == ggml_type_size(t->type);
	return t->nb[0] == ggml_elem_bytes(t->type);
}

static bool gaudi_supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
	const ggml_tensor * s0 = op->src[0];
	const ggml_tensor * s1 = op->src[1];
	const ggml_tensor * s2 = op->src[2];

	switch (op->op) {
	case GGML_OP_NONE:
	case GGML_OP_RESHAPE:
	case GGML_OP_VIEW:
	case GGML_OP_PERMUTE:
	case GGML_OP_TRANSPOSE:
		return true;

	case GGML_OP_CPY:
		if (s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_Q8_0 &&
		    is_contig_dim0(s0) && is_contig_dim0(op) && (op->ne[0] % 32 == 0) &&
		    s0->ne[0] == op->ne[0] && s0->ne[1] == op->ne[1] &&
		    s0->ne[2] == op->ne[2] && s0->ne[3] == op->ne[3])
			return true;
		/* fallthrough */
	case GGML_OP_CONT:
	case GGML_OP_DUP:
		return s0 && is_f32_bf16_f16(s0->type) && is_f32_bf16_f16(op->type) && is_contig_dim0(op);

	case GGML_OP_ADD:
	case GGML_OP_SUB:
	case GGML_OP_MUL:
	case GGML_OP_DIV:
		return s0 && s1 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
		       op->type == GGML_TYPE_F32 && is_contig_dim0(s0) && is_contig_dim0(s1) && is_contig_dim0(op);

	case GGML_OP_SCALE:
	case GGML_OP_SQR:
	case GGML_OP_SQRT:
	case GGML_OP_CLAMP:
		return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
		       ggml_is_contiguous(s0) && ggml_is_contiguous(op);

	case GGML_OP_UNARY: {
		if (!s0 || s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
		if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(op)) return false;
		enum ggml_unary_op uop = ggml_get_unary_op(op);
		return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU ||
		       uop == GGML_UNARY_OP_RELU || uop == GGML_UNARY_OP_SIGMOID ||
		       uop == GGML_UNARY_OP_TANH || uop == GGML_UNARY_OP_NEG ||
		       uop == GGML_UNARY_OP_ABS  || uop == GGML_UNARY_OP_EXP;
	}

	case GGML_OP_GLU: {
		if (!s0 || s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
		if (s1 && (s1->type != GGML_TYPE_F32 || !is_contig_dim0(s1))) return false;
		if (!is_contig_dim0(s0) || !is_contig_dim0(op)) return false;
		if (!s1 && (!ggml_is_contiguous(s0) || !ggml_is_contiguous(op))) return false;
		enum ggml_glu_op gop = ggml_get_glu_op(op);
		return gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_GEGLU || gop == GGML_GLU_OP_REGLU;
	}

	case GGML_OP_RMS_NORM:
	case GGML_OP_NORM:
		return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
		       ggml_is_contiguous(s0) && ggml_is_contiguous(op);

	case GGML_OP_SOFT_MAX:
		if (!s0 || s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
		if (!is_contig_dim0(s0) || !is_contig_dim0(op)) return false;
		if (s2 != nullptr) return false; /* sinks not yet implemented */
		if (s1 && !(s1->type == GGML_TYPE_F32 || s1->type == GGML_TYPE_F16)) return false;
		if (s1 && !is_contig_dim0(s1)) return false;
		return true;

	case GGML_OP_ROPE: {
		if (!s0 || !s1 || s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
		if (s1->type != GGML_TYPE_I32) return false;
		if (!is_contig_dim0(s0) || !is_contig_dim0(op)) return false;
		if (s2 && s2->type != GGML_TYPE_F32) return false;
		if (op->op_params[15] != 0) return false; /* n_offs not yet supported */
		int mode = op->op_params[2];
		/* Support standard (0) and NEOX (2) RoPE */
		return (mode == 0 || mode == GGML_ROPE_TYPE_NEOX);
	}

	case GGML_OP_GET_ROWS:
		if (!s0 || !s1 || s1->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) return false;
		if (!is_contig_dim0(s0) || !is_contig_dim0(op)) return false;
		if ((s0->type == GGML_TYPE_Q4_K || s0->type == GGML_TYPE_Q6_K ||
		     s0->type == GGML_TYPE_Q5_K || s0->type == GGML_TYPE_IQ4_XS) && (s0->ne[0] % 256 != 0))
			return false;
		return s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_BF16 ||
		       s0->type == GGML_TYPE_F16 || s0->type == GGML_TYPE_Q8_0 ||
		       s0->type == GGML_TYPE_Q4_0 || s0->type == GGML_TYPE_Q4_K ||
		       s0->type == GGML_TYPE_Q6_K || s0->type == GGML_TYPE_Q5_K ||
		       s0->type == GGML_TYPE_IQ4_XS;

	case GGML_OP_FLASH_ATTN_EXT: {
		const ggml_tensor * mask = op->src[3];
		const ggml_tensor * sinks = op->src[4];
		if (!s0 || !s1 || !s2 || sinks != nullptr) return false;
		if (s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
		const bool kv_ok = (is_f32_bf16_f16(s1->type) ||
				    (s1->type == GGML_TYPE_Q8_0 && (s0->ne[0] % 32 == 0))) &&
				   (s1->type == s2->type);
		if (!kv_ok) return false;
		if (s0->ne[0] != s1->ne[0] || s0->ne[0] != s2->ne[0] || s0->ne[0] > 256) return false;
		if (!is_contig_dim0(s0) || !is_contig_dim0(s1) || !is_contig_dim0(s2) || !is_contig_dim0(op)) return false;
		if (mask && !(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32)) return false;
		if (mask && !is_contig_dim0(mask)) return false;
		return true;
	}

	case GGML_OP_SET_ROWS:
		if (!s0 || !s1 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_I64) return false;
		if (!is_f32_bf16_f16(op->type) && !(op->type == GGML_TYPE_Q8_0 && (s0->ne[0] % 32 == 0))) return false;
		return is_contig_dim0(s0) && is_contig_dim0(op);

	case GGML_OP_REPEAT:
		return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
		       is_contig_dim0(s0) && is_contig_dim0(op);

	case GGML_OP_CONCAT:
		return s0 && s1 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
		       op->type == GGML_TYPE_F32 && is_contig_dim0(s0) && is_contig_dim0(s1) && is_contig_dim0(op);

	case GGML_OP_MUL_MAT: {
		if (!s0 || !s1 || s1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
		if (!is_contig_dim0(s1) || !is_contig_dim0(op)) return false;
		if (s0->type == GGML_TYPE_Q8_0 || s0->type == GGML_TYPE_Q4_0)
			return is_contig_dim0(s0) && (s0->ne[0] % 32 == 0);
		if (s0->type == GGML_TYPE_Q4_K || s0->type == GGML_TYPE_Q6_K ||
		    s0->type == GGML_TYPE_Q5_K || s0->type == GGML_TYPE_IQ4_XS)
			return is_contig_dim0(s0) && (s0->ne[0] % 256 == 0);
		return is_f32_bf16_f16(s0->type);
	}

	default:
		return false;
	}
}

static go_sig_t emit_cast_2d(ggml_gaudi_backend_ctx * ctx, go_sig_t dep,
			     uint64_t src_va, enum go_dtype src_dt,
			     uint64_t dst_va, enum go_dtype dst_dt,
			     uint32_t ne0, uint32_t rows,
			     uint64_t scales_va = 0) {
	int kid = -1;
	if (src_dt == GO_DT_FP32 && dst_dt == GO_DT_BF16)      kid = GK_CAST_F32_BF16;
	else if (src_dt == GO_DT_BF16 && dst_dt == GO_DT_FP32) kid = GK_CAST_BF16_F32;
	else if (src_dt == GO_DT_FP32 && dst_dt == GO_DT_FP16) kid = GK_CAST_F32_F16;
	else if (src_dt == GO_DT_FP16 && dst_dt == GO_DT_FP32) kid = GK_CAST_F16_F32;
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = td_2d(src_va, src_dt, ne0, rows);
	op.tensors[1] = td_2d(dst_va, dst_dt, ne0, rows);
	op.n_tensors = 2;
	op.srf[0] = ne0;
	if (kid == GK_CAST_F32_F16) {
		op.tensors[2] = td_2d(scales_va ? scales_va : dst_va, GO_DT_FP32, 1, rows);
		op.n_tensors = 3;
		op.srf[1] = scales_va ? 1u : 0u;
	}
	op.grid[0] = rows;
	op.grid[1] = 1;
	return go_emit_tpc(ctx->graph, ctx->dev_ctx->k_va[kid], &op, &dep, dep.target ? 1 : 0);
}

static struct go_tensor_desc td_flat_strided(const ggml_tensor * t, uint32_t st_out[4]) {
	size_t eb = ggml_elem_bytes(t->type);
	st_out[0] = (uint32_t)(t->nb[0] / eb);
	st_out[1] = (uint32_t)(t->nb[1] / eb);
	st_out[2] = (uint32_t)(t->nb[2] / eb);
	st_out[3] = (uint32_t)(t->nb[3] / eb);
	uint64_t max_off = (uint64_t)(t->ne[0] - 1) * st_out[0] +
			   (uint64_t)(t->ne[1] - 1) * st_out[1] +
			   (uint64_t)(t->ne[2] - 1) * st_out[2] +
			   (uint64_t)(t->ne[3] - 1) * st_out[3] + 1;
	uint32_t rows = (uint32_t)((max_off + 65535ull) >> 16);
	if (rows == 0) rows = 1;
	return td_2d((uint64_t)(uintptr_t)t->data, ggml_to_go_dtype(t->type), 65536u, rows);
}

static go_sig_t emit_node(ggml_gaudi_backend_ctx * ctx, struct ggml_tensor * node, go_sig_t dep) {
	go_graph_t * g = ctx->graph;
	go_device_t * dev = ctx->dev;
	const uint64_t * kva = ctx->dev_ctx->k_va;
	const ggml_tensor * s0 = node->src[0];
	const ggml_tensor * s1 = node->src[1];
	const ggml_tensor * s2 = node->src[2];

	if (ggml_nelements(node) == 0) return dep;
	/* Safe to reuse transient scratch across sequential nodes: every node waits on dep! */
	go_scratch_reset(dev);

	switch (node->op) {
	case GGML_OP_NONE:
	case GGML_OP_RESHAPE:
	case GGML_OP_VIEW:
	case GGML_OP_PERMUTE:
	case GGML_OP_TRANSPOSE:
		return dep;

	case GGML_OP_CPY:
	case GGML_OP_CONT:
	case GGML_OP_DUP: {
		if (node->op == GGML_OP_CPY && s0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_Q8_0) {
			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = td_4d(s0);
			op.tensors[1] = td_4d(s0);
			op.tensors[2] = td_4d(node);
			op.n_tensors = 3;
			op.srf[0] = (uint32_t)s0->ne[0]; op.srf[1] = (uint32_t)s0->ne[1];
			op.srf[2] = (uint32_t)s0->ne[2]; op.srf[3] = (uint32_t)s0->ne[3];
			op.srf[4] = 1u; op.srf[5] = 1u; op.srf[6] = 0u; /* use_ids = 0 */
			op.grid[0] = (uint32_t)(s0->ne[1] * s0->ne[2] * s0->ne[3]);
			op.grid[1] = 1;
			return go_emit_tpc(g, kva[GK_QUANT_F32_Q8_0], &op, &dep, dep.target ? 1 : 0);
		}
		int sdt = ggml_to_go_dt_code(s0->type);
		int ddt = ggml_to_go_dt_code(node->type);
		uint32_t d0 = (uint32_t)node->ne[0], d1 = (uint32_t)node->ne[1],
			 d2 = (uint32_t)node->ne[2], d3 = (uint32_t)node->ne[3];
		const bool same_shape = (s0->ne[0] == node->ne[0] && s0->ne[1] == node->ne[1] &&
					 s0->ne[2] == node->ne[2] && s0->ne[3] == node->ne[3]);
		/* Fast path: reshaped CPY where both src and dst are contiguous */
		if (node->op == GGML_OP_CPY && !same_shape &&
		    ggml_is_contiguous(s0) && ggml_is_contiguous(node)) {
			uint64_t n = (uint64_t)ggml_nelements(node);
			uint32_t cols = (n >= 256) ? 256u : (uint32_t)n;
			uint32_t rows = (uint32_t)(n / cols);
			if (rows * cols != n) { cols = (uint32_t)n; rows = 1; }
			if (sdt == 0 && ddt == 1)
				return emit_cast_2d(ctx, dep, (uint64_t)(uintptr_t)s0->data, GO_DT_FP32,
						    (uint64_t)(uintptr_t)node->data, GO_DT_BF16, cols, rows);
			if (sdt == 1 && ddt == 0)
				return emit_cast_2d(ctx, dep, (uint64_t)(uintptr_t)s0->data, GO_DT_BF16,
						    (uint64_t)(uintptr_t)node->data, GO_DT_FP32, cols, rows);
			if (sdt == 0 && ddt == 2)
				return emit_cast_2d(ctx, dep, (uint64_t)(uintptr_t)s0->data, GO_DT_FP32,
						    (uint64_t)(uintptr_t)node->data, GO_DT_FP16, cols, rows);
			if (sdt == 2 && ddt == 0)
				return emit_cast_2d(ctx, dep, (uint64_t)(uintptr_t)s0->data, GO_DT_FP16,
						    (uint64_t)(uintptr_t)node->data, GO_DT_FP32, cols, rows);
			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = td_4d_contig((uint64_t)(uintptr_t)s0->data, ggml_to_go_dtype(s0->type), cols, rows, 1, 1);
			op.tensors[1] = td_4d_contig((uint64_t)(uintptr_t)node->data, ggml_to_go_dtype(node->type), cols, rows, 1, 1);
			op.n_tensors = 2;
			op.srf[0] = cols; op.srf[1] = rows; op.srf[2] = 1; op.srf[3] = 1;
			op.srf[4] = (uint32_t)sdt; op.srf[5] = (uint32_t)ddt; op.srf[6] = 1;
			op.grid[0] = rows; op.grid[1] = 1;
			return go_emit_tpc(g, kva[GK_CPY_4D], &op, &dep, dep.target ? 1 : 0);
		}
		/* Reshaped CPY into a non-contiguous (permuted) dst: stage via contiguous F32 scratch */
		if (!same_shape && !ggml_is_contiguous(node)) {
			uint64_t tmp = go_scratch_alloc(dev, (size_t)ggml_nelements(node) * 4, 256);
			uint32_t st[4] = {1, 0, 0, 0};
			struct go_tpc_op op1;
			memset(&op1, 0, sizeof(op1));
			bool c0 = is_contig_dim0(s0);
			op1.tensors[0] = c0 ? td_4d(s0) : td_flat_strided(s0, st);
			op1.tensors[1] = td_4d_contig(tmp, GO_DT_FP32, (uint32_t)s0->ne[0], (uint32_t)s0->ne[1],
						      (uint32_t)s0->ne[2], (uint32_t)s0->ne[3]);
			op1.n_tensors = 2;
			op1.srf[0] = (uint32_t)s0->ne[0]; op1.srf[1] = (uint32_t)s0->ne[1];
			op1.srf[2] = (uint32_t)s0->ne[2]; op1.srf[3] = (uint32_t)s0->ne[3];
			op1.srf[4] = (uint32_t)sdt; op1.srf[5] = 0; op1.srf[6] = c0 ? 1u : 0u;
			op1.srf[7] = st[0]; op1.srf[8] = st[1]; op1.srf[9] = st[2]; op1.srf[10] = st[3];
			op1.grid[0] = (uint32_t)(s0->ne[1] * s0->ne[2] * s0->ne[3]);
			op1.grid[1] = 1;
			go_sig_t s = go_emit_tpc(g, kva[GK_CPY_4D], &op1, &dep, dep.target ? 1 : 0);
			struct go_tpc_op op2;
			memset(&op2, 0, sizeof(op2));
			op2.tensors[0] = td_4d_contig(tmp, GO_DT_FP32, d0, d1, d2, d3);
			op2.tensors[1] = td_4d(node);
			op2.n_tensors = 2;
			op2.srf[0] = d0; op2.srf[1] = d1; op2.srf[2] = d2; op2.srf[3] = d3;
			op2.srf[4] = 0; op2.srf[5] = (uint32_t)ddt; op2.srf[6] = 1u;
			op2.grid[0] = d1 * d2 * d3;
			op2.grid[1] = 1;
			return go_emit_tpc(g, kva[GK_CPY_4D], &op2, &s, 1);
		}
		/* General 4D strided copy/cast */
		uint32_t st[4] = {1, 0, 0, 0};
		bool c0 = is_contig_dim0(s0);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = c0 ? td_4d(s0) : td_flat_strided(s0, st);
		op.tensors[1] = td_4d(node);
		op.n_tensors = 2;
		/* If CPY has different shape into contiguous dst, map via src dims into flat contig dst */
		if (!same_shape) {
			d0 = (uint32_t)s0->ne[0]; d1 = (uint32_t)s0->ne[1];
			d2 = (uint32_t)s0->ne[2]; d3 = (uint32_t)s0->ne[3];
			op.tensors[1] = td_4d_contig((uint64_t)(uintptr_t)node->data, ggml_to_go_dtype(node->type), d0, d1, d2, d3);
		}
		op.srf[0] = d0; op.srf[1] = d1; op.srf[2] = d2; op.srf[3] = d3;
		op.srf[4] = (uint32_t)sdt;
		op.srf[5] = (uint32_t)ddt;
		op.srf[6] = c0 ? 1u : 0u;
		op.srf[7] = st[0]; op.srf[8] = st[1]; op.srf[9] = st[2]; op.srf[10] = st[3];
		op.grid[0] = d1 * d2 * d3;
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_CPY_4D], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_ADD:
	case GGML_OP_SUB:
	case GGML_OP_MUL:
	case GGML_OP_DIV: {
		uint32_t code = (node->op == GGML_OP_ADD) ? 0u :
				(node->op == GGML_OP_SUB) ? 1u :
				(node->op == GGML_OP_MUL) ? 2u : 3u;
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_4d(s0);
		op.tensors[1] = td_4d(s1);
		op.tensors[2] = td_4d(node);
		op.n_tensors = 3;
		op.srf[0] = (uint32_t)node->ne[0]; op.srf[1] = (uint32_t)node->ne[1];
		op.srf[2] = (uint32_t)node->ne[2]; op.srf[3] = (uint32_t)node->ne[3];
		op.srf[4] = (uint32_t)s1->ne[0];   op.srf[5] = (uint32_t)s1->ne[1];
		op.srf[6] = (uint32_t)s1->ne[2];   op.srf[7] = (uint32_t)s1->ne[3];
		op.srf[8] = code;
		op.grid[0] = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_BINOP_F32], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_SCALE:
	case GGML_OP_SQR:
	case GGML_OP_SQRT:
	case GGML_OP_CLAMP:
	case GGML_OP_UNARY: {
		uint32_t code = 0, p0 = 0, p1 = 0;
		if (node->op == GGML_OP_SCALE) {
			code = 0;
			p0 = (uint32_t)node->op_params[0];
			p1 = (uint32_t)node->op_params[1];
		} else if (node->op == GGML_OP_SQR) {
			code = 8;
		} else if (node->op == GGML_OP_SQRT) {
			code = 9;
		} else if (node->op == GGML_OP_CLAMP) {
			code = 11;
			p0 = (uint32_t)node->op_params[0];
			p1 = (uint32_t)node->op_params[1];
		} else {
			switch (ggml_get_unary_op(node)) {
			case GGML_UNARY_OP_SILU:    code = 1;  break;
			case GGML_UNARY_OP_GELU:    code = 2;  break;
			case GGML_UNARY_OP_RELU:    code = 3;  break;
			case GGML_UNARY_OP_SIGMOID: code = 4;  break;
			case GGML_UNARY_OP_TANH:    code = 5;  break;
			case GGML_UNARY_OP_NEG:     code = 6;  break;
			case GGML_UNARY_OP_ABS:     code = 7;  break;
			case GGML_UNARY_OP_EXP:     code = 10; break;
			default: code = 1; break;
			}
		}
		uint32_t d0 = (uint32_t)node->ne[0];
		uint32_t rows = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_2d((uint64_t)(uintptr_t)s0->data, GO_DT_FP32, d0, rows);
		op.tensors[1] = td_2d((uint64_t)(uintptr_t)node->data, GO_DT_FP32, d0, rows);
		op.n_tensors = 2;
		op.srf[0] = d0; op.srf[1] = code; op.srf[2] = p0; op.srf[3] = p1; op.srf[4] = 0;
		op.grid[0] = rows; op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_UNARY_F32], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_GLU: {
		enum ggml_glu_op gop = ggml_get_glu_op(node);
		int swapped = node->op_params[1];
		if (s1 != nullptr) {
			uint32_t code = (gop == GGML_GLU_OP_SWIGLU) ? 4u :
					(gop == GGML_GLU_OP_GEGLU)  ? 5u : 6u;
			const ggml_tensor * ga = swapped ? s1 : s0;
			const ggml_tensor * up = swapped ? s0 : s1;
			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = td_4d(ga);
			op.tensors[1] = td_4d(up);
			op.tensors[2] = td_4d(node);
			op.n_tensors = 3;
			op.srf[0] = (uint32_t)node->ne[0]; op.srf[1] = (uint32_t)node->ne[1];
			op.srf[2] = (uint32_t)node->ne[2]; op.srf[3] = (uint32_t)node->ne[3];
			op.srf[4] = (uint32_t)up->ne[0];   op.srf[5] = (uint32_t)up->ne[1];
			op.srf[6] = (uint32_t)up->ne[2];   op.srf[7] = (uint32_t)up->ne[3];
			op.srf[8] = code;
			op.grid[0] = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
			op.grid[1] = 1;
			return go_emit_tpc(g, kva[GK_BINOP_F32], &op, &dep, dep.target ? 1 : 0);
		} else {
			uint32_t code = (gop == GGML_GLU_OP_SWIGLU) ? 12u :
					(gop == GGML_GLU_OP_GEGLU)  ? 13u : 14u;
			uint32_t d0 = (uint32_t)node->ne[0];
			uint32_t rows = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = td_2d((uint64_t)(uintptr_t)s0->data, GO_DT_FP32, (uint32_t)s0->ne[0], rows);
			op.tensors[1] = td_2d((uint64_t)(uintptr_t)node->data, GO_DT_FP32, d0, rows);
			op.n_tensors = 2;
			op.srf[0] = d0; op.srf[1] = code; op.srf[2] = 0; op.srf[3] = 0; op.srf[4] = (uint32_t)swapped;
			op.grid[0] = rows; op.grid[1] = 1;
			return go_emit_tpc(g, kva[GK_UNARY_F32], &op, &dep, dep.target ? 1 : 0);
		}
	}

	case GGML_OP_RMS_NORM:
	case GGML_OP_NORM: {
		uint32_t ne0 = (uint32_t)node->ne[0];
		uint32_t rows = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_2d((uint64_t)(uintptr_t)s0->data, GO_DT_FP32, ne0, rows);
		op.tensors[1] = td_2d((uint64_t)(uintptr_t)node->data, GO_DT_FP32, ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0;
		op.srf[1] = (uint32_t)node->op_params[0]; /* eps bits */
		op.srf[2] = (node->op == GGML_OP_NORM) ? 1u : 0u;
		op.grid[0] = rows;
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_RMS_NORM_F32], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_SOFT_MAX: {
		float scale = 1.0f, max_bias = 0.0f;
		memcpy(&scale,    (const uint8_t *)node->op_params + 0, 4);
		memcpy(&max_bias, (const uint8_t *)node->op_params + 4, 4);
		uint32_t n_head = (uint32_t)node->ne[2];
		uint32_t n_head_log2 = 1u << (uint32_t)floor(log2((double)n_head));
		float m0 = powf(2.0f, -max_bias / (float)n_head_log2);
		float m1 = powf(2.0f, -max_bias / (float)(2u * n_head_log2));

		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_4d(s0);
		op.tensors[1] = s1 ? td_4d(s1) : td_4d(s0);
		op.tensors[2] = td_4d(node);
		op.n_tensors = 3;
		op.srf[0] = (uint32_t)node->ne[0]; op.srf[1] = (uint32_t)node->ne[1];
		op.srf[2] = (uint32_t)node->ne[2]; op.srf[3] = (uint32_t)node->ne[3];
		op.srf[4] = s1 ? (uint32_t)s1->ne[2] : 1u;
		op.srf[5] = s1 ? (uint32_t)s1->ne[3] : 1u;
		op.srf[6] = !s1 ? 0u : (s1->type == GGML_TYPE_F32 ? 1u : 2u);
		op.srf[7] = f32_bits(scale);
		op.srf[8] = f32_bits(max_bias);
		op.srf[9] = n_head_log2;
		op.srf[10] = f32_bits(m0);
		op.srf[11] = f32_bits(m1);
		op.grid[0] = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_SOFTMAX_F32], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_ROPE: {
		const int32_t * params = (const int32_t *)node->op_params;
		int n_dims = params[1];
		int mode   = params[2];
		int n_ctx_orig = params[4];
		float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
		memcpy(&freq_base,   &params[5],  4);
		memcpy(&freq_scale,  &params[6],  4);
		memcpy(&ext_factor,  &params[7],  4);
		memcpy(&attn_factor, &params[8],  4);
		memcpy(&beta_fast,   &params[9],  4);
		memcpy(&beta_slow,   &params[10], 4);
		float corr_dims[2] = { 0.0f, 0.0f };
		if (ext_factor != 0.0f)
			ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims);

		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_4d(s0);
		op.tensors[1] = td_4d(s1);
		op.tensors[2] = s2 ? td_4d(s2) : td_4d(s1);
		op.tensors[3] = td_4d(node);
		op.n_tensors = 4;
		op.srf[0] = (uint32_t)node->ne[0]; op.srf[1] = (uint32_t)node->ne[1];
		op.srf[2] = (uint32_t)node->ne[2]; op.srf[3] = (uint32_t)node->ne[3];
		op.srf[4] = (uint32_t)n_dims;
		op.srf[5] = (uint32_t)mode;
		op.srf[6] = f32_bits(freq_base);
		op.srf[7] = f32_bits(freq_scale);
		op.srf[8] = f32_bits(ext_factor);
		op.srf[9] = f32_bits(attn_factor);
		op.srf[10] = f32_bits(corr_dims[0]);
		op.srf[11] = f32_bits(corr_dims[1]);
		op.srf[12] = s2 ? 1u : 0u;
		op.grid[0] = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_ROPE_F32], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_GET_ROWS: {
		int stype = (s0->type == GGML_TYPE_F32)    ? 0 :
			    (s0->type == GGML_TYPE_BF16)   ? 1 :
			    (s0->type == GGML_TYPE_F16)    ? 2 :
			    (s0->type == GGML_TYPE_Q8_0)   ? 3 :
			    (s0->type == GGML_TYPE_Q4_0)   ? 4 :
			    (s0->type == GGML_TYPE_Q4_K)   ? 5 :
			    (s0->type == GGML_TYPE_Q6_K)   ? 6 :
			    (s0->type == GGML_TYPE_Q5_K)   ? 7 : 8;
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		if (stype >= 3) {
			uint32_t rbytes = (uint32_t)ggml_row_size(s0->type, s0->ne[0]);
			uint32_t tot_rows = (uint32_t)(s0->ne[1] * s0->ne[2] * s0->ne[3]);
			op.tensors[0] = td_2d((uint64_t)(uintptr_t)s0->data, GO_DT_UINT8, rbytes, tot_rows);
			op.tensors[0].strides[0] = 1;
			op.tensors[0].strides[1] = (uint64_t)s0->nb[1];
		} else {
			op.tensors[0] = td_4d(s0);
		}
		op.tensors[1] = td_4d(s1);
		op.tensors[2] = td_4d(node);
		op.n_tensors = 3;
		op.srf[0] = (uint32_t)node->ne[0];
		op.srf[1] = (uint32_t)node->ne[1];
		op.srf[2] = (uint32_t)node->ne[2];
		op.srf[3] = (uint32_t)s0->ne[2];
		op.srf[4] = (uint32_t)s0->ne[3];
		op.srf[5] = (uint32_t)stype;
		op.srf[6] = (uint32_t)ggml_row_size(s0->type, s0->ne[0]);
		op.srf[7] = (uint32_t)s0->ne[1];
		op.grid[0] = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_GET_ROWS], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_SET_ROWS: {
		if (s0->ne[1] == 0 || s0->ne[2] == 0 || s0->ne[3] == 0) return dep;
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_4d(s0);
		/* View i64 row_ids [ne1, id2, id3] as i32 [2, ne1, id2, id3] */
		struct go_tensor_desc id_td;
		memset(&id_td, 0, sizeof(id_td));
		id_td.va = (uint64_t)(uintptr_t)s1->data;
		id_td.dt = GO_DT_INT32;
		id_td.dims[0] = 2;
		id_td.dims[1] = (uint32_t)s1->ne[0];
		id_td.dims[2] = (uint32_t)s1->ne[1];
		id_td.dims[3] = (uint32_t)s1->ne[2];
		id_td.dims[4] = 1;
		id_td.strides[0] = 1;
		id_td.strides[1] = (uint64_t)(s1->nb[0] / 4);
		id_td.strides[2] = (uint64_t)(s1->nb[1] / 4);
		id_td.strides[3] = (uint64_t)(s1->nb[2] / 4);
		id_td.strides[4] = id_td.strides[3] * id_td.dims[3];
		op.tensors[1] = id_td;
		op.tensors[2] = td_4d(node);
		op.n_tensors = 3;
		op.srf[0] = (uint32_t)s0->ne[0]; op.srf[1] = (uint32_t)s0->ne[1];
		op.srf[2] = (uint32_t)s0->ne[2]; op.srf[3] = (uint32_t)s0->ne[3];
		op.srf[4] = (uint32_t)s1->ne[1]; op.srf[5] = (uint32_t)s1->ne[2];
		if (node->type == GGML_TYPE_Q8_0) {
			op.srf[6] = 1u; /* use_ids = 1 */
			op.grid[0] = (uint32_t)(s0->ne[1] * s0->ne[2] * s0->ne[3]);
			op.grid[1] = 1;
			return go_emit_tpc(g, kva[GK_QUANT_F32_Q8_0], &op, &dep, dep.target ? 1 : 0);
		}
		op.srf[6] = (uint32_t)ggml_to_go_dt_code(node->type);
		op.grid[0] = (uint32_t)(s0->ne[1] * s0->ne[2] * s0->ne[3]);
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_SET_ROWS], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_REPEAT:
	case GGML_OP_CONCAT: {
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_4d(s0);
		op.tensors[1] = s1 ? td_4d(s1) : td_4d(s0);
		op.tensors[2] = td_4d(node);
		op.n_tensors = 3;
		op.srf[0] = (uint32_t)node->ne[0]; op.srf[1] = (uint32_t)node->ne[1];
		op.srf[2] = (uint32_t)node->ne[2]; op.srf[3] = (uint32_t)node->ne[3];
		op.srf[4] = (uint32_t)s0->ne[0];   op.srf[5] = (uint32_t)s0->ne[1];
		op.srf[6] = (uint32_t)s0->ne[2];   op.srf[7] = (uint32_t)s0->ne[3];
		op.srf[8] = (node->op == GGML_OP_CONCAT) ? 1u : 0u;
		op.srf[9] = (node->op == GGML_OP_CONCAT) ? (uint32_t)node->op_params[0] : 0u;
		op.grid[0] = (uint32_t)(node->ne[1] * node->ne[2] * node->ne[3]);
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_REPEAT_CONCAT_F32], &op, &dep, dep.target ? 1 : 0);
	}

	case GGML_OP_FLASH_ATTN_EXT: {
		const ggml_tensor * mask = node->src[3];
		float scale = 1.0f, max_bias = 0.0f, softcap = 0.0f;
		memcpy(&scale,    (const uint8_t *)node->op_params + 0, 4);
		memcpy(&max_bias, (const uint8_t *)node->op_params + 4, 4);
		memcpy(&softcap,  (const uint8_t *)node->op_params + 8, 4);
		uint32_t D      = (uint32_t)s0->ne[0];
		uint32_t T_q    = (uint32_t)s0->ne[1];
		uint32_t n_q    = (uint32_t)s0->ne[2];
		uint32_t B      = (uint32_t)s0->ne[3];
		uint32_t kv_len = (uint32_t)s1->ne[1];
		uint32_t n_kv   = (uint32_t)s1->ne[2];
		uint32_t n_head_log2 = 1u << (uint32_t)floor(log2((double)n_q));
		float m0 = powf(2.0f, -max_bias / (float)n_head_log2);
		float m1 = powf(2.0f, -max_bias / (float)(2u * n_head_log2));

		go_sig_t cur_dep = dep;
		uint64_t k_bf_va = 0, v_bf_va = 0;

		/* v0.3 Fast Path 1: Vectorized 24-TPC 4D Q8_0 -> BF16 KV dequantization (O(S) once, <50 us!)
		 * Eliminates O(S^2) scalar Q8_0 inner-loop dequantization in prefill & GQA decode! */
		if (s1->type == GGML_TYPE_Q8_0 && s2->type == GGML_TYPE_Q8_0 && (D % 32u == 0u) &&
		    (T_q > 1u || n_q > n_kv)) {
			size_t kv_bf_bytes = (size_t)D * kv_len * n_kv * B * 2u;
			k_bf_va = go_scratch_alloc(dev, kv_bf_bytes, 256);
			v_bf_va = go_scratch_alloc(dev, kv_bf_bytes, 256);
			if (k_bf_va && v_bf_va) {
				struct go_tpc_op dq;
				memset(&dq, 0, sizeof(dq));
				dq.tensors[0] = td_4d(s1);
				dq.tensors[1] = td_4d_contig(k_bf_va, GO_DT_BF16, D, kv_len, n_kv, B);
				dq.n_tensors = 2;
				dq.srf[0] = D; dq.srf[1] = kv_len; dq.srf[2] = n_kv; dq.srf[3] = B;
				dq.grid[0] = kv_len * n_kv * B; dq.grid[1] = 1;
				cur_dep = go_emit_tpc(g, kva[GK_DEQUANT_Q8_0_4D], &dq,
						      cur_dep.target ? &cur_dep : nullptr,
						      cur_dep.target ? 1 : 0);

				dq.tensors[0] = td_4d(s2);
				dq.tensors[1] = td_4d_contig(v_bf_va, GO_DT_BF16, D, kv_len, n_kv, B);
				cur_dep = go_emit_tpc(g, kva[GK_DEQUANT_Q8_0_4D], &dq, &cur_dep, 1);
			} else {
				k_bf_va = v_bf_va = 0;
			}
		}

		/* v0.3 Fast Path 2: 4-DCORE MME-Tiled 48 MiB SRAM Prefill FlashAttention-2!
		 * Handles BF16, F16, and vectorized-dequanted Q8_0 KV caches with optional F32/F16 mask! */
		const bool can_mme_fa2 =
			(B == 1u) && (T_q >= 32u) && (kv_len >= 32u) &&
			(max_bias == 0.0f) && (softcap == 0.0f) &&
			(D == 64u || D == 128u || D == 256u) &&
			(n_kv > 0u) && (n_q % n_kv == 0u) &&
			ggml_is_contiguous(node) &&
			(s0->type == GGML_TYPE_F32) &&
			(!mask || ((mask->type == GGML_TYPE_F32 || mask->type == GGML_TYPE_F16) &&
				   mask->ne[2] == 1 && mask->ne[3] == 1 && is_contig_dim0(mask))) &&
			((k_bf_va && v_bf_va) ||
			 (s1->type == GGML_TYPE_BF16 && s2->type == GGML_TYPE_BF16) ||
			 (s1->type == GGML_TYPE_F16  && s2->type == GGML_TYPE_F16));

		if (can_mme_fa2) {
			uint64_t q_va = (uint64_t)(uintptr_t)s0->data;
			int q_head_major = 1;
			const bool q_is_hm = (s0->nb[0] == 4 &&
					      s0->nb[1] == (size_t)D * 4 &&
					      s0->nb[2] == (size_t)D * T_q * 4);
			const bool q_is_tm = (s0->nb[0] == 4 &&
					      s0->nb[2] == (size_t)D * 4 &&
					      s0->nb[1] == (size_t)D * n_q * 4);
			bool q_ok = true;
			if (q_is_hm) {
				q_head_major = 1;
			} else if (q_is_tm) {
				q_head_major = 0;
			} else {
				uint64_t q_tmp = go_scratch_alloc(dev, (size_t)D * T_q * n_q * 4u, 256);
				if (q_tmp) {
					struct go_tpc_op cpy_q;
					memset(&cpy_q, 0, sizeof(cpy_q));
					cpy_q.tensors[0] = td_4d(s0);
					cpy_q.tensors[1] = td_4d_contig(q_tmp, GO_DT_FP32, D, T_q, n_q, 1);
					cpy_q.n_tensors = 2;
					cpy_q.srf[0] = D; cpy_q.srf[1] = T_q; cpy_q.srf[2] = n_q; cpy_q.srf[3] = 1;
					cpy_q.srf[4] = 0; cpy_q.srf[5] = 0; cpy_q.srf[6] = 1;
					cpy_q.grid[0] = T_q * n_q; cpy_q.grid[1] = 1;
					cur_dep = go_emit_tpc(g, kva[GK_CPY_4D], &cpy_q,
							      cur_dep.target ? &cur_dep : nullptr,
							      cur_dep.target ? 1 : 0);
					q_va = q_tmp;
					q_head_major = 1;
				} else {
					q_ok = false;
				}
			}

			if (q_ok && !k_bf_va) {
				if (s1->type == GGML_TYPE_BF16 && s2->type == GGML_TYPE_BF16 &&
				    ggml_is_contiguous(s1) && ggml_is_contiguous(s2)) {
					k_bf_va = (uint64_t)(uintptr_t)s1->data;
					v_bf_va = (uint64_t)(uintptr_t)s2->data;
				} else {
					size_t kv_bf_bytes = (size_t)D * kv_len * n_kv * 2u;
					k_bf_va = go_scratch_alloc(dev, kv_bf_bytes, 256);
					v_bf_va = go_scratch_alloc(dev, kv_bf_bytes, 256);
					if (k_bf_va && v_bf_va) {
						uint32_t sdt = (uint32_t)ggml_to_go_dt_code(s1->type);
						struct go_tpc_op cpy_kv;
						memset(&cpy_kv, 0, sizeof(cpy_kv));
						cpy_kv.tensors[0] = td_4d(s1);
						cpy_kv.tensors[1] = td_4d_contig(k_bf_va, GO_DT_BF16, D, kv_len, n_kv, 1);
						cpy_kv.n_tensors = 2;
						cpy_kv.srf[0] = D; cpy_kv.srf[1] = kv_len; cpy_kv.srf[2] = n_kv; cpy_kv.srf[3] = 1;
						cpy_kv.srf[4] = sdt; cpy_kv.srf[5] = 1u; cpy_kv.srf[6] = 1u;
						cpy_kv.grid[0] = kv_len * n_kv; cpy_kv.grid[1] = 1;
						cur_dep = go_emit_tpc(g, kva[GK_CPY_4D], &cpy_kv,
								      cur_dep.target ? &cur_dep : nullptr,
								      cur_dep.target ? 1 : 0);

						cpy_kv.tensors[0] = td_4d(s2);
						cpy_kv.tensors[1] = td_4d_contig(v_bf_va, GO_DT_BF16, D, kv_len, n_kv, 1);
						cur_dep = go_emit_tpc(g, kva[GK_CPY_4D], &cpy_kv, &cur_dep, 1);
					} else {
						k_bf_va = v_bf_va = 0;
					}
				}
			}

			if (q_ok && k_bf_va && v_bf_va) {
				struct go_fa2_prefill_cfg fcfg;
				memset(&fcfg, 0, sizeof(fcfg));
				fcfg.q_len        = T_q;
				fcfg.kv_len       = kv_len;
				fcfg.start_pos    = 0;
				fcfg.n_q_heads    = n_q;
				fcfg.n_kv_heads   = n_kv;
				fcfg.head_dim     = D;
				fcfg.scale        = scale;
				fcfg.causal       = false; /* explicit mask (or none) from ggml controls causality */
				fcfg.is_paged     = false;
				fcfg.q_va         = q_va;
				fcfg.k_va         = k_bf_va;
				fcfg.v_va         = v_bf_va;
				fcfg.o_va         = (uint64_t)(uintptr_t)node->data;
				fcfg.q_head_major = q_head_major;
				fcfg.o_head_major = 0; /* ggml output is [D, n_q, T_q] token-major! */
				if (mask) {
					fcfg.mask_mode    = (mask->type == GGML_TYPE_F32) ? 1 : 2;
					fcfg.mask_va      = (uint64_t)(uintptr_t)mask->data;
					size_t meb        = ggml_elem_bytes(mask->type);
					fcfg.mask_stride1 = (uint32_t)(mask->nb[1] / meb);
				}
				return go_emit_flash_attn_prefill_mme(
					dev, g, &fcfg,
					cur_dep.target ? &cur_dep : nullptr,
					cur_dep.target ? 1 : 0, nullptr);
			}
		}

		/* ggml result is permuted [D, n_q, T_q, B] -> map strides directly to [D, T_q, n_q, B]! */
		struct go_tensor_desc out_td;
		memset(&out_td, 0, sizeof(out_td));
		out_td.va = (uint64_t)(uintptr_t)node->data;
		out_td.dt = GO_DT_FP32;
		out_td.dims[0] = D; out_td.dims[1] = T_q; out_td.dims[2] = n_q; out_td.dims[3] = B; out_td.dims[4] = 1;
		out_td.strides[0] = (uint64_t)(node->nb[0] / 4);
		out_td.strides[1] = (uint64_t)(node->nb[2] / 4);
		out_td.strides[2] = (uint64_t)(node->nb[1] / 4);
		out_td.strides[3] = (uint64_t)(node->nb[3] / 4);
		out_td.strides[4] = out_td.strides[3] * B;

		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_4d(s0);
		op.tensors[1] = (k_bf_va && v_bf_va) ? td_4d_contig(k_bf_va, GO_DT_BF16, D, kv_len, n_kv, B) : td_4d(s1);
		op.tensors[2] = (k_bf_va && v_bf_va) ? td_4d_contig(v_bf_va, GO_DT_BF16, D, kv_len, n_kv, B) : td_4d(s2);
		op.tensors[3] = mask ? td_4d(mask) : td_4d(s0);
		op.tensors[4] = td_4d(s0);
		op.tensors[5] = out_td;
		op.n_tensors = 6;
		op.srf[0] = D; op.srf[1] = T_q; op.srf[2] = kv_len;
		op.srf[3] = n_q; op.srf[4] = n_kv; op.srf[5] = B;
		op.srf[6] = 0u; /* mode 0: contiguous */
		op.srf[7] = (k_bf_va && v_bf_va) ? 1u
			  : ((s1->type == GGML_TYPE_Q8_0) ? 3u : (uint32_t)ggml_to_go_dt_code(s1->type));
		op.srf[8] = !mask ? 0u : (mask->type == GGML_TYPE_F32 ? 1u : 2u);
		op.srf[9] = mask ? (uint32_t)mask->ne[2] : 1u;
		op.srf[10] = mask ? (uint32_t)mask->ne[3] : 1u;
		op.srf[11] = f32_bits(scale);
		op.srf[12] = f32_bits(max_bias);
		op.srf[13] = n_head_log2;
		op.srf[14] = f32_bits(m0);
		op.srf[15] = f32_bits(m1);
		op.srf[16] = f32_bits(softcap);
		op.grid[0] = T_q * n_q * B;
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_FLASH_ATTN_F32], &op,
				   cur_dep.target ? &cur_dep : nullptr,
				   cur_dep.target ? 1 : 0);
	}

	case GGML_OP_MUL_MAT: {
		const uint32_t K  = (uint32_t)s0->ne[0];
		const uint32_t N  = (uint32_t)s0->ne[1];
		const uint32_t M  = (uint32_t)s1->ne[1];
		const uint32_t a2 = (uint32_t)s0->ne[2], a3 = (uint32_t)s0->ne[3];
		const uint32_t b2 = (uint32_t)s1->ne[2], b3 = (uint32_t)s1->ne[3];
		const bool is_2d = (a2 == 1 && a3 == 1 && b2 == 1 && b3 == 1);

		/* Fast Path 1: Contiguous 2D BF16 or F16 weights -> 4-DCORE MME (417 TFLOPS / 2,168 GB/s!) */
		if (is_2d && (s0->type == GGML_TYPE_BF16 || s0->type == GGML_TYPE_F16) &&
		    ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(node)) {
			enum go_dtype mdt = (s0->type == GGML_TYPE_BF16) ? GO_DT_BF16 : GO_DT_FP16;
			uint64_t b_tmp = go_scratch_alloc(dev, (size_t)M * K * 2, 256);
			uint64_t row_sc = (mdt == GO_DT_FP16) ? go_scratch_alloc(dev, (size_t)M * 4, 256) : 0;
			go_sig_t s = emit_cast_2d(ctx, dep, (uint64_t)(uintptr_t)s1->data, GO_DT_FP32,
						  b_tmp, mdt, K, M, row_sc);
			struct go_gemm_cfg m;
			memset(&m, 0, sizeof(m));
			m.M = M; m.N = N; m.K = K; m.batch = 1;
			m.dt_in = mdt; m.dt_out = GO_DT_FP32;
			m.trans_a = false; m.trans_b = true;
			m.base_a = b_tmp;
			m.base_b = (uint64_t)(uintptr_t)s0->data;
			m.base_c = (uint64_t)(uintptr_t)node->data;
			m.split_k = 1;
			go_sig_t sm = go_emit_mme(g, &m, &s, 1);
			if (row_sc) {
				struct go_tpc_op mul;
				memset(&mul, 0, sizeof(mul));
				mul.tensors[0] = td_4d_contig((uint64_t)(uintptr_t)node->data, GO_DT_FP32, N, M, 1, 1);
				mul.tensors[1] = td_4d_contig(row_sc, GO_DT_FP32, 1, M, 1, 1);
				mul.tensors[2] = mul.tensors[0];
				mul.n_tensors = 3;
				mul.srf[0] = N; mul.srf[1] = M; mul.srf[2] = 1; mul.srf[3] = 1;
				mul.srf[4] = 1; mul.srf[5] = M; mul.srf[6] = 1; mul.srf[7] = 1;
				mul.srf[8] = 2u; /* MUL */
				mul.grid[0] = M; mul.grid[1] = 1;
				return go_emit_tpc(g, kva[GK_BINOP_F32], &mul, &sm, 1);
			}
			return sm;
		}

		/* Fast Path 2: Q8_0 / Q4_0 / Q4_K / Q6_K / Q5_K / IQ4_XS weights:
		 *   - Prefill (M > 8, 2D): 24-TPC dequant -> BF16 + 4-DCORE MME (417 TFLOPS!)
		 *   - Decode (M <= 8 or batched): direct 24-TPC native dequant-on-the-fly GEMV (zero extra HBM)! */
		if (s0->type == GGML_TYPE_Q8_0 || s0->type == GGML_TYPE_Q4_0 ||
		    s0->type == GGML_TYPE_Q4_K || s0->type == GGML_TYPE_Q6_K ||
		    s0->type == GGML_TYPE_Q5_K || s0->type == GGML_TYPE_IQ4_XS) {
			const int dq_kid = (s0->type == GGML_TYPE_Q8_0) ? GK_DEQUANT_Q8_0 :
					   (s0->type == GGML_TYPE_Q4_0) ? GK_DEQUANT_Q4_0 :
					   (s0->type == GGML_TYPE_Q4_K) ? GK_DEQUANT_Q4_K :
					   (s0->type == GGML_TYPE_Q6_K) ? GK_DEQUANT_Q6_K :
					   (s0->type == GGML_TYPE_Q5_K) ? GK_DEQUANT_Q5_K : GK_DEQUANT_IQ4_XS;
			const int gv_kid = (s0->type == GGML_TYPE_Q8_0) ? GK_GEMV_Q8_0 :
					   (s0->type == GGML_TYPE_Q4_0) ? GK_GEMV_Q4_0 :
					   (s0->type == GGML_TYPE_Q4_K) ? GK_GEMV_Q4_K :
					   (s0->type == GGML_TYPE_Q6_K) ? GK_GEMV_Q6_K :
					   (s0->type == GGML_TYPE_Q5_K) ? GK_GEMV_Q5_K : GK_GEMV_IQ4_XS;
			if (is_2d && M > 8 && ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(node)) {
				uint64_t w_bf = go_scratch_alloc(dev, (size_t)N * K * 2, 256);
				uint64_t x_bf = go_scratch_alloc(dev, (size_t)M * K * 2, 256);
				if (w_bf && x_bf) {
					struct go_tpc_op dq;
					memset(&dq, 0, sizeof(dq));
					dq.tensors[0] = td_2d((uint64_t)(uintptr_t)s0->data, GO_DT_UINT8,
							      (uint32_t)ggml_row_size(s0->type, K), N);
					dq.tensors[1] = td_2d(w_bf, GO_DT_BF16, K, N);
					dq.n_tensors = 2;
					dq.srf[0] = K;
					dq.grid[0] = N; dq.grid[1] = 1;
					go_sig_t sdq = go_emit_tpc(g, kva[dq_kid], &dq, &dep, dep.target ? 1 : 0);
					go_sig_t sx = emit_cast_2d(ctx, sdq, (uint64_t)(uintptr_t)s1->data, GO_DT_FP32,
								   x_bf, GO_DT_BF16, K, M);
					struct go_gemm_cfg m;
					memset(&m, 0, sizeof(m));
					m.M = M; m.N = N; m.K = K; m.batch = 1;
					m.dt_in = GO_DT_BF16; m.dt_out = GO_DT_FP32;
					m.trans_a = false; m.trans_b = true;
					m.base_a = x_bf; m.base_b = w_bf; m.base_c = (uint64_t)(uintptr_t)node->data;
					m.split_k = 1;
					return go_emit_mme(g, &m, &sx, 1);
				}
			}
			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = td_4d(s0);
			op.tensors[1] = td_4d(s1);
			op.tensors[2] = td_4d(node);
			op.n_tensors = 3;
			op.srf[0] = K; op.srf[1] = N; op.srf[2] = M;
			op.srf[3] = a2; op.srf[4] = a3; op.srf[5] = b2; op.srf[6] = b3;
			op.grid[0] = ((N + 63u) >> 6) * M * b2 * b3;
			op.grid[1] = 1;
			return go_emit_tpc(g, kva[gv_kid], &op, &dep, dep.target ? 1 : 0);
		}

		/* Fast Path 3: Batched / GQA BF16/F16 prefill (Q@K^T with permuted Q and P@V with transposed V!) -> 4-DCORE MME! */
		if (!is_2d && (b2 % a2 == 0) && a3 == b3 && (M * (b2 / a2) >= 16) &&
		    (s0->type == GGML_TYPE_BF16 || s0->type == GGML_TYPE_F16) &&
		    ggml_is_contiguous(node)) {
			const uint32_t r2 = b2 / a2;
			const uint32_t M_eff = M * r2;
			const uint32_t n_grp = a2 * a3;
			enum go_dtype mdt = (s0->type == GGML_TYPE_BF16) ? GO_DT_BF16 : GO_DT_FP16;
			const int mdt_code = (s0->type == GGML_TYPE_BF16) ? 1 : 2;
			const bool head_contig = is_contig_dim0(s0) && ((size_t)s0->nb[1] == (size_t)K * 2);

			uint64_t b_tmp = go_scratch_alloc(dev, (size_t)n_grp * M_eff * K * 2, 256);
			uint64_t a_tmp = head_contig ? 0 : go_scratch_alloc(dev, (size_t)n_grp * N * K * 2, 256);
			if (b_tmp && (head_contig || a_tmp)) {
				go_sig_t cur_s = dep;
				if (!head_contig) {
					uint32_t st[4] = {1, 0, 0, 0};
					bool c0 = is_contig_dim0(s0);
					struct go_tpc_op cpy;
					memset(&cpy, 0, sizeof(cpy));
					cpy.tensors[0] = c0 ? td_4d(s0) : td_flat_strided(s0, st);
					cpy.tensors[1] = td_4d_contig(a_tmp, mdt, K, N, a2, a3);
					cpy.n_tensors = 2;
					cpy.srf[0] = K; cpy.srf[1] = N; cpy.srf[2] = a2; cpy.srf[3] = a3;
					cpy.srf[4] = (uint32_t)mdt_code; cpy.srf[5] = (uint32_t)mdt_code;
					cpy.srf[6] = c0 ? 1u : 0u;
					cpy.srf[7] = st[0]; cpy.srf[8] = st[1]; cpy.srf[9] = st[2]; cpy.srf[10] = st[3];
					cpy.grid[0] = N * a2 * a3; cpy.grid[1] = 1;
					cur_s = go_emit_tpc(g, kva[GK_CPY_4D], &cpy, &cur_s, cur_s.target ? 1 : 0);
				}
				if (ggml_is_contiguous(s1)) {
					cur_s = emit_cast_2d(ctx, cur_s, (uint64_t)(uintptr_t)s1->data, GO_DT_FP32,
							     b_tmp, mdt, K, n_grp * M_eff);
				} else {
					/* Permuted Q [K, M, b2, b3] -> contiguous BF16/F16 b_tmp in 1 vectorized TPC pass! */
					struct go_tpc_op cpy_q;
					memset(&cpy_q, 0, sizeof(cpy_q));
					cpy_q.tensors[0] = td_4d(s1);
					cpy_q.tensors[1] = td_4d_contig(b_tmp, mdt, K, M, b2, b3);
					cpy_q.n_tensors = 2;
					cpy_q.srf[0] = K; cpy_q.srf[1] = M; cpy_q.srf[2] = b2; cpy_q.srf[3] = b3;
					cpy_q.srf[4] = 0; cpy_q.srf[5] = (uint32_t)mdt_code; cpy_q.srf[6] = 1;
					cpy_q.grid[0] = M * b2 * b3; cpy_q.grid[1] = 1;
					cur_s = go_emit_tpc(g, kva[GK_CPY_4D], &cpy_q, &cur_s, cur_s.target ? 1 : 0);
				}
				std::vector<struct go_gemm_cfg> cfgs(n_grp);
				for (uint32_t h3 = 0; h3 < a3; h3++) {
					for (uint32_t h2 = 0; h2 < a2; h2++) {
						uint32_t idx = h3 * a2 + h2;
						struct go_gemm_cfg & m = cfgs[idx];
						memset(&m, 0, sizeof(m));
						m.M = M_eff; m.N = N; m.K = K; m.batch = 1;
						m.dt_in = mdt; m.dt_out = GO_DT_FP32;
						m.trans_a = false; m.trans_b = true;
						m.base_a = b_tmp + (uint64_t)idx * M_eff * K * 2;
						m.base_b = head_contig
							? ((uint64_t)(uintptr_t)s0->data + h2 * s0->nb[2] + h3 * s0->nb[3])
							: (a_tmp + (uint64_t)idx * N * K * 2);
						m.base_c = (uint64_t)(uintptr_t)node->data + (uint64_t)idx * M_eff * N * 4;
						m.split_k = 1;
					}
				}
				return go_emit_mme_grouped(g, cfgs.data(), (int)n_grp, &cur_s, 1);
			}
		}

		/* General Path: Exact 24-TPC FP32 GEMM/BGEMM (handles F32 weights, GQA attention, strided KV views!)
		 * If s0 is non-contiguous along dim0 (e.g. transposed V cache in attention!), materialize to F32 scratch first! */
		struct go_tensor_desc td_a = td_4d(s0);
		int a_dt = ggml_to_go_dt_code(s0->type);
		go_sig_t cur_dep = dep;
		if (!is_contig_dim0(s0)) {
			uint64_t a_tmp = go_scratch_alloc(dev, (size_t)K * N * a2 * a3 * 4, 256);
			uint32_t st[4] = {1, 0, 0, 0};
			struct go_tpc_op cpy;
			memset(&cpy, 0, sizeof(cpy));
			cpy.tensors[0] = td_flat_strided(s0, st);
			cpy.tensors[1] = td_4d_contig(a_tmp, GO_DT_FP32, K, N, a2, a3);
			cpy.n_tensors = 2;
			cpy.srf[0] = K; cpy.srf[1] = N; cpy.srf[2] = a2; cpy.srf[3] = a3;
			cpy.srf[4] = (uint32_t)a_dt; cpy.srf[5] = 0; cpy.srf[6] = 0;
			cpy.srf[7] = st[0]; cpy.srf[8] = st[1]; cpy.srf[9] = st[2]; cpy.srf[10] = st[3];
			cpy.grid[0] = N * a2 * a3; cpy.grid[1] = 1;
			cur_dep = go_emit_tpc(g, kva[GK_CPY_4D], &cpy, &cur_dep, cur_dep.target ? 1 : 0);
			td_a = td_4d_contig(a_tmp, GO_DT_FP32, K, N, a2, a3);
			a_dt = 0;
		}
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = td_a;
		op.tensors[1] = td_4d(s1);
		op.tensors[2] = td_4d(node);
		op.n_tensors = 3;
		op.srf[0] = K; op.srf[1] = N; op.srf[2] = M;
		op.srf[3] = a2; op.srf[4] = a3; op.srf[5] = b2; op.srf[6] = b3;
		op.srf[7] = (uint32_t)a_dt;
		op.grid[0] = ((N + 63u) >> 6) * M * b2 * b3;
		op.grid[1] = 1;
		return go_emit_tpc(g, kva[GK_GEMM_F32], &op, &cur_dep, cur_dep.target ? 1 : 0);
	}

	default:
		fprintf(stderr, "ggml-gaudi: unsupported op %s\n", ggml_op_name(node->op));
		abort();
	}
}

/* ============================================================================
 * Backend Stream Interface
 * ============================================================================ */

static const char * gaudi_backend_get_name(ggml_backend_t backend) {
	auto * ctx = (ggml_gaudi_backend_ctx *)backend->context;
	return ctx->dev_ctx->name.c_str();
}

static void gaudi_backend_free(ggml_backend_t backend) {
	auto * ctx = (ggml_gaudi_backend_ctx *)backend->context;
	if (ctx) {
		if (ctx->graph) go_graph_destroy(ctx->graph);
		delete ctx;
	}
	delete backend;
}

static enum ggml_status gaudi_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
	auto * ctx = (ggml_gaudi_backend_ctx *)backend->context;
	go_scratch_reset(ctx->dev);
	go_graph_reset(ctx->graph);
	go_sig_t sig = { 0, 0 };

	static const bool prof = (getenv("GGML_GAUDI_PROFILE") != nullptr);
	struct timespec t0{}, t1{};
	if (prof) clock_gettime(CLOCK_MONOTONIC, &t0);

	for (int i = 0; i < cgraph->n_nodes; i++) {
		struct ggml_tensor * node = cgraph->nodes[i];
		if (ggml_is_empty(node)) continue;
		sig = emit_node(ctx, node, sig);

		/* Safety chunking: auto-flush before SOB or MME->TPC monitor-ring pressure limits! */
		if (i + 1 < cgraph->n_nodes && go_graph_needs_flush(ctx->graph, 1100u, 960u)) {
			if (go_graph_maybe_flush(ctx->dev, ctx->graph, &sig, 1100u, 960u, 1, 60u, nullptr) != 0)
				return GGML_STATUS_FAILED;
		}
	}

	if (sig.target > 0) {
		double exec_ms = 0.0;
		uint32_t sobs = 0, q_bytes = 0;
		if (prof) {
			clock_gettime(CLOCK_MONOTONIC, &t1);
			go_graph_stats(ctx->graph, &sobs, nullptr, &q_bytes);
		}
		if (go_graph_run_once(ctx->dev, ctx->graph, &sig, 1, 60, prof ? &exec_ms : nullptr) != 0)
			return GGML_STATUS_FAILED;
		if (prof) {
			double build_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
			fprintf(stderr, "[gaudi-prof] nodes=%d sobs=%u qman=%.1fKB build=%.2fms exec=%.2fms\n",
				cgraph->n_nodes, sobs, q_bytes / 1024.0, build_ms, exec_ms);
		}
	}
	return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i kGaudiBackendIface = {
	/* .get_name           = */ gaudi_backend_get_name,
	/* .free               = */ gaudi_backend_free,
	/* .set_tensor_async   = */ nullptr,
	/* .get_tensor_async   = */ nullptr,
	/* .set_tensor_2d_async= */ nullptr,
	/* .get_tensor_2d_async= */ nullptr,
	/* .cpy_tensor_async   = */ nullptr,
	/* .synchronize        = */ nullptr,
	/* .graph_plan_create  = */ nullptr,
	/* .graph_plan_free    = */ nullptr,
	/* .graph_plan_update  = */ nullptr,
	/* .graph_plan_compute = */ nullptr,
	/* .graph_compute      = */ gaudi_backend_graph_compute,
	/* .event_record       = */ nullptr,
	/* .event_wait         = */ nullptr,
	/* .graph_optimize     = */ nullptr,
};

/* ============================================================================
 * Device & Registry Implementation
 * ============================================================================ */

static const char * gaudi_dev_get_name(ggml_backend_dev_t dev) {
	return ((ggml_gaudi_device_ctx *)dev->context)->name.c_str();
}

static const char * gaudi_dev_get_desc(ggml_backend_dev_t dev) {
	return ((ggml_gaudi_device_ctx *)dev->context)->desc.c_str();
}

static void gaudi_dev_get_memory(ggml_backend_dev_t dev, size_t * free_b, size_t * total_b) {
	auto * ctx = (ggml_gaudi_device_ctx *)dev->context;
	if (ctx->dev) {
		struct go_device_info info;
		go_get_info(ctx->dev, &info);
		*free_b = info.hbm_free_bytes;
		*total_b = info.hbm_total_bytes;
	} else {
		*total_b = 82ull << 30;
		*free_b  = 82ull << 30;
	}
}

static enum ggml_backend_dev_type gaudi_dev_get_type(ggml_backend_dev_t) {
	return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void gaudi_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
	props->name        = gaudi_dev_get_name(dev);
	props->description = gaudi_dev_get_desc(dev);
	props->type        = gaudi_dev_get_type(dev);
	gaudi_dev_get_memory(dev, &props->memory_free, &props->memory_total);
	props->caps = {
		/* .async                = */ false,
		/* .host_buffer          = */ false,
		/* .buffer_from_host_ptr = */ false,
		/* .events               = */ false,
		/* .mmap_support         = */ false,
	};
}

static ggml_backend_t gaudi_dev_init_backend(ggml_backend_dev_t dev, const char *) {
	auto * dev_ctx = (ggml_gaudi_device_ctx *)dev->context;
	go_device_t * gd = dev_ctx->ensure_open();
	if (!gd) return nullptr;
	go_graph_t * graph = go_graph_create(gd, 0);
	if (!graph) return nullptr;
	auto * ctx = new ggml_gaudi_backend_ctx{ dev_ctx, gd, graph };
	return new ggml_backend{
		/* .guid    = */ ggml_backend_gaudi_guid(),
		/* .iface   = */ kGaudiBackendIface,
		/* .device  = */ dev,
		/* .context = */ ctx,
	};
}

static ggml_backend_buffer_type_t gaudi_dev_get_buft(ggml_backend_dev_t dev) {
	return &((ggml_gaudi_device_ctx *)dev->context)->buft;
}

static bool gaudi_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
	return buft == &((ggml_gaudi_device_ctx *)dev->context)->buft;
}

static bool gaudi_dev_offload_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
	return op->op == GGML_OP_MUL_MAT;
}

static const struct ggml_backend_device_i kGaudiDevIface = {
	/* .get_name             = */ gaudi_dev_get_name,
	/* .get_description      = */ gaudi_dev_get_desc,
	/* .get_memory           = */ gaudi_dev_get_memory,
	/* .get_type             = */ gaudi_dev_get_type,
	/* .get_props            = */ gaudi_dev_get_props,
	/* .init_backend         = */ gaudi_dev_init_backend,
	/* .get_buffer_type      = */ gaudi_dev_get_buft,
	/* .get_host_buffer_type = */ nullptr,
	/* .buffer_from_host_ptr = */ nullptr,
	/* .supports_op          = */ gaudi_supports_op,
	/* .supports_buft        = */ gaudi_dev_supports_buft,
	/* .offload_op           = */ gaudi_dev_offload_op,
	/* .event_new            = */ nullptr,
	/* .event_free           = */ nullptr,
	/* .event_synchronize    = */ nullptr,
};

struct ggml_gaudi_reg_ctx {
	std::vector<std::unique_ptr<ggml_gaudi_device_ctx>> dev_ctxs;
	std::vector<std::unique_ptr<ggml_backend_device>>   devs;
};

static const char * gaudi_reg_get_name(ggml_backend_reg_t) { return GGML_GAUDI_NAME; }

static size_t gaudi_reg_get_dev_count(ggml_backend_reg_t reg) {
	return ((ggml_gaudi_reg_ctx *)reg->context)->devs.size();
}

static ggml_backend_dev_t gaudi_reg_get_dev(ggml_backend_reg_t reg, size_t idx) {
	auto * rctx = (ggml_gaudi_reg_ctx *)reg->context;
	return idx < rctx->devs.size() ? rctx->devs[idx].get() : nullptr;
}

static const struct ggml_backend_reg_i kGaudiRegIface = {
	/* .get_name         = */ gaudi_reg_get_name,
	/* .get_device_count = */ gaudi_reg_get_dev_count,
	/* .get_device       = */ gaudi_reg_get_dev,
	/* .get_proc_address = */ nullptr,
};

} /* namespace */

extern "C" {

GGML_BACKEND_API ggml_guid_t ggml_backend_gaudi_guid(void) {
	static ggml_guid guid = {
		0x67, 0x61, 0x75, 0x64, 0x69, 0x32, 0x6f, 0x70,
		0x65, 0x6e, 0x2d, 0x67, 0x67, 0x6d, 0x6c, 0x31
	};
	return &guid;
}

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_gaudi_reg(void) {
	static ggml_backend_reg reg;
	static ggml_gaudi_reg_ctx rctx;
	static bool inited = false;
	if (!inited) {
		inited = true;
		reg.api_version = GGML_BACKEND_API_VERSION;
		reg.iface = kGaudiRegIface;
		reg.context = &rctx;
		int n = go_device_count();
		for (int i = 0; i < n; i++) {
			auto dctx = std::make_unique<ggml_gaudi_device_ctx>();
			dctx->dev_idx = i;
			dctx->name = "Gaudi" + std::to_string(i);
			dctx->desc = "Intel Gaudi2 (HL-225, Open Driver)";
			auto dev = std::make_unique<ggml_backend_device>();
			dev->iface = kGaudiDevIface;
			dev->reg = &reg;
			dev->context = dctx.get();
			dctx->buft.iface = {
				/* .get_name       = */ gaudi_buft_get_name,
				/* .alloc_buffer   = */ gaudi_buft_alloc_buffer,
				/* .get_alignment  = */ gaudi_buft_get_alignment,
				/* .get_max_size   = */ gaudi_buft_get_max_size,
				/* .get_alloc_size = */ nullptr,
				/* .is_host        = */ gaudi_buft_is_host,
			};
			dctx->buft.device = dev.get();
			dctx->buft.context = dctx.get();
			rctx.dev_ctxs.push_back(std::move(dctx));
			rctx.devs.push_back(std::move(dev));
		}
	}
	return &reg;
}

GGML_BACKEND_API int ggml_backend_gaudi_get_device_count(void) {
	return (int)gaudi_reg_get_dev_count(ggml_backend_gaudi_reg());
}

GGML_BACKEND_API ggml_backend_t ggml_backend_gaudi_init(size_t dev_idx) {
	ggml_backend_dev_t dev = gaudi_reg_get_dev(ggml_backend_gaudi_reg(), dev_idx);
	return dev ? gaudi_dev_init_backend(dev, nullptr) : nullptr;
}

GGML_BACKEND_API bool ggml_backend_is_gaudi(ggml_backend_t backend) {
	return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_gaudi_guid());
}

GGML_BACKEND_API void ggml_backend_gaudi_get_device_description(int dev_idx, char * description, size_t description_size) {
	ggml_backend_dev_t dev = gaudi_reg_get_dev(ggml_backend_gaudi_reg(), (size_t)dev_idx);
	snprintf(description, description_size, "%s", dev ? gaudi_dev_get_desc(dev) : "None");
}

GGML_BACKEND_API void ggml_backend_gaudi_get_device_memory(int dev_idx, size_t * free_b, size_t * total_b) {
	ggml_backend_dev_t dev = gaudi_reg_get_dev(ggml_backend_gaudi_reg(), (size_t)dev_idx);
	if (dev) gaudi_dev_get_memory(dev, free_b, total_b);
	else { *free_b = 0; *total_b = 0; }
}

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_gaudi_buffer_type(size_t dev_num) {
	ggml_backend_dev_t dev = gaudi_reg_get_dev(ggml_backend_gaudi_reg(), dev_num);
	return dev ? gaudi_dev_get_buft(dev) : nullptr;
}

} /* extern "C" */

GGML_BACKEND_DL_IMPL(ggml_backend_gaudi_reg)
