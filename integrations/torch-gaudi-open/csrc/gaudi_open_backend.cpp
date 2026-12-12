/* SPDX-License-Identifier: MIT
 * gaudi_open_backend.cpp — Experimental PyTorch PrivateUse1 (`torch.gaudi_open`) Backend
 * over standalone libgaudi_open.so (ZERO SynapseAI, ZERO habana_frameworks).
 *
 * Native Gaudi2 hardware dispatch:
 *   - HBM Allocator:  go_malloc / go_free (82 GiB Gaudi2 HBM)
 *   - Data movement:  PDMA H2D / D2H / D2D / memset
 *   - 4-DCORE MME:    mm, addmm, bmm (BF16, FP16, FP32; zero-copy trans_a/trans_b for nn.Linear!)
 *   - 24-TPC ALU:     add, sub, mul, div, relu, silu, gelu, sigmoid, tanh, neg, abs, exp, sqrt,
 *                     _softmax, embedding (go_get_rows), rms_norm (go_rms_norm_f32)
 *   - Unimplemented:  clean at::native::cpu_fallback so arbitrary torch.nn.Module graphs work.
 */
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/CPUFallback.h>
#include <c10/core/Allocator.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/library.h>

#include "gaudi_open.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gaudi_open_torch {

static constexpr c10::DeviceType kDevType = c10::DeviceType::PrivateUse1;

struct Runtime {
	std::recursive_mutex mu;
	go_device_t *dev = nullptr;
	go_graph_t  *graph = nullptr;
	int          cur_dev = 0;
	std::atomic<bool>     alive{ true };
	std::atomic<uint64_t> mme_calls{ 0 };
	std::atomic<uint64_t> tpc_calls{ 0 };
	std::atomic<uint64_t> pdma_calls{ 0 };
	std::atomic<uint64_t> sdpa_calls{ 0 };
	std::atomic<uint64_t> plan_execs{ 0 };
	std::atomic<size_t>   alloc_bytes{ 0 };
	std::unordered_map<uint64_t, size_t> ptr_sizes;

	uint64_t k_cast_f32_bf16 = 0;
	uint64_t k_cast_bf16_f32 = 0;
	uint64_t k_cast_f32_f16  = 0;
	uint64_t k_cast_f16_f32  = 0;
	uint64_t k_binop_f32     = 0;
	uint64_t k_unary_f32     = 0;
	uint64_t k_rms_norm_f32  = 0;
	uint64_t k_softmax_f32   = 0;
	uint64_t k_get_rows      = 0;
	uint64_t k_flash_attn    = 0;
	uint64_t k_adamw_step    = 0;
	uint64_t k_cpy_4d        = 0;

	void ensure_init() {
		std::lock_guard<std::recursive_mutex> lk(mu);
		if (dev) return;
		dev = go_open(cur_dev, nullptr);
		TORCH_CHECK(dev != nullptr, "gaudi_open: go_open(", cur_dev, ") failed: ", go_last_error());
		graph = go_graph_create(dev, 0);
		TORCH_CHECK(graph != nullptr, "gaudi_open: go_graph_create failed: ", go_last_error());

		k_cast_f32_bf16 = go_load_kernel(dev, "go_cast_f32_bf16");
		k_cast_bf16_f32 = go_load_kernel(dev, "go_cast_bf16_f32");
		k_cast_f32_f16  = go_load_kernel(dev, "go_cast_f32_f16");
		k_cast_f16_f32  = go_load_kernel(dev, "go_cast_f16_f32");
		k_binop_f32     = go_load_kernel(dev, "go_binop_f32");
		k_unary_f32     = go_load_kernel(dev, "go_unary_f32");
		k_rms_norm_f32  = go_load_kernel(dev, "go_rms_norm_f32");
		k_softmax_f32   = go_load_kernel(dev, "go_softmax_f32");
		k_get_rows      = go_load_kernel(dev, "go_get_rows");
		k_flash_attn    = go_load_kernel(dev, "go_flash_attn_f32");
		k_adamw_step    = go_load_kernel(dev, "go_adamw_step_f32");
		k_cpy_4d        = go_load_kernel(dev, "go_cpy_4d");
		TORCH_CHECK(k_cast_f32_bf16 && k_cast_bf16_f32 && k_binop_f32 &&
			    k_unary_f32 && k_rms_norm_f32 && k_softmax_f32 && k_get_rows &&
			    k_flash_attn && k_adamw_step && k_cpy_4d,
			    "gaudi_open: failed to load embedded TPC kernels: ", go_last_error());
	}

	void shutdown() {
		std::lock_guard<std::recursive_mutex> lk(mu);
		alive.store(false);
		if (graph) { go_graph_destroy(graph); graph = nullptr; }
		if (dev)   { go_close(dev);           dev = nullptr; }
		ptr_sizes.clear();
		alloc_bytes.store(0);
	}
};

static Runtime &rt() {
	static Runtime *instance = new Runtime(); /* intentionally leaked past Python GC; cleaned via atexit */
	return *instance;
}

static inline uint32_t f32_bits(float v) {
	uint32_t u;
	memcpy(&u, &v, 4);
	return u;
}

static inline uint64_t tensor_va(const at::Tensor &t) {
	return (uint64_t)(uintptr_t)t.data_ptr();
}

static inline struct go_tensor_desc mk_td(uint64_t va, enum go_dtype dt,
					  uint32_t d0, uint32_t d1, uint32_t d2 = 1, uint32_t d3 = 1) {
	struct go_tensor_desc td;
	memset(&td, 0, sizeof(td));
	td.va = va; td.dt = dt;
	td.dims[0] = d0; td.dims[1] = d1; td.dims[2] = d2; td.dims[3] = d3; td.dims[4] = 1;
	return td;
}

static bool to_mme_dtype(at::ScalarType st, enum go_dtype *out) {
	if (st == at::kBFloat16) { *out = GO_DT_BF16; return true; }
	if (st == at::kHalf)     { *out = GO_DT_FP16; return true; }
	if (st == at::kFloat)    { *out = GO_DT_FP32; return true; }
	return false;
}

/* ============================================================================
 * 1. Gaudi2 HBM Allocator & PrivateUse1 DeviceGuard
 * ============================================================================ */

static void gaudi_hbm_deleter(void *ptr) {
	if (!ptr) return;
	auto &r = rt();
	if (!r.alive.load()) return;
	uint64_t va = (uint64_t)(uintptr_t)ptr;
	std::lock_guard<std::recursive_mutex> lk(r.mu);
	if (!r.dev) return;
	auto it = r.ptr_sizes.find(va);
	if (it != r.ptr_sizes.end()) {
		r.alloc_bytes.fetch_sub(it->second);
		r.ptr_sizes.erase(it);
	}
	go_free(r.dev, va);
}

struct GaudiOpenAllocator final : public c10::Allocator {
	c10::DataPtr allocate(size_t nbytes) override {
		auto &r = rt();
		r.ensure_init();
		if (nbytes == 0) {
			return { nullptr, nullptr, &gaudi_hbm_deleter, c10::Device(kDevType, r.cur_dev) };
		}
		uint64_t va = 0;
		{
			std::lock_guard<std::recursive_mutex> lk(r.mu);
			va = go_malloc(r.dev, nbytes, 256);
			TORCH_CHECK(va != 0, "gaudi_open HBM OOM allocating ", nbytes, " bytes: ", go_last_error());
			r.ptr_sizes[va] = nbytes;
			r.alloc_bytes.fetch_add(nbytes);
		}
		return { (void *)(uintptr_t)va, (void *)(uintptr_t)va, &gaudi_hbm_deleter,
			 c10::Device(kDevType, r.cur_dev) };
	}
	c10::DeleterFnPtr raw_deleter() const override { return &gaudi_hbm_deleter; }
	void copy_data(void *dest, const void *src, std::size_t count) const override {
		if (count == 0) return;
		auto &r = rt();
		r.ensure_init();
		r.pdma_calls.fetch_add(1);
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		int rc = go_memcpy_d2d(r.dev, (uint64_t)(uintptr_t)dest, (uint64_t)(uintptr_t)src, count);
		TORCH_CHECK(rc == 0, "gaudi_open PDMA D2D failed: ", go_last_error());
	}
};

static GaudiOpenAllocator g_allocator;
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_allocator);

struct GaudiOpenGuardImpl final : public c10::impl::DeviceGuardImplInterface {
	c10::DeviceType type() const override { return kDevType; }
	c10::Device exchangeDevice(c10::Device d) const override {
		auto &r = rt();
		c10::Device old(kDevType, r.cur_dev);
		r.cur_dev = d.index() >= 0 ? d.index() : 0;
		return old;
	}
	c10::Device getDevice() const override { return c10::Device(kDevType, rt().cur_dev); }
	void setDevice(c10::Device d) const override { rt().cur_dev = d.index() >= 0 ? d.index() : 0; }
	void uncheckedSetDevice(c10::Device d) const noexcept override {
		rt().cur_dev = d.index() >= 0 ? d.index() : 0;
	}
	c10::Stream getStream(c10::Device d) const noexcept override {
		return c10::Stream(c10::Stream::DEFAULT, d);
	}
	c10::Stream exchangeStream(c10::Stream s) const noexcept override { return s; }
	c10::DeviceIndex deviceCount() const noexcept override { return (c10::DeviceIndex)go_device_count(); }
};

C10_REGISTER_GUARD_IMPL(PrivateUse1, GaudiOpenGuardImpl);

struct GaudiOpenHooksInterface final : public at::PrivateUse1HooksInterface {
	bool hasPrimaryContext(c10::DeviceIndex /*device_index*/) const override { return true; }
	c10::Device getDeviceFromPtr(void * /*data*/) const override {
		return c10::Device(kDevType, rt().cur_dev);
	}
	void resizePrivateUse1Bytes(const c10::Storage &storage, size_t newsize) const override {
		c10::StorageImpl *impl = storage.unsafeGetStorageImpl();
		size_t old_bytes = impl->nbytes();
		if (newsize == 0) {
			impl->set_data_ptr_noswap(g_allocator.allocate(0));
			impl->set_nbytes(0);
			return;
		}
		c10::DataPtr new_data = g_allocator.allocate(newsize);
		size_t copy_bytes = std::min(old_bytes, newsize);
		if (copy_bytes > 0 && impl->data() != nullptr) {
			g_allocator.copy_data(new_data.get(), impl->data(), copy_bytes);
		}
		impl->set_data_ptr_noswap(std::move(new_data));
		impl->set_nbytes(newsize);
	}
};

static int g_register_hooks = []() {
	at::RegisterPrivateUse1HooksInterface(new GaudiOpenHooksInterface());
	return 0;
}();

/* ============================================================================
 * 2. Core Memory, Views & PDMA Copy Kernels
 * ============================================================================ */

static at::Tensor empty_memory_format(
	c10::IntArrayRef size,
	std::optional<at::ScalarType> dtype_opt,
	std::optional<at::Layout> layout_opt,
	std::optional<at::Device> device_opt,
	std::optional<bool> pin_memory_opt,
	std::optional<c10::MemoryFormat> memory_format_opt)
{
	auto dtype = c10::dtype_or_default(dtype_opt);
	auto device = device_opt.value_or(c10::Device(kDevType, rt().cur_dev));
	return at::detail::empty_generic(size, &g_allocator, c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
					 dtype, memory_format_opt);
}

static at::Tensor empty_strided(
	c10::IntArrayRef size,
	c10::IntArrayRef stride,
	std::optional<at::ScalarType> dtype_opt,
	std::optional<at::Layout> layout_opt,
	std::optional<at::Device> device_opt,
	std::optional<bool> pin_memory_opt)
{
	auto dtype = c10::dtype_or_default(dtype_opt);
	return at::detail::empty_strided_generic(size, stride, &g_allocator,
						 c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), dtype);
}

static at::Tensor copy_from_impl(const at::Tensor &self, const at::Tensor &dst, bool non_blocking) {
	(void)non_blocking;
	auto &r = rt();
	r.ensure_init();
	if (self.numel() == 0) return dst;

	bool src_go = (self.device().type() == kDevType);
	bool dst_go = (dst.device().type() == kDevType);

	/* Fast PDMA path when same dtype and both contiguous */
	if (self.scalar_type() == dst.scalar_type() && self.is_contiguous() && dst.is_contiguous()) {
		size_t nbytes = (size_t)self.numel() * self.element_size();
		r.pdma_calls.fetch_add(1);
		int rc = 0;
		if (!src_go && dst_go) {
			rc = go_memcpy_h2d(r.dev, tensor_va(dst), self.data_ptr(), nbytes);
		} else if (src_go && !dst_go) {
			rc = go_memcpy_d2h(r.dev, dst.data_ptr(), tensor_va(self), nbytes);
		} else if (src_go && dst_go) {
			rc = go_memcpy_d2d(r.dev, tensor_va(dst), tensor_va(self), nbytes);
		} else {
			memcpy(dst.data_ptr(), self.data_ptr(), nbytes);
		}
		TORCH_CHECK(rc == 0, "gaudi_open PDMA copy failed: ", go_last_error());
		return dst;
	}

	/* On-device 24-TPC cast for contiguous F32 <-> BF16 / F16 */
	if (src_go && dst_go && self.is_contiguous() && dst.is_contiguous() &&
	    ((self.scalar_type() == at::kFloat && (dst.scalar_type() == at::kBFloat16 || dst.scalar_type() == at::kHalf)) ||
	     (dst.scalar_type() == at::kFloat && (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kHalf)))) {
		uint64_t n = (uint64_t)self.numel();
		uint32_t ne0 = (n >= 256 && (n % 256 == 0)) ? 256u : (uint32_t)n;
		uint32_t rows = (uint32_t)(n / ne0);
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		enum go_dtype sdt = (self.scalar_type() == at::kFloat) ? GO_DT_FP32 :
				    (self.scalar_type() == at::kBFloat16 ? GO_DT_BF16 : GO_DT_FP16);
		enum go_dtype ddt = (dst.scalar_type() == at::kFloat) ? GO_DT_FP32 :
				    (dst.scalar_type() == at::kBFloat16 ? GO_DT_BF16 : GO_DT_FP16);
		uint64_t kva = (sdt == GO_DT_FP32 && ddt == GO_DT_BF16) ? r.k_cast_f32_bf16 :
			       (sdt == GO_DT_BF16 && ddt == GO_DT_FP32) ? r.k_cast_bf16_f32 :
			       (sdt == GO_DT_FP32 && ddt == GO_DT_FP16) ? r.k_cast_f32_f16  : r.k_cast_f16_f32;
		op.tensors[0] = mk_td(tensor_va(self), sdt, ne0, rows);
		op.tensors[1] = mk_td(tensor_va(dst),  ddt, ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0;
		if (kva == r.k_cast_f32_f16) {
			op.tensors[2] = mk_td(tensor_va(dst), GO_DT_FP32, 1, rows);
			op.n_tensors = 3;
			op.srf[1] = 0;
		}
		op.grid[0] = rows; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, kva, &op, nullptr, 0);
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open cast failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
		return dst;
	}

	/* General strided / cross-dtype copy via CPU staging */
	at::Tensor src_cpu;
	if (src_go) {
		size_t st_bytes = self.storage().nbytes();
		std::vector<uint8_t> tmp(st_bytes);
		if (st_bytes > 0) {
			std::lock_guard<std::recursive_mutex> lk(r.mu);
			go_memcpy_d2h(r.dev, tmp.data(), (uint64_t)(uintptr_t)self.storage().data(), st_bytes);
		}
		at::Tensor cpu_storage = at::from_blob(tmp.data(), { (int64_t)st_bytes }, at::kByte);
		at::Tensor src_view = at::empty({ 0 }, self.options().device(at::kCPU));
		src_view.set_(cpu_storage.storage(), self.storage_offset(), self.sizes(), self.strides());
		src_cpu = src_view.to(dst.scalar_type()).clone(at::MemoryFormat::Contiguous);
	} else {
		src_cpu = self.to(dst.scalar_type()).contiguous();
	}

	if (!dst_go) {
		dst.copy_(src_cpu);
		return dst;
	}
	if (dst.is_contiguous()) {
		r.pdma_calls.fetch_add(1);
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		TORCH_CHECK(go_memcpy_h2d(r.dev, tensor_va(dst), src_cpu.data_ptr(),
					  (size_t)src_cpu.numel() * src_cpu.element_size()) == 0,
			    "gaudi_open H2D copy failed: ", go_last_error());
		return dst;
	}
	/* Strided destination fallback (respects full backing storage & storage_offset!) */
	size_t dst_st_bytes = dst.storage().nbytes();
	std::vector<uint8_t> dst_buf(dst_st_bytes);
	if (dst_st_bytes > 0) {
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_memcpy_d2h(r.dev, dst_buf.data(), (uint64_t)(uintptr_t)dst.storage().data(), dst_st_bytes);
	}
	at::Tensor dst_cpu_storage = at::from_blob(dst_buf.data(), { (int64_t)dst_st_bytes }, at::kByte);
	at::Tensor dst_cpu_view = at::empty({ 0 }, dst.options().device(at::kCPU));
	dst_cpu_view.set_(dst_cpu_storage.storage(), dst.storage_offset(), dst.sizes(), dst.strides());
	dst_cpu_view.copy_(src_cpu);
	if (dst_st_bytes > 0) {
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_memcpy_h2d(r.dev, (uint64_t)(uintptr_t)dst.storage().data(), dst_buf.data(), dst_st_bytes);
	}
	return dst;
}

static at::Tensor _copy_from_and_resize(const at::Tensor &self, const at::Tensor &dst) {
	dst.resize_(self.sizes());
	return copy_from_impl(self, dst, false);
}

static const at::Tensor &resize_(const at::Tensor &self, c10::IntArrayRef size,
				 std::optional<c10::MemoryFormat> memory_format)
{
	(void)memory_format;
	auto *impl = self.unsafeGetTensorImpl();
	impl->set_sizes_contiguous(size);
	size_t need = (size_t)self.numel() * self.element_size();
	if (need > self.storage().nbytes()) {
		auto new_dp = g_allocator.allocate(need);
		impl->storage().set_data_ptr_noswap(std::move(new_dp));
		impl->storage().set_nbytes(need);
	}
	return self;
}

static at::Tensor &fill_scalar_(at::Tensor &self, const at::Scalar &value) {
	if (self.numel() == 0) return self;
	if (self.is_contiguous() && value.toDouble() == 0.0) {
		auto &r = rt();
		r.ensure_init();
		r.pdma_calls.fetch_add(1);
		TORCH_CHECK(go_memset(r.dev, tensor_va(self), 0, (size_t)self.numel() * self.element_size()) == 0,
			    "gaudi_open go_memset failed");
		return self;
	}
	at::Tensor cpu = at::full(self.sizes(), value, self.options().device(at::kCPU));
	copy_from_impl(cpu, self, false);
	return self;
}

static at::Scalar _local_scalar_dense(const at::Tensor &self) {
	at::Tensor cpu = at::empty({}, self.options().device(at::kCPU));
	copy_from_impl(self.contiguous(), cpu, false);
	return cpu.item();
}

/* ============================================================================
 * 3. Native 4-DCORE MME Kernels: mm, addmm, bmm (BF16 / FP16 / FP32)
 * ============================================================================ */

static void check_2d_layout(const at::Tensor &t, bool *trans, at::Tensor *owned) {
	if (t.is_contiguous()) {
		*trans = false;
		*owned = t;
	} else if (t.stride(0) == 1 && t.stride(1) == t.size(0)) {
		/* Column-major == transposed row-major! Zero copy for nn.Linear weight.T! */
		*trans = true;
		*owned = t;
	} else {
		*trans = false;
		*owned = t.contiguous();
	}
}

static at::Tensor mm_impl(const at::Tensor &a_in, const at::Tensor &b_in) {
	TORCH_CHECK(a_in.dim() == 2 && b_in.dim() == 2, "mm expects 2D tensors");
	TORCH_CHECK(a_in.size(1) == b_in.size(0), "mm shape mismatch");
	enum go_dtype dt;
	if (!to_mme_dtype(a_in.scalar_type(), &dt) || a_in.scalar_type() != b_in.scalar_type()) {
		return at::mm(a_in.cpu(), b_in.cpu()).to(a_in.device());
	}
	auto &r = rt();
	r.ensure_init();

	bool ta = false, tb = false;
	at::Tensor a, b;
	check_2d_layout(a_in, &ta, &a);
	check_2d_layout(b_in, &tb, &b);

	int64_t M = a.size(0), K = a.size(1), N = b.size(1);
	at::Tensor out = empty_memory_format({ M, N }, a.scalar_type(), std::nullopt, a.device(), std::nullopt, std::nullopt);
	if (M == 0 || N == 0 || K == 0) {
		fill_scalar_(out, 0);
		return out;
	}

	std::lock_guard<std::recursive_mutex> lk(r.mu);
	go_graph_reset(r.graph);
	struct go_gemm_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.M = (uint32_t)M; cfg.N = (uint32_t)N; cfg.K = (uint32_t)K; cfg.batch = 1;
	cfg.dt_in = dt; cfg.dt_out = dt;
	cfg.trans_a = ta; cfg.trans_b = tb;
	cfg.base_a = tensor_va(a); cfg.base_b = tensor_va(b); cfg.base_c = tensor_va(out);
	cfg.split_k = 1;
	go_sig_t s = go_emit_mme(r.graph, &cfg, nullptr, 0);
	TORCH_CHECK(s.target && go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
		    "gaudi_open MME mm failed: ", go_last_error());
	r.mme_calls.fetch_add(1);
	return out;
}

static void check_3d_layout(const at::Tensor &t, bool *trans, at::Tensor *owned) {
	if (t.is_contiguous()) {
		*trans = false;
		*owned = t;
	} else if (t.stride(1) == 1 && t.stride(2) == t.size(1) &&
		   (t.size(0) <= 1 || t.stride(0) == t.size(1) * t.size(2))) {
		/* Per-batch transposed [B, M, K] stored as contiguous [B, K, M] -> zero-copy MME transpose! */
		*trans = true;
		*owned = t;
	} else {
		*trans = false;
		*owned = t.contiguous();
	}
}

static at::Tensor bmm_impl(const at::Tensor &a_in, const at::Tensor &b_in) {
	TORCH_CHECK(a_in.dim() == 3 && b_in.dim() == 3, "bmm expects 3D tensors");
	enum go_dtype dt;
	if (!to_mme_dtype(a_in.scalar_type(), &dt) || a_in.scalar_type() != b_in.scalar_type()) {
		return at::bmm(a_in.cpu(), b_in.cpu()).to(a_in.device());
	}
	auto &r = rt();
	r.ensure_init();
	bool ta = false, tb = false;
	at::Tensor a, b;
	check_3d_layout(a_in, &ta, &a);
	check_3d_layout(b_in, &tb, &b);
	int64_t B = a.size(0), M = a.size(1), K = a.size(2), N = b.size(2);
	at::Tensor out = empty_memory_format({ B, M, N }, a.scalar_type(), std::nullopt, a.device(), std::nullopt, std::nullopt);
	if (B == 0 || M == 0 || N == 0 || K == 0) {
		fill_scalar_(out, 0);
		return out;
	}

	std::lock_guard<std::recursive_mutex> lk(r.mu);
	go_graph_reset(r.graph);
	struct go_gemm_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.M = (uint32_t)M; cfg.N = (uint32_t)N; cfg.K = (uint32_t)K; cfg.batch = (uint32_t)B;
	cfg.dt_in = dt; cfg.dt_out = dt;
	cfg.trans_a = ta; cfg.trans_b = tb;
	cfg.base_a = tensor_va(a); cfg.base_b = tensor_va(b); cfg.base_c = tensor_va(out);
	cfg.split_k = 1;
	go_sig_t s = go_emit_mme(r.graph, &cfg, nullptr, 0);
	TORCH_CHECK(s.target && go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
		    "gaudi_open MME bmm failed: ", go_last_error());
	r.mme_calls.fetch_add(1);
	return out;
}

static at::Tensor addmm_impl(const at::Tensor &self, const at::Tensor &mat1, const at::Tensor &mat2,
			     const at::Scalar &beta, const at::Scalar &alpha)
{
	at::Tensor prod = mm_impl(mat1, mat2);
	double bval = beta.toDouble();
	double aval = alpha.toDouble();
	if (aval == 1.0 && bval == 1.0) return at::add(prod, self);
	if (bval == 0.0) return (aval == 1.0) ? prod : at::mul(prod, aval);
	return at::add(at::mul(prod, aval), at::mul(self, bval));
}

/* ============================================================================
 * 4. Native 24-TPC Pure-ALU Kernels (Binop, Unary, Softmax, Embedding, RMSNorm)
 * ============================================================================ */

static at::Tensor run_scale_tpc(const at::Tensor &self, float scale, float bias);

static at::Tensor run_binop_tpc(const at::Tensor &a_in, const at::Tensor &b_in, uint32_t code) {
	c10::Device dev = (a_in.device().type() == kDevType) ? a_in.device() : b_in.device();
	/* Fast path for 0-D scalar tensors (including PyTorch CPU wrapped scalars in `tensor * 0.125`) */
	if (b_in.dim() == 0 && a_in.device().type() == kDevType &&
	    (a_in.scalar_type() == at::kFloat || a_in.scalar_type() == at::kBFloat16)) {
		float v = b_in.item<float>();
		if (code == 0) return run_scale_tpc(a_in, 1.0f, v);
		if (code == 1) return run_scale_tpc(a_in, 1.0f, -v);
		if (code == 2) return run_scale_tpc(a_in, v, 0.0f);
		return run_scale_tpc(a_in, 1.0f / v, 0.0f);
	}
	if (a_in.dim() == 0 && b_in.device().type() == kDevType &&
	    (b_in.scalar_type() == at::kFloat || b_in.scalar_type() == at::kBFloat16)) {
		float v = a_in.item<float>();
		if (code == 0) return run_scale_tpc(b_in, 1.0f, v);
		if (code == 2) return run_scale_tpc(b_in, v, 0.0f);
	}
	at::Tensor a_dev = (a_in.device().type() == kDevType) ? a_in : a_in.to(dev);
	at::Tensor b_dev = (b_in.device().type() == kDevType) ? b_in : b_in.to(dev);
	if (a_dev.scalar_type() != at::kFloat && a_dev.scalar_type() != at::kBFloat16) {
		at::Tensor ac = a_dev.cpu(), bc = b_dev.cpu();
		at::Tensor r = (code == 0) ? at::add(ac, bc) :
			       (code == 1) ? at::sub(ac, bc) :
			       (code == 2) ? at::mul(ac, bc) : at::div(ac, bc);
		return r.to(dev);
	}
	auto out_shape = at::infer_size(a_dev.sizes(), b_dev.sizes());
	at::Tensor a = (a_dev.scalar_type() == at::kFloat) ? a_dev.expand(out_shape).contiguous()
							   : a_dev.to(at::kFloat).expand(out_shape).contiguous();
	at::Tensor b = (b_dev.scalar_type() == at::kFloat) ? b_dev.expand(out_shape).contiguous()
							   : b_dev.to(at::kFloat).expand(out_shape).contiguous();
	int64_t n = a.numel();
	at::Tensor out_f32 = empty_memory_format(out_shape, at::kFloat, std::nullopt, dev, std::nullopt, std::nullopt);
	if (n > 0) {
		uint32_t d0 = (out_shape.size() >= 1 && out_shape.back() > 0) ? (uint32_t)out_shape.back() : (uint32_t)n;
		uint32_t d1 = (uint32_t)(n / d0);
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(tensor_va(a),       GO_DT_FP32, d0, d1);
		op.tensors[1] = mk_td(tensor_va(b),       GO_DT_FP32, d0, d1);
		op.tensors[2] = mk_td(tensor_va(out_f32), GO_DT_FP32, d0, d1);
		op.n_tensors = 3;
		op.srf[0] = d0; op.srf[1] = d1; op.srf[2] = 1; op.srf[3] = 1;
		op.srf[4] = d0; op.srf[5] = d1; op.srf[6] = 1; op.srf[7] = 1;
		op.srf[8] = code;
		op.grid[0] = d1; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, r.k_binop_f32, &op, nullptr, 0);
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open binop failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
	}
	return (a_in.scalar_type() == at::kFloat) ? out_f32 : out_f32.to(a_in.scalar_type());
}

static at::Tensor add_tensor(const at::Tensor &a, const at::Tensor &b, const at::Scalar &alpha) {
	if (alpha.toDouble() != 1.0) return run_binop_tpc(a, at::mul(b, alpha), 0u);
	return run_binop_tpc(a, b, 0u);
}
static at::Tensor sub_tensor(const at::Tensor &a, const at::Tensor &b, const at::Scalar &alpha) {
	if (alpha.toDouble() != 1.0) return run_binop_tpc(a, at::mul(b, alpha), 1u);
	return run_binop_tpc(a, b, 1u);
}
static at::Tensor mul_tensor(const at::Tensor &a, const at::Tensor &b) { return run_binop_tpc(a, b, 2u); }
static at::Tensor div_tensor(const at::Tensor &a, const at::Tensor &b) { return run_binop_tpc(a, b, 3u); }

/* Unary codes in go_unary_f32.c:
 * 1=SILU, 2=GELU, 3=RELU, 4=SIGMOID, 5=TANH, 6=NEG, 7=ABS, 8=SQR, 9=SQRT, 10=EXP */
static at::Tensor run_unary_tpc(const at::Tensor &self, uint32_t code) {
	if (self.scalar_type() != at::kFloat && self.scalar_type() != at::kBFloat16) {
		return self.cpu(); /* fallback handled by caller if needed */
	}
	at::Tensor x = (self.scalar_type() == at::kFloat) ? self.contiguous() : self.to(at::kFloat).contiguous();
	int64_t n = x.numel();
	at::Tensor out_f32 = empty_memory_format(self.sizes(), at::kFloat, std::nullopt, self.device(), std::nullopt, std::nullopt);
	if (n > 0) {
		uint32_t ne0 = (self.dim() >= 1 && self.size(-1) > 0) ? (uint32_t)self.size(-1) : (uint32_t)n;
		uint32_t rows = (uint32_t)(n / ne0);
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(tensor_va(x),       GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(tensor_va(out_f32), GO_DT_FP32, ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0; op.srf[1] = code;
		op.grid[0] = rows; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, r.k_unary_f32, &op, nullptr, 0);
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open unary failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
	}
	return (self.scalar_type() == at::kFloat) ? out_f32 : out_f32.to(self.scalar_type());
}

static at::Tensor run_scale_tpc(const at::Tensor &self, float scale, float bias) {
	if (self.scalar_type() != at::kFloat && self.scalar_type() != at::kBFloat16) {
		return (self.cpu() * scale + bias).to(self.device());
	}
	at::Tensor x = (self.scalar_type() == at::kFloat) ? self.contiguous() : self.to(at::kFloat).contiguous();
	int64_t n = x.numel();
	at::Tensor out_f32 = empty_memory_format(self.sizes(), at::kFloat, std::nullopt, self.device(), std::nullopt, std::nullopt);
	if (n > 0) {
		uint32_t ne0 = (self.dim() >= 1 && self.size(-1) > 0) ? (uint32_t)self.size(-1) : (uint32_t)n;
		uint32_t rows = (uint32_t)(n / ne0);
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(tensor_va(x),       GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(tensor_va(out_f32), GO_DT_FP32, ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0; op.srf[1] = 0u; /* SCALE: x * p0 + p1 */
		op.srf[2] = f32_bits(scale);
		op.srf[3] = f32_bits(bias);
		op.grid[0] = rows; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, r.k_unary_f32, &op, nullptr, 0);
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open scale failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
	}
	return (self.scalar_type() == at::kFloat) ? out_f32 : out_f32.to(self.scalar_type());
}

static at::Tensor add_scalar(const at::Tensor &self, const at::Scalar &other, const at::Scalar &alpha) {
	return run_scale_tpc(self, 1.0f, (float)(other.toDouble() * alpha.toDouble()));
}

static at::Tensor mul_scalar(const at::Tensor &self, const at::Scalar &other) {
	return run_scale_tpc(self, (float)other.toDouble(), 0.0f);
}

static at::Tensor &add_tensor_(at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha) {
	at::Tensor res = add_tensor(self, other, alpha);
	copy_from_impl(res, self, false);
	return self;
}

static at::Tensor &sub_tensor_(at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha) {
	at::Tensor res = sub_tensor(self, other, alpha);
	copy_from_impl(res, self, false);
	return self;
}

static at::Tensor &mul_scalar_(at::Tensor &self, const at::Scalar &other) {
	at::Tensor res = mul_scalar(self, other);
	copy_from_impl(res, self, false);
	return self;
}

static at::Tensor silu_impl(const at::Tensor &x)    { return run_unary_tpc(x, 1u); }
static at::Tensor silu_backward_impl(const at::Tensor &grad_output, const at::Tensor &self) {
	/* d/dx [x * sigmoid(x)] = sigmoid(x) * (1 + x * (1 - sigmoid(x))) — 100% on 24 TPCs! */
	at::Tensor sig = run_unary_tpc(self, 4u);
	at::Tensor one_minus_sig = run_scale_tpc(sig, -1.0f, 1.0f);
	at::Tensor term = run_scale_tpc(run_binop_tpc(self, one_minus_sig, 2u), 1.0f, 1.0f);
	at::Tensor deriv = run_binop_tpc(sig, term, 2u);
	return run_binop_tpc(grad_output, deriv, 2u);
}

static at::Tensor softmax_backward_impl(const at::Tensor &grad_output, const at::Tensor &output,
					int64_t dim, at::ScalarType input_dtype) {
	int64_t d = (dim < 0) ? (dim + output.dim()) : dim;
	if (d != output.dim() - 1 || (output.scalar_type() != at::kFloat && output.scalar_type() != at::kBFloat16)) {
		return at::_softmax_backward_data(grad_output.cpu(), output.cpu(), dim, input_dtype).to(output.device());
	}
	at::Tensor prod = run_binop_tpc(grad_output, output, 2u);
	at::Tensor sum = prod.sum(d, /*keepdim=*/true);
	at::Tensor diff = run_binop_tpc(grad_output, sum, 1u);
	at::Tensor res = run_binop_tpc(output, diff, 2u);
	return (res.scalar_type() == input_dtype) ? res : res.to(input_dtype);
}

static at::Tensor sdpa_impl(
	const at::Tensor &query,
	const at::Tensor &key,
	const at::Tensor &value,
	const std::optional<at::Tensor> &attn_mask,
	double dropout_p,
	bool is_causal,
	std::optional<double> scale_opt,
	bool enable_gqa)
{
	const bool ok_shape = (query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
			       query.size(0) == key.size(0) && key.size(0) == value.size(0) &&
			       key.size(1) == value.size(1) && key.size(2) == value.size(2) &&
			       query.size(3) == key.size(3) && key.size(3) == value.size(3));
	const int64_t D = ok_shape ? query.size(3) : 0;
	const int64_t n_q = ok_shape ? query.size(1) : 0;
	const int64_t n_kv = ok_shape ? key.size(1) : 0;
	const bool ok_heads = ok_shape && n_kv > 0 && (n_q == n_kv || (enable_gqa && (n_q % n_kv == 0)));
	const bool ok_dtype = (query.scalar_type() == at::kFloat || query.scalar_type() == at::kBFloat16) &&
			      (key.scalar_type() == query.scalar_type()) &&
			      (value.scalar_type() == query.scalar_type());
	const bool ok_mask = !attn_mask.has_value() || !attn_mask->defined() ||
			     (attn_mask->dim() == 2 &&
			      (attn_mask->scalar_type() == at::kFloat || attn_mask->scalar_type() == at::kHalf));

	if (!ok_heads || !ok_dtype || !ok_mask || dropout_p != 0.0 || !(D == 64 || D == 128 || D == 256)) {
		return at::scaled_dot_product_attention(
			query.cpu(), key.cpu(), value.cpu(),
			(attn_mask.has_value() && attn_mask->defined())
				? std::optional<at::Tensor>(attn_mask->cpu()) : std::nullopt,
			dropout_p, is_causal, scale_opt, enable_gqa).to(query.device());
	}

	const int64_t B = query.size(0);
	const int64_t S_q = query.size(2);
	const int64_t S_kv = key.size(2);
	const float scale = (float)scale_opt.value_or(1.0 / std::sqrt((double)D));

	/* Convert Q -> FP32 and K,V -> BF16 BEFORE locking & resetting r.graph! */
	at::Tensor q_f32 = (query.scalar_type() == at::kFloat) ? query.contiguous() : query.to(at::kFloat).contiguous();
	at::Tensor k_bf  = (key.scalar_type() == at::kBFloat16) ? key.contiguous() : key.to(at::kBFloat16).contiguous();
	at::Tensor v_bf  = (value.scalar_type() == at::kBFloat16) ? value.contiguous() : value.to(at::kBFloat16).contiguous();
	at::Tensor m_contig;
	int mask_mode = 0;
	if (attn_mask.has_value() && attn_mask->defined()) {
		m_contig = attn_mask->contiguous();
		mask_mode = (m_contig.scalar_type() == at::kFloat) ? 1 : 2;
	}
	at::Tensor out_f32 = empty_memory_format({ B, n_q, S_q, D }, at::kFloat, std::nullopt,
						 query.device(), std::nullopt, std::nullopt);

	if (out_f32.numel() > 0) {
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_scratch_reset(r.dev);
		go_graph_reset(r.graph);
		go_sig_t sig{ 0, 0 };
		const uint64_t q_b_bytes = (uint64_t)n_q * (uint64_t)S_q * (uint64_t)D * 4ull;
		const uint64_t kv_b_bytes = (uint64_t)n_kv * (uint64_t)S_kv * (uint64_t)D * 2ull;
		for (int64_t b = 0; b < B; ++b) {
			struct go_fa2_prefill_cfg fcfg;
			memset(&fcfg, 0, sizeof(fcfg));
			fcfg.q_len        = (uint32_t)S_q;
			fcfg.kv_len       = (uint32_t)S_kv;
			fcfg.start_pos    = 0;
			fcfg.n_q_heads    = (uint32_t)n_q;
			fcfg.n_kv_heads   = (uint32_t)n_kv;
			fcfg.head_dim     = (uint32_t)D;
			fcfg.scale        = scale;
			fcfg.causal       = is_causal;
			fcfg.is_paged     = false;
			fcfg.q_va         = tensor_va(q_f32) + (uint64_t)b * q_b_bytes;
			fcfg.k_va         = tensor_va(k_bf)  + (uint64_t)b * kv_b_bytes;
			fcfg.v_va         = tensor_va(v_bf)  + (uint64_t)b * kv_b_bytes;
			fcfg.o_va         = tensor_va(out_f32) + (uint64_t)b * q_b_bytes;
			fcfg.q_head_major = 1; /* PyTorch [B, n_q, S_q, D] == [D, S_q, n_q, B] */
			fcfg.o_head_major = 1;
			if (mask_mode != 0) {
				fcfg.mask_mode    = mask_mode;
				fcfg.mask_va      = tensor_va(m_contig);
				fcfg.mask_stride1 = (uint32_t)m_contig.size(1);
			}
			sig = go_emit_flash_attn_prefill_mme(
				r.dev, r.graph, &fcfg,
				sig.target ? &sig : nullptr, sig.target ? 1 : 0, nullptr);
			TORCH_CHECK(sig.target != 0, "gaudi_open MME-FA2 SDPA emit failed: ", go_last_error());
		}
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &sig, 1, 60, nullptr) == 0,
			    "gaudi_open MME-FA2 SDPA exec failed: ", go_last_error());
		r.sdpa_calls.fetch_add(1);
		r.mme_calls.fetch_add(2 * (uint64_t)B);
	}
	return (query.scalar_type() == at::kFloat) ? out_f32 : out_f32.to(query.scalar_type());
}
static at::Tensor gelu_impl(const at::Tensor &x, c10::string_view approx) {
	(void)approx;
	return run_unary_tpc(x, 2u);
}
static at::Tensor relu_impl(const at::Tensor &x)    { return run_unary_tpc(x, 3u); }
static at::Tensor sigmoid_impl(const at::Tensor &x) { return run_unary_tpc(x, 4u); }
static at::Tensor tanh_impl(const at::Tensor &x)    { return run_unary_tpc(x, 5u); }
static at::Tensor neg_impl(const at::Tensor &x)     { return run_unary_tpc(x, 6u); }
static at::Tensor abs_impl(const at::Tensor &x)     { return run_unary_tpc(x, 7u); }
static at::Tensor sqrt_impl(const at::Tensor &x)    { return run_unary_tpc(x, 9u); }
static at::Tensor exp_impl(const at::Tensor &x)     { return run_unary_tpc(x, 10u); }

static at::Tensor softmax_impl(const at::Tensor &self, int64_t dim, bool half_to_float) {
	int64_t d = (dim < 0) ? (dim + self.dim()) : dim;
	if (d != self.dim() - 1 || (self.scalar_type() != at::kFloat && self.scalar_type() != at::kBFloat16)) {
		return at::_softmax(self.cpu(), dim, half_to_float).to(self.device());
	}
	at::Tensor x = (self.scalar_type() == at::kFloat) ? self.contiguous() : self.to(at::kFloat).contiguous();
	uint32_t ne0 = (uint32_t)x.size(-1);
	uint32_t rows = (uint32_t)(x.numel() / ne0);
	at::Tensor out_f32 = empty_memory_format(self.sizes(), at::kFloat, std::nullopt, self.device(), std::nullopt, std::nullopt);
	if (x.numel() > 0) {
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(tensor_va(x),       GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(tensor_va(x),       GO_DT_FP32, ne0, rows);
		op.tensors[2] = mk_td(tensor_va(out_f32), GO_DT_FP32, ne0, rows);
		op.n_tensors = 3;
		op.srf[0] = ne0; op.srf[1] = rows; op.srf[2] = 1; op.srf[3] = 1;
		op.srf[4] = 1; op.srf[5] = 1; op.srf[6] = 0; op.srf[7] = f32_bits(1.0f);
		op.grid[0] = rows; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, r.k_softmax_f32, &op, nullptr, 0);
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open softmax failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
	}
	return (half_to_float || self.scalar_type() == at::kFloat) ? out_f32 : out_f32.to(self.scalar_type());
}

static at::Tensor embedding_impl(const at::Tensor &weight, const at::Tensor &indices,
				 int64_t padding_idx, bool scale_grad_by_freq, bool sparse)
{
	(void)padding_idx; (void)scale_grad_by_freq; (void)sparse;
	if (weight.scalar_type() != at::kFloat && weight.scalar_type() != at::kBFloat16) {
		return at::embedding(weight.cpu(), indices.cpu()).to(weight.device());
	}
	at::Tensor w = weight.contiguous();
	at::Tensor ids_i32 = indices.to(at::kInt).contiguous();
	std::vector<int64_t> out_sizes(indices.sizes().begin(), indices.sizes().end());
	out_sizes.push_back(w.size(1));
	uint32_t ne0 = (uint32_t)w.size(1);
	uint32_t n_rows = (uint32_t)w.size(0);
	uint32_t n_ids = (uint32_t)ids_i32.numel();
	at::Tensor out_f32 = empty_memory_format(out_sizes, at::kFloat, std::nullopt, weight.device(), std::nullopt, std::nullopt);
	if (n_ids > 0) {
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		uint32_t stype = (w.scalar_type() == at::kFloat) ? 0u : 1u;
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(tensor_va(w),       stype == 0 ? GO_DT_FP32 : GO_DT_BF16, ne0, n_rows);
		op.tensors[1] = mk_td(tensor_va(ids_i32), GO_DT_INT32, n_ids, 1);
		op.tensors[2] = mk_td(tensor_va(out_f32), GO_DT_FP32,  ne0, n_ids);
		op.n_tensors = 3;
		op.srf[0] = ne0; op.srf[1] = n_ids; op.srf[2] = 1; op.srf[3] = 1; op.srf[4] = 1;
		op.srf[5] = stype; op.srf[6] = ne0 * (stype == 0 ? 4u : 2u); op.srf[7] = n_rows;
		op.grid[0] = n_ids; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, r.k_get_rows, &op, nullptr, 0);
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open embedding failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
	}
	return (weight.scalar_type() == at::kFloat) ? out_f32 : out_f32.to(weight.scalar_type());
}

static at::Tensor rms_norm_impl(const at::Tensor &input, c10::IntArrayRef normalized_shape,
				const std::optional<at::Tensor> &weight, std::optional<double> eps_opt)
{
	if (normalized_shape.size() != 1 || (input.scalar_type() != at::kFloat && input.scalar_type() != at::kBFloat16)) {
		return at::rms_norm(input.cpu(), normalized_shape,
				    weight.has_value() ? std::optional<at::Tensor>(weight->cpu()) : std::nullopt,
				    eps_opt).to(input.device());
	}
	float eps = (float)eps_opt.value_or(1e-6);
	at::Tensor x = (input.scalar_type() == at::kFloat) ? input.contiguous() : input.to(at::kFloat).contiguous();
	uint32_t ne0 = (uint32_t)normalized_shape[0];
	uint32_t rows = (uint32_t)(x.numel() / ne0);
	at::Tensor out_f32 = empty_memory_format(input.sizes(), at::kFloat, std::nullopt, input.device(), std::nullopt, std::nullopt);
	at::Tensor w_f32;
	if (weight.has_value() && weight->defined()) {
		w_f32 = (weight->scalar_type() == at::kFloat) ? weight->contiguous() : weight->to(at::kFloat).contiguous();
	}
	if (x.numel() > 0) {
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(tensor_va(x),       GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(tensor_va(out_f32), GO_DT_FP32, ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0; op.srf[1] = f32_bits(eps); op.srf[2] = 0;
		op.grid[0] = rows; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, r.k_rms_norm_f32, &op, nullptr, 0);
		if (w_f32.defined()) {
			struct go_tpc_op mul;
			memset(&mul, 0, sizeof(mul));
			mul.tensors[0] = mk_td(tensor_va(out_f32), GO_DT_FP32, ne0, rows);
			mul.tensors[1] = mk_td(tensor_va(w_f32),   GO_DT_FP32, ne0, 1);
			mul.tensors[2] = mk_td(tensor_va(out_f32), GO_DT_FP32, ne0, rows);
			mul.n_tensors = 3;
			mul.srf[0] = ne0; mul.srf[1] = rows; mul.srf[2] = 1; mul.srf[3] = 1;
			mul.srf[4] = ne0; mul.srf[5] = 1;    mul.srf[6] = 1; mul.srf[7] = 1;
			mul.srf[8] = 2u;
			mul.grid[0] = rows; mul.grid[1] = 1;
			s = go_emit_tpc(r.graph, r.k_binop_f32, &mul, &s, 1);
		}
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open rms_norm failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
	}
	return (input.scalar_type() == at::kFloat) ? out_f32 : out_f32.to(input.scalar_type());
}

static void gaudi_open_cpu_fallback(const c10::OperatorHandle &op, torch::jit::Stack *stack) {
	at::native::cpu_fallback(op, stack);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
	m.impl("empty.memory_format",   &empty_memory_format);
	m.impl("empty_strided",         &empty_strided);
	m.impl("as_strided",            &at::native::as_strided_tensorimpl);
	m.impl("view",                  &at::native::view);
	m.impl("_copy_from",            &copy_from_impl);
	m.impl("_copy_from_and_resize", &_copy_from_and_resize);
	m.impl("resize_",               &resize_);
	m.impl("fill_.Scalar",          &fill_scalar_);
	m.impl("_local_scalar_dense",   &_local_scalar_dense);
	m.impl("mm",                    &mm_impl);
	m.impl("addmm",                 &addmm_impl);
	m.impl("bmm",                   &bmm_impl);
	m.impl("add.Tensor",            &add_tensor);
	m.impl("add.Scalar",            &add_scalar);
	m.impl("add_.Tensor",           &add_tensor_);
	m.impl("sub.Tensor",            &sub_tensor);
	m.impl("sub_.Tensor",           &sub_tensor_);
	m.impl("mul.Tensor",            &mul_tensor);
	m.impl("mul.Scalar",            &mul_scalar);
	m.impl("mul_.Scalar",           &mul_scalar_);
	m.impl("div.Tensor",            &div_tensor);
	m.impl("silu",                  &silu_impl);
	m.impl("silu_backward",         &silu_backward_impl);
	m.impl("gelu",                  &gelu_impl);
	m.impl("relu",                  &relu_impl);
	m.impl("sigmoid",               &sigmoid_impl);
	m.impl("tanh",                  &tanh_impl);
	m.impl("neg",                   &neg_impl);
	m.impl("abs",                   &abs_impl);
	m.impl("exp",                   &exp_impl);
	m.impl("sqrt",                  &sqrt_impl);
	m.impl("_softmax",              &softmax_impl);
	m.impl("_softmax_backward_data",&softmax_backward_impl);
	m.impl("embedding",             &embedding_impl);
	m.impl("rms_norm",              &rms_norm_impl);
	m.impl("scaled_dot_product_attention", &sdpa_impl);
}

/* ============================================================================
 * 5. Persistent .gplan Graph Compiler Bindings for torch.compile(backend="gaudi_open")
 * ============================================================================ */

struct CompiledPlan {
	go_plan_t *plan = nullptr;
	uint32_t   n_mme = 0;
	uint32_t   n_tpc = 0;

	~CompiledPlan() { destroy(); }
	void destroy() {
		if (!plan) return;
		auto &r = rt();
		if (r.alive.load() && r.dev) {
			std::lock_guard<std::recursive_mutex> lk(r.mu);
			if (r.dev) go_plan_destroy(r.dev, plan);
		}
		plan = nullptr;
	}
	double execute() {
		TORCH_CHECK(plan != nullptr, "CompiledPlan already destroyed");
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		double us = 0.0;
		int rc = go_plan_exec(r.dev, plan, 60, &us);
		TORCH_CHECK(rc == 0, "gaudi_open compiled .gplan exec failed: ", go_last_error());
		r.plan_execs.fetch_add(1);
		r.mme_calls.fetch_add(n_mme);
		r.tpc_calls.fetch_add(n_tpc);
		return us;
	}
};

struct PlanBuilder {
	go_graph_t *g = nullptr;
	go_sig_t    sig{ 0, 0 };
	uint32_t    n_mme = 0;
	uint32_t    n_tpc = 0;

	PlanBuilder() {
		auto &r = rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		g = go_graph_create(r.dev, 0);
		TORCH_CHECK(g != nullptr, "PlanBuilder go_graph_create failed");
	}
	~PlanBuilder() {
		if (g) { go_graph_destroy(g); g = nullptr; }
	}

	static enum go_dtype code_to_dt(int c) {
		if (c == 1) return GO_DT_BF16;
		if (c == 2) return GO_DT_FP16;
		return GO_DT_FP32;
	}

	void emit_mm(uint64_t a_va, uint64_t b_va, uint64_t c_va,
		     uint32_t M, uint32_t N, uint32_t K, int dt_code, bool ta, bool tb) {
		struct go_gemm_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = 1;
		cfg.dt_in = code_to_dt(dt_code); cfg.dt_out = code_to_dt(dt_code);
		cfg.trans_a = ta; cfg.trans_b = tb;
		cfg.base_a = a_va; cfg.base_b = b_va; cfg.base_c = c_va;
		cfg.split_k = 1;
		sig = go_emit_mme(g, &cfg, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_mm failed");
		n_mme++;
	}

	void emit_bmm(uint64_t a_va, uint64_t b_va, uint64_t c_va,
		      uint32_t B, uint32_t M, uint32_t N, uint32_t K, int dt_code, bool ta, bool tb) {
		struct go_gemm_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = B;
		cfg.dt_in = code_to_dt(dt_code); cfg.dt_out = code_to_dt(dt_code);
		cfg.trans_a = ta; cfg.trans_b = tb;
		cfg.base_a = a_va; cfg.base_b = b_va; cfg.base_c = c_va;
		cfg.split_k = 1;
		sig = go_emit_mme(g, &cfg, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_bmm failed");
		n_mme++;
	}

	void emit_sdpa(uint64_t q_f32_va, uint64_t k_bf16_va, uint64_t v_bf16_va, uint64_t o_f32_va,
		       uint32_t B, uint32_t n_q, uint32_t n_kv, uint32_t S_q, uint32_t S_kv, uint32_t D,
		       float scale, bool causal, int mask_mode, uint64_t mask_va, uint32_t mask_stride1) {
		auto &r = rt();
		const uint64_t q_b_bytes  = (uint64_t)n_q * (uint64_t)S_q * (uint64_t)D * 4ull;
		const uint64_t kv_b_bytes = (uint64_t)n_kv * (uint64_t)S_kv * (uint64_t)D * 2ull;
		for (uint32_t b = 0; b < B; ++b) {
			struct go_fa2_prefill_cfg fc;
			memset(&fc, 0, sizeof(fc));
			fc.q_len        = S_q;
			fc.kv_len       = S_kv;
			fc.start_pos    = 0;
			fc.n_q_heads    = n_q;
			fc.n_kv_heads   = n_kv;
			fc.head_dim     = D;
			fc.scale        = scale;
			fc.causal       = causal;
			fc.is_paged     = false;
			fc.q_va         = q_f32_va + (uint64_t)b * q_b_bytes;
			fc.k_va         = k_bf16_va + (uint64_t)b * kv_b_bytes;
			fc.v_va         = v_bf16_va + (uint64_t)b * kv_b_bytes;
			fc.o_va         = o_f32_va + (uint64_t)b * q_b_bytes;
			fc.q_head_major = 1;
			fc.o_head_major = 1;
			if (mask_mode != 0 && mask_va != 0) {
				fc.mask_mode    = mask_mode;
				fc.mask_va      = mask_va;
				fc.mask_stride1 = mask_stride1;
			}
			sig = go_emit_flash_attn_prefill_mme(
				r.dev, g, &fc, sig.target ? &sig : nullptr, sig.target ? 1 : 0, nullptr);
			TORCH_CHECK(sig.target != 0, "PlanBuilder emit_sdpa failed: ", go_last_error());
			n_mme += 2;
			n_tpc += 4;
		}
	}

	/* Emit strided 4D transpose/permute copy inside .gplan (e.g. [B, S, H, D] <-> [B, H, S, D])! */
	void emit_permute_4d(uint64_t src_va, uint64_t dst_va, int dt_code,
			     uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
			     uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3) {
		auto &r = rt();
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		bool c0 = (s0 == 1);
		if (c0) {
			op.tensors[0] = mk_td(src_va, code_to_dt(dt_code), d0, d1, d2, d3);
			op.tensors[0].strides[0] = s0; op.tensors[0].strides[1] = s1;
			op.tensors[0].strides[2] = s2; op.tensors[0].strides[3] = s3;
		} else {
			op.tensors[0] = mk_td(src_va, code_to_dt(dt_code), 65536u, 65536u, 1u, 1u);
			op.tensors[0].strides[0] = 1; op.tensors[0].strides[1] = 65536;
		}
		op.tensors[1] = mk_td(dst_va, code_to_dt(dt_code), d0, d1, d2, d3);
		op.n_tensors = 2;
		op.srf[0] = d0; op.srf[1] = d1; op.srf[2] = d2; op.srf[3] = d3;
		op.srf[4] = (uint32_t)dt_code; op.srf[5] = (uint32_t)dt_code;
		op.srf[6] = c0 ? 1u : 0u;
		op.srf[7] = (uint32_t)s0; op.srf[8] = (uint32_t)s1;
		op.srf[9] = (uint32_t)s2; op.srf[10] = (uint32_t)s3;
		op.grid[0] = d1 * d2 * d3; op.grid[1] = 1;
		sig = go_emit_tpc(g, r.k_cpy_4d, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_permute_4d failed");
		n_tpc++;
	}

	void emit_binop(uint64_t a_va, uint64_t b_va, uint64_t c_va,
			uint32_t d0, uint32_t d1, uint32_t b0, uint32_t b1, uint32_t code) {
		auto &r = rt();
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(a_va, GO_DT_FP32, d0, d1);
		op.tensors[1] = mk_td(b_va, GO_DT_FP32, b0, b1);
		op.tensors[2] = mk_td(c_va, GO_DT_FP32, d0, d1);
		op.n_tensors = 3;
		op.srf[0] = d0; op.srf[1] = d1; op.srf[2] = 1; op.srf[3] = 1;
		op.srf[4] = b0; op.srf[5] = b1; op.srf[6] = 1; op.srf[7] = 1;
		op.srf[8] = code;
		op.grid[0] = d1; op.grid[1] = 1;
		sig = go_emit_tpc(g, r.k_binop_f32, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_binop failed");
		n_tpc++;
	}

	void emit_unary(uint64_t x_va, uint64_t y_va, uint32_t ne0, uint32_t rows,
			uint32_t code, float p0, float p1) {
		auto &r = rt();
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(x_va, GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(y_va, GO_DT_FP32, ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0; op.srf[1] = code;
		op.srf[2] = f32_bits(p0); op.srf[3] = f32_bits(p1);
		op.grid[0] = rows; op.grid[1] = 1;
		sig = go_emit_tpc(g, r.k_unary_f32, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_unary failed");
		n_tpc++;
	}

	void emit_cast(uint64_t src_va, uint64_t dst_va, uint32_t ne0, uint32_t rows, int src_dt, int dst_dt) {
		auto &r = rt();
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(src_va, code_to_dt(src_dt), ne0, rows);
		op.tensors[1] = mk_td(dst_va, code_to_dt(dst_dt), ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0;
		op.grid[0] = rows; op.grid[1] = 1;
		uint64_t kva = (src_dt == 0 && dst_dt == 1) ? r.k_cast_f32_bf16 : r.k_cast_bf16_f32;
		sig = go_emit_tpc(g, kva, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_cast failed");
		n_tpc++;
	}

	void emit_rms_norm(uint64_t x_va, uint64_t w_va, uint64_t y_va, uint32_t ne0, uint32_t rows, float eps) {
		auto &r = rt();
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(x_va, GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(y_va, GO_DT_FP32, ne0, rows);
		op.n_tensors = 2;
		op.srf[0] = ne0; op.srf[1] = f32_bits(eps); op.srf[2] = 0;
		op.grid[0] = rows; op.grid[1] = 1;
		sig = go_emit_tpc(g, r.k_rms_norm_f32, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_rms_norm failed");
		n_tpc++;
		if (w_va != 0) {
			emit_binop(y_va, w_va, y_va, ne0, rows, ne0, 1, 2u);
		}
	}

	void emit_softmax(uint64_t x_va, uint64_t y_va, uint32_t ne0, uint32_t rows) {
		auto &r = rt();
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(x_va, GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(x_va, GO_DT_FP32, ne0, rows);
		op.tensors[2] = mk_td(y_va, GO_DT_FP32, ne0, rows);
		op.n_tensors = 3;
		op.srf[0] = ne0; op.srf[1] = rows; op.srf[2] = 1; op.srf[3] = 1;
		op.srf[4] = 1; op.srf[5] = 1; op.srf[6] = 0; op.srf[7] = f32_bits(1.0f);
		op.grid[0] = rows; op.grid[1] = 1;
		sig = go_emit_tpc(g, r.k_softmax_f32, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_softmax failed");
		n_tpc++;
	}

	void emit_sdpa_backward(uint64_t q_f32_va, uint64_t k_bf16_va, uint64_t v_bf16_va,
				uint64_t o_f32_va, uint64_t do_f32_va,
				uint64_t dq_f32_va, uint64_t dk_f32_va, uint64_t dv_f32_va,
				uint32_t B, uint32_t n_q, uint32_t n_kv, uint32_t S_q, uint32_t S_kv,
				uint32_t D, float scale, bool causal) {
		auto &r = rt();
		const uint64_t q_b_bytes  = (uint64_t)n_q * (uint64_t)S_q * (uint64_t)D * 4ull;
		const uint64_t kv_bf_b    = (uint64_t)n_kv * (uint64_t)S_kv * (uint64_t)D * 2ull;
		const uint64_t kv_f32_b   = (uint64_t)n_kv * (uint64_t)S_kv * (uint64_t)D * 4ull;
		for (uint32_t b = 0; b < B; ++b) {
			struct go_fa2_backward_cfg bc;
			memset(&bc, 0, sizeof(bc));
			bc.q_len = S_q; bc.kv_len = S_kv;
			bc.n_q_heads = n_q; bc.n_kv_heads = n_kv; bc.head_dim = D;
			bc.scale = scale; bc.causal = causal;
			bc.q_va  = q_f32_va  + (uint64_t)b * q_b_bytes;
			bc.k_va  = k_bf16_va + (uint64_t)b * kv_bf_b;
			bc.v_va  = v_bf16_va + (uint64_t)b * kv_bf_b;
			bc.o_va  = o_f32_va  + (uint64_t)b * q_b_bytes;
			bc.do_va = do_f32_va + (uint64_t)b * q_b_bytes;
			bc.dq_va = dq_f32_va + (uint64_t)b * q_b_bytes;
			bc.dk_va = dk_f32_va + (uint64_t)b * kv_f32_b;
			bc.dv_va = dv_f32_va + (uint64_t)b * kv_f32_b;
			sig = go_emit_flash_attn_backward_mme(
				r.dev, g, &bc, sig.target ? &sig : nullptr, sig.target ? 1 : 0, nullptr);
			TORCH_CHECK(sig.target != 0, "PlanBuilder emit_sdpa_backward failed: ", go_last_error());
			n_mme += 5;
			n_tpc += 6;
		}
	}

	void emit_adamw_step(uint64_t param_va, uint64_t grad_va, uint64_t m_va, uint64_t v_va,
			     uint32_t ne0, uint32_t rows, double beta1, double beta2,
			     double step_size, double inv_sqrt_bc2, double wd_factor, double eps) {
		auto &r = rt();
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = mk_td(param_va, GO_DT_FP32, ne0, rows);
		op.tensors[1] = mk_td(grad_va,  GO_DT_FP32, ne0, rows);
		op.tensors[2] = mk_td(m_va,     GO_DT_FP32, ne0, rows);
		op.tensors[3] = mk_td(v_va,     GO_DT_FP32, ne0, rows);
		op.n_tensors = 4;
		op.srf[0] = ne0;
		op.srf[1] = f32_bits((float)beta1);
		op.srf[2] = f32_bits((float)beta2);
		op.srf[3] = f32_bits((float)step_size);
		op.srf[4] = f32_bits((float)inv_sqrt_bc2);
		op.srf[5] = f32_bits((float)wd_factor);
		op.srf[6] = f32_bits((float)eps);
		op.grid[0] = rows; op.grid[1] = 1;
		sig = go_emit_tpc(g, r.k_adamw_step, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "PlanBuilder emit_adamw_step failed");
		n_tpc++;
	}

	void emit_silu_backward(uint64_t grad_out_va, uint64_t x_va, uint64_t grad_in_va,
				uint64_t tmp1_va, uint64_t tmp2_va, uint32_t ne0, uint32_t rows) {
		/* sig = sigmoid(x); tmp2 = 1 - sig; tmp2 = x * tmp2 + 1; tmp1 = sig * tmp2; grad_in = grad_out * tmp1 */
		emit_unary(x_va, tmp1_va, ne0, rows, 4u, 0.0f, 0.0f);       /* tmp1 = sig */
		emit_unary(tmp1_va, tmp2_va, ne0, rows, 0u, -1.0f, 1.0f);   /* tmp2 = 1 - sig */
		emit_binop(x_va, tmp2_va, tmp2_va, ne0, rows, ne0, rows, 2u); /* tmp2 = x * (1 - sig) */
		emit_unary(tmp2_va, tmp2_va, ne0, rows, 0u, 1.0f, 1.0f);    /* tmp2 = 1 + x*(1 - sig) */
		emit_binop(tmp1_va, tmp2_va, tmp1_va, ne0, rows, ne0, rows, 2u); /* tmp1 = sig * (1 + x*(1-sig)) */
		emit_binop(grad_out_va, tmp1_va, grad_in_va, ne0, rows, ne0, rows, 2u);
	}

	static enum go_dtype scalar_to_go_dt(at::ScalarType st) {
		switch (st) {
		case at::kFloat:    return GO_DT_FP32;
		case at::kBFloat16: return GO_DT_BF16;
		case at::kHalf:     return GO_DT_FP16;
		case at::kInt:      return GO_DT_INT32;
		case at::kByte:     return GO_DT_UINT8;
		case at::kChar:     return GO_DT_INT8;
		default:            return GO_DT_FP32;
		}
	}

	void emit_custom_tpc(uint64_t kernel_va,
			     const std::vector<at::Tensor> &tensors,
			     const std::vector<std::vector<uint32_t>> &dims,
			     const std::vector<uint32_t> &srf,
			     const std::vector<uint32_t> &grid) {
		TORCH_CHECK(kernel_va != 0, "emit_custom_tpc: kernel_va must be non-zero");
		TORCH_CHECK(!tensors.empty() && tensors.size() <= 16, "emit_custom_tpc: 1..16 tensors required");
		TORCH_CHECK(dims.size() == tensors.size(), "emit_custom_tpc: dims size mismatch");
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.n_tensors = (int)tensors.size();
		for (size_t i = 0; i < tensors.size(); ++i) {
			TORCH_CHECK(tensors[i].device().type() == kDevType, "emit_custom_tpc expects gaudi_open tensors");
			op.tensors[i].va = tensor_va(tensors[i]);
			op.tensors[i].dt = scalar_to_go_dt(tensors[i].scalar_type());
			for (int d = 0; d < 5; ++d)
				op.tensors[i].dims[d] = (d < (int)dims[i].size() && dims[i][d] > 0) ? dims[i][d] : 1u;
		}
		for (size_t i = 0; i < srf.size() && i < 32; ++i) op.srf[i] = srf[i];
		op.grid[0] = (grid.size() > 0 && grid[0] > 0) ? grid[0] : 1u;
		op.grid[1] = (grid.size() > 1 && grid[1] > 0) ? grid[1] : 1u;
		op.grid[2] = (grid.size() > 2 && grid[2] > 0) ? grid[2] : 1u;
		sig = go_emit_tpc(g, kernel_va, &op, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
		TORCH_CHECK(sig.target != 0, "emit_custom_tpc failed: ", go_last_error());
		n_tpc++;
	}

	std::shared_ptr<CompiledPlan> compile() {
		TORCH_CHECK(sig.target != 0 && go_graph_error(g) == 0, "PlanBuilder has empty or invalid graph");
		auto &r = rt();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_plan_t *p = go_graph_compile(g, &sig, 1);
		TORCH_CHECK(p != nullptr, "PlanBuilder go_graph_compile failed: ", go_last_error());
		auto cp = std::make_shared<CompiledPlan>();
		cp->plan = p;
		cp->n_mme = n_mme;
		cp->n_tpc = n_tpc;
		return cp;
	}
};

struct CommGroup {
	go_comm_t *comm = nullptr;
	int rank = 0;
	int world_size = 1;

	CommGroup(const std::string &group_name, int r_idx, int ws, size_t max_bytes,
		  const std::string &transport_str, const std::string &master_addr, int master_port, int roce_port)
		: rank(r_idx), world_size(ws) {
		auto &r = rt();
		r.ensure_init();
		struct go_comm_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.group_name = group_name.c_str();
		cfg.rank = r_idx;
		cfg.world_size = ws;
		cfg.max_bytes = max_bytes ? max_bytes : (16ull * 1024ull * 1024ull);
		if (transport_str == "shm")       cfg.transport = GO_COMM_SHM;
		else if (transport_str == "tcp")  cfg.transport = GO_COMM_TCP;
		else if (transport_str == "roce") cfg.transport = GO_COMM_ROCE;
		else                              cfg.transport = GO_COMM_AUTO;
		cfg.master_addr = master_addr.empty() ? "127.0.0.1" : master_addr.c_str();
		cfg.master_port = master_port ? master_port : 29500;
		cfg.roce_port   = roce_port;
		comm = go_comm_create_ex(&cfg);
		TORCH_CHECK(comm != nullptr, "CommGroup go_comm_create_ex failed: ", go_last_error());
	}
	~CommGroup() { destroy(); }
	void destroy() {
		if (comm) { go_comm_destroy(comm); comm = nullptr; }
	}
	int reg_dmabuf(const at::Tensor &t) {
		TORCH_CHECK(comm != nullptr && t.device().type() == kDevType, "reg_dmabuf requires gaudi_open tensor");
		auto &r = rt();
		r.ensure_init();
		return go_comm_reg_dmabuf(comm, r.dev, tensor_va(t), (size_t)t.nbytes());
	}
	void allreduce(at::Tensor t) {
		TORCH_CHECK(comm != nullptr && t.device().type() == kDevType && t.is_contiguous(),
			    "CommGroup.allreduce requires contiguous gaudi_open tensor");
		auto &r = rt();
		r.ensure_init();
		uint64_t va = tensor_va(t);
		int rc = 0;
		if (t.scalar_type() == at::kFloat) {
			rc = go_comm_allreduce_f32(comm, r.dev, va, va, (size_t)t.numel());
		} else if (t.scalar_type() == at::kBFloat16) {
			rc = go_comm_allreduce_bf16(comm, r.dev, va, va, (size_t)t.numel());
		} else {
			at::Tensor f = t.to(at::kFloat).contiguous();
			rc = go_comm_allreduce_f32(comm, r.dev, tensor_va(f), tensor_va(f), (size_t)f.numel());
			t.copy_(f.to(t.scalar_type()));
		}
		TORCH_CHECK(rc == 0, "CommGroup.allreduce failed: ", go_last_error());
	}
	void allgather(at::Tensor dst, const at::Tensor &src) {
		TORCH_CHECK(comm != nullptr && dst.device().type() == kDevType && src.device().type() == kDevType,
			    "CommGroup.allgather requires gaudi_open tensors");
		auto &r = rt();
		r.ensure_init();
		at::Tensor sc = src.contiguous();
		int rc = go_comm_allgather(comm, r.dev, tensor_va(dst), tensor_va(sc), (size_t)sc.nbytes());
		TORCH_CHECK(rc == 0, "CommGroup.allgather failed: ", go_last_error());
	}
	void alltoall(at::Tensor dst, const at::Tensor &src) {
		TORCH_CHECK(comm != nullptr && dst.device().type() == kDevType && src.device().type() == kDevType,
			    "CommGroup.alltoall requires gaudi_open tensors");
		auto &r = rt();
		r.ensure_init();
		at::Tensor sc = src.contiguous();
		size_t bpp = (size_t)sc.nbytes() / (size_t)world_size;
		int rc = go_comm_alltoall(comm, r.dev, tensor_va(dst), tensor_va(sc), bpp);
		TORCH_CHECK(rc == 0, "CommGroup.alltoall failed: ", go_last_error());
	}
	void broadcast(at::Tensor t, int root) {
		TORCH_CHECK(comm != nullptr && t.device().type() == kDevType && t.is_contiguous(),
			    "CommGroup.broadcast requires contiguous gaudi_open tensor");
		auto &r = rt();
		r.ensure_init();
		int rc = go_comm_broadcast(comm, r.dev, tensor_va(t), (size_t)t.nbytes(), root);
		TORCH_CHECK(rc == 0, "CommGroup.broadcast failed: ", go_last_error());
	}
	void barrier() {
		TORCH_CHECK(comm != nullptr, "CommGroup destroyed");
		TORCH_CHECK(go_comm_barrier(comm) == 0, "CommGroup.barrier failed: ", go_last_error());
	}
	py::dict stats() {
		py::dict d;
		struct go_comm_stats st;
		if (comm && go_comm_get_stats(comm, &st) == 0) {
			d["transport"] = std::string(st.transport);
			d["rdma_dev"] = std::string(st.rdma_dev);
			d["rdma_active"] = (st.rdma_active != 0);
			d["ring_steps"] = st.ring_steps;
			d["ops_count"] = st.ops_count;
			d["bytes_transferred"] = st.bytes_transferred;
			d["dmabuf_active"] = (st.dmabuf_active != 0);
			d["dmabuf_fd"] = st.dmabuf_fd;
		}
		return d;
	}
	py::dict roce_info() {
		py::dict d;
		struct go_roce_verbs_info vi;
		if (comm && go_comm_get_roce_info(comm, &vi) == 0) {
			d["dev_name"] = std::string(vi.dev_name);
			d["transport"] = std::string(vi.transport);
			d["num_ports"] = vi.num_ports;
			d["active_ports"] = vi.active_ports;
			d["striped_ports"] = vi.striped_ports;
			d["qp_count"] = vi.qp_count;
			d["aggregate_gbps"] = vi.aggregate_gbps;
			d["verbs_opened"] = (vi.verbs_opened != 0);
			d["qp_init_ok"] = (vi.qp_init_ok != 0);
			d["routable_gid"] = (vi.routable_gid != 0);
			d["rdma_active"] = (vi.rdma_active != 0);
			d["dmabuf_mr_active"] = (vi.dmabuf_mr_active != 0);
			d["gpudirect_zero_copy"] = (vi.gpudirect_zero_copy != 0);
			d["rdma_posts"] = vi.rdma_posts;
			d["zero_copy_bytes"] = vi.zero_copy_bytes;
		}
		return d;
	}
};

struct AsyncEvent {
	go_event_t *ev = nullptr;
	AsyncEvent() { ev = go_event_create(); }
	~AsyncEvent() { if (ev) { go_event_destroy(ev); ev = nullptr; } }
};

struct AsyncStream {
	go_stream_t *s = nullptr;
	AsyncStream(int kind) {
		auto &r = rt();
		r.ensure_init();
		s = go_stream_create(r.dev, (enum go_stream_kind)kind);
		TORCH_CHECK(s != nullptr, "AsyncStream go_stream_create failed");
	}
	~AsyncStream() { destroy(); }
	void destroy() { if (s) { go_stream_destroy(s); s = nullptr; } }
	void submit_plan(std::shared_ptr<CompiledPlan> cp, uint32_t timeout_s) {
		TORCH_CHECK(s && cp && cp->plan, "invalid AsyncStream.submit_plan");
		TORCH_CHECK(go_stream_submit_plan(s, cp->plan, timeout_s) == 0, "submit_plan failed");
	}
	void submit_allreduce(std::shared_ptr<CommGroup> cg, at::Tensor t) {
		TORCH_CHECK(s && cg && cg->comm && t.device().type() == kDevType && t.scalar_type() == at::kFloat && t.is_contiguous(),
			    "submit_allreduce requires contiguous FP32 gaudi_open tensor");
		uint64_t va = tensor_va(t);
		TORCH_CHECK(go_stream_submit_allreduce_f32(s, cg->comm, va, va, (size_t)t.numel()) == 0, "submit_allreduce failed");
	}
	void record_event(std::shared_ptr<AsyncEvent> ev) {
		TORCH_CHECK(s && ev && ev->ev, "invalid record_event");
		go_stream_record_event(s, ev->ev);
	}
	void wait_event(std::shared_ptr<AsyncEvent> ev) {
		TORCH_CHECK(s && ev && ev->ev, "invalid wait_event");
		go_stream_wait_event(s, ev->ev);
	}
	double synchronize() {
		TORCH_CHECK(s != nullptr, "AsyncStream destroyed");
		double us = 0.0;
		int rc = go_stream_sync(s, &us);
		TORCH_CHECK(rc == 0, "AsyncStream.synchronize failed: ", go_last_error());
		return us;
	}
};

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
	m.fallback(torch::CppFunction::makeFromBoxedFunction<&gaudi_open_cpu_fallback>());
}

} /* namespace gaudi_open_torch */

PYBIND11_MODULE(_C, m) {
	m.def("device_count", []() { return go_device_count(); });
	m.def("current_device", []() { return gaudi_open_torch::rt().cur_dev; });
	m.def("set_device", [](int idx) { gaudi_open_torch::rt().cur_dev = idx; });
	m.def("synchronize", []() { /* all gaudi_open submissions synchronize cleanly */ });
	m.def("memory_allocated", []() { return gaudi_open_torch::rt().alloc_bytes.load(); });
	m.def("get_device_name", []() {
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		struct go_device_info info;
		go_get_info(r.dev, &info);
		return std::string(info.name);
	});
	m.def("get_telemetry", []() {
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		struct go_telemetry tel;
		go_get_telemetry(r.dev, &tel);
		py::dict d;
		d["power_mw"] = tel.power_mw;
		d["max_power_mw"] = tel.max_power_mw;
		d["temp_c"] = tel.temp_c;
		d["clk_cur_mhz"] = tel.clk_cur_mhz;
		d["clk_max_mhz"] = tel.clk_max_mhz;
		d["pci_addr"] = std::string(tel.pci_addr);
		d["driver_ver"] = std::string(tel.driver_ver);
		return d;
	});
	m.def("get_roce_info", []() {
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		struct go_roce_info ri;
		py::dict d;
		if (go_get_roce_info(r.dev, &ri) == 0) {
			d["dev_name"] = std::string(ri.dev_name);
			d["fw_ver"] = std::string(ri.fw_ver);
			d["num_ports"] = ri.num_ports;
			d["active_ports"] = ri.active_ports;
			d["link_speed_gbps"] = ri.link_speed_gbps;
			d["ports_mask"] = ri.ports_mask;
			d["verbs_available"] = (ri.verbs_available != 0);
			d["dmabuf_mr_supported"] = (ri.dmabuf_mr_supported != 0);
		}
		return d;
	});
	m.def("roce_probe_verbs", []() {
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		struct go_roce_verbs_info vi;
		py::dict d;
		if (go_roce_probe_verbs(r.dev, &vi) == 0) {
			d["dev_name"] = std::string(vi.dev_name);
			d["transport"] = std::string(vi.transport);
			d["num_ports"] = vi.num_ports;
			d["active_ports"] = vi.active_ports;
			d["striped_ports"] = vi.striped_ports;
			d["qp_count"] = vi.qp_count;
			d["aggregate_gbps"] = vi.aggregate_gbps;
			d["verbs_opened"] = (vi.verbs_opened != 0);
			d["qp_init_ok"] = (vi.qp_init_ok != 0);
			d["routable_gid"] = (vi.routable_gid != 0);
			d["rdma_active"] = (vi.rdma_active != 0);
			d["dmabuf_mr_active"] = (vi.dmabuf_mr_active != 0);
			d["gpudirect_zero_copy"] = (vi.gpudirect_zero_copy != 0);
			d["rdma_posts"] = vi.rdma_posts;
			d["zero_copy_bytes"] = vi.zero_copy_bytes;
		}
		return d;
	});
	m.def("get_stats", []() {
		auto &r = gaudi_open_torch::rt();
		py::dict d;
		d["mme_calls"] = r.mme_calls.load();
		d["tpc_calls"] = r.tpc_calls.load();
		d["pdma_calls"] = r.pdma_calls.load();
		d["sdpa_calls"] = r.sdpa_calls.load();
		d["plan_execs"] = r.plan_execs.load();
		return d;
	});
	m.def("audit_zero_synapse", []() {
		char buf[512] = {};
		int n = go_audit_zero_synapse(buf, sizeof(buf));
		std::vector<std::string> res;
		if (n > 0 && buf[0]) res.emplace_back(buf);
		return res;
	});
	m.def("shutdown", []() { gaudi_open_torch::rt().shutdown(); });

	m.def("fused_adamw_step", [](at::Tensor param, at::Tensor grad, at::Tensor exp_avg, at::Tensor exp_avg_sq,
				     double beta1, double beta2, double step_size,
				     double inv_sqrt_bc2, double wd_factor, double eps) {
		TORCH_CHECK(param.device().type() == gaudi_open_torch::kDevType &&
			    param.scalar_type() == at::kFloat && param.is_contiguous() &&
			    grad.scalar_type() == at::kFloat && grad.is_contiguous() &&
			    exp_avg.scalar_type() == at::kFloat && exp_avg.is_contiguous() &&
			    exp_avg_sq.scalar_type() == at::kFloat && exp_avg_sq.is_contiguous(),
			    "fused_adamw_step requires contiguous FP32 gaudi_open tensors");
		int64_t n = param.numel();
		if (n == 0) return;
		uint32_t ne0 = (param.dim() >= 1 && param.size(-1) > 0) ? (uint32_t)param.size(-1) : (uint32_t)n;
		uint32_t rows = (uint32_t)(n / ne0);
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = gaudi_open_torch::mk_td(gaudi_open_torch::tensor_va(param),      GO_DT_FP32, ne0, rows);
		op.tensors[1] = gaudi_open_torch::mk_td(gaudi_open_torch::tensor_va(grad),       GO_DT_FP32, ne0, rows);
		op.tensors[2] = gaudi_open_torch::mk_td(gaudi_open_torch::tensor_va(exp_avg),    GO_DT_FP32, ne0, rows);
		op.tensors[3] = gaudi_open_torch::mk_td(gaudi_open_torch::tensor_va(exp_avg_sq), GO_DT_FP32, ne0, rows);
		op.n_tensors = 4;
		op.srf[0] = ne0;
		op.srf[1] = gaudi_open_torch::f32_bits((float)beta1);
		op.srf[2] = gaudi_open_torch::f32_bits((float)beta2);
		op.srf[3] = gaudi_open_torch::f32_bits((float)step_size);
		op.srf[4] = gaudi_open_torch::f32_bits((float)inv_sqrt_bc2);
		op.srf[5] = gaudi_open_torch::f32_bits((float)wd_factor);
		op.srf[6] = gaudi_open_torch::f32_bits((float)eps);
		op.grid[0] = rows; op.grid[1] = 1;
		go_sig_t s = go_emit_tpc(r.graph, r.k_adamw_step, &op, nullptr, 0);
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gaudi_open fused_adamw_step failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
	});

	m.def("flash_attn_backward_mme", [](at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor o, at::Tensor dO,
					    bool is_causal, double scale) {
		TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && o.dim() == 4 && dO.dim() == 4 &&
			    q.device().type() == gaudi_open_torch::kDevType,
			    "flash_attn_backward_mme expects 4D gaudi_open tensors");
		uint32_t B = (uint32_t)q.size(0), n_q = (uint32_t)q.size(1), S_q = (uint32_t)q.size(2), D = (uint32_t)q.size(3);
		uint32_t n_kv = (uint32_t)k.size(1), S_kv = (uint32_t)k.size(2);
		at::Tensor q_f  = (q.scalar_type()  == at::kFloat)    ? q.contiguous()  : q.to(at::kFloat).contiguous();
		at::Tensor k_bf = (k.scalar_type()  == at::kBFloat16) ? k.contiguous()  : k.to(at::kBFloat16).contiguous();
		at::Tensor v_bf = (v.scalar_type()  == at::kBFloat16) ? v.contiguous()  : v.to(at::kBFloat16).contiguous();
		at::Tensor o_f  = (o.scalar_type()  == at::kFloat)    ? o.contiguous()  : o.to(at::kFloat).contiguous();
		at::Tensor do_f = (dO.scalar_type() == at::kFloat)    ? dO.contiguous() : dO.to(at::kFloat).contiguous();

		at::Tensor dq_f = gaudi_open_torch::empty_memory_format({B, n_q, S_q, D}, at::kFloat, std::nullopt, q.device(), std::nullopt, std::nullopt);
		at::Tensor dk_f = gaudi_open_torch::empty_memory_format({B, n_kv, S_kv, D}, at::kFloat, std::nullopt, q.device(), std::nullopt, std::nullopt);
		at::Tensor dv_f = gaudi_open_torch::empty_memory_format({B, n_kv, S_kv, D}, at::kFloat, std::nullopt, q.device(), std::nullopt, std::nullopt);

		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		go_sig_t sig{ 0, 0 };
		const uint64_t q_b_bytes  = (uint64_t)n_q * (uint64_t)S_q * (uint64_t)D * 4ull;
		const uint64_t kv_bf_b    = (uint64_t)n_kv * (uint64_t)S_kv * (uint64_t)D * 2ull;
		const uint64_t kv_f32_b   = (uint64_t)n_kv * (uint64_t)S_kv * (uint64_t)D * 4ull;
		for (uint32_t b = 0; b < B; ++b) {
			struct go_fa2_backward_cfg bc;
			memset(&bc, 0, sizeof(bc));
			bc.q_len = S_q; bc.kv_len = S_kv;
			bc.n_q_heads = n_q; bc.n_kv_heads = n_kv; bc.head_dim = D;
			bc.scale = (float)scale; bc.causal = is_causal;
			bc.q_va  = gaudi_open_torch::tensor_va(q_f)  + (uint64_t)b * q_b_bytes;
			bc.k_va  = gaudi_open_torch::tensor_va(k_bf) + (uint64_t)b * kv_bf_b;
			bc.v_va  = gaudi_open_torch::tensor_va(v_bf) + (uint64_t)b * kv_bf_b;
			bc.o_va  = gaudi_open_torch::tensor_va(o_f)  + (uint64_t)b * q_b_bytes;
			bc.do_va = gaudi_open_torch::tensor_va(do_f) + (uint64_t)b * q_b_bytes;
			bc.dq_va = gaudi_open_torch::tensor_va(dq_f) + (uint64_t)b * q_b_bytes;
			bc.dk_va = gaudi_open_torch::tensor_va(dk_f) + (uint64_t)b * kv_f32_b;
			bc.dv_va = gaudi_open_torch::tensor_va(dv_f) + (uint64_t)b * kv_f32_b;
			sig = go_emit_flash_attn_backward_mme(
				r.dev, r.graph, &bc, sig.target ? &sig : nullptr, sig.target ? 1 : 0, nullptr);
			TORCH_CHECK(sig.target != 0, "flash_attn_backward_mme emit failed: ", go_last_error());
		}
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &sig, 1, 60, nullptr) == 0,
			    "flash_attn_backward_mme exec failed: ", go_last_error());
		r.mme_calls.fetch_add(5 * (uint64_t)B);
		r.tpc_calls.fetch_add(6 * (uint64_t)B);
		return py::make_tuple(
			(q.scalar_type() == at::kFloat) ? dq_f : dq_f.to(q.scalar_type()),
			(k.scalar_type() == at::kFloat) ? dk_f : dk_f.to(k.scalar_type()),
			(v.scalar_type() == at::kFloat) ? dv_f : dv_f.to(v.scalar_type()));
	});

	py::class_<gaudi_open_torch::CommGroup, std::shared_ptr<gaudi_open_torch::CommGroup>>(m, "CommGroup")
		.def(py::init<const std::string &, int, int, size_t, const std::string &, const std::string &, int, int>(),
		     py::arg("group_name"), py::arg("rank"), py::arg("world_size"),
		     py::arg("max_bytes") = 16 * 1024 * 1024, py::arg("transport") = "auto",
		     py::arg("master_addr") = "127.0.0.1", py::arg("master_port") = 29500, py::arg("roce_port") = 0,
		     py::call_guard<py::gil_scoped_release>())
		.def("reg_dmabuf", &gaudi_open_torch::CommGroup::reg_dmabuf, py::call_guard<py::gil_scoped_release>())
		.def("allreduce", &gaudi_open_torch::CommGroup::allreduce, py::call_guard<py::gil_scoped_release>())
		.def("allgather", &gaudi_open_torch::CommGroup::allgather, py::call_guard<py::gil_scoped_release>())
		.def("alltoall", &gaudi_open_torch::CommGroup::alltoall, py::call_guard<py::gil_scoped_release>())
		.def("broadcast", &gaudi_open_torch::CommGroup::broadcast, py::call_guard<py::gil_scoped_release>())
		.def("barrier", &gaudi_open_torch::CommGroup::barrier, py::call_guard<py::gil_scoped_release>())
		.def("stats", &gaudi_open_torch::CommGroup::stats)
		.def("roce_info", &gaudi_open_torch::CommGroup::roce_info)
		.def("destroy", &gaudi_open_torch::CommGroup::destroy, py::call_guard<py::gil_scoped_release>());

	py::class_<gaudi_open_torch::AsyncEvent, std::shared_ptr<gaudi_open_torch::AsyncEvent>>(m, "AsyncEvent")
		.def(py::init<>());

	py::class_<gaudi_open_torch::AsyncStream, std::shared_ptr<gaudi_open_torch::AsyncStream>>(m, "AsyncStream")
		.def(py::init<int>(), py::arg("kind") = 0)
		.def("submit_plan", &gaudi_open_torch::AsyncStream::submit_plan, py::arg("plan"), py::arg("timeout_s") = 30)
		.def("submit_allreduce", &gaudi_open_torch::AsyncStream::submit_allreduce)
		.def("record_event", &gaudi_open_torch::AsyncStream::record_event)
		.def("wait_event", &gaudi_open_torch::AsyncStream::wait_event)
		.def("synchronize", &gaudi_open_torch::AsyncStream::synchronize, py::call_guard<py::gil_scoped_release>())
		.def("destroy", &gaudi_open_torch::AsyncStream::destroy, py::call_guard<py::gil_scoped_release>());

	py::class_<gaudi_open_torch::CompiledPlan, std::shared_ptr<gaudi_open_torch::CompiledPlan>>(m, "CompiledPlan")
		.def("execute", &gaudi_open_torch::CompiledPlan::execute)
		.def("destroy", &gaudi_open_torch::CompiledPlan::destroy)
		.def_readonly("n_mme", &gaudi_open_torch::CompiledPlan::n_mme)
		.def_readonly("n_tpc", &gaudi_open_torch::CompiledPlan::n_tpc);

	py::class_<gaudi_open_torch::PlanBuilder>(m, "PlanBuilder")
		.def(py::init<>())
		.def("emit_mm", &gaudi_open_torch::PlanBuilder::emit_mm)
		.def("emit_bmm", &gaudi_open_torch::PlanBuilder::emit_bmm)
		.def("emit_sdpa", &gaudi_open_torch::PlanBuilder::emit_sdpa)
		.def("emit_permute_4d", &gaudi_open_torch::PlanBuilder::emit_permute_4d)
		.def("emit_binop", &gaudi_open_torch::PlanBuilder::emit_binop)
		.def("emit_unary", &gaudi_open_torch::PlanBuilder::emit_unary)
		.def("emit_cast", &gaudi_open_torch::PlanBuilder::emit_cast)
		.def("emit_rms_norm", &gaudi_open_torch::PlanBuilder::emit_rms_norm)
		.def("emit_softmax", &gaudi_open_torch::PlanBuilder::emit_softmax)
		.def("emit_sdpa_backward", &gaudi_open_torch::PlanBuilder::emit_sdpa_backward)
		.def("emit_adamw_step", &gaudi_open_torch::PlanBuilder::emit_adamw_step)
		.def("emit_silu_backward", &gaudi_open_torch::PlanBuilder::emit_silu_backward)
		.def("emit_custom_tpc", &gaudi_open_torch::PlanBuilder::emit_custom_tpc)
		.def("compile", &gaudi_open_torch::PlanBuilder::compile);

	/* v0.6.0: Dynamic TPC Kernel Registration & Launch (for Triton-to-TPC / MLIR Frontend) */
	m.def("register_kernel_mem", [](const std::string &name, py::bytes bin_bytes) {
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		std::string buf = bin_bytes;
		TORCH_CHECK(!buf.empty(), "register_kernel_mem: empty kernel binary");
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		uint64_t va = go_register_kernel_mem(r.dev, name.c_str(), buf.data(), buf.size());
		TORCH_CHECK(va != 0, "go_register_kernel_mem failed: ", go_last_error());
		return va;
	});

	m.def("launch_custom_tpc", [](uint64_t kernel_va,
				      const std::vector<at::Tensor> &tensors,
				      const std::vector<std::vector<uint32_t>> &dims,
				      const std::vector<uint32_t> &srf,
				      const std::vector<uint32_t> &grid) {
		TORCH_CHECK(kernel_va != 0, "launch_custom_tpc: kernel_va must be non-zero");
		TORCH_CHECK(!tensors.empty() && tensors.size() <= 16, "launch_custom_tpc: 1..16 tensors required");
		TORCH_CHECK(dims.size() == tensors.size(), "launch_custom_tpc: dims size mismatch");
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.n_tensors = (int)tensors.size();
		for (size_t i = 0; i < tensors.size(); ++i) {
			TORCH_CHECK(tensors[i].device().type() == gaudi_open_torch::kDevType,
				    "launch_custom_tpc expects gaudi_open tensors");
			op.tensors[i].va = gaudi_open_torch::tensor_va(tensors[i]);
			op.tensors[i].dt = gaudi_open_torch::PlanBuilder::scalar_to_go_dt(tensors[i].scalar_type());
			for (int d = 0; d < 5; ++d)
				op.tensors[i].dims[d] = (d < (int)dims[i].size() && dims[i][d] > 0) ? dims[i][d] : 1u;
		}
		for (size_t i = 0; i < srf.size() && i < 32; ++i) op.srf[i] = srf[i];
		op.grid[0] = (grid.size() > 0 && grid[0] > 0) ? grid[0] : 1u;
		op.grid[1] = (grid.size() > 1 && grid[1] > 0) ? grid[1] : 1u;
		op.grid[2] = (grid.size() > 2 && grid[2] > 0) ? grid[2] : 1u;
		go_sig_t s = go_emit_tpc(r.graph, kernel_va, &op, nullptr, 0);
		TORCH_CHECK(s.target != 0, "launch_custom_tpc emit failed: ", go_last_error());
		double hw_us = 0.0;
		TORCH_CHECK(go_graph_run_once(r.dev, r.graph, &s, 1, 30, &hw_us) == 0,
			    "launch_custom_tpc exec failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
		return hw_us;
	});

	/* v0.6.0: RoCE NIC Telemetry for FSDP2/DTensor Benchmarks */
	m.def("roce_info", []() {
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		struct go_roce_info ri;
		memset(&ri, 0, sizeof(ri));
		int rc = go_get_roce_info(r.dev, &ri);
		py::dict d;
		d["ok"] = (rc == 0);
		d["dev_name"] = std::string(ri.dev_name);
		d["fw_ver"] = std::string(ri.fw_ver);
		d["node_guid"] = std::string(ri.node_guid);
		d["num_ports"] = ri.num_ports;
		d["active_ports"] = ri.active_ports;
		d["link_speed_gbps"] = ri.link_speed_gbps;
		d["verbs_available"] = (ri.verbs_available != 0);
		d["dmabuf_mr_supported"] = (ri.dmabuf_mr_supported != 0);
		return d;
	});

	/* v0.6.0: Native Hardware FP8_143 MME GEMM, NVFP4 MME GEMM, and 3D MRoPE */
	m.def("gemm_fp8_mme", [](at::Tensor x, at::Tensor w_fp8, at::Tensor w_scale, bool w_per_channel, bool out_bf16) {
		TORCH_CHECK(x.dim() == 2 && w_fp8.dim() == 2 && x.device().type() == gaudi_open_torch::kDevType,
			    "gemm_fp8_mme expects 2D gaudi_open tensors");
		uint32_t M = (uint32_t)x.size(0), K = (uint32_t)x.size(1), N = (uint32_t)w_fp8.size(0);
		TORCH_CHECK((uint32_t)w_fp8.size(1) == K, "gemm_fp8_mme K mismatch");
		at::Tensor xc = x.contiguous();
		at::Tensor wc = w_fp8.contiguous();
		at::Tensor wsc = (w_scale.scalar_type() == at::kFloat) ? w_scale.contiguous() : w_scale.to(at::kFloat).contiguous();
		at::ScalarType out_st = out_bf16 ? at::kBFloat16 : at::kFloat;
		at::Tensor out = gaudi_open_torch::empty_memory_format({M, N}, out_st, std::nullopt, x.device(), std::nullopt, std::nullopt);
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_scratch_reset(r.dev);
		go_graph_reset(r.graph);
		struct go_gemm_fp8_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.M = M; cfg.N = N; cfg.K = K;
		cfg.dt_x = (xc.scalar_type() == at::kBFloat16) ? GO_DT_BF16 : GO_DT_FP32;
		cfg.dt_out = out_bf16 ? GO_DT_BF16 : GO_DT_FP32;
		cfg.w_per_channel = w_per_channel ? 1 : 0;
		cfg.x_va = gaudi_open_torch::tensor_va(xc);
		cfg.w_fp8_va = gaudi_open_torch::tensor_va(wc);
		cfg.w_scale_va = gaudi_open_torch::tensor_va(wsc);
		cfg.out_va = gaudi_open_torch::tensor_va(out);
		go_sig_t s = go_emit_gemm_fp8_mme(r.dev, r.graph, &cfg, nullptr, 0);
		TORCH_CHECK(s.target != 0 && go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gemm_fp8_mme failed: ", go_last_error());
		r.mme_calls.fetch_add(1);
		return out;
	}, py::arg("x"), py::arg("w_fp8"), py::arg("w_scale"), py::arg("w_per_channel") = true, py::arg("out_bf16") = true);

	m.def("gemm_nvfp4_mme", [](at::Tensor x_bf16, at::Tensor w_fp4, at::Tensor w_scale, double global_scale, bool out_bf16) {
		TORCH_CHECK(x_bf16.dim() == 2 && w_fp4.dim() == 2 && x_bf16.device().type() == gaudi_open_torch::kDevType,
			    "gemm_nvfp4_mme expects 2D gaudi_open tensors");
		uint32_t M = (uint32_t)x_bf16.size(0), K = (uint32_t)x_bf16.size(1), N = (uint32_t)w_fp4.size(0);
		at::Tensor xc = (x_bf16.scalar_type() == at::kBFloat16) ? x_bf16.contiguous() : x_bf16.to(at::kBFloat16).contiguous();
		at::Tensor wc = w_fp4.contiguous(), wsc = w_scale.contiguous();
		at::ScalarType out_st = out_bf16 ? at::kBFloat16 : at::kFloat;
		at::Tensor out = gaudi_open_torch::empty_memory_format({M, N}, out_st, std::nullopt, x_bf16.device(), std::nullopt, std::nullopt);
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_scratch_reset(r.dev);
		go_graph_reset(r.graph);
		struct go_gemm_nvfp4_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.M = M; cfg.N = N; cfg.K = K;
		cfg.dt_out = out_bf16 ? GO_DT_BF16 : GO_DT_FP32;
		cfg.global_scale = (float)global_scale;
		cfg.x_bf16_va = gaudi_open_torch::tensor_va(xc);
		cfg.w_fp4_va = gaudi_open_torch::tensor_va(wc);
		cfg.w_scale_va = gaudi_open_torch::tensor_va(wsc);
		cfg.out_va = gaudi_open_torch::tensor_va(out);
		go_sig_t s = go_emit_gemm_nvfp4_mme(r.dev, r.graph, &cfg, nullptr, 0);
		TORCH_CHECK(s.target != 0 && go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "gemm_nvfp4_mme failed: ", go_last_error());
		r.mme_calls.fetch_add(1);
		return out;
	}, py::arg("x_bf16"), py::arg("w_fp4"), py::arg("w_scale"), py::arg("global_scale") = 1.0, py::arg("out_bf16") = false);

	m.def("mrope_3d", [](at::Tensor x, at::Tensor pos3d, uint32_t rot_dim, double rope_theta,
			     std::vector<uint8_t> section, bool interleaved) {
		TORCH_CHECK(x.dim() == 3 && pos3d.dim() == 2 && pos3d.size(0) == 3 &&
			    x.device().type() == gaudi_open_torch::kDevType,
			    "mrope_3d expects x[S, H, D] and pos3d[3, S] on gaudi_open");
		at::Tensor xc = x.contiguous();
		at::Tensor pc = (pos3d.scalar_type() == at::kInt) ? pos3d.contiguous() : pos3d.to(at::kInt).contiguous();
		at::Tensor out = gaudi_open_torch::empty_memory_format(xc.sizes(), xc.scalar_type(), std::nullopt, x.device(), std::nullopt, std::nullopt);
		auto &r = gaudi_open_torch::rt();
		r.ensure_init();
		std::lock_guard<std::recursive_mutex> lk(r.mu);
		go_graph_reset(r.graph);
		struct go_mrope_3d_cfg cfg;
		memset(&cfg, 0, sizeof(cfg));
		cfg.seq_len = (uint32_t)xc.size(0);
		cfg.n_heads = (uint32_t)xc.size(1);
		cfg.head_dim = (uint32_t)xc.size(2);
		cfg.rot_dim = rot_dim ? rot_dim : cfg.head_dim;
		cfg.rope_theta = (float)rope_theta;
		for (int i = 0; i < 3 && i < (int)section.size(); ++i) cfg.section[i] = section[i];
		cfg.interleaved = interleaved ? 1 : 0;
		cfg.dt = (xc.scalar_type() == at::kBFloat16) ? GO_DT_BF16 : GO_DT_FP32;
		cfg.x_va = gaudi_open_torch::tensor_va(xc);
		cfg.pos3d_va = gaudi_open_torch::tensor_va(pc);
		cfg.y_va = gaudi_open_torch::tensor_va(out);
		go_sig_t s = go_emit_mrope_3d(r.dev, r.graph, &cfg, nullptr, 0);
		TORCH_CHECK(s.target != 0 && go_graph_run_once(r.dev, r.graph, &s, 1, 30, nullptr) == 0,
			    "mrope_3d failed: ", go_last_error());
		r.tpc_calls.fetch_add(1);
		return out;
	}, py::arg("x"), py::arg("pos3d"), py::arg("rot_dim") = 0, py::arg("rope_theta") = 1e7,
	   py::arg("section") = std::vector<uint8_t>{11, 11, 10}, py::arg("interleaved") = true);
}
