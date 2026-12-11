/* SPDX-License-Identifier: MIT
 * gaudi_open.cpp — Generic Open-Source User-Space Driver & 26-Queue Graph Runtime for Intel Gaudi2.
 *
 * ZERO SynapseAI, ZERO SCAL, ZERO PyTorch, ZERO model-specific logic.
 */
#include "gaudi_open.h"
#include "gd2.h"
#include "gd2_mme.h"
#include "mme_gen.h"
#include "gd2_tpc_util.h"
#include "q4_graph.h"

#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef GO_HAS_EMBEDDED_KERNELS
extern "C" {
struct go_embedded_kernel {
	const char    *name;
	const uint8_t *data;
	size_t         size;
};
extern const struct go_embedded_kernel go_embedded_kernels[];
}
#endif

namespace {

thread_local char tls_last_error[512] = "";

void set_last_error(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(tls_last_error, sizeof(tls_last_error), fmt, ap);
	va_end(ap);
}

bool read_sysfs_str(const std::string &path, char *out, size_t out_sz)
{
	FILE *f = fopen(path.c_str(), "r");
	if (!f) return false;
	if (!fgets(out, (int)out_sz, f)) {
		fclose(f);
		return false;
	}
	fclose(f);
	size_t n = strlen(out);
	while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r' || out[n - 1] == ' '))
		out[--n] = '\0';
	return true;
}

bool read_sysfs_i64(const std::string &path, int64_t *val)
{
	char buf[64];
	if (!read_sysfs_str(path, buf, sizeof(buf))) return false;
	char *end = nullptr;
	long long v = strtoll(buf, &end, 10);
	if (end == buf) return false;
	*val = (int64_t)v;
	return true;
}

struct FreeBlock {
	uint64_t va;
	size_t   size;
};

/* Simple, fast coalescing free-list HBM allocator */
struct HbmAllocator {
	uint64_t base = 0;
	size_t   total = 0;
	size_t   used = 0;
	std::vector<FreeBlock> free_list;
	std::unordered_map<uint64_t, size_t> alloc_map;

	void init(uint64_t b, size_t sz)
	{
		base = b;
		total = sz;
		used = 0;
		free_list.clear();
		alloc_map.clear();
		free_list.push_back({ b, sz });
	}

	uint64_t alloc(size_t size, size_t align)
	{
		if (size == 0) size = 256;
		if (align < 256) align = 256;
		size = (size + 255ull) & ~size_t(255);

		/* Best-fit search */
		int best = -1;
		size_t best_waste = SIZE_MAX;
		for (int i = 0; i < (int)free_list.size(); i++) {
			uint64_t a = (free_list[i].va + align - 1) & ~(uint64_t)(align - 1);
			size_t pad = (size_t)(a - free_list[i].va);
			if (free_list[i].size >= pad + size) {
				size_t rem = free_list[i].size - (pad + size);
				if (rem < best_waste) {
					best_waste = rem;
					best = i;
				}
			}
		}
		if (best < 0) return 0;

		FreeBlock fb = free_list[best];
		free_list.erase(free_list.begin() + best);

		uint64_t a = (fb.va + align - 1) & ~(uint64_t)(align - 1);
		size_t pad = (size_t)(a - fb.va);
		if (pad > 0)
			free_list.push_back({ fb.va, pad });
		uint64_t tail_va = a + size;
		size_t tail_sz = (fb.va + fb.size) - tail_va;
		if (tail_sz > 0)
			free_list.push_back({ tail_va, tail_sz });

		alloc_map[a] = size;
		used += size;
		return a;
	}

	void free_va(uint64_t va)
	{
		if (!va) return;
		auto it = alloc_map.find(va);
		if (it == alloc_map.end()) return;
		size_t sz = it->second;
		alloc_map.erase(it);
		used -= sz;

		free_list.push_back({ va, sz });
		std::sort(free_list.begin(), free_list.end(),
			  [](const FreeBlock &x, const FreeBlock &y) { return x.va < y.va; });
		size_t w = 0;
		for (size_t r = 0; r < free_list.size(); r++) {
			if (w > 0 && free_list[w - 1].va + free_list[w - 1].size == free_list[r].va) {
				free_list[w - 1].size += free_list[r].size;
			} else {
				free_list[w++] = free_list[r];
			}
		}
		free_list.resize(w);
	}
};

static enum mme_dtype to_mme_dt(enum go_dtype dt)
{
	switch (dt) {
	case GO_DT_FP16:    return MME_DT_FP16;
	case GO_DT_BF16:    return MME_DT_BF16;
	case GO_DT_FP32:    return MME_DT_FP32;
	case GO_DT_FP8_143: return MME_DT_FP8_143;
	case GO_DT_FP8_152: return MME_DT_FP8_152;
	default:            return MME_DT_BF16;
	}
}

static enum gd2_tensor_dtype to_tpc_dt(enum go_dtype dt)
{
	switch (dt) {
	case GO_DT_FP16:    return GD2_DT_FP16;
	case GO_DT_BF16:    return GD2_DT_BF16;
	case GO_DT_FP32:    return GD2_DT_FP32;
	case GO_DT_FP8_143: return GD2_DT_UINT8;
	case GO_DT_FP8_152: return GD2_DT_UINT8;
	case GO_DT_INT32:   return GD2_DT_INT32;
	case GO_DT_UINT32:  return GD2_DT_UINT32;
	case GO_DT_INT16:   return GD2_DT_INT16;
	case GO_DT_UINT16:  return GD2_DT_UINT16;
	case GO_DT_INT8:    return GD2_DT_INT8;
	case GO_DT_UINT8:   return GD2_DT_UINT8;
	}
	return GD2_DT_FP32;
}

static uint64_t load_kernel_from_file(go_device_t *d, const char *name, const char *dir);

} /* namespace */

struct go_device {
	int            dev_idx;
	struct gd2_dev dev;
	std::string    kernels_dir;
	std::mutex     mu;

	uint64_t dram_hdl = 0;
	uint64_t dram_va = 0;
	uint64_t dram_size = 0;

	/* Host pinned DMA staging */
	void    *pdma_cb_host = nullptr;
	uint64_t pdma_cb_va = 0;
	void    *ephem_kick_host = nullptr;
	uint64_t ephem_kick_va = 0;
	void    *dma_host = nullptr;
	uint64_t dma_va = 0;
	size_t   dma_size = 0;

	/* Reserved ephemeral CB slot + transient scratch arena + SRAM bump + general HBM allocator */
	uint64_t ephem_cb_va = 0;
	uint32_t ephem_cb_stride = 0;
	uint64_t scratch_base = 0;
	uint64_t scratch_cur = 0;
	uint64_t scratch_end = 0;

	uint64_t sram_base = 0;
	uint64_t sram_cur = 0;
	uint64_t sram_end = 0;

	HbmAllocator hbm_alloc;
	std::unordered_map<std::string, uint64_t> kernels;
};

struct go_graph {
	go_device_t       *dev;
	struct q4_builder  builder;
};

struct go_plan {
	struct q4_gplan plan;
	uint64_t        alloc_va;
};

struct go_fence {
	uint64_t cs_seq;
	double   t0;
	bool     completed;
};

struct GoShmHeader {
	std::atomic<uint32_t> barrier_count;
	std::atomic<uint32_t> barrier_gen;
	uint32_t              world_size;
	uint32_t              pad;
	uint64_t              slot_bytes;
};

struct go_comm {
	std::string  shm_name;
	int          fd = -1;
	int          rank = 0;
	int          world_size = 1;
	size_t       slot_bytes = 0;
	size_t       total_bytes = 0;
	void        *map_ptr = nullptr;
	GoShmHeader *hdr = nullptr;
	uint8_t     *slots = nullptr;
	std::vector<float> tmp_reduce;
};

static int pdma_h2d_locked(go_device_t *d, uint64_t dst, const void *src, size_t bytes)
{
	if (bytes == 0) return 0;
	const uint8_t *p = (const uint8_t *)src;
	size_t off = 0;
	while (off < bytes) {
		size_t ch = bytes - off;
		if (ch > d->dma_size) ch = d->dma_size;
		size_t ach = (ch + 3ull) & ~size_t(3); /* Gaudi2 PDMA requires 4B alignment/length */
		if (ach < 4) ach = 4;
		memcpy(d->dma_host, p + off, ch);
		if (ach > ch) memset((uint8_t *)d->dma_host + ch, 0, ach - ch);
		struct gd2_cb cb;
		gd2_cb_init(&cb, d->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, d->dma_va, dst + off, (uint32_t)ach, 0, true, true);
		if (gd2_run(&d->dev, GAUDI2_QUEUE_ID_PDMA_0_0, d->pdma_cb_va, gd2_cb_size(&cb), 10000000)) {
			set_last_error("pdma_h2d failed at offset %zu/%zu", off, bytes);
			return -1;
		}
		off += ch;
	}
	return 0;
}

static int pdma_d2h_locked(go_device_t *d, void *dst, uint64_t src, size_t bytes)
{
	if (bytes == 0) return 0;
	uint8_t *p = (uint8_t *)dst;
	size_t off = 0;
	while (off < bytes) {
		size_t ch = bytes - off;
		if (ch > d->dma_size) ch = d->dma_size;
		size_t ach = (ch + 3ull) & ~size_t(3);
		if (ach < 4) ach = 4;
		struct gd2_cb cb;
		gd2_cb_init(&cb, d->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, src + off, d->dma_va, (uint32_t)ach, 0, true, true);
		if (gd2_run(&d->dev, GAUDI2_QUEUE_ID_PDMA_1_0, d->pdma_cb_va, gd2_cb_size(&cb), 10000000)) {
			set_last_error("pdma_d2h failed at offset %zu/%zu", off, bytes);
			return -1;
		}
		memcpy(p + off, d->dma_host, ch);
		off += ch;
	}
	return 0;
}

static int pdma_d2d_locked(go_device_t *d, uint64_t dst, uint64_t src, size_t bytes)
{
	if (bytes == 0) return 0;
	size_t off = 0;
	const size_t max_chunk = 1u << 30;
	while (off < bytes) {
		size_t ch = bytes - off;
		if (ch > max_chunk) ch = max_chunk;
		size_t ach = (ch + 3ull) & ~size_t(3);
		if (ach < 4) ach = 4;
		struct gd2_cb cb;
		gd2_cb_init(&cb, d->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, src + off, dst + off, (uint32_t)ach, 0, true, true);
		if (gd2_run(&d->dev, GAUDI2_QUEUE_ID_PDMA_0_0, d->pdma_cb_va, gd2_cb_size(&cb), 10000000)) {
			set_last_error("pdma_d2d failed at offset %zu/%zu", off, bytes);
			return -1;
		}
		off += ch;
	}
	return 0;
}

namespace {

static uint64_t load_kernel_from_file(go_device_t *d, const char *name, const char *dir)
{
	if (!dir || !dir[0]) return 0;
	char path[1024];
	snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
	FILE *f = fopen(path, "rb");
	if (!f) return 0;
	fseek(f, 0, SEEK_END);
	long lsz = ftell(f);
	if (lsz <= 0) {
		fclose(f);
		return 0;
	}
	size_t sz = (size_t)lsz;
	fseek(f, 0, SEEK_SET);
	std::vector<uint8_t> buf(sz);
	if (fread(buf.data(), 1, sz, f) != sz) {
		fclose(f);
		return 0;
	}
	fclose(f);
	return go_register_kernel_mem(d, name, buf.data(), sz);
}

static void comm_barrier(go_comm_t *c)
{
	if (c->world_size <= 1) return;
	uint32_t gen = c->hdr->barrier_gen.load(std::memory_order_acquire);
	uint32_t arrived = c->hdr->barrier_count.fetch_add(1u, std::memory_order_acq_rel) + 1u;
	if (arrived == (uint32_t)c->world_size) {
		c->hdr->barrier_count.store(0u, std::memory_order_release);
		c->hdr->barrier_gen.store(gen + 1u, std::memory_order_release);
	} else {
		while (c->hdr->barrier_gen.load(std::memory_order_acquire) == gen) {
			/* Brief yield to avoid starving sibling ranks */
			usleep(1);
		}
	}
}

} /* namespace */

extern "C" {

GO_API uint32_t go_abi_version(void)
{
	return GO_ABI_VERSION;
}

GO_API const char *go_version_string(void)
{
	return "0.1.0";
}

GO_API const char *go_last_error(void)
{
	return tls_last_error;
}

GO_API int go_audit_zero_synapse(char *buf, size_t buf_sz)
{
	static const char *const kForbidden[] = {
		"libsynapse",
		"libscal",
		"libtpcfuser",
		"libcomplexguid",
		"libtpc_kernels",
		"habana_frameworks",
		"libhabanalabs",
		"libhlml",
		"libhcl",
	};
	if (buf && buf_sz) buf[0] = '\0';

	FILE *f = fopen("/proc/self/maps", "r");
	if (!f) {
		set_last_error("failed to open /proc/self/maps");
		return -1;
	}
	char line[1024];
	std::vector<std::string> hits;
	while (fgets(line, sizeof(line), f)) {
		std::string low(line);
		for (char &ch : low) ch = (char)tolower((unsigned char)ch);
		for (const char *pat : kForbidden) {
			if (low.find(pat) != std::string::npos) {
				std::string s(line);
				while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
				auto sp = s.rfind(' ');
				std::string name = (sp != std::string::npos) ? s.substr(sp + 1) : std::string(pat);
				if (std::find(hits.begin(), hits.end(), name) == hits.end())
					hits.push_back(name);
			}
		}
	}
	fclose(f);

	if (buf && buf_sz && !hits.empty()) {
		size_t off = 0;
		for (size_t i = 0; i < hits.size() && off + 1 < buf_sz; i++) {
			off += (size_t)snprintf(buf + off, buf_sz - off, "%s%s",
						(i > 0) ? "," : "", hits[i].c_str());
		}
	}
	return (int)hits.size();
}

GO_API int go_device_count(void)
{
	int count = 0;
	for (int i = 0; i < 8; i++) {
		char path[64];
		snprintf(path, sizeof(path), "/dev/accel/accel%d", i);
		int fd = open(path, O_RDWR);
		if (fd >= 0) {
			close(fd);
			count++;
		}
	}
	return count;
}

GO_API go_device_t *go_open(int dev_idx, const char *kernels_dir)
{
	tls_last_error[0] = '\0';
	go_device_t *d = new go_device_t();
	d->dev_idx = dev_idx;
	memset(&d->dev, 0, sizeof(d->dev));

	if (kernels_dir && kernels_dir[0]) {
		d->kernels_dir = kernels_dir;
	} else {
		const char *env_dir = getenv("GAUDI_OPEN_KERNELS_DIR");
		if (env_dir && env_dir[0]) d->kernels_dir = env_dir;
	}

	char path[64];
	snprintf(path, sizeof(path), "/dev/accel/accel%d", dev_idx);
	if (gd2_open(&d->dev, path)) {
		set_last_error("failed to open %s", path);
		delete d;
		return nullptr;
	}

	/* Allocate up to 84 GiB HBM arena (leaves ~4-12 GiB headroom for driver/kernel) */
	uint64_t avail = d->dev.ip.dram_size;
	uint64_t want = (avail > (4ull << 30)) ? ((avail - (4ull << 30)) & ~((1ull << 30) - 1ull)) : avail;
	if (want > (84ull << 30)) want = 84ull << 30;
	d->dram_size = want;
	if (gd2_dram_alloc(&d->dev, d->dram_size, &d->dram_hdl) ||
	    gd2_dram_map(&d->dev, d->dram_hdl, &d->dram_va)) {
		set_last_error("HBM alloc (%llu GiB) failed", (unsigned long long)(d->dram_size >> 30));
		gd2_close(&d->dev);
		delete d;
		return nullptr;
	}

	d->dma_size = 64u << 20;
	if (posix_memalign(&d->pdma_cb_host, 4096, 4096) ||
	    posix_memalign(&d->ephem_kick_host, 4096, 4096) ||
	    posix_memalign(&d->dma_host, 4096, d->dma_size) ||
	    gd2_host_map(&d->dev, d->pdma_cb_host, 4096, &d->pdma_cb_va) ||
	    gd2_host_map(&d->dev, d->ephem_kick_host, 4096, &d->ephem_kick_va) ||
	    gd2_host_map(&d->dev, d->dma_host, d->dma_size, &d->dma_va)) {
		set_last_error("host DMA buffer mapping failed");
		go_close(d);
		return nullptr;
	}

	if (q4_clear_sobs_now(&d->dev, d->pdma_cb_host, d->pdma_cb_va,
			      d->dev.sm0.first_available_sync_object, Q4_MAX_SOBS)) {
		set_last_error("initial hardware SOB clear failed");
		go_close(d);
		return nullptr;
	}

	/* Partition HBM arena:
	 *   [0 .. 104 MB): ephemeral CB slot (26 * 4 MB)
	 *   [104 MB .. 2152 MB): 2 GiB transient scratch arena
	 *   [2152 MB .. end): general coalescing HBM allocator (~82 GiB free!) */
	d->ephem_cb_stride = 4u << 20;
	uint64_t cur = d->dram_va;
	d->ephem_cb_va = cur;
	cur += (uint64_t)Q4_NUM_QUEUES * d->ephem_cb_stride;
	cur = (cur + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull);

	const uint64_t scratch_sz = 2ull << 30;
	d->scratch_base = cur;
	d->scratch_cur = cur;
	d->scratch_end = cur + scratch_sz;
	cur += scratch_sz;

	d->hbm_alloc.init(cur, (size_t)((d->dram_va + d->dram_size) - cur));

	/* Initialize 48 MB on-chip SRAM bump allocator */
	uint64_t sram_sz = d->dev.ip.sram_size ? d->dev.ip.sram_size : (48ull << 20);
	d->sram_base = d->dev.ip.sram_base_address;
	d->sram_cur  = d->sram_base;
	d->sram_end  = d->sram_base + sram_sz;
	return d;
}

GO_API void go_close(go_device_t *d)
{
	if (!d) return;
	if (d->pdma_cb_va)      gd2_unmap(&d->dev, d->pdma_cb_va);
	if (d->ephem_kick_va)   gd2_unmap(&d->dev, d->ephem_kick_va);
	if (d->dma_va)          gd2_unmap(&d->dev, d->dma_va);
	free(d->pdma_cb_host);
	free(d->ephem_kick_host);
	free(d->dma_host);
	if (d->dram_va)  gd2_unmap(&d->dev, d->dram_va);
	if (d->dram_hdl) gd2_dram_free(&d->dev, d->dram_hdl);
	gd2_close(&d->dev);
	delete d;
}

GO_API void go_get_info(go_device_t *d, struct go_device_info *info)
{
	memset(info, 0, sizeof(*info));
	info->dev_idx = d->dev_idx;
	snprintf(info->name, sizeof(info->name), "Intel Gaudi2 (HL-225, gaudi-open %s)", go_version_string());
	info->hbm_total_bytes = d->hbm_alloc.total;
	info->hbm_free_bytes  = d->hbm_alloc.total - d->hbm_alloc.used;
	info->sram_va         = d->sram_base;
	info->sram_size_bytes = d->sram_end - d->sram_base;
	info->num_tpcs        = Q4_NUM_TPCS;
	info->num_mme_pairs   = Q4_NUM_MME_PAIRS;
}

GO_API int go_get_telemetry(go_device_t *d, struct go_telemetry *out)
{
	if (!d || !out) return -1;
	memset(out, 0, sizeof(*out));
	out->hbm_used_bytes  = d->hbm_alloc.used;
	out->hbm_total_bytes = d->hbm_alloc.total;

	char base[128];
	snprintf(base, sizeof(base), "/sys/class/accel/accel%d/device", d->dev_idx);
	std::string sbase(base);

	read_sysfs_str(sbase + "/pci_addr", out->pci_addr, sizeof(out->pci_addr));
	read_sysfs_str(sbase + "/driver_ver", out->driver_ver, sizeof(out->driver_ver));

	int64_t v = 0;
	if (read_sysfs_i64(sbase + "/clk_cur_freq_mhz", &v)) out->clk_cur_mhz = (uint32_t)v;
	if (read_sysfs_i64(sbase + "/clk_max_freq_mhz", &v)) out->clk_max_mhz = (uint32_t)v;
	if (read_sysfs_i64(sbase + "/max_power", &v)) {
		/* habanalabs reports max_power in mW */
		out->max_power_mw = (uint32_t)v;
	}

	/* Scan hwmon/hwmon* for power1_input (uW) and max die temperature (mC) */
	std::string hdir = sbase + "/hwmon";
	DIR *dir = opendir(hdir.c_str());
	if (dir) {
		struct dirent *ent;
		while ((ent = readdir(dir)) != nullptr) {
			if (strncmp(ent->d_name, "hwmon", 5) != 0) continue;
			std::string hw = hdir + "/" + ent->d_name;
			if (read_sysfs_i64(hw + "/power1_input", &v)) {
				/* habanalabs reports mW (e.g. 64000); standard hwmon uW (>2e6) scaled to mW */
				out->power_mw = (v > 2000000) ? (uint32_t)(v / 1000) : (uint32_t)v;
			}
			int32_t max_t = 0;
			for (int ti = 1; ti <= 22; ti++) {
				char tpath[256];
				snprintf(tpath, sizeof(tpath), "%s/temp%d_input", hw.c_str(), ti);
				if (read_sysfs_i64(tpath, &v)) {
					int32_t tc = (int32_t)(v / 1000);
					if (tc > max_t && tc < 150) max_t = tc;
				}
			}
			out->temp_c = max_t;
			break;
		}
		closedir(dir);
	}
	return 0;
}

GO_API uint64_t go_malloc(go_device_t *d, size_t size, size_t align)
{
	std::lock_guard<std::mutex> lk(d->mu);
	uint64_t va = d->hbm_alloc.alloc(size, align);
	if (!va) set_last_error("HBM OOM allocating %zu bytes", size);
	return va;
}

GO_API void go_free(go_device_t *d, uint64_t va)
{
	std::lock_guard<std::mutex> lk(d->mu);
	d->hbm_alloc.free_va(va);
}

GO_API int go_memcpy_h2d(go_device_t *d, uint64_t dst_va, const void *src, size_t bytes)
{
	std::lock_guard<std::mutex> lk(d->mu);
	return pdma_h2d_locked(d, dst_va, src, bytes);
}

GO_API int go_memcpy_d2h(go_device_t *d, void *dst, uint64_t src_va, size_t bytes)
{
	std::lock_guard<std::mutex> lk(d->mu);
	return pdma_d2h_locked(d, dst, src_va, bytes);
}

GO_API int go_memcpy_d2d(go_device_t *d, uint64_t dst_va, uint64_t src_va, size_t bytes)
{
	std::lock_guard<std::mutex> lk(d->mu);
	return pdma_d2d_locked(d, dst_va, src_va, bytes);
}

GO_API int go_memset(go_device_t *d, uint64_t dst_va, uint8_t val, size_t bytes)
{
	if (bytes == 0) return 0;
	std::lock_guard<std::mutex> lk(d->mu);
	size_t chunk = (bytes < d->dma_size) ? bytes : d->dma_size;
	size_t achunk = (chunk + 3ull) & ~size_t(3);
	if (achunk < 4) achunk = 4;
	memset(d->dma_host, val, achunk);
	size_t off = 0;
	while (off < bytes) {
		size_t ch = bytes - off;
		if (ch > chunk) ch = chunk;
		size_t ach = (ch + 3ull) & ~size_t(3);
		if (ach < 4) ach = 4;
		struct gd2_cb cb;
		gd2_cb_init(&cb, d->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, d->dma_va, dst_va + off, (uint32_t)ach, 0, true, true);
		if (gd2_run(&d->dev, GAUDI2_QUEUE_ID_PDMA_0_0, d->pdma_cb_va, gd2_cb_size(&cb), 10000000)) {
			set_last_error("go_memset PDMA failed");
			return -1;
		}
		off += ch;
	}
	return 0;
}

GO_API void go_scratch_reset(go_device_t *d)
{
	d->scratch_cur = d->scratch_base;
}

GO_API uint64_t go_scratch_alloc(go_device_t *d, size_t size, size_t align)
{
	if (align < 256) align = 256;
	uint64_t a = (d->scratch_cur + align - 1) & ~(uint64_t)(align - 1);
	size = (size + 255ull) & ~size_t(255);
	if (a + size > d->scratch_end) {
		set_last_error("scratch arena OOM (need %zu bytes)", size);
		return 0;
	}
	d->scratch_cur = a + size;
	return a;
}

GO_API void go_sram_reset(go_device_t *d)
{
	d->sram_cur = d->sram_base;
}

GO_API uint64_t go_sram_alloc(go_device_t *d, size_t size, size_t align)
{
	if (align < 256) align = 256;
	uint64_t a = (d->sram_cur + align - 1) & ~(uint64_t)(align - 1);
	size = (size + 255ull) & ~size_t(255);
	if (a + size > d->sram_end) {
		set_last_error("on-chip SRAM OOM (need %zu bytes, free %llu)",
			       size, (unsigned long long)(d->sram_end - d->sram_cur));
		return 0;
	}
	d->sram_cur = a + size;
	return a;
}

GO_API size_t go_sram_used(go_device_t *d)
{
	return (size_t)(d->sram_cur - d->sram_base);
}

GO_API uint64_t go_register_kernel_mem(go_device_t *d, const char *name,
				       const void *bin, size_t bytes)
{
	std::lock_guard<std::mutex> lk(d->mu);
	auto it = d->kernels.find(name);
	if (it != d->kernels.end()) return it->second;
	size_t asz = (bytes + 4095ull) & ~size_t(4095);
	uint64_t va = d->hbm_alloc.alloc(asz, 4096);
	if (!va) {
		set_last_error("HBM OOM registering kernel '%s'", name);
		return 0;
	}
	std::vector<uint8_t> buf((bytes + 255ull) & ~size_t(255), 0);
	memcpy(buf.data(), bin, bytes);
	if (pdma_h2d_locked(d, va, buf.data(), buf.size())) {
		d->hbm_alloc.free_va(va);
		return 0;
	}
	d->kernels[name] = va;
	return va;
}

GO_API uint64_t go_load_kernel(go_device_t *d, const char *name)
{
	{
		std::lock_guard<std::mutex> lk(d->mu);
		auto it = d->kernels.find(name);
		if (it != d->kernels.end()) return it->second;
	}

	/* 1. Explicit kernels_dir / GAUDI_OPEN_KERNELS_DIR override on disk */
	if (!d->kernels_dir.empty()) {
		uint64_t va = load_kernel_from_file(d, name, d->kernels_dir.c_str());
		if (va) return va;
	}

	/* 2. Built-in compiled-in embedded kernels (zero runtime file dependency!) */
#ifdef GO_HAS_EMBEDDED_KERNELS
	for (size_t i = 0; go_embedded_kernels[i].name != nullptr; i++) {
		if (strcmp(go_embedded_kernels[i].name, name) == 0) {
			return go_register_kernel_mem(d, name,
						      go_embedded_kernels[i].data,
						      go_embedded_kernels[i].size);
		}
	}
#endif

	/* 3. Standard install directory fallback */
#ifdef GO_DEFAULT_KERNELS_INSTALL_DIR
	{
		uint64_t va = load_kernel_from_file(d, name, GO_DEFAULT_KERNELS_INSTALL_DIR);
		if (va) return va;
	}
#endif

	set_last_error("kernel '%s' not found in kernels_dir, embedded table, or install dir", name);
	return 0;
}

GO_API int go_list_embedded_kernels(const char **names_out, int max_names)
{
	int n = 0;
#ifdef GO_HAS_EMBEDDED_KERNELS
	for (int i = 0; go_embedded_kernels[i].name != nullptr; i++) {
		if (names_out && n < max_names)
			names_out[n] = go_embedded_kernels[i].name;
		n++;
	}
#else
	(void)names_out;
	(void)max_names;
#endif
	return n;
}

GO_API go_graph_t *go_graph_create(go_device_t *d, uint32_t cb_stride)
{
	if (cb_stride == 0) cb_stride = d->ephem_cb_stride;
	go_graph_t *g = new go_graph_t();
	g->dev = d;
	if (q4_builder_init(&g->builder, &d->dev, cb_stride)) {
		set_last_error("q4_builder_init failed (cb_stride=%u)", cb_stride);
		delete g;
		return nullptr;
	}
	return g;
}

GO_API void go_graph_destroy(go_graph_t *g)
{
	if (!g) return;
	q4_builder_destroy(&g->builder);
	delete g;
}

GO_API void go_graph_reset(go_graph_t *g)
{
	q4_builder_reset(&g->builder);
}

GO_API int go_graph_error(const go_graph_t *g)
{
	if (!g) return -1;
	if (g->builder.error_code) set_last_error("%s", g->builder.error_msg);
	return g->builder.error_code;
}

static struct mme_gemm_cfg convert_gemm(const struct go_gemm_cfg *c)
{
	struct mme_gemm_cfg m;
	memset(&m, 0, sizeof(m));
	m.M = c->M; m.N = c->N; m.K = c->K;
	m.batch = c->batch ? c->batch : 1u;
	m.dt_in  = to_mme_dt(c->dt_in);
	m.dt_out = to_mme_dt(c->dt_out);
	m.trans_a = c->trans_a;
	m.trans_b = c->trans_b;
	m.bias_a = (m.dt_in == MME_DT_FP8_143) ? 7 : -1;
	m.bias_b = (m.dt_in == MME_DT_FP8_143) ? 7 : -1;
	m.bias_out = -1;
	m.base_a = c->base_a;
	m.base_b = c->base_b;
	m.base_c = c->base_c;
	m.geom = MME_GEOM_AUTO;
	m.split_k = (c->split_k >= 2) ? 2 : 1;
	return m;
}

GO_API go_sig_t go_emit_mme(go_graph_t *g, const struct go_gemm_cfg *cfg,
			    const go_sig_t *deps, int n_deps)
{
	struct mme_gemm_cfg m = convert_gemm(cfg);
	struct q4_sig qd[2] = {{0, 0}, {0, 0}};
	int nd = 0;
	for (int i = 0; i < n_deps && nd < 2; i++) {
		if (deps[i].target) qd[nd++] = { deps[i].sob, deps[i].target };
	}
	struct q4_sig s = q4_emit_mme(&g->builder, &m, qd, nd);
	if (g->builder.error_code) set_last_error("%s", g->builder.error_msg);
	return { s.sob, s.target };
}

GO_API go_sig_t go_emit_mme_grouped(go_graph_t *g, const struct go_gemm_cfg *cfgs, int n_cfgs,
				    const go_sig_t *deps, int n_deps)
{
	std::vector<struct mme_gemm_cfg> ms(n_cfgs);
	for (int i = 0; i < n_cfgs; i++) ms[i] = convert_gemm(&cfgs[i]);
	struct q4_sig qd[2] = {{0, 0}, {0, 0}};
	int nd = 0;
	for (int i = 0; i < n_deps && nd < 2; i++) {
		if (deps[i].target) qd[nd++] = { deps[i].sob, deps[i].target };
	}
	struct q4_sig s = q4_emit_mme_grouped(&g->builder, ms.data(), n_cfgs, qd, nd);
	if (g->builder.error_code) set_last_error("%s", g->builder.error_msg);
	return { s.sob, s.target };
}

GO_API go_sig_t go_emit_tpc(go_graph_t *g, uint64_t kernel_va, const struct go_tpc_op *op,
			    const go_sig_t *deps, int n_deps)
{
	struct gd2_tpc_desc td;
	memset(&td, 0, sizeof(td));
	for (int t = 0; t < op->n_tensors && t < 16; t++) {
		const struct go_tensor_desc *src = &op->tensors[t];
		struct gd2_tpc_tensor *dst = &td.tensor[t];
		dst->base_addr_low  = (uint32_t)src->va;
		dst->base_addr_high = (uint32_t)(src->va >> 32);
		dst->tensor_config  = gd2_tensor_config(to_tpc_dt(src->dt), 0xF, 3);
		uint64_t stride = 1;
		for (int i = 0; i < 5; i++) {
			uint32_t dm = src->dims[i] ? src->dims[i] : 1u;
			uint64_t st = src->strides[i] ? src->strides[i] : stride;
			dst->dim[i].size = dm;
			dst->dim[i].stride = (uint32_t)st;
			dst->dim_size_stride_high[i] = (uint32_t)((st >> 32) << 16);
			stride = st * dm;
		}
	}
	memcpy(td.srf, op->srf, sizeof(td.srf));

	struct q4_sig qd[2] = {{0, 0}, {0, 0}};
	int nd = 0;
	for (int i = 0; i < n_deps && nd < 2; i++) {
		if (deps[i].target) qd[nd++] = { deps[i].sob, deps[i].target };
	}
	int max_c = op->max_cores > 0 ? op->max_cores : Q4_NUM_TPCS;
	uint32_t g0 = op->grid[0] ? op->grid[0] : 1u;
	uint32_t g1 = op->grid[1] ? op->grid[1] : 1u;
	struct q4_sig s = q4_emit_tpc_range(&g->builder, kernel_va, &td,
					    g0, g1, op->split_dim, op->core_start, max_c, qd, nd);
	if (g->builder.error_code) set_last_error("%s", g->builder.error_msg);
	return { s.sob, s.target };
}

GO_API go_plan_t *go_graph_compile(go_graph_t *g, const go_sig_t *final_deps, int n_final_deps)
{
	if (g->builder.error_code) {
		set_last_error("%s", g->builder.error_msg);
		return nullptr;
	}
	go_device_t *d = g->dev;
	std::lock_guard<std::mutex> lk(d->mu);

	struct q4_sig qd[2] = {{0, 0}, {0, 0}};
	int nd = 0;
	for (int i = 0; i < n_final_deps && nd < 2; i++) {
		if (final_deps[i].target) qd[nd++] = { final_deps[i].sob, final_deps[i].target };
	}

	/* Compute compact HBM size needed for actual used CBs */
	size_t need = (size_t)Q4_NUM_QUEUES * g->builder.cb_stride;
	uint64_t pva = d->hbm_alloc.alloc(need, 4096);
	if (!pva) {
		set_last_error("HBM OOM compiling persistent .gplan (%zu bytes)", need);
		return nullptr;
	}

	go_plan_t *p = new go_plan_t();
	p->alloc_va = pva;
	if (q4_builder_finalize(&g->builder, qd, nd, pva,
				d->pdma_cb_host, d->pdma_cb_va,
				d->dma_host, d->dma_va, d->dma_size, &p->plan)) {
		set_last_error("q4_builder_finalize failed");
		d->hbm_alloc.free_va(pva);
		delete p;
		return nullptr;
	}
	return p;
}

GO_API int go_plan_exec(go_device_t *d, const go_plan_t *plan,
			uint32_t timeout_s, double *us_out)
{
	std::lock_guard<std::mutex> lk(d->mu);
	int rc = q4_gplan_exec(&d->dev, &plan->plan, timeout_s ? timeout_s : 30u, us_out);
	if (rc) set_last_error("go_plan_exec failed (rc=%d)", rc);
	return rc;
}

GO_API void go_plan_destroy(go_device_t *d, go_plan_t *plan)
{
	if (!plan) return;
	std::lock_guard<std::mutex> lk(d->mu);
	q4_gplan_destroy(&d->dev, &plan->plan);
	d->hbm_alloc.free_va(plan->alloc_va);
	delete plan;
}

GO_API int go_plan_exec_async(go_device_t *d, const go_plan_t *plan,
			      uint32_t timeout_s, go_fence_t **fence_out)
{
	if (!d || !plan || !fence_out) return -1;
	uint64_t seq = 0;
	double t0 = 0.0;
	{
		std::lock_guard<std::mutex> lk(d->mu);
		int rc = q4_gplan_submit_async(&d->dev, &plan->plan,
					       timeout_s ? timeout_s : 30u, &seq, &t0);
		if (rc) {
			set_last_error("go_plan_exec_async submit failed (rc=%d)", rc);
			return rc;
		}
	}
	go_fence_t *f = new go_fence_t();
	f->cs_seq = seq;
	f->t0 = t0;
	f->completed = false;
	*fence_out = f;
	return 0;
}

GO_API int go_fence_poll(go_device_t *d, go_fence_t *fence)
{
	if (!d || !fence) return -1;
	if (fence->completed) return 1;
	int rc = q4_gplan_poll_async(&d->dev, fence->cs_seq);
	if (rc == 1) fence->completed = true;
	return rc;
}

GO_API int go_fence_wait(go_device_t *d, go_fence_t *fence,
			 uint32_t timeout_s, double *us_out)
{
	if (!d || !fence) return -1;
	if (fence->completed) {
		if (us_out) *us_out = 0.0;
		return 0;
	}
	int rc = q4_gplan_wait_async(&d->dev, fence->cs_seq,
				     timeout_s ? timeout_s : 30u, fence->t0, us_out);
	if (rc == 0) {
		fence->completed = true;
	} else {
		set_last_error("go_fence_wait failed (seq=%llu, rc=%d)",
			       (unsigned long long)fence->cs_seq, rc);
	}
	return rc;
}

GO_API void go_fence_destroy(go_fence_t *fence)
{
	delete fence;
}

GO_API int go_graph_run_once(go_device_t *d, go_graph_t *g,
			     const go_sig_t *final_deps, int n_final_deps,
			     uint32_t timeout_s, double *us_out)
{
	if (g->builder.error_code) {
		set_last_error("%s", g->builder.error_msg);
		return g->builder.error_code;
	}
	std::lock_guard<std::mutex> lk(d->mu);
	struct q4_sig qd[2] = {{0, 0}, {0, 0}};
	int nd = 0;
	for (int i = 0; i < n_final_deps && nd < 2; i++) {
		if (final_deps[i].target) qd[nd++] = { final_deps[i].sob, final_deps[i].target };
	}
	struct q4_gplan plan;
	if (q4_builder_finalize_ex(&g->builder, qd, nd, d->ephem_cb_va,
				   d->pdma_cb_host, d->pdma_cb_va,
				   d->dma_host, d->dma_va, d->dma_size,
				   d->ephem_kick_host, d->ephem_kick_va, &plan)) {
		set_last_error("go_graph_run_once finalize failed");
		return -1;
	}
	int rc = q4_gplan_exec(&d->dev, &plan, timeout_s ? timeout_s : 30u, us_out);
	q4_gplan_destroy(&d->dev, &plan);
	if (rc) set_last_error("go_graph_run_once execution failed (rc=%d)", rc);
	return rc;
}

GO_API void go_graph_stats(const go_graph_t *g, uint32_t *sobs, uint32_t *mme_ops, uint32_t *tpc_ops)
{
	if (sobs)    *sobs    = g->builder.sob_cur;
	if (mme_ops) *mme_ops = g->builder.n_mme_ops;
	if (tpc_ops) *tpc_ops = g->builder.n_tpc_launches;
}

GO_API void go_graph_stats_ex(const go_graph_t *g, uint32_t *sobs, uint32_t *mons,
			      uint32_t *mons_since_mme, uint32_t *mme_ops, uint32_t *tpc_ops)
{
	if (sobs)           *sobs           = g->builder.sob_cur;
	if (mons)           *mons           = g->builder.mon_cur;
	if (mons_since_mme) *mons_since_mme = g->builder.mons_since_mme;
	if (mme_ops)        *mme_ops        = g->builder.n_mme_ops;
	if (tpc_ops)        *tpc_ops        = g->builder.n_tpc_launches;
}

GO_API int go_graph_needs_flush(const go_graph_t *g, uint32_t sob_limit, uint32_t mon_gap_limit)
{
	if (!g) return 0;
	if (sob_limit == 0)     sob_limit = 1100u;
	if (mon_gap_limit == 0) mon_gap_limit = 960u;
	return (g->builder.sob_cur >= sob_limit || g->builder.mons_since_mme >= mon_gap_limit) ? 1 : 0;
}

GO_API int go_graph_maybe_flush(go_device_t *d, go_graph_t *g, go_sig_t *sig_inout,
				uint32_t sob_limit, uint32_t mon_gap_limit, int force,
				uint32_t timeout_s, double *us_accum)
{
	if (!sig_inout || !sig_inout->target) return 0;
	if (!force && !go_graph_needs_flush(g, sob_limit, mon_gap_limit)) return 0;
	double us = 0.0;
	int rc = go_graph_run_once(d, g, sig_inout, 1, timeout_s ? timeout_s : 60u, &us);
	if (rc != 0) return rc;
	if (us_accum) *us_accum += us;
	go_graph_reset(g);
	go_scratch_reset(d);
	sig_inout->sob = 0;
	sig_inout->target = 0;
	return 0;
}

/* ============================================================================
 * Multi-Card Collective Primitives (POSIX SHM + PDMA)
 * ============================================================================ */

GO_API go_comm_t *go_comm_create_shm(const char *group_name, int rank, int world_size, size_t max_bytes)
{
	if (!group_name || world_size < 1 || rank < 0 || rank >= world_size || max_bytes == 0) {
		set_last_error("invalid go_comm_create_shm arguments");
		return nullptr;
	}
	go_comm_t *c = new go_comm_t();
	c->rank = rank;
	c->world_size = world_size;
	c->slot_bytes = (max_bytes + 4095ull) & ~size_t(4095);
	c->total_bytes = 4096ull + (size_t)world_size * c->slot_bytes;
	c->shm_name = (group_name[0] == '/') ? std::string(group_name) : ("/" + std::string(group_name));

	if (world_size == 1) {
		c->tmp_reduce.resize(c->slot_bytes / sizeof(float));
		return c;
	}

	c->fd = shm_open(c->shm_name.c_str(), O_CREAT | O_RDWR, 0660);
	if (c->fd < 0) {
		set_last_error("shm_open(%s) failed", c->shm_name.c_str());
		delete c;
		return nullptr;
	}
	if (ftruncate(c->fd, (off_t)c->total_bytes) != 0) {
		set_last_error("ftruncate(%s) failed", c->shm_name.c_str());
		close(c->fd);
		delete c;
		return nullptr;
	}
	c->map_ptr = mmap(nullptr, c->total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, c->fd, 0);
	if (c->map_ptr == MAP_FAILED) {
		set_last_error("mmap(%s) failed", c->shm_name.c_str());
		close(c->fd);
		delete c;
		return nullptr;
	}
	c->hdr = (GoShmHeader *)c->map_ptr;
	c->slots = (uint8_t *)c->map_ptr + 4096;
	if (rank == 0) {
		c->hdr->barrier_count.store(0u, std::memory_order_relaxed);
		c->hdr->barrier_gen.store(0u, std::memory_order_relaxed);
		c->hdr->world_size = (uint32_t)world_size;
		c->hdr->slot_bytes = c->slot_bytes;
	}
	c->tmp_reduce.resize(c->slot_bytes / sizeof(float));
	return c;
}

GO_API int go_comm_allreduce_f32(go_comm_t *c, go_device_t *dev,
				 uint64_t dst_va, uint64_t src_va, size_t count)
{
	if (!c || !dev) return -1;
	size_t bytes = count * sizeof(float);
	if (bytes == 0) return 0;
	if (bytes > c->slot_bytes) {
		set_last_error("go_comm_allreduce_f32: bytes=%zu > max_bytes=%zu", bytes, c->slot_bytes);
		return -1;
	}
	if (c->world_size == 1) {
		if (dst_va != src_va) return go_memcpy_d2d(dev, dst_va, src_va, bytes);
		return 0;
	}

	uint8_t *my_slot = c->slots + (size_t)c->rank * c->slot_bytes;
	if (go_memcpy_d2h(dev, my_slot, src_va, bytes) != 0) return -1;
	comm_barrier(c);

	/* Sum all ranks locally in host FP32 buffer */
	float *acc = c->tmp_reduce.data();
	memcpy(acc, c->slots, bytes);
	for (int r = 1; r < c->world_size; r++) {
		const float *rp = (const float *)(c->slots + (size_t)r * c->slot_bytes);
		for (size_t i = 0; i < count; i++) acc[i] += rp[i];
	}
	comm_barrier(c);
	return go_memcpy_h2d(dev, dst_va, acc, bytes);
}

GO_API int go_comm_allgather(go_comm_t *c, go_device_t *dev,
			     uint64_t dst_va, uint64_t src_va, size_t bytes_per_rank)
{
	if (!c || !dev) return -1;
	if (bytes_per_rank == 0) return 0;
	if (bytes_per_rank > c->slot_bytes) {
		set_last_error("go_comm_allgather: bytes_per_rank=%zu > max_bytes=%zu",
			       bytes_per_rank, c->slot_bytes);
		return -1;
	}
	if (c->world_size == 1) {
		if (dst_va != src_va) return go_memcpy_d2d(dev, dst_va, src_va, bytes_per_rank);
		return 0;
	}

	uint8_t *my_slot = c->slots + (size_t)c->rank * c->slot_bytes;
	if (go_memcpy_d2h(dev, my_slot, src_va, bytes_per_rank) != 0) return -1;
	comm_barrier(c);

	for (int r = 0; r < c->world_size; r++) {
		const uint8_t *rp = c->slots + (size_t)r * c->slot_bytes;
		if (go_memcpy_h2d(dev, dst_va + (uint64_t)r * bytes_per_rank, rp, bytes_per_rank) != 0)
			return -1;
	}
	comm_barrier(c);
	return 0;
}

GO_API void go_comm_destroy(go_comm_t *c)
{
	if (!c) return;
	if (c->map_ptr && c->map_ptr != MAP_FAILED) munmap(c->map_ptr, c->total_bytes);
	if (c->fd >= 0) close(c->fd);
	if (c->rank == 0 && c->world_size > 1 && !c->shm_name.empty())
		shm_unlink(c->shm_name.c_str());
	delete c;
}

} /* extern "C" */
