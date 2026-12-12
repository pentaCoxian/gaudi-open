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
#include "go_rdma.h"

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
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
	enum go_comm_transport transport = GO_COMM_SHM;
	std::string  transport_label = "shm";
	std::string  shm_name;
	int          fd = -1;
	int          rank = 0;
	int          world_size = 1;
	size_t       slot_bytes = 0;
	size_t       total_bytes = 0;
	void        *map_ptr = nullptr;
	GoShmHeader *hdr = nullptr;
	uint8_t     *slots = nullptr;
	/* v0.3: Direct libibverbs RDMA_WRITE_WITH_IMM / Direct-Neighbor TCP-Ring communicator */
	go_ring_comm_t *ring = nullptr;
	uint64_t        shm_ops = 0;
	uint64_t        shm_bytes = 0;
	int             shm_dmabuf_fd = -1;
	std::vector<float>   tmp_reduce;
	std::vector<uint8_t> tmp_buf;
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
	return "0.7.0";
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
		struct stat st;
		if (stat(path, &st) == 0 && S_ISCHR(st.st_mode)) {
			count++;
		}
	}
	return count;
}

static std::atomic<int> g_active_core_fd{-1};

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
	int open_rc = -1;
	for (int attempt = 0; attempt < 25; attempt++) {
		open_rc = gd2_open(&d->dev, path);
		if (open_rc == 0) break;
		usleep(40000); /* wait for habanalabs async context release on back-to-back open */
	}
	if (open_rc != 0) {
		set_last_error("failed to open %s (rc=%d: %s)", path, open_rc, strerror(-open_rc));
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
	g_active_core_fd.store(d->dev.fd);
	return d;
}

GO_API void go_close(go_device_t *d)
{
	if (!d) return;
	if (g_active_core_fd.load() == d->dev.fd) g_active_core_fd.store(-1);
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

GO_API int go_export_dmabuf_fd(go_device_t *d, uint64_t va, size_t size, int *fd_out)
{
	if (!d || !fd_out || size == 0) {
		set_last_error("go_export_dmabuf_fd: invalid arguments");
		return -1;
	}
	*fd_out = -1;
	if (va < d->dram_va || va + size > d->dram_va + d->dram_size) {
		set_last_error("go_export_dmabuf_fd: VA 0x%llx..+0x%zx outside HBM range [0x%llx, 0x%llx)",
			       (unsigned long long)va, size,
			       (unsigned long long)d->dram_va,
			       (unsigned long long)(d->dram_va + d->dram_size));
		return -1;
	}
	/* Align offset down & size up to 4 KiB page boundary for mainline habanalabs DMA-BUF export */
	uint64_t raw_off = va - d->dram_va;
	uint64_t aligned_off = raw_off & ~uint64_t(4095);
	uint64_t end_off = (raw_off + size + 4095ull) & ~uint64_t(4095);
	uint64_t aligned_sz = end_off - aligned_off;
	if (aligned_off + aligned_sz > d->dram_size) aligned_sz = d->dram_size - aligned_off;

	union hl_mem_args args;
	memset(&args, 0, sizeof(args));
	args.in.op = HL_MEM_OP_EXPORT_DMABUF_FD;
	args.in.flags = O_RDWR | O_CLOEXEC;
	args.in.export_dmabuf_fd.addr = d->dram_va;
	args.in.export_dmabuf_fd.offset = aligned_off;
	args.in.export_dmabuf_fd.mem_size = aligned_sz;

	std::lock_guard<std::mutex> lk(d->mu);
	if (ioctl(d->dev.fd, DRM_IOCTL_HL_MEMORY, &args) != 0) {
		set_last_error("HL_MEM_OP_EXPORT_DMABUF_FD failed: errno=%d (%s)", errno, strerror(errno));
		return -1;
	}
	*fd_out = (int)args.out.fd;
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
 * High-Level MME-Tiled SRAM Prefill FlashAttention-2 (4-DCORE MME + 48 MB SRAM)
 * ============================================================================ */

static inline uint32_t go_f32_bits_local(float v)
{
	uint32_t u;
	memcpy(&u, &v, sizeof(u));
	return u;
}

static inline struct go_tensor_desc go_mk_td(uint64_t va, enum go_dtype dt,
					     uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3)
{
	struct go_tensor_desc td;
	memset(&td, 0, sizeof(td));
	td.va = va;
	td.dt = dt;
	td.dims[0] = d0; td.dims[1] = d1; td.dims[2] = d2; td.dims[3] = d3; td.dims[4] = 1;
	return td;
}

GO_API go_sig_t go_emit_flash_attn_prefill_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_fa2_prefill_cfg *cfg,
	const go_sig_t *deps,
	int n_deps,
	double *flush_us_accum)
{
	go_sig_t zero_sig = { 0, 0 };
	if (!dev || !g || !cfg || cfg->q_len == 0 || cfg->kv_len == 0 ||
	    cfg->n_q_heads == 0 || cfg->n_kv_heads == 0 || cfg->head_dim == 0 ||
	    (cfg->n_q_heads % cfg->n_kv_heads) != 0) {
		set_last_error("invalid go_fa2_prefill_cfg arguments");
		return zero_sig;
	}

	uint64_t k_pack = go_load_kernel(dev, "go_fa2_pack_qkv");
	uint64_t k_soft = go_load_kernel(dev, "go_fa2_softmax_tile");
	uint64_t k_acc  = go_load_kernel(dev, "go_fa2_rescale_acc");
	if (!k_pack || !k_soft || !k_acc) return zero_sig;

	const uint32_t n_q   = cfg->n_q_heads;
	const uint32_t n_kv  = cfg->n_kv_heads;
	const uint32_t gqa   = n_q / n_kv;
	const uint32_t D     = cfg->head_dim;
	const float    scale = (cfg->scale != 0.0f) ? cfg->scale : (1.0f / sqrtf((float)D));

	/* Auto-select (B_q, B_kv) to maximize MME tile efficiency inside 48 MiB SRAM */
	const size_t sram_cap = (size_t)(dev->sram_end - dev->sram_base);
	auto sram_needed = [&](uint32_t bq, uint32_t bkv) -> size_t {
		size_t q_b   = (size_t)n_q  * bq  * D   * 2u + 4096u;
		size_t kv_b  = (size_t)n_kv * bkv * D   * 4u + 4096u; /* K + V BF16 */
		size_t s_b   = (size_t)n_q  * bq  * bkv * 4u + 4096u; /* S FP32 */
		size_t p_b   = (size_t)n_q  * bq  * bkv * 2u + 4096u; /* P BF16 */
		size_t pv_b  = (size_t)n_q  * bq  * D   * 4u + 4096u; /* PV FP32 */
		size_t o_b   = (size_t)n_q  * bq  * D   * 4u + 4096u; /* O_acc FP32 */
		size_t vec_b = (size_t)n_q  * bq  * 12u      + 4096u; /* m, l, alpha */
		return q_b + kv_b + s_b + p_b + pv_b + o_b + vec_b;
	};

	uint32_t B_q  = cfg->tile_q;
	uint32_t B_kv = cfg->tile_kv;
	if (B_q == 0 || B_kv == 0) {
		static const uint32_t cands[][2] = {
			{ 256, 256 }, { 128, 256 }, { 128, 128 }, { 64, 128 }, { 32, 128 }
		};
		B_q = 32; B_kv = 128;
		for (auto &c : cands) {
			if (sram_needed(c[0], c[1]) <= sram_cap) {
				B_q = c[0]; B_kv = c[1];
				break;
			}
		}
		/* Shrink B_q if q_len is small to avoid wasted compute */
		if (cfg->q_len <= 128 && B_q > 128) B_q = 128;
		if (cfg->q_len <= 64  && B_q > 64)  B_q = 64;
	}
	/* B_kv must be multiple of 128 for go_fa2_softmax_tile */
	if (B_kv < 128) B_kv = 128;
	B_kv = (B_kv + 127u) & ~127u;

	const uint32_t M_per_kv = gqa * B_q;
	const uint32_t M_tot    = n_q * B_q;

	/* Allocate all FA2 tile buffers inside 48 MiB on-chip SRAM (fallback to scratch if huge n_q) */
	bool use_sram = (sram_needed(B_q, B_kv) <= sram_cap);
	auto tile_alloc = [&](size_t sz) -> uint64_t {
		return use_sram ? go_sram_alloc(dev, sz, 256) : go_scratch_alloc(dev, sz, 256);
	};
	if (use_sram) go_sram_reset(dev);

	uint64_t q_tile_va  = tile_alloc((size_t)M_tot * D * 2u);
	uint64_t k_tile_va  = tile_alloc((size_t)n_kv * B_kv * D * 2u);
	uint64_t v_tile_va  = tile_alloc((size_t)n_kv * B_kv * D * 2u);
	uint64_t s_tile_va  = tile_alloc((size_t)M_tot * B_kv * 4u);
	uint64_t p_tile_va  = tile_alloc((size_t)M_tot * B_kv * 2u);
	uint64_t pv_tile_va = tile_alloc((size_t)M_tot * D * 4u);
	uint64_t o_acc_va   = tile_alloc((size_t)M_tot * D * 4u);
	uint64_t m_vec_va   = tile_alloc((size_t)M_tot * 4u);
	uint64_t l_vec_va   = tile_alloc((size_t)M_tot * 4u);
	uint64_t a_vec_va   = tile_alloc((size_t)M_tot * 4u);
	if (!q_tile_va || !k_tile_va || !v_tile_va || !s_tile_va || !p_tile_va ||
	    !pv_tile_va || !o_acc_va || !m_vec_va || !l_vec_va || !a_vec_va) {
		set_last_error("FA2 tile buffer allocation failed");
		return zero_sig;
	}

	go_sig_t sig = zero_sig;
	if (deps && n_deps > 0 && deps[0].target) sig = deps[0];

	const uint32_t n_q_tiles = (cfg->q_len + B_q - 1u) / B_q;
	for (uint32_t qt = 0; qt < n_q_tiles; ++qt) {
		const uint32_t q_off = qt * B_q;
		uint32_t kv_end = cfg->kv_len;
		if (cfg->causal) {
			uint32_t c_end = cfg->start_pos + q_off + B_q;
			if (c_end < kv_end) kv_end = c_end;
		}
		if (kv_end == 0) continue;
		const uint32_t n_kv_tiles = (kv_end + B_kv - 1u) / B_kv;

		/* Flush graph if SOBs/monitors are getting close to ring limits before starting next Q tile */
		if (sig.target && go_graph_needs_flush(g, 900u, 768u)) {
			if (go_graph_maybe_flush(dev, g, &sig, 900u, 768u, 1, 60u, flush_us_accum) != 0)
				return zero_sig;
			if (!use_sram) {
				/* Re-allocate scratch tile pointers after scratch reset */
				q_tile_va  = tile_alloc((size_t)M_tot * D * 2u);
				k_tile_va  = tile_alloc((size_t)n_kv * B_kv * D * 2u);
				v_tile_va  = tile_alloc((size_t)n_kv * B_kv * D * 2u);
				s_tile_va  = tile_alloc((size_t)M_tot * B_kv * 4u);
				p_tile_va  = tile_alloc((size_t)M_tot * B_kv * 2u);
				pv_tile_va = tile_alloc((size_t)M_tot * D * 4u);
				o_acc_va   = tile_alloc((size_t)M_tot * D * 4u);
				m_vec_va   = tile_alloc((size_t)M_tot * 4u);
				l_vec_va   = tile_alloc((size_t)M_tot * 4u);
				a_vec_va   = tile_alloc((size_t)M_tot * 4u);
			}
		}

		/* 1. Pack Q tile (FP32 HBM -> BF16 SRAM [D, gqa*B_q, n_kv]) */
		{
			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = cfg->q_head_major
				? go_mk_td(cfg->q_va, GO_DT_FP32, D, cfg->q_len, n_q, 1)
				: go_mk_td(cfg->q_va, GO_DT_FP32, D, n_q, cfg->q_len, 1);
			op.tensors[1] = go_mk_td(q_tile_va,  GO_DT_BF16, D, M_per_kv, n_kv, 1);
			op.tensors[2] = op.tensors[1];
			op.tensors[3] = op.tensors[1];
			op.tensors[4] = op.tensors[1];
			op.n_tensors = 5;
			op.srf[0] = D; op.srf[1] = B_q; op.srf[2] = gqa; op.srf[3] = q_off;
			op.srf[4] = cfg->q_len; op.srf[5] = 0u; /* mode 0 = pack Q */
			op.srf[6] = cfg->q_head_major ? 1u : 0u;
			op.grid[0] = M_tot; op.grid[1] = 1;
			sig = go_emit_tpc(g, k_pack, &op, sig.target ? &sig : NULL, sig.target ? 1 : 0);
		}

		for (uint32_t kt = 0; kt < n_kv_tiles; ++kt) {
			const uint32_t kv_off   = kt * B_kv;
			const uint32_t is_first = (kt == 0u) ? 1u : 0u;
			const uint32_t is_last  = (kt + 1u == n_kv_tiles) ? 1u : 0u;

			/* Flush mid-KV-loop only if SOBs are nearly full (preserves SRAM contents!) */
			if (use_sram && sig.target && go_graph_needs_flush(g, 1050u, 850u)) {
				if (go_graph_maybe_flush(dev, g, &sig, 1050u, 850u, 1, 60u, flush_us_accum) != 0)
					return zero_sig;
			}

			/* 2. Pack K & V tile (BF16 or FP8_143 HBM/Paged -> BF16 SRAM [D, B_kv, n_kv]) */
			{
				struct go_tpc_op op;
				memset(&op, 0, sizeof(op));
				enum go_dtype kv_go_dt = (cfg->kv_dt == 4) ? GO_DT_UINT8 : GO_DT_BF16;
				if (cfg->is_paged) {
					op.tensors[0] = go_mk_td(cfg->k_va, kv_go_dt, D, cfg->block_size, n_kv, cfg->num_blocks);
					op.tensors[1] = go_mk_td(cfg->v_va, kv_go_dt, D, cfg->block_size, n_kv, cfg->num_blocks);
					op.tensors[2] = go_mk_td(cfg->block_table_va, GO_DT_INT32,
								 cfg->max_blocks_per_seq ? cfg->max_blocks_per_seq : 1u,
								 cfg->req_idx + 1u, 1, 1);
				} else {
					op.tensors[0] = go_mk_td(cfg->k_va, kv_go_dt, D, cfg->kv_len, n_kv, 1);
					op.tensors[1] = go_mk_td(cfg->v_va, kv_go_dt, D, cfg->kv_len, n_kv, 1);
					op.tensors[2] = op.tensors[0];
				}
				op.tensors[3] = go_mk_td(k_tile_va, GO_DT_BF16, D, B_kv, n_kv, 1);
				op.tensors[4] = go_mk_td(v_tile_va, GO_DT_BF16, D, B_kv, n_kv, 1);
				op.n_tensors = 5;
				op.srf[0] = D; op.srf[1] = B_kv; op.srf[2] = kv_off; op.srf[3] = cfg->kv_len;
				op.srf[4] = cfg->is_paged ? 1u : 0u;
				op.srf[5] = 1u; /* mode 1 = pack K & V */
				op.srf[6] = cfg->block_size;
				op.srf[7] = cfg->block_shift;
				op.srf[8] = cfg->req_idx;
				op.srf[9] = (uint32_t)cfg->kv_dt;
				op.srf[10] = (cfg->k_scale != 0.0f) ? go_f32_bits_local(cfg->k_scale) : 0u;
				op.srf[11] = (cfg->v_scale != 0.0f) ? go_f32_bits_local(cfg->v_scale) : 0u;
				op.grid[0] = n_kv * B_kv; op.grid[1] = 1;
				sig = go_emit_tpc(g, k_pack, &op, sig.target ? &sig : NULL, sig.target ? 1 : 0);
			}

			/* 3. 4-DCORE MME GEMM #1 (SRAM -> SRAM): S = Q @ K^T [n_kv, gqa*B_q, B_kv] */
			{
				struct go_gemm_cfg m1;
				memset(&m1, 0, sizeof(m1));
				m1.M = M_per_kv; m1.N = B_kv; m1.K = D; m1.batch = n_kv;
				m1.dt_in = GO_DT_BF16; m1.dt_out = GO_DT_FP32;
				m1.trans_a = false; m1.trans_b = true;
				m1.base_a = q_tile_va; m1.base_b = k_tile_va; m1.base_c = s_tile_va;
				m1.split_k = 1;
				sig = go_emit_mme(g, &m1, &sig, 1);
			}

			/* 4. 24-TPC Online Softmax Tile (SRAM -> SRAM): P_bf16, m, l, alpha */
			{
				struct go_tpc_op op;
				memset(&op, 0, sizeof(op));
				int mm = ((cfg->mask_mode == 1 || cfg->mask_mode == 2) && cfg->mask_va) ? cfg->mask_mode : 0;
				uint32_t m_s1 = cfg->mask_stride1 ? cfg->mask_stride1 : cfg->kv_len;
				op.tensors[0] = go_mk_td(s_tile_va, GO_DT_FP32, B_kv, M_tot, 1, 1);
				op.tensors[1] = go_mk_td(p_tile_va, GO_DT_BF16, B_kv, M_tot, 1, 1);
				op.tensors[2] = go_mk_td(m_vec_va,  GO_DT_FP32, 1, M_tot, 1, 1);
				op.tensors[3] = go_mk_td(l_vec_va,  GO_DT_FP32, 1, M_tot, 1, 1);
				op.tensors[4] = go_mk_td(a_vec_va,  GO_DT_FP32, 1, M_tot, 1, 1);
				if (mm == 1)
					op.tensors[5] = go_mk_td(cfg->mask_va, GO_DT_FP32, m_s1, cfg->q_len, 1, 1);
				else if (mm == 2)
					op.tensors[5] = go_mk_td(cfg->mask_va, GO_DT_FP16, m_s1, cfg->q_len, 1, 1);
				else
					op.tensors[5] = op.tensors[0];
				op.n_tensors = 6;
				op.srf[0] = B_kv; op.srf[1] = B_q; op.srf[2] = q_off; op.srf[3] = kv_off;
				op.srf[4] = cfg->kv_len; op.srf[5] = cfg->start_pos;
				op.srf[6] = cfg->causal ? 1u : 0u;
				op.srf[7] = is_first;
				op.srf[8] = go_f32_bits_local(scale);
				op.srf[9] = (uint32_t)mm;
				op.grid[0] = M_tot; op.grid[1] = 1;
				sig = go_emit_tpc(g, k_soft, &op, &sig, 1);
			}

			/* 5. 4-DCORE MME GEMM #2 (SRAM -> SRAM): PV = P @ V [n_kv, gqa*B_q, D] */
			{
				struct go_gemm_cfg m2;
				memset(&m2, 0, sizeof(m2));
				m2.M = M_per_kv; m2.N = D; m2.K = B_kv; m2.batch = n_kv;
				m2.dt_in = GO_DT_BF16; m2.dt_out = GO_DT_FP32;
				m2.trans_a = false; m2.trans_b = false;
				m2.base_a = p_tile_va; m2.base_b = v_tile_va; m2.base_c = pv_tile_va;
				m2.split_k = 1;
				sig = go_emit_mme(g, &m2, &sig, 1);
			}

			/* 6. 24-TPC Online O_acc Rescale (+ final normalize -> HBM O on is_last) */
			{
				struct go_tpc_op op;
				memset(&op, 0, sizeof(op));
				op.tensors[0] = go_mk_td(pv_tile_va, GO_DT_FP32, D, M_tot, 1, 1);
				op.tensors[1] = go_mk_td(o_acc_va,   GO_DT_FP32, D, M_tot, 1, 1);
				op.tensors[2] = go_mk_td(a_vec_va,   GO_DT_FP32, M_tot, 1, 1, 1);
				op.tensors[3] = go_mk_td(l_vec_va,   GO_DT_FP32, M_tot, 1, 1, 1);
				op.tensors[4] = cfg->o_head_major
					? go_mk_td(cfg->o_va, GO_DT_FP32, D, cfg->q_len, n_q, 1)
					: go_mk_td(cfg->o_va, GO_DT_FP32, D, n_q, cfg->q_len, 1);
				op.n_tensors = 5;
				op.srf[0] = D; op.srf[1] = B_q; op.srf[2] = gqa; op.srf[3] = q_off;
				op.srf[4] = cfg->q_len; op.srf[5] = is_first; op.srf[6] = is_last;
				op.srf[7] = cfg->o_head_major ? 1u : 0u;
				op.grid[0] = M_tot; op.grid[1] = 1;
				sig = go_emit_tpc(g, k_acc, &op, &sig, 1);
			}
		}
	}

	if (use_sram) go_sram_reset(dev);
	return sig;
}

/* ============================================================================
 * Gaudi2 RoCE Scale-Out NIC Telemetry & Multi-Transport Collectives (TP=2/4/8)
 * ============================================================================ */

GO_API int go_get_roce_info(go_device_t *d, struct go_roce_info *out)
{
	if (!d || !out) return -1;
	memset(out, 0, sizeof(*out));

	char ib_dir[160];
	snprintf(ib_dir, sizeof(ib_dir), "/sys/class/accel/accel%d/device/infiniband", d->dev_idx);
	DIR *dir = opendir(ib_dir);
	std::string ib_name;
	if (dir) {
		struct dirent *ent;
		while ((ent = readdir(dir)) != nullptr) {
			if (ent->d_name[0] == '.') continue;
			ib_name = ent->d_name;
			break;
		}
		closedir(dir);
	}
	if (ib_name.empty()) {
		char fallback[32];
		snprintf(fallback, sizeof(fallback), "hbl_%d", d->dev_idx);
		struct stat st;
		if (stat((std::string("/sys/class/infiniband/") + fallback).c_str(), &st) == 0)
			ib_name = fallback;
	}
	if (ib_name.empty()) {
		set_last_error("no Gaudi2 RoCE/IB device found for accel%d", d->dev_idx);
		return -1;
	}

	snprintf(out->dev_name, sizeof(out->dev_name), "%s", ib_name.c_str());
	std::string base = "/sys/class/infiniband/" + ib_name;
	read_sysfs_str(base + "/fw_ver", out->fw_ver, sizeof(out->fw_ver));
	read_sysfs_str(base + "/node_guid", out->node_guid, sizeof(out->node_guid));

	char hbuf[64];
	if (read_sysfs_str(base + "/ports_mask", hbuf, sizeof(hbuf)))
		out->ports_mask = (uint32_t)strtoull(hbuf, nullptr, 16);
	if (read_sysfs_str(base + "/ext_ports_mask", hbuf, sizeof(hbuf)))
		out->ext_ports_mask = (uint32_t)strtoull(hbuf, nullptr, 16);

	for (uint32_t p = 1; p <= 24; p++) {
		char ppath[256];
		snprintf(ppath, sizeof(ppath), "%s/ports/%u/state", base.c_str(), p);
		char sbuf[64];
		if (!read_sysfs_str(ppath, sbuf, sizeof(sbuf))) continue;
		out->num_ports++;
		if (strstr(sbuf, "ACTIVE") != nullptr) {
			out->active_ports++;
			if (out->link_speed_gbps == 0) {
				snprintf(ppath, sizeof(ppath), "%s/ports/%u/rate", base.c_str(), p);
				if (read_sysfs_str(ppath, sbuf, sizeof(sbuf))) {
					unsigned long spd = strtoul(sbuf, nullptr, 10);
					if (spd > 0) out->link_speed_gbps = (uint32_t)spd;
				}
			}
		}
	}

	/* Probe standard open Linux libibverbs.so.1 (zero closed libhcl!) */
	void *ibv = dlopen("libibverbs.so.1", RTLD_LAZY);
	if (ibv) {
		typedef void **(*fn_get_list)(int *);
		typedef void (*fn_free_list)(void **);
		typedef const char *(*fn_get_name)(void *);
		auto get_list  = (fn_get_list)dlsym(ibv, "ibv_get_device_list");
		auto free_list = (fn_free_list)dlsym(ibv, "ibv_free_device_list");
		auto get_name  = (fn_get_name)dlsym(ibv, "ibv_get_device_name");
		if (dlsym(ibv, "ibv_reg_dmabuf_mr") != nullptr) {
			out->dmabuf_mr_supported = 1;
		}
		if (get_list && free_list && get_name) {
			int n_dev = 0;
			void **list = get_list(&n_dev);
			if (list) {
				for (int i = 0; i < n_dev; i++) {
					const char *nm = get_name(list[i]);
					if (nm && strcmp(nm, out->dev_name) == 0) {
						out->verbs_available = 1;
						break;
					}
				}
				free_list(list);
			}
		}
		dlclose(ibv);
	}
	return 0;
}

static inline float bf16_to_f32_host(uint16_t b)
{
	uint32_t u = (uint32_t)b << 16;
	float f;
	memcpy(&f, &u, sizeof(f));
	return f;
}

static inline uint16_t f32_to_bf16_host(float f)
{
	uint32_t u;
	memcpy(&u, &f, sizeof(u));
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

GO_API go_comm_t *go_comm_create_shm(const char *group_name, int rank, int world_size, size_t max_bytes)
{
	struct go_comm_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.group_name = group_name;
	cfg.rank = rank;
	cfg.world_size = world_size;
	cfg.max_bytes = max_bytes;
	cfg.transport = GO_COMM_SHM;
	return go_comm_create_ex(&cfg);
}

GO_API go_comm_t *go_comm_create_ex(const struct go_comm_cfg *cfg)
{
	if (!cfg || cfg->world_size < 1 || cfg->rank < 0 || cfg->rank >= cfg->world_size || cfg->max_bytes == 0) {
		set_last_error("invalid go_comm_create_ex arguments");
		return nullptr;
	}
	enum go_comm_transport tr = cfg->transport;
	if (tr == GO_COMM_AUTO) {
		bool is_local = (!cfg->master_addr || !cfg->master_addr[0] ||
				 strcmp(cfg->master_addr, "127.0.0.1") == 0 ||
				 strcmp(cfg->master_addr, "localhost") == 0);
		tr = (is_local && cfg->group_name && cfg->group_name[0]) ? GO_COMM_SHM : GO_COMM_ROCE;
	}

	go_comm_t *c = new go_comm_t();
	c->transport = tr;
	c->rank = cfg->rank;
	c->world_size = cfg->world_size;
	c->slot_bytes = (cfg->max_bytes + 4095ull) & ~size_t(4095);
	c->tmp_reduce.resize(c->slot_bytes / sizeof(float));
	c->tmp_buf.resize(c->slot_bytes);

	if (cfg->world_size == 1) {
		c->transport_label = (tr == GO_COMM_SHM) ? "shm" : (tr == GO_COMM_ROCE ? "roce-single" : "tcp-ring");
		return c;
	}

	if (tr == GO_COMM_SHM) {
		if (!cfg->group_name || !cfg->group_name[0]) {
			set_last_error("GO_COMM_SHM requires group_name");
			delete c;
			return nullptr;
		}
		c->transport_label = "shm";
		c->total_bytes = 4096ull + (size_t)cfg->world_size * c->slot_bytes;
		c->shm_name = (cfg->group_name[0] == '/') ? std::string(cfg->group_name)
							  : ("/" + std::string(cfg->group_name));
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
		if (cfg->rank == 0) {
			c->hdr->barrier_count.store(0u, std::memory_order_relaxed);
			c->hdr->barrier_gen.store(0u, std::memory_order_relaxed);
			c->hdr->world_size = (uint32_t)cfg->world_size;
			c->hdr->slot_bytes = c->slot_bytes;
		}
		return c;
	}

	/* GO_COMM_TCP or GO_COMM_ROCE:
	 * v0.3 Direct libibverbs RDMA_WRITE_WITH_IMM Ring (try_rdma=1 for ROCE)
	 * with bandwidth-optimal 2*(W-1)-step Direct-Neighbor TCP-Ring fallback. */
	char err_buf[256] = "";
	int try_rdma = (tr == GO_COMM_ROCE) ? 1 : 0;
	c->ring = go_ring_create(cfg->rank, cfg->world_size, c->slot_bytes,
				 cfg->master_addr, cfg->master_port,
				 cfg->roce_port, try_rdma, g_active_core_fd.load(),
				 err_buf, sizeof(err_buf));
	if (!c->ring) {
		set_last_error("%s", err_buf[0] ? err_buf : "go_ring_create failed");
		go_comm_destroy(c);
		return nullptr;
	}
	c->transport_label = go_ring_transport_name(c->ring);
	return c;
}

GO_API const char *go_comm_transport_name(const go_comm_t *c)
{
	if (!c) return "none";
	if (c->ring) return go_ring_transport_name(c->ring);
	return c->transport_label.c_str();
}

GO_API int go_comm_get_stats(const go_comm_t *c, struct go_comm_stats *out)
{
	if (!c || !out) return -1;
	memset(out, 0, sizeof(*out));
	const char *tr = go_comm_transport_name(c);
	snprintf(out->transport, sizeof(out->transport), "%s", tr ? tr : "none");
	if (c->ring) {
		const char *rdev = go_ring_rdma_dev_name(c->ring);
		if (rdev && rdev[0]) snprintf(out->rdma_dev, sizeof(out->rdma_dev), "%s", rdev);
		out->rdma_active = go_ring_rdma_is_active(c->ring);
		out->ring_steps = (c->world_size > 1) ? (uint32_t)(2 * (c->world_size - 1)) : 0u;
		out->ops_count = go_ring_ops_count(c->ring);
		out->bytes_transferred = go_ring_bytes_transferred(c->ring);
		out->dmabuf_active = go_ring_dmabuf_is_active(c->ring);
		out->dmabuf_fd = go_ring_dmabuf_fd(c->ring);
	} else {
		out->rdma_active = 0;
		out->ring_steps = 0;
		out->ops_count = c->shm_ops;
		out->bytes_transferred = c->shm_bytes;
		out->dmabuf_active = 0;
		out->dmabuf_fd = c->shm_dmabuf_fd;
	}
	return 0;
}

GO_API int go_roce_probe_verbs(go_device_t *dev, struct go_roce_verbs_info *out)
{
	if (!out) return -1;
	memset(out, 0, sizeof(*out));
	int dmabuf_fd = -1;
	uint64_t probe_va = 0;
	const size_t probe_bytes = 2u * 1024u * 1024u;
	if (dev) {
		probe_va = go_malloc(dev, probe_bytes, 4096);
		if (probe_va) {
			if (go_export_dmabuf_fd(dev, probe_va, probe_bytes, &dmabuf_fd) != 0)
				dmabuf_fd = -1;
		}
	}
	int core_fd = dev ? dev->dev.fd : g_active_core_fd.load();
	int rc = go_ring_probe_verbs(core_fd, dmabuf_fd, probe_va, dmabuf_fd >= 0 ? probe_bytes : 0u, out);
	if (dmabuf_fd >= 0) close(dmabuf_fd);
	if (dev && probe_va) go_free(dev, probe_va);
	return rc;
}

GO_API int go_comm_get_roce_info(const go_comm_t *c, struct go_roce_verbs_info *out)
{
	if (!c || !out) return -1;
	memset(out, 0, sizeof(*out));
	if (c->ring) {
		go_ring_get_roce_info(c->ring, out);
		return 0;
	}
	snprintf(out->transport, sizeof(out->transport), "%s", c->transport_label.c_str());
	return 0;
}

static int hbm_add_f32_inplace(go_device_t *dev, uint64_t dst_va, uint64_t rhs_va, size_t count)
{
	if (!dev || count == 0) return 0;
	uint64_t k_bin = go_load_kernel(dev, "go_binop_f32");
	if (!k_bin) return -1;
	go_graph_t *g = go_graph_create(dev, 0);
	if (!g) return -1;
	uint32_t ne0 = (count >= 1024u) ? 1024u : (uint32_t)count;
	while (ne0 > 1u && (count % ne0) != 0u) ne0 >>= 1;
	uint32_t rows = (uint32_t)(count / ne0);
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(dst_va, GO_DT_FP32, ne0, rows, 1, 1);
	op.tensors[1] = go_mk_td(rhs_va, GO_DT_FP32, ne0, rows, 1, 1);
	op.tensors[2] = go_mk_td(dst_va, GO_DT_FP32, ne0, rows, 1, 1);
	op.n_tensors = 3;
	op.srf[0] = ne0; op.srf[1] = rows; op.srf[2] = 1; op.srf[3] = 1;
	op.srf[4] = ne0; op.srf[5] = rows; op.srf[6] = 1; op.srf[7] = 1;
	op.srf[8] = 0u; /* ADD */
	op.grid[0] = rows; op.grid[1] = 1;
	go_sig_t sig = go_emit_tpc(g, k_bin, &op, NULL, 0);
	int rc = go_graph_run_once(dev, g, &sig, 1, 10, NULL);
	go_graph_destroy(g);
	return rc;
}

GO_API int go_comm_reg_dmabuf(go_comm_t *c, go_device_t *dev, uint64_t hbm_va, size_t bytes)
{
	if (!c || !dev || bytes == 0) {
		set_last_error("go_comm_reg_dmabuf: invalid arguments");
		return -1;
	}
	int fd = -1;
	if (go_export_dmabuf_fd(dev, hbm_va, bytes, &fd) != 0) return -1;
	if (c->ring) {
		int rc = go_ring_reg_dmabuf(c->ring, dev->dev.fd, fd, hbm_va, bytes);
		if (rc < 0) {
			close(fd);
			return -1;
		}
		return 0;
	}
	if (c->shm_dmabuf_fd >= 0) close(c->shm_dmabuf_fd);
	c->shm_dmabuf_fd = fd;
	return 0;
}

GO_API int go_comm_barrier(go_comm_t *c)
{
	if (!c) return -1;
	if (c->world_size <= 1) return 0;
	if (c->transport == GO_COMM_SHM) {
		comm_barrier(c);
		return 0;
	}
	return c->ring ? go_ring_barrier(c->ring) : -1;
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

	if (c->transport == GO_COMM_SHM) {
		uint8_t *my_slot = c->slots + (size_t)c->rank * c->slot_bytes;
		if (go_memcpy_d2h(dev, my_slot, src_va, bytes) != 0) return -1;
		comm_barrier(c);

		float *acc = c->tmp_reduce.data();
		memcpy(acc, c->slots, bytes);
		for (int r = 1; r < c->world_size; r++) {
			const float *rp = (const float *)(c->slots + (size_t)r * c->slot_bytes);
			for (size_t i = 0; i < count; i++) acc[i] += rp[i];
		}
		comm_barrier(c);
		c->shm_ops++;
		c->shm_bytes += bytes;
		return go_memcpy_h2d(dev, dst_va, acc, bytes);
	}

	if (!c->ring) return -1;
	/* v0.7 Zero-Copy GPUDirect HBM-to-HBM Ring AllReduce when dst_va + scratch fit inside registered DMA-BUF MR */
	if (go_ring_gpudirect_is_ready(c->ring)) {
		uint64_t db_base = go_ring_dmabuf_hbm_va(c->ring);
		size_t   db_len  = go_ring_dmabuf_bytes(c->ring);
		const int W = c->world_size;
		const int R = c->rank;
		size_t max_chunk_bytes = ((count + (size_t)W - 1u) / (size_t)W) * sizeof(float);
		if (dst_va >= db_base && dst_va + bytes + max_chunk_bytes <= db_base + db_len) {
			if (dst_va != src_va && go_memcpy_d2d(dev, dst_va, src_va, bytes) != 0) return -1;
			std::vector<size_t> off((size_t)W + 1, 0);
			for (int i = 0; i < W; i++) {
				size_t ch = count / (size_t)W + ((size_t)i < (count % (size_t)W) ? 1u : 0u);
				off[(size_t)i + 1] = off[(size_t)i] + ch;
			}
			size_t base_off = (size_t)(dst_va - db_base);
			size_t rx_scratch_off = base_off + bytes;
			uint64_t rx_scratch_va = db_base + rx_scratch_off;
			/* Phase 1: Zero-Copy Reduce-Scatter directly in HBM + 24-TPC on-chip FP32 add */
			for (int s = 0; s < W - 1; s++) {
				int send_c = (R - s + W) % W;
				int recv_c = (R - s - 1 + W) % W;
				size_t s_cnt = off[(size_t)send_c + 1] - off[(size_t)send_c];
				size_t r_cnt = off[(size_t)recv_c + 1] - off[(size_t)recv_c];
				if (go_ring_exchange_hbm(c->ring,
							 base_off + off[(size_t)send_c] * sizeof(float),
							 s_cnt * sizeof(float),
							 rx_scratch_off,
							 r_cnt * sizeof(float),
							 (uint32_t)s) != 0)
					return -1;
				if (hbm_add_f32_inplace(dev, dst_va + off[(size_t)recv_c] * sizeof(float),
							rx_scratch_va, r_cnt) != 0)
					return -1;
			}
			/* Phase 2: Zero-Copy AllGather directly into peer HBM destination offsets */
			for (int s = 0; s < W - 1; s++) {
				int send_c = (R - s + 1 + W) % W;
				int recv_c = (R - s + W) % W;
				size_t s_cnt = off[(size_t)send_c + 1] - off[(size_t)send_c];
				size_t r_cnt = off[(size_t)recv_c + 1] - off[(size_t)recv_c];
				if (go_ring_exchange_hbm(c->ring,
							 base_off + off[(size_t)send_c] * sizeof(float),
							 s_cnt * sizeof(float),
							 base_off + off[(size_t)send_c] * sizeof(float),
							 r_cnt * sizeof(float),
							 (uint32_t)(W + s)) != 0)
					return -1;
			}
			return 0;
		}
	}
	float *acc = c->tmp_reduce.data();
	if (go_memcpy_d2h(dev, acc, src_va, bytes) != 0) return -1;
	if (go_ring_allreduce_f32(c->ring, acc, count) != 0) {
		set_last_error("go_ring_allreduce_f32 failed");
		return -1;
	}
	return go_memcpy_h2d(dev, dst_va, acc, bytes);
}

GO_API int go_comm_allreduce_bf16(go_comm_t *c, go_device_t *dev,
				  uint64_t dst_va, uint64_t src_va, size_t count)
{
	if (!c || !dev) return -1;
	size_t bytes = count * sizeof(uint16_t);
	if (bytes == 0) return 0;
	if (bytes > c->slot_bytes || count > c->tmp_reduce.size()) {
		set_last_error("go_comm_allreduce_bf16: count=%zu exceeds max_bytes=%zu", count, c->slot_bytes);
		return -1;
	}
	if (c->world_size == 1) {
		if (dst_va != src_va) return go_memcpy_d2d(dev, dst_va, src_va, bytes);
		return 0;
	}

	if (c->transport == GO_COMM_SHM) {
		uint8_t *my_slot = c->slots + (size_t)c->rank * c->slot_bytes;
		if (go_memcpy_d2h(dev, my_slot, src_va, bytes) != 0) return -1;
		comm_barrier(c);

		float *acc = c->tmp_reduce.data();
		const uint16_t *r0 = (const uint16_t *)c->slots;
		for (size_t i = 0; i < count; i++) acc[i] = bf16_to_f32_host(r0[i]);
		for (int r = 1; r < c->world_size; r++) {
			const uint16_t *rp = (const uint16_t *)(c->slots + (size_t)r * c->slot_bytes);
			for (size_t i = 0; i < count; i++) acc[i] += bf16_to_f32_host(rp[i]);
		}
		uint16_t *out = (uint16_t *)c->tmp_buf.data();
		for (size_t i = 0; i < count; i++) out[i] = f32_to_bf16_host(acc[i]);
		comm_barrier(c);
		c->shm_ops++;
		c->shm_bytes += bytes;
		return go_memcpy_h2d(dev, dst_va, out, bytes);
	}

	if (!c->ring) return -1;
	uint16_t *local_bf16 = (uint16_t *)c->tmp_buf.data();
	if (go_memcpy_d2h(dev, local_bf16, src_va, bytes) != 0) return -1;
	if (go_ring_allreduce_bf16(c->ring, local_bf16, count) != 0) {
		set_last_error("go_ring_allreduce_bf16 failed");
		return -1;
	}
	return go_memcpy_h2d(dev, dst_va, local_bf16, bytes);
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

	if (c->transport == GO_COMM_SHM) {
		uint8_t *my_slot = c->slots + (size_t)c->rank * c->slot_bytes;
		if (go_memcpy_d2h(dev, my_slot, src_va, bytes_per_rank) != 0) return -1;
		comm_barrier(c);

		for (int r = 0; r < c->world_size; r++) {
			const uint8_t *rp = c->slots + (size_t)r * c->slot_bytes;
			if (go_memcpy_h2d(dev, dst_va + (uint64_t)r * bytes_per_rank, rp, bytes_per_rank) != 0)
				return -1;
		}
		comm_barrier(c);
		c->shm_ops++;
		c->shm_bytes += bytes_per_rank * (size_t)c->world_size;
		return 0;
	}

	if (!c->ring) return -1;
	/* v0.7 Zero-Copy GPUDirect HBM-to-HBM Ring AllGather when dst_va lies inside registered DMA-BUF MR */
	if (go_ring_gpudirect_is_ready(c->ring)) {
		uint64_t db_base = go_ring_dmabuf_hbm_va(c->ring);
		size_t   db_len  = go_ring_dmabuf_bytes(c->ring);
		size_t   total_ag = (size_t)c->world_size * bytes_per_rank;
		if (dst_va >= db_base && dst_va + total_ag <= db_base + db_len) {
			uint64_t my_dst = dst_va + (uint64_t)c->rank * bytes_per_rank;
			if (my_dst != src_va && go_memcpy_d2d(dev, my_dst, src_va, bytes_per_rank) != 0) return -1;
			size_t base_off = (size_t)(dst_va - db_base);
			const int W = c->world_size;
			const int R = c->rank;
			for (int s = 0; s < W - 1; s++) {
				int send_c = (R - s + W) % W;
				if (go_ring_exchange_hbm(c->ring,
							 base_off + (size_t)send_c * bytes_per_rank, bytes_per_rank,
							 base_off + (size_t)send_c * bytes_per_rank, bytes_per_rank,
							 (uint32_t)(0xA600u + s)) != 0)
					return -1;
			}
			return 0;
		}
	}
	std::vector<uint8_t> all((size_t)c->world_size * bytes_per_rank);
	uint8_t *src_host = c->tmp_buf.data();
	if (go_memcpy_d2h(dev, src_host, src_va, bytes_per_rank) != 0) return -1;
	if (go_ring_allgather(c->ring, all.data(), src_host, bytes_per_rank) != 0) {
		set_last_error("go_ring_allgather failed");
		return -1;
	}
	return go_memcpy_h2d(dev, dst_va, all.data(), all.size());
}

GO_API int go_comm_alltoall(go_comm_t *c, go_device_t *dev,
			    uint64_t dst_va, uint64_t src_va, size_t bytes_per_peer)
{
	if (!c || !dev) return -1;
	if (bytes_per_peer == 0) return 0;
	const size_t total = (size_t)c->world_size * bytes_per_peer;
	if (total > c->slot_bytes) {
		set_last_error("go_comm_alltoall: total=%zu > max_bytes=%zu", total, c->slot_bytes);
		return -1;
	}
	if (c->world_size == 1) {
		if (dst_va != src_va) return go_memcpy_d2d(dev, dst_va, src_va, bytes_per_peer);
		return 0;
	}

	if (c->transport == GO_COMM_SHM) {
		uint8_t *my_slot = c->slots + (size_t)c->rank * c->slot_bytes;
		if (go_memcpy_d2h(dev, my_slot, src_va, total) != 0) return -1;
		comm_barrier(c);

		uint8_t *dst_host = c->tmp_buf.data();
		for (int src_r = 0; src_r < c->world_size; src_r++) {
			const uint8_t *peer_slot = c->slots + (size_t)src_r * c->slot_bytes;
			memcpy(dst_host + (size_t)src_r * bytes_per_peer,
			       peer_slot + (size_t)c->rank * bytes_per_peer,
			       bytes_per_peer);
		}
		comm_barrier(c);
		c->shm_ops++;
		c->shm_bytes += total;
		return go_memcpy_h2d(dev, dst_va, dst_host, total);
	}

	if (!c->ring) return -1;
	std::vector<uint8_t> src_host(total);
	std::vector<uint8_t> dst_host(total);
	if (go_memcpy_d2h(dev, src_host.data(), src_va, total) != 0) return -1;
	if (go_ring_alltoall(c->ring, dst_host.data(), src_host.data(), bytes_per_peer) != 0) {
		set_last_error("go_ring_alltoall failed");
		return -1;
	}
	return go_memcpy_h2d(dev, dst_va, dst_host.data(), total);
}

GO_API int go_comm_broadcast(go_comm_t *c, go_device_t *dev,
			     uint64_t va, size_t bytes, int root)
{
	if (!c || !dev || root < 0 || root >= c->world_size) return -1;
	if (bytes == 0 || c->world_size == 1) return 0;
	if (bytes > c->slot_bytes) {
		set_last_error("go_comm_broadcast: bytes=%zu > max_bytes=%zu", bytes, c->slot_bytes);
		return -1;
	}
	if (c->transport == GO_COMM_SHM) {
		if (c->rank == root) {
			if (go_memcpy_d2h(dev, c->slots, va, bytes) != 0) return -1;
		}
		comm_barrier(c);
		if (c->rank != root) {
			if (go_memcpy_h2d(dev, va, c->slots, bytes) != 0) return -1;
		}
		comm_barrier(c);
		c->shm_ops++;
		c->shm_bytes += bytes;
		return 0;
	}

	if (!c->ring) return -1;
	uint8_t *buf = c->tmp_buf.data();
	if (c->rank == root) {
		if (go_memcpy_d2h(dev, buf, va, bytes) != 0) return -1;
	}
	if (go_ring_broadcast(c->ring, buf, bytes, root) != 0) {
		set_last_error("go_ring_broadcast failed");
		return -1;
	}
	if (c->rank != root) {
		if (go_memcpy_h2d(dev, va, buf, bytes) != 0) return -1;
	}
	return 0;
}

GO_API void go_comm_destroy(go_comm_t *c)
{
	if (!c) return;
	if (c->ring) {
		go_ring_destroy(c->ring);
		c->ring = nullptr;
	}
	if (c->shm_dmabuf_fd >= 0) {
		close(c->shm_dmabuf_fd);
		c->shm_dmabuf_fd = -1;
	}
	if (c->map_ptr && c->map_ptr != MAP_FAILED) munmap(c->map_ptr, c->total_bytes);
	if (c->fd >= 0) close(c->fd);
	if (c->rank == 0 && c->world_size > 1 && !c->shm_name.empty())
		shm_unlink(c->shm_name.c_str());
	delete c;
}

/* ============================================================================
 * SRAM-Tiled FlashAttention-2 Backward Pass (4-DCORE MME + 48 MiB SRAM, v0.5)
 * ============================================================================ */

GO_API go_sig_t go_emit_flash_attn_backward_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_fa2_backward_cfg *cfg,
	const go_sig_t *deps,
	int n_deps,
	double *flush_us_accum)
{
	go_sig_t zero_sig = { 0, 0 };
	if (!dev || !g || !cfg || cfg->q_len == 0 || cfg->kv_len == 0 ||
	    cfg->n_q_heads == 0 || cfg->n_kv_heads == 0 || cfg->head_dim == 0 ||
	    (cfg->n_q_heads % cfg->n_kv_heads) != 0) {
		set_last_error("invalid go_fa2_backward_cfg arguments");
		return zero_sig;
	}

	uint64_t k_pack = go_load_kernel(dev, "go_fa2_pack_qkv");
	uint64_t k_bwd  = go_load_kernel(dev, "go_fa2_bwd_tile");
	uint64_t k_cpy  = go_load_kernel(dev, "go_cpy_4d");
	uint64_t k_bin  = go_load_kernel(dev, "go_binop_f32");
	uint64_t k_un   = go_load_kernel(dev, "go_unary_f32");
	if (!k_pack || !k_bwd || !k_cpy || !k_bin || !k_un) return zero_sig;

	const uint32_t n_q   = cfg->n_q_heads;
	const uint32_t n_kv  = cfg->n_kv_heads;
	const uint32_t gqa   = n_q / n_kv;
	const uint32_t D     = cfg->head_dim;
	const float    scale = (cfg->scale != 0.0f) ? cfg->scale : (1.0f / sqrtf((float)D));

	const size_t sram_cap = (size_t)(dev->sram_end - dev->sram_base);
	auto sram_needed = [&](uint32_t bq, uint32_t bkv) -> size_t {
		size_t qdo_b = (size_t)n_q  * bq  * D   * 4u + 4096u; /* Q + dO BF16 */
		size_t kv_b  = (size_t)n_kv * bkv * D   * 4u + 4096u; /* K + V BF16 */
		size_t sd_b  = (size_t)n_q  * bq  * bkv * 8u + 4096u; /* S + dP FP32 */
		size_t pd_b  = (size_t)n_q  * bq  * bkv * 4u + 4096u; /* P + dS BF16 */
		size_t dq_b  = (size_t)n_q  * bq  * D   * 8u + 4096u; /* dQ_acc + tmp_dQ FP32 */
		size_t dkv_b = (size_t)n_kv * bkv * D   * 8u + 4096u; /* tmp_dKV + cur_dKV FP32 */
		size_t vec_b = (size_t)n_q  * bq  * 12u + (size_t)n_q * cfg->q_len * 4u + 4096u;
		return qdo_b + kv_b + sd_b + pd_b + dq_b + dkv_b + vec_b;
	};

	uint32_t B_q  = cfg->tile_q;
	uint32_t B_kv = cfg->tile_kv;
	if (B_q == 0 || B_kv == 0) {
		static const uint32_t cands[][2] = {
			{ 128, 128 }, { 64, 128 }, { 32, 128 }
		};
		B_q = 32; B_kv = 128;
		for (auto &c : cands) {
			if (sram_needed(c[0], c[1]) <= sram_cap) {
				B_q = c[0]; B_kv = c[1];
				break;
			}
		}
		if (cfg->q_len <= 64 && B_q > 64) B_q = 64;
	}
	if (B_kv < 128) B_kv = 128;
	B_kv = (B_kv + 127u) & ~127u;

	const uint32_t M_per_kv = gqa * B_q;
	const uint32_t M_tot    = n_q * B_q;

	bool use_sram = (sram_needed(B_q, B_kv) <= sram_cap);
	auto tile_alloc = [&](size_t sz) -> uint64_t {
		return use_sram ? go_sram_alloc(dev, sz, 256) : go_scratch_alloc(dev, sz, 256);
	};
	if (use_sram) go_sram_reset(dev);

	uint64_t q_tile_va   = tile_alloc((size_t)M_tot * D * 2u);
	uint64_t do_tile_va  = tile_alloc((size_t)M_tot * D * 2u);
	uint64_t k_tile_va   = tile_alloc((size_t)n_kv * B_kv * D * 2u);
	uint64_t v_tile_va   = tile_alloc((size_t)n_kv * B_kv * D * 2u);
	uint64_t s_tile_va   = tile_alloc((size_t)M_tot * B_kv * 4u);
	uint64_t dp_tile_va  = tile_alloc((size_t)M_tot * B_kv * 4u);
	uint64_t p_tile_va   = tile_alloc((size_t)M_tot * B_kv * 2u);
	uint64_t ds_tile_va  = tile_alloc((size_t)M_tot * B_kv * 2u);
	uint64_t dq_acc_va   = tile_alloc((size_t)M_tot * D * 4u);
	uint64_t dq_tmp_va   = tile_alloc((size_t)M_tot * D * 4u);
	uint64_t dkv_tmp_va  = tile_alloc((size_t)n_kv * B_kv * D * 4u);
	uint64_t dkv_cur_va  = tile_alloc((size_t)n_kv * B_kv * D * 4u);
	uint64_t m_vec_va    = tile_alloc((size_t)M_tot * 4u);
	uint64_t l_vec_va    = tile_alloc((size_t)M_tot * 4u);
	uint64_t lse_vec_va  = tile_alloc((size_t)M_tot * 4u);
	uint64_t D_vec_va    = tile_alloc((size_t)n_q * cfg->q_len * 4u);

	if (!q_tile_va || !do_tile_va || !k_tile_va || !v_tile_va || !s_tile_va || !dp_tile_va ||
	    !p_tile_va || !ds_tile_va || !dq_acc_va || !dq_tmp_va || !dkv_tmp_va || !dkv_cur_va ||
	    !m_vec_va || !l_vec_va || !lse_vec_va || !D_vec_va) {
		set_last_error("FA2 backward tile buffer allocation failed");
		return zero_sig;
	}

	go_sig_t sig = zero_sig;
	if (deps && n_deps > 0 && deps[0].target) sig = deps[0];

	/* 0a. Zero-initialize dK and dV buffers in HBM via SCALE(0, 0) */
	auto emit_zero_f32 = [&](uint64_t va, uint32_t ne0, uint32_t rows) {
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(va, GO_DT_FP32, ne0, rows, 1, 1);
		op.tensors[1] = op.tensors[0];
		op.n_tensors = 2;
		op.srf[0] = ne0; op.srf[1] = 0u; /* SCALE */
		op.srf[2] = 0u;  op.srf[3] = 0u;
		op.grid[0] = rows; op.grid[1] = 1;
		sig = go_emit_tpc(g, k_un, &op, sig.target ? &sig : NULL, sig.target ? 1 : 0);
	};
	emit_zero_f32(cfg->dk_va, D, n_kv * cfg->kv_len);
	emit_zero_f32(cfg->dv_va, D, n_kv * cfg->kv_len);

	/* 0b. Precompute D_vec[h, q] = sum_d(O[h, q, d] * dO[h, q, d]) */
	{
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(cfg->o_va,  GO_DT_FP32, D, cfg->q_len, n_q, 1);
		op.tensors[1] = go_mk_td(cfg->do_va, GO_DT_FP32, D, cfg->q_len, n_q, 1);
		op.tensors[2] = go_mk_td(D_vec_va,   GO_DT_FP32, 1, cfg->q_len, n_q, 1);
		op.tensors[3] = op.tensors[2];
		op.tensors[4] = op.tensors[2];
		op.tensors[5] = op.tensors[2];
		op.n_tensors = 6;
		op.srf[0] = D; op.srf[1] = cfg->q_len; op.srf[2] = n_q;
		op.srf[8] = 0u; /* mode 0 = D_i */
		op.grid[0] = n_q * cfg->q_len; op.grid[1] = 1;
		sig = go_emit_tpc(g, k_bwd, &op, sig.target ? &sig : NULL, sig.target ? 1 : 0);
	}

	auto emit_pack_kv = [&](uint32_t kv_off) {
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(cfg->k_va, GO_DT_BF16, D, cfg->kv_len, n_kv, 1);
		op.tensors[1] = go_mk_td(cfg->v_va, GO_DT_BF16, D, cfg->kv_len, n_kv, 1);
		op.tensors[2] = op.tensors[0];
		op.tensors[3] = go_mk_td(k_tile_va, GO_DT_BF16, D, B_kv, n_kv, 1);
		op.tensors[4] = go_mk_td(v_tile_va, GO_DT_BF16, D, B_kv, n_kv, 1);
		op.n_tensors = 5;
		op.srf[0] = D; op.srf[1] = B_kv; op.srf[2] = kv_off; op.srf[3] = cfg->kv_len;
		op.srf[4] = 0u; op.srf[5] = 1u; /* mode 1 = pack KV */
		op.grid[0] = n_kv * B_kv; op.grid[1] = 1;
		sig = go_emit_tpc(g, k_pack, &op, sig.target ? &sig : NULL, sig.target ? 1 : 0);
	};

	auto emit_add_contig = [&](uint64_t a_va, uint64_t b_va, uint64_t c_va, uint32_t ne0, uint32_t rows) {
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(a_va, GO_DT_FP32, ne0, rows, 1, 1);
		op.tensors[1] = go_mk_td(b_va, GO_DT_FP32, ne0, rows, 1, 1);
		op.tensors[2] = go_mk_td(c_va, GO_DT_FP32, ne0, rows, 1, 1);
		op.n_tensors = 3;
		op.srf[0] = ne0; op.srf[1] = rows; op.srf[2] = 1; op.srf[3] = 1;
		op.srf[4] = ne0; op.srf[5] = rows; op.srf[6] = 1; op.srf[7] = 1;
		op.srf[8] = 0u; /* ADD */
		op.grid[0] = rows; op.grid[1] = 1;
		sig = go_emit_tpc(g, k_bin, &op, &sig, 1);
	};

	auto emit_slice_cpy = [&](uint64_t src_va, uint32_t src_d1_stride_rows,
				  uint64_t dst_va, uint32_t dst_d1_stride_rows,
				  uint32_t n_rows, uint32_t n_heads) {
		struct go_tpc_op op;
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(src_va, GO_DT_FP32, D, n_rows, n_heads, 1);
		op.tensors[0].strides[0] = 1;
		op.tensors[0].strides[1] = D;
		op.tensors[0].strides[2] = (uint64_t)src_d1_stride_rows * D;
		op.tensors[0].strides[3] = (uint64_t)n_heads * src_d1_stride_rows * D;
		op.tensors[1] = go_mk_td(dst_va, GO_DT_FP32, D, n_rows, n_heads, 1);
		op.tensors[1].strides[0] = 1;
		op.tensors[1].strides[1] = D;
		op.tensors[1].strides[2] = (uint64_t)dst_d1_stride_rows * D;
		op.tensors[1].strides[3] = (uint64_t)n_heads * dst_d1_stride_rows * D;
		op.n_tensors = 2;
		op.srf[0] = D; op.srf[1] = n_rows; op.srf[2] = n_heads; op.srf[3] = 1;
		op.srf[4] = 0u; op.srf[5] = 0u; op.srf[6] = 1u;
		op.grid[0] = n_rows * n_heads; op.grid[1] = 1;
		sig = go_emit_tpc(g, k_cpy, &op, &sig, 1);
	};

	const uint32_t n_q_tiles = (cfg->q_len + B_q - 1u) / B_q;
	for (uint32_t qt = 0; qt < n_q_tiles; ++qt) {
		const uint32_t q_off   = qt * B_q;
		const uint32_t q_valid = std::min(B_q, cfg->q_len - q_off);
		uint32_t kv_end = cfg->kv_len;
		if (cfg->causal) {
			uint32_t c_end = q_off + B_q;
			if (c_end < kv_end) kv_end = c_end;
		}
		if (kv_end == 0) continue;
		const uint32_t n_kv_tiles = (kv_end + B_kv - 1u) / B_kv;

		if (use_sram && sig.target && go_graph_needs_flush(g, 900u, 768u)) {
			if (go_graph_maybe_flush(dev, g, &sig, 900u, 768u, 1, 60u, flush_us_accum) != 0)
				return zero_sig;
		}

		/* 1. Pack Q_tile and dO_tile (FP32 head-major -> BF16 SRAM [D, gqa*B_q, n_kv]) */
		auto emit_pack_q_or_do = [&](uint64_t src_va, uint64_t dst_va) {
			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = go_mk_td(src_va, GO_DT_FP32, D, cfg->q_len, n_q, 1);
			op.tensors[1] = go_mk_td(dst_va, GO_DT_BF16, D, M_per_kv, n_kv, 1);
			op.tensors[2] = op.tensors[1];
			op.tensors[3] = op.tensors[1];
			op.tensors[4] = op.tensors[1];
			op.n_tensors = 5;
			op.srf[0] = D; op.srf[1] = B_q; op.srf[2] = gqa; op.srf[3] = q_off;
			op.srf[4] = cfg->q_len; op.srf[5] = 0u; op.srf[6] = 1u; /* head-major */
			op.grid[0] = M_tot; op.grid[1] = 1;
			sig = go_emit_tpc(g, k_pack, &op, sig.target ? &sig : NULL, sig.target ? 1 : 0);
		};
		emit_pack_q_or_do(cfg->q_va,  q_tile_va);
		emit_pack_q_or_do(cfg->do_va, do_tile_va);

		/* 2. Pass A: Compute exact global LSE[r] across all KV tiles */
		for (uint32_t kt = 0; kt < n_kv_tiles; ++kt) {
			const uint32_t kv_off = kt * B_kv;
			emit_pack_kv(kv_off);

			struct go_gemm_cfg m_s;
			memset(&m_s, 0, sizeof(m_s));
			m_s.M = M_per_kv; m_s.N = B_kv; m_s.K = D; m_s.batch = n_kv;
			m_s.dt_in = GO_DT_BF16; m_s.dt_out = GO_DT_FP32;
			m_s.trans_a = false; m_s.trans_b = true;
			m_s.base_a = q_tile_va; m_s.base_b = k_tile_va; m_s.base_c = s_tile_va;
			m_s.split_k = 1;
			sig = go_emit_mme(g, &m_s, &sig, 1);

			struct go_tpc_op op;
			memset(&op, 0, sizeof(op));
			op.tensors[0] = go_mk_td(s_tile_va,  GO_DT_FP32, B_kv, M_tot, 1, 1);
			op.tensors[1] = go_mk_td(m_vec_va,   GO_DT_FP32, 1,    M_tot, 1, 1);
			op.tensors[2] = go_mk_td(l_vec_va,   GO_DT_FP32, 1,    M_tot, 1, 1);
			op.tensors[3] = go_mk_td(lse_vec_va, GO_DT_FP32, 1,    M_tot, 1, 1);
			op.tensors[4] = op.tensors[3];
			op.tensors[5] = op.tensors[3];
			op.n_tensors = 6;
			op.srf[0] = B_kv; op.srf[1] = B_q; op.srf[2] = q_off; op.srf[3] = kv_off;
			op.srf[4] = cfg->kv_len; op.srf[5] = cfg->causal ? 1u : 0u;
			op.srf[6] = (kt == 0u) ? 1u : 0u;
			op.srf[7] = go_f32_bits_local(scale);
			op.srf[8] = 1u; /* mode 1 = LSE pass */
			op.srf[9] = (kt + 1u == n_kv_tiles) ? 1u : 0u;
			op.grid[0] = M_tot; op.grid[1] = 1;
			sig = go_emit_tpc(g, k_bwd, &op, &sig, 1);
		}

		/* 3. Pass B: Compute P_tile, dS_tile -> accumulate dQ, dK, dV using 4-DCORE MME! */
		for (uint32_t kt = 0; kt < n_kv_tiles; ++kt) {
			const uint32_t kv_off  = kt * B_kv;
			const uint32_t k_valid = std::min(B_kv, cfg->kv_len - kv_off);

			if (use_sram && sig.target && go_graph_needs_flush(g, 1000u, 820u)) {
				if (go_graph_maybe_flush(dev, g, &sig, 1000u, 820u, 1, 60u, flush_us_accum) != 0)
					return zero_sig;
			}

			/* If multiple KV tiles, repack K/V and recompute S_tile; single KV tile reuses SRAM directly! */
			if (n_kv_tiles > 1u) {
				emit_pack_kv(kv_off);
				struct go_gemm_cfg m_s;
				memset(&m_s, 0, sizeof(m_s));
				m_s.M = M_per_kv; m_s.N = B_kv; m_s.K = D; m_s.batch = n_kv;
				m_s.dt_in = GO_DT_BF16; m_s.dt_out = GO_DT_FP32;
				m_s.trans_a = false; m_s.trans_b = true;
				m_s.base_a = q_tile_va; m_s.base_b = k_tile_va; m_s.base_c = s_tile_va;
				m_s.split_k = 1;
				sig = go_emit_mme(g, &m_s, &sig, 1);
			}

			/* 3a. MME: dP_tile = dO_tile @ V_tile^T [n_kv, gqa*B_q, B_kv] */
			{
				struct go_gemm_cfg m_dp;
				memset(&m_dp, 0, sizeof(m_dp));
				m_dp.M = M_per_kv; m_dp.N = B_kv; m_dp.K = D; m_dp.batch = n_kv;
				m_dp.dt_in = GO_DT_BF16; m_dp.dt_out = GO_DT_FP32;
				m_dp.trans_a = false; m_dp.trans_b = true;
				m_dp.base_a = do_tile_va; m_dp.base_b = v_tile_va; m_dp.base_c = dp_tile_va;
				m_dp.split_k = 1;
				sig = go_emit_mme(g, &m_dp, &sig, 1);
			}

			/* 3b. TPC go_fa2_bwd_tile(mode=2): S_tile + dP_tile -> P_tile(BF16) + dS_tile(BF16) */
			{
				struct go_tpc_op op;
				memset(&op, 0, sizeof(op));
				op.tensors[0] = go_mk_td(s_tile_va,  GO_DT_FP32, B_kv, M_tot,      1,   1);
				op.tensors[1] = go_mk_td(dp_tile_va, GO_DT_FP32, B_kv, M_tot,      1,   1);
				op.tensors[2] = go_mk_td(D_vec_va,   GO_DT_FP32, 1,    cfg->q_len, n_q, 1);
				op.tensors[3] = go_mk_td(lse_vec_va, GO_DT_FP32, 1,    M_tot,      1,   1);
				op.tensors[4] = go_mk_td(p_tile_va,  GO_DT_BF16, B_kv, M_tot,      1,   1);
				op.tensors[5] = go_mk_td(ds_tile_va, GO_DT_BF16, B_kv, M_tot,      1,   1);
				op.n_tensors = 6;
				op.srf[0] = B_kv; op.srf[1] = B_q; op.srf[2] = q_off; op.srf[3] = kv_off;
				op.srf[4] = cfg->kv_len; op.srf[5] = cfg->causal ? 1u : 0u;
				op.srf[6] = cfg->q_len;
				op.srf[7] = go_f32_bits_local(scale);
				op.srf[8] = 2u; /* mode 2 = P + dS */
				op.srf[9] = gqa;
				op.grid[0] = M_tot; op.grid[1] = 1;
				sig = go_emit_tpc(g, k_bwd, &op, &sig, 1);
			}

			/* 3c. MME: dQ_tile += dS_tile @ K_tile [n_kv, gqa*B_q, D] */
			{
				struct go_gemm_cfg m_dq;
				memset(&m_dq, 0, sizeof(m_dq));
				m_dq.M = M_per_kv; m_dq.N = D; m_dq.K = B_kv; m_dq.batch = n_kv;
				m_dq.dt_in = GO_DT_BF16; m_dq.dt_out = GO_DT_FP32;
				m_dq.trans_a = false; m_dq.trans_b = false;
				m_dq.base_a = ds_tile_va; m_dq.base_b = k_tile_va;
				m_dq.base_c = (kt == 0u) ? dq_acc_va : dq_tmp_va;
				m_dq.split_k = 1;
				sig = go_emit_mme(g, &m_dq, &sig, 1);
				if (kt > 0u) emit_add_contig(dq_acc_va, dq_tmp_va, dq_acc_va, D, M_tot);
			}

			/* 3d. MME: dV_tile += P_tile^T @ dO_tile [n_kv, B_kv, D] (automatic GQA head reduction!) */
			{
				struct go_gemm_cfg m_dv;
				memset(&m_dv, 0, sizeof(m_dv));
				m_dv.M = B_kv; m_dv.N = D; m_dv.K = M_per_kv; m_dv.batch = n_kv;
				m_dv.dt_in = GO_DT_BF16; m_dv.dt_out = GO_DT_FP32;
				m_dv.trans_a = true; m_dv.trans_b = false;
				m_dv.base_a = p_tile_va; m_dv.base_b = do_tile_va; m_dv.base_c = dkv_tmp_va;
				m_dv.split_k = 1;
				sig = go_emit_mme(g, &m_dv, &sig, 1);

				uint64_t dv_slice_va = cfg->dv_va + (uint64_t)kv_off * D * 4ull;
				if (qt == 0u) {
					emit_slice_cpy(dkv_tmp_va, B_kv, dv_slice_va, cfg->kv_len, k_valid, n_kv);
				} else {
					emit_slice_cpy(dv_slice_va, cfg->kv_len, dkv_cur_va, k_valid, k_valid, n_kv);
					emit_slice_cpy(dkv_tmp_va,  B_kv,        dkv_tmp_va, k_valid, k_valid, n_kv);
					emit_add_contig(dkv_cur_va, dkv_tmp_va, dkv_cur_va, D, k_valid * n_kv);
					emit_slice_cpy(dkv_cur_va,  k_valid,     dv_slice_va, cfg->kv_len, k_valid, n_kv);
				}
			}

			/* 3e. MME: dK_tile += dS_tile^T @ Q_tile [n_kv, B_kv, D] (automatic GQA head reduction!) */
			{
				struct go_gemm_cfg m_dk;
				memset(&m_dk, 0, sizeof(m_dk));
				m_dk.M = B_kv; m_dk.N = D; m_dk.K = M_per_kv; m_dk.batch = n_kv;
				m_dk.dt_in = GO_DT_BF16; m_dk.dt_out = GO_DT_FP32;
				m_dk.trans_a = true; m_dk.trans_b = false;
				m_dk.base_a = ds_tile_va; m_dk.base_b = q_tile_va; m_dk.base_c = dkv_tmp_va;
				m_dk.split_k = 1;
				sig = go_emit_mme(g, &m_dk, &sig, 1);

				uint64_t dk_slice_va = cfg->dk_va + (uint64_t)kv_off * D * 4ull;
				if (qt == 0u) {
					emit_slice_cpy(dkv_tmp_va, B_kv, dk_slice_va, cfg->kv_len, k_valid, n_kv);
				} else {
					emit_slice_cpy(dk_slice_va, cfg->kv_len, dkv_cur_va, k_valid, k_valid, n_kv);
					emit_slice_cpy(dkv_tmp_va,  B_kv,        dkv_tmp_va, k_valid, k_valid, n_kv);
					emit_add_contig(dkv_cur_va, dkv_tmp_va, dkv_cur_va, D, k_valid * n_kv);
					emit_slice_cpy(dkv_cur_va,  k_valid,     dk_slice_va, cfg->kv_len, k_valid, n_kv);
				}
			}
		}

		/* 4. Unpack dQ_acc [D, B_q, n_q] -> cfg->dq_va [D, q_len, n_q] at q_off */
		uint64_t dq_slice_va = cfg->dq_va + (uint64_t)q_off * D * 4ull;
		emit_slice_cpy(dq_acc_va, B_q, dq_slice_va, cfg->q_len, q_valid, n_q);
	}
	return sig;
}

/* ============================================================================
 * Grouped MME FP8 Block-Scaled Prefill MoE (128x128 weight_scale_inv, v0.5)
 * ============================================================================ */

GO_API go_sig_t go_emit_moe_prefill_fp8_blk_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_moe_prefill_fp8_blk_cfg *cfg,
	const go_sig_t *deps,
	int n_deps)
{
	go_sig_t zero_sig = { 0, 0 };
	if (!dev || !g || !cfg || cfg->M == 0 || cfg->N == 0 || cfg->K == 0) {
		set_last_error("invalid go_moe_prefill_fp8_blk_cfg arguments");
		return zero_sig;
	}
	uint64_t k_dq = go_load_kernel(dev, "go_dequant_fp8_blk_bf16");
	if (!k_dq) return zero_sig;

	const uint32_t E  = cfg->n_experts ? cfg->n_experts : 1u;
	const uint32_t kb = (cfg->K + 127u) >> 7;
	const uint32_t nb = (cfg->N + 127u) >> 7;
	const size_t w_bf16_bytes = (size_t)cfg->N * (size_t)cfg->K * 2u;
	const size_t sram_cap = (size_t)(dev->sram_end - dev->sram_base);
	uint64_t w_bf16_va = 0;
	if (w_bf16_bytes + 4096u <= sram_cap) {
		go_sram_reset(dev);
		w_bf16_va = go_sram_alloc(dev, w_bf16_bytes, 256);
	}
	if (!w_bf16_va) w_bf16_va = go_scratch_alloc(dev, w_bf16_bytes, 256);
	if (!w_bf16_va) {
		set_last_error("go_emit_moe_prefill_fp8_blk_mme temp weight alloc failed");
		return zero_sig;
	}

	struct go_tpc_op dq;
	memset(&dq, 0, sizeof(dq));
	dq.tensors[0] = go_mk_td(cfg->w_fp8_va, GO_DT_UINT8, cfg->K, cfg->N, E, 1);
	dq.tensors[1] = go_mk_td(cfg->w_sc_va,  GO_DT_FP32,  kb,     nb,     E, 1);
	dq.tensors[2] = go_mk_td(w_bf16_va,     GO_DT_BF16,  cfg->K, cfg->N, 1, 1);
	dq.n_tensors = 3;
	dq.srf[0] = cfg->K;
	dq.srf[1] = cfg->N;
	dq.srf[2] = cfg->expert_idx;
	dq.grid[0] = cfg->N;
	dq.grid[1] = 1;
	go_sig_t s = go_emit_tpc(g, k_dq, &dq, deps, n_deps);
	if (!s.target) return zero_sig;

	struct go_gemm_cfg mc;
	memset(&mc, 0, sizeof(mc));
	mc.M = cfg->M; mc.N = cfg->N; mc.K = cfg->K; mc.batch = 1;
	mc.dt_in = GO_DT_BF16;
	mc.dt_out = (cfg->dt_out == GO_DT_BF16) ? GO_DT_BF16 : GO_DT_FP32;
	mc.trans_a = false;
	mc.trans_b = true;
	mc.base_a = cfg->x_bf16_va;
	mc.base_b = w_bf16_va;
	mc.base_c = cfg->out_va;
	mc.split_k = 1;
	return go_emit_mme(g, &mc, &s, 1);
}

/* ============================================================================
 * Native Hardware FP8_143 & NVFP4 (E2M1 + E4M3) MME GEMM Helpers (v0.6)
 * ============================================================================ */

GO_API go_sig_t go_emit_gemm_fp8_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_gemm_fp8_cfg *cfg,
	const go_sig_t *deps,
	int n_deps)
{
	go_sig_t zero_sig = { 0, 0 };
	if (!dev || !g || !cfg || cfg->M == 0 || cfg->N == 0 || cfg->K == 0 ||
	    !cfg->x_va || !cfg->w_fp8_va || !cfg->w_scale_va || !cfg->out_va) {
		set_last_error("invalid go_gemm_fp8_cfg arguments");
		return zero_sig;
	}
	uint64_t k_qfp8 = go_load_kernel(dev, "go_quant_fp8_143_row");
	if (!k_qfp8) return zero_sig;

	uint64_t x_fp8_va = cfg->x_va;
	uint64_t x_sc_va  = cfg->x_scale_va;
	go_sig_t s_q = zero_sig;
	const go_sig_t *mme_deps = deps;
	int mme_ndeps = n_deps;

	const size_t x_fp8_bytes = (size_t)cfg->M * (size_t)cfg->K;
	const size_t x_sc_bytes  = (size_t)cfg->M * 4u;
	const size_t tmp_bytes   = (size_t)cfg->M * (size_t)cfg->N * 4u;

	/* Place transient FP8 activations & FP32 MME accumulator in 48 MiB on-chip SRAM when they fit!
	 * Eliminates 2x HBM round-trips between MME and post-scale TPC kernel. */
	const size_t need_sram = ((cfg->dt_x != GO_DT_FP8_143) ? (x_fp8_bytes + x_sc_bytes + 512u) : 0u)
			       + tmp_bytes + 512u;
	const size_t sram_cap  = (size_t)(dev->sram_end - dev->sram_base);
	const bool use_sram    = (need_sram + 4096u <= sram_cap);
	if (use_sram) go_sram_reset(dev);
	auto alloc_tmp = [&](size_t bytes) -> uint64_t {
		if (use_sram) {
			uint64_t va = go_sram_alloc(dev, bytes, 256);
			if (va) return va;
		}
		return go_scratch_alloc(dev, bytes, 256);
	};

	if (cfg->dt_x != GO_DT_FP8_143) {
		x_fp8_va = alloc_tmp(x_fp8_bytes);
		if (!x_sc_va) x_sc_va = alloc_tmp(x_sc_bytes);
		if (!x_fp8_va || !x_sc_va) {
			set_last_error("go_emit_gemm_fp8_mme scratch alloc failed");
			return zero_sig;
		}
		struct go_tpc_op qop;
		memset(&qop, 0, sizeof(qop));
		qop.tensors[0] = go_mk_td(cfg->x_va, cfg->dt_x, cfg->K, cfg->M, 1, 1);
		qop.tensors[1] = go_mk_td(x_fp8_va,  GO_DT_UINT8, cfg->K, cfg->M, 1, 1);
		qop.tensors[2] = go_mk_td(x_sc_va,   GO_DT_FP32,  1,      cfg->M, 1, 1);
		qop.tensors[3] = qop.tensors[2];
		qop.n_tensors  = 4;
		qop.srf[0]     = cfg->K;
		qop.srf[1]     = (cfg->dt_x == GO_DT_BF16) ? 1u : 0u;
		qop.srf[2]     = 0u; /* mode 0: quantize */
		qop.grid[0]    = cfg->M;
		qop.grid[1]    = 1;
		s_q = go_emit_tpc(g, k_qfp8, &qop, deps, n_deps);
		if (!s_q.target) return zero_sig;
		mme_deps  = &s_q;
		mme_ndeps = 1;
	} else if (!x_sc_va) {
		set_last_error("go_emit_gemm_fp8_mme requires x_scale_va when dt_x == GO_DT_FP8_143");
		return zero_sig;
	}

	uint64_t tmp_f32_va = alloc_tmp(tmp_bytes);
	if (!tmp_f32_va) {
		set_last_error("go_emit_gemm_fp8_mme MME output scratch alloc failed");
		return zero_sig;
	}

	struct go_gemm_cfg mc;
	memset(&mc, 0, sizeof(mc));
	mc.M = cfg->M; mc.N = cfg->N; mc.K = cfg->K; mc.batch = 1;
	mc.dt_in   = GO_DT_FP8_143;
	mc.dt_out  = GO_DT_FP32;
	mc.trans_a = false;
	mc.trans_b = true;
	mc.base_a  = x_fp8_va;
	mc.base_b  = cfg->w_fp8_va;
	mc.base_c  = tmp_f32_va;
	mc.split_k = 1;
	go_sig_t s_mme = go_emit_mme(g, &mc, mme_deps, mme_ndeps);
	if (!s_mme.target) return zero_sig;

	struct go_tpc_op sop;
	memset(&sop, 0, sizeof(sop));
	sop.tensors[0] = go_mk_td(tmp_f32_va,      GO_DT_FP32, cfg->N, cfg->M, 1, 1);
	sop.tensors[1] = go_mk_td(x_sc_va,         GO_DT_FP32, 1,      cfg->M, 1, 1);
	sop.tensors[2] = go_mk_td(cfg->w_scale_va, GO_DT_FP32, cfg->w_per_channel ? cfg->N : 1u, 1, 1, 1);
	sop.tensors[3] = go_mk_td(cfg->out_va,
				  (cfg->dt_out == GO_DT_BF16) ? GO_DT_BF16 : GO_DT_FP32,
				  cfg->N, cfg->M, 1, 1);
	sop.n_tensors  = 4;
	sop.srf[0]     = cfg->N;
	sop.srf[1]     = ((cfg->dt_out == GO_DT_BF16) ? 2u : 0u) | (cfg->w_per_channel ? 4u : 0u);
	sop.srf[2]     = 1u; /* mode 1: post-MME scale */
	sop.grid[0]    = cfg->M;
	sop.grid[1]    = 1;
	return go_emit_tpc(g, k_qfp8, &sop, &s_mme, 1);
}

GO_API go_sig_t go_emit_gemm_nvfp4_mme(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_gemm_nvfp4_cfg *cfg,
	const go_sig_t *deps,
	int n_deps)
{
	go_sig_t zero_sig = { 0, 0 };
	if (!dev || !g || !cfg || cfg->M == 0 || cfg->N == 0 || cfg->K == 0 || (cfg->K % 128u) != 0 ||
	    !cfg->x_bf16_va || !cfg->w_fp4_va || !cfg->w_scale_va || !cfg->out_va) {
		set_last_error("invalid go_gemm_nvfp4_cfg arguments (K must be multiple of 128)");
		return zero_sig;
	}
	uint64_t k_dq = go_load_kernel(dev, "go_dequant_nvfp4_bf16");
	if (!k_dq) return zero_sig;

	const float gscale = (cfg->global_scale == 0.0f) ? 1.0f : cfg->global_scale;
	const size_t w_bf16_bytes = (size_t)cfg->N * (size_t)cfg->K * 2u;
	const size_t sram_cap = (size_t)(dev->sram_end - dev->sram_base);
	uint64_t w_bf16_va = 0;
	if (w_bf16_bytes + 4096u <= sram_cap) {
		go_sram_reset(dev);
		w_bf16_va = go_sram_alloc(dev, w_bf16_bytes, 256);
	}
	if (!w_bf16_va) w_bf16_va = go_scratch_alloc(dev, w_bf16_bytes, 256);
	if (!w_bf16_va) {
		set_last_error("go_emit_gemm_nvfp4_mme temp weight alloc failed");
		return zero_sig;
	}

	struct go_tpc_op dq;
	memset(&dq, 0, sizeof(dq));
	dq.tensors[0] = go_mk_td(cfg->w_fp4_va,   GO_DT_UINT8, cfg->K / 2u,  cfg->N, 1, 1);
	dq.tensors[1] = go_mk_td(cfg->w_scale_va, GO_DT_UINT8, cfg->K / 16u, cfg->N, 1, 1);
	dq.tensors[2] = go_mk_td(w_bf16_va,       GO_DT_BF16,  cfg->K,       cfg->N, 1, 1);
	dq.n_tensors  = 3;
	dq.srf[0]     = cfg->K;
	dq.srf[1]     = 0u; /* n0 */
	dq.srf[2]     = 0u; /* k0 */
	dq.srf[3]     = go_f32_bits_local(gscale);
	dq.grid[0]    = cfg->N;
	dq.grid[1]    = 1;
	go_sig_t s = go_emit_tpc(g, k_dq, &dq, deps, n_deps);
	if (!s.target) return zero_sig;

	struct go_gemm_cfg mc;
	memset(&mc, 0, sizeof(mc));
	mc.M = cfg->M; mc.N = cfg->N; mc.K = cfg->K; mc.batch = 1;
	mc.dt_in   = GO_DT_BF16;
	mc.dt_out  = (cfg->dt_out == GO_DT_BF16) ? GO_DT_BF16 : GO_DT_FP32;
	mc.trans_a = false;
	mc.trans_b = true;
	mc.base_a  = cfg->x_bf16_va;
	mc.base_b  = w_bf16_va;
	mc.base_c  = cfg->out_va;
	mc.split_k = 1;
	return go_emit_mme(g, &mc, &s, 1);
}

/* ============================================================================
 * Vision-Encoder (ViT / PatchEmbed / 3D MRoPE) Primitives for VLMs (v0.6)
 * ============================================================================ */

GO_API go_sig_t go_emit_mrope_3d(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_mrope_3d_cfg *cfg,
	const go_sig_t *deps,
	int n_deps)
{
	go_sig_t zero_sig = { 0, 0 };
	if (!dev || !g || !cfg || cfg->seq_len == 0 || cfg->n_heads == 0 || cfg->head_dim == 0 ||
	    !cfg->x_va || !cfg->pos3d_va || !cfg->y_va) {
		set_last_error("invalid go_mrope_3d_cfg arguments");
		return zero_sig;
	}
	uint64_t k_mr = go_load_kernel(dev, "go_mrope_3d");
	if (!k_mr) return zero_sig;

	const uint32_t rot_dim = (cfg->rot_dim && cfg->rot_dim <= cfg->head_dim) ? cfg->rot_dim : cfg->head_dim;
	const float theta = (cfg->rope_theta > 0.0f) ? cfg->rope_theta : 1000000.0f;
	uint32_t s0 = cfg->section[0], s1 = cfg->section[1], s2 = cfg->section[2];
	if (s0 + s1 + s2 == 0u) {
		s0 = rot_dim / 2u; s1 = 0u; s2 = 0u;
	}
	const uint32_t sec_packed = (s0 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16)
				  | ((cfg->interleaved ? 1u : 0u) << 24);

	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(cfg->x_va,     cfg->dt,     cfg->head_dim, cfg->n_heads, cfg->seq_len, 1);
	op.tensors[1] = go_mk_td(cfg->pos3d_va, GO_DT_INT32, cfg->seq_len,  3,            1,            1);
	op.tensors[2] = go_mk_td(cfg->y_va,     cfg->dt,     cfg->head_dim, cfg->n_heads, cfg->seq_len, 1);
	op.n_tensors  = 3;
	op.srf[0]     = rot_dim;
	op.srf[1]     = go_f32_bits_local(theta);
	op.srf[2]     = sec_packed;
	op.srf[3]     = (cfg->dt == GO_DT_BF16) ? 1u : 0u;
	op.grid[0]    = cfg->n_heads;
	op.grid[1]    = cfg->seq_len;
	return go_emit_tpc(g, k_mr, &op, deps, n_deps);
}

GO_API go_sig_t go_emit_vit_block(
	go_device_t *dev,
	go_graph_t *g,
	const struct go_vit_block_cfg *cfg,
	const go_sig_t *deps,
	int n_deps,
	double *flush_us_accum)
{
	go_sig_t zero_sig = { 0, 0 };
	if (!dev || !g || !cfg || cfg->n_tokens == 0 || cfg->hidden_size == 0 ||
	    cfg->n_heads == 0 || (cfg->hidden_size % cfg->n_heads) != 0 || cfg->mlp_dim == 0) {
		set_last_error("invalid go_vit_block_cfg arguments");
		return zero_sig;
	}
	uint64_t k_vit  = go_load_kernel(dev, "go_vit_ops");
	uint64_t k_cast = go_load_kernel(dev, "go_cast_f32_bf16");
	if (!k_vit || !k_cast) return zero_sig;

	const uint32_t N = cfg->n_tokens;
	const uint32_t C = cfg->hidden_size;
	const uint32_t H = cfg->n_heads;
	const uint32_t D = C / H;
	const uint32_t M = cfg->mlp_dim;
	const float eps  = (cfg->eps > 0.0f) ? cfg->eps : 1e-6f;
	const uint32_t dt_bf16 = 1u << 4;

	uint64_t ln_va   = go_scratch_alloc(dev, (size_t)N * C * 2u, 256);
	uint64_t qkv_va  = go_scratch_alloc(dev, (size_t)N * 3u * C * 2u, 256);
	uint64_t q_va    = go_scratch_alloc(dev, (size_t)N * C * 4u, 256);
	uint64_t k_va    = go_scratch_alloc(dev, (size_t)N * C * 2u, 256);
	uint64_t k_tr_va = cfg->pos3d_va ? go_scratch_alloc(dev, (size_t)N * C * 2u, 256) : k_va;
	uint64_t v_va    = go_scratch_alloc(dev, (size_t)N * C * 2u, 256);
	uint64_t o_f32   = go_scratch_alloc(dev, (size_t)N * C * 4u, 256);
	uint64_t o_bf16  = go_scratch_alloc(dev, (size_t)N * C * 2u, 256);
	uint64_t h1_va   = go_scratch_alloc(dev, (size_t)N * C * 2u, 256);
	uint64_t fc1_va  = go_scratch_alloc(dev, (size_t)N * M * 2u, 256);
	if (!ln_va || !qkv_va || !q_va || !k_va || !k_tr_va || !v_va || !o_f32 || !o_bf16 || !h1_va || !fc1_va) {
		set_last_error("go_emit_vit_block scratch alloc failed");
		return zero_sig;
	}

	/* 1. LayerNorm1(x) -> ln_va */
	struct go_tpc_op op;
	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(cfg->x_va,       GO_DT_BF16, C, N, 1, 1);
	op.tensors[1] = go_mk_td(cfg->norm1_w_va, GO_DT_BF16, C, 1, 1, 1);
	op.tensors[2] = go_mk_td(cfg->norm1_b_va, GO_DT_BF16, C, 1, 1, 1);
	op.tensors[3] = go_mk_td(ln_va,           GO_DT_BF16, C, N, 1, 1);
	op.n_tensors = 4; op.srf[0] = C; op.srf[1] = go_f32_bits_local(eps); op.srf[2] = 0u | dt_bf16;
	op.grid[0] = N; op.grid[1] = 1;
	go_sig_t s = go_emit_tpc(g, k_vit, &op, deps, n_deps);
	if (!s.target) return zero_sig;

	/* 2. QKV = ln1 @ qkv_w^T -> qkv_va, then + qkv_b in-place */
	struct go_gemm_cfg mc;
	memset(&mc, 0, sizeof(mc));
	mc.M = N; mc.N = 3u * C; mc.K = C; mc.batch = 1;
	mc.dt_in = GO_DT_BF16; mc.dt_out = GO_DT_BF16; mc.trans_b = true;
	mc.base_a = ln_va; mc.base_b = cfg->qkv_w_va; mc.base_c = qkv_va; mc.split_k = 1;
	s = go_emit_mme(g, &mc, &s, 1);
	if (!s.target) return zero_sig;

	if (cfg->qkv_b_va) {
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(qkv_va,        GO_DT_BF16, 3u * C, N, 1, 1);
		op.tensors[1] = go_mk_td(cfg->qkv_b_va, GO_DT_BF16, 3u * C, 1, 1, 1);
		op.tensors[2] = op.tensors[0];
		op.tensors[3] = op.tensors[0];
		op.n_tensors = 4; op.srf[0] = 3u * C; op.srf[1] = 0u; op.srf[2] = 2u | dt_bf16;
		op.grid[0] = N; op.grid[1] = 1;
		s = go_emit_tpc(g, k_vit, &op, &s, 1);
		if (!s.target) return zero_sig;
	}

	/* 3. Split QKV -> Q [D,H,N] f32, K [D,N,H] (or [D,H,N] if RoPE), V [D,N,H] bf16 */
	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(qkv_va, GO_DT_BF16, 3u * C, N, 1, 1);
	op.tensors[1] = go_mk_td(q_va,   GO_DT_FP32, D,      H, N, 1);
	op.tensors[2] = cfg->pos3d_va
		? go_mk_td(k_va, GO_DT_BF16, D, H, N, 1)
		: go_mk_td(k_va, GO_DT_BF16, D, N, H, 1);
	op.tensors[3] = go_mk_td(v_va,   GO_DT_BF16, D, N, H, 1);
	op.n_tensors = 4;
	op.srf[0] = D;
	op.srf[1] = H | (cfg->pos3d_va ? (1u << 16) : 0u);
	op.srf[2] = 4u | dt_bf16;
	op.grid[0] = N; op.grid[1] = 1;
	s = go_emit_tpc(g, k_vit, &op, &s, 1);
	if (!s.target) return zero_sig;

	/* Optional 2D/3D ViT RoPE on Q and K */
	if (cfg->pos3d_va) {
		struct go_mrope_3d_cfg mr;
		memset(&mr, 0, sizeof(mr));
		mr.seq_len = N; mr.n_heads = H; mr.head_dim = D;
		mr.rot_dim = cfg->rope_rot_dim ? cfg->rope_rot_dim : D;
		mr.rope_theta = (cfg->rope_theta > 0.0f) ? cfg->rope_theta : 10000.0f;
		mr.section[0] = cfg->rope_section[0];
		mr.section[1] = cfg->rope_section[1];
		mr.section[2] = cfg->rope_section[2];
		mr.interleaved = 0;
		mr.dt = GO_DT_FP32; mr.x_va = q_va; mr.pos3d_va = cfg->pos3d_va; mr.y_va = q_va;
		go_sig_t sq = go_emit_mrope_3d(dev, g, &mr, &s, 1);
		mr.dt = GO_DT_BF16; mr.x_va = k_va; mr.y_va = k_va;
		go_sig_t sk = go_emit_mrope_3d(dev, g, &mr, &s, 1);
		if (!sq.target || !sk.target) return zero_sig;
		/* Transpose K [D, H, N] -> k_tr_va [D, N, H] */
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(k_va,    GO_DT_BF16, D, H, N, 1);
		op.tensors[1] = op.tensors[0];
		op.tensors[2] = op.tensors[0];
		op.tensors[3] = go_mk_td(k_tr_va, GO_DT_BF16, D, N, H, 1);
		op.n_tensors = 4; op.srf[0] = D; op.srf[1] = H; op.srf[2] = 5u | dt_bf16;
		op.grid[0] = N; op.grid[1] = 1;
		go_sig_t d2[2] = { sq, sk };
		s = go_emit_tpc(g, k_vit, &op, d2, 2);
		if (!s.target) return zero_sig;
	}

	/* 4. Bidirectional MME-Tiled SRAM FlashAttention-2 (is_causal=0) */
	struct go_fa2_prefill_cfg fa;
	memset(&fa, 0, sizeof(fa));
	fa.q_len = N; fa.kv_len = N; fa.n_q_heads = H; fa.n_kv_heads = H; fa.head_dim = D;
	fa.scale = 1.0f / sqrtf((float)D);
	fa.causal = 0;
	fa.q_head_major = 0;
	fa.q_va = q_va; fa.k_va = k_tr_va; fa.v_va = v_va; fa.o_va = o_f32;
	s = go_emit_flash_attn_prefill_mme(dev, g, &fa, &s, 1, flush_us_accum);
	if (!s.target) return zero_sig;

	/* 5. Cast O_f32 -> O_bf16, Proj MME + bias + residual -> h1_va */
	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(o_f32,  GO_DT_FP32, C, N, 1, 1);
	op.tensors[1] = go_mk_td(o_bf16, GO_DT_BF16, C, N, 1, 1);
	op.n_tensors = 2; op.srf[0] = C; op.grid[0] = N; op.grid[1] = 1;
	s = go_emit_tpc(g, k_cast, &op, &s, 1);
	if (!s.target) return zero_sig;

	mc.M = N; mc.N = C; mc.K = C;
	mc.base_a = o_bf16; mc.base_b = cfg->proj_w_va; mc.base_c = ln_va;
	s = go_emit_mme(g, &mc, &s, 1);
	if (!s.target) return zero_sig;

	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(ln_va,          GO_DT_BF16, C, N, 1, 1);
	op.tensors[1] = go_mk_td(cfg->proj_b_va, GO_DT_BF16, C, 1, 1, 1);
	op.tensors[2] = go_mk_td(cfg->x_va,      GO_DT_BF16, C, N, 1, 1);
	op.tensors[3] = go_mk_td(h1_va,          GO_DT_BF16, C, N, 1, 1);
	op.n_tensors = 4; op.srf[0] = C; op.srf[1] = 1u; op.srf[2] = 2u | dt_bf16;
	op.grid[0] = N; op.grid[1] = 1;
	s = go_emit_tpc(g, k_vit, &op, &s, 1);
	if (!s.target) return zero_sig;

	/* 6. LayerNorm2(h1) -> ln_va */
	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(h1_va,           GO_DT_BF16, C, N, 1, 1);
	op.tensors[1] = go_mk_td(cfg->norm2_w_va, GO_DT_BF16, C, 1, 1, 1);
	op.tensors[2] = go_mk_td(cfg->norm2_b_va, GO_DT_BF16, C, 1, 1, 1);
	op.tensors[3] = go_mk_td(ln_va,           GO_DT_BF16, C, N, 1, 1);
	op.n_tensors = 4; op.srf[0] = C; op.srf[1] = go_f32_bits_local(eps); op.srf[2] = 0u | dt_bf16;
	op.grid[0] = N; op.grid[1] = 1;
	s = go_emit_tpc(g, k_vit, &op, &s, 1);
	if (!s.target) return zero_sig;

	/* 7. FC1 MME + bias -> GELU_tanh -> FC2 MME + bias + h1 residual -> out_va */
	mc.M = N; mc.N = M; mc.K = C;
	mc.base_a = ln_va; mc.base_b = cfg->fc1_w_va; mc.base_c = fc1_va;
	s = go_emit_mme(g, &mc, &s, 1);
	if (!s.target) return zero_sig;

	if (cfg->fc1_b_va) {
		memset(&op, 0, sizeof(op));
		op.tensors[0] = go_mk_td(fc1_va,        GO_DT_BF16, M, N, 1, 1);
		op.tensors[1] = go_mk_td(cfg->fc1_b_va, GO_DT_BF16, M, 1, 1, 1);
		op.tensors[2] = op.tensors[0];
		op.tensors[3] = op.tensors[0];
		op.n_tensors = 4; op.srf[0] = M; op.srf[1] = 0u; op.srf[2] = 2u | dt_bf16;
		op.grid[0] = N; op.grid[1] = 1;
		s = go_emit_tpc(g, k_vit, &op, &s, 1);
		if (!s.target) return zero_sig;
	}

	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(fc1_va, GO_DT_BF16, M, N, 1, 1);
	op.tensors[1] = op.tensors[0]; op.tensors[2] = op.tensors[0]; op.tensors[3] = op.tensors[0];
	op.n_tensors = 4; op.srf[0] = M; op.srf[1] = 0u; op.srf[2] = 1u | dt_bf16;
	op.grid[0] = N; op.grid[1] = 1;
	s = go_emit_tpc(g, k_vit, &op, &s, 1);
	if (!s.target) return zero_sig;

	mc.M = N; mc.N = C; mc.K = M;
	mc.base_a = fc1_va; mc.base_b = cfg->fc2_w_va; mc.base_c = ln_va;
	s = go_emit_mme(g, &mc, &s, 1);
	if (!s.target) return zero_sig;

	memset(&op, 0, sizeof(op));
	op.tensors[0] = go_mk_td(ln_va,         GO_DT_BF16, C, N, 1, 1);
	op.tensors[1] = go_mk_td(cfg->fc2_b_va, GO_DT_BF16, C, 1, 1, 1);
	op.tensors[2] = go_mk_td(h1_va,         GO_DT_BF16, C, N, 1, 1);
	op.tensors[3] = go_mk_td(cfg->out_va,   GO_DT_BF16, C, N, 1, 1);
	op.n_tensors = 4; op.srf[0] = C; op.srf[1] = 1u; op.srf[2] = 2u | dt_bf16;
	op.grid[0] = N; op.grid[1] = 1;
	return go_emit_tpc(g, k_vit, &op, &s, 1);
}

/* ============================================================================
 * Asynchronous Dual-Stream Compute / Comm / DMA Overlap (v0.5)
 * ============================================================================ */

struct go_event {
	std::mutex              mu;
	std::condition_variable cv;
	bool                    signaled = false;
};

struct go_stream {
	go_device_t            *dev  = nullptr;
	enum go_stream_kind     kind = GO_STREAM_COMPUTE;
	std::mutex              mu;
	std::condition_variable cv_work;
	std::condition_variable cv_idle;
	std::deque<std::function<int(double *)>> queue;
	std::thread             worker;
	bool                    stop = false;
	bool                    busy = false;
	int                     last_rc = 0;
	double                  last_us = 0.0;

	void start() {
		worker = std::thread([this]() {
			while (true) {
				std::function<int(double *)> fn;
				{
					std::unique_lock<std::mutex> lk(mu);
					cv_work.wait(lk, [this]() { return stop || !queue.empty(); });
					if (stop && queue.empty()) break;
					fn = std::move(queue.front());
					queue.pop_front();
					busy = true;
				}
				double us = 0.0;
				int rc = fn(&us);
				{
					std::lock_guard<std::mutex> lk(mu);
					if (rc != 0) last_rc = rc;
					last_us = us;
					busy = false;
					if (queue.empty()) cv_idle.notify_all();
				}
			}
		});
	}

	void enqueue(std::function<int(double *)> fn) {
		std::lock_guard<std::mutex> lk(mu);
		queue.push_back(std::move(fn));
		cv_work.notify_one();
	}
};

GO_API go_stream_t *go_stream_create(go_device_t *dev, enum go_stream_kind kind)
{
	if (!dev) return nullptr;
	go_stream_t *s = new go_stream_t();
	s->dev = dev;
	s->kind = kind;
	s->start();
	return s;
}

GO_API void go_stream_destroy(go_stream_t *s)
{
	if (!s) return;
	{
		std::lock_guard<std::mutex> lk(s->mu);
		s->stop = true;
	}
	s->cv_work.notify_all();
	if (s->worker.joinable()) s->worker.join();
	delete s;
}

GO_API go_event_t *go_event_create(void)
{
	return new go_event_t();
}

GO_API void go_event_destroy(go_event_t *ev)
{
	delete ev;
}

GO_API int go_stream_record_event(go_stream_t *s, go_event_t *ev)
{
	if (!s || !ev) return -1;
	{
		std::lock_guard<std::mutex> lk(ev->mu);
		ev->signaled = false;
	}
	s->enqueue([ev](double *us) -> int {
		if (us) *us = 0.0;
		std::lock_guard<std::mutex> lk(ev->mu);
		ev->signaled = true;
		ev->cv.notify_all();
		return 0;
	});
	return 0;
}

GO_API int go_stream_wait_event(go_stream_t *s, go_event_t *ev)
{
	if (!s || !ev) return -1;
	s->enqueue([ev](double *us) -> int {
		if (us) *us = 0.0;
		std::unique_lock<std::mutex> lk(ev->mu);
		ev->cv.wait(lk, [ev]() { return ev->signaled; });
		return 0;
	});
	return 0;
}

GO_API int go_stream_submit_plan(go_stream_t *s, const go_plan_t *plan, uint32_t timeout_s)
{
	if (!s || !plan) return -1;
	go_device_t *dev = s->dev;
	s->enqueue([dev, plan, timeout_s](double *us) -> int {
		go_fence_t *f = nullptr;
		int rc = go_plan_exec_async(dev, plan, timeout_s ? timeout_s : 30u, &f);
		if (rc != 0 || !f) return rc ? rc : -1;
		rc = go_fence_wait(dev, f, timeout_s ? timeout_s : 30u, us);
		go_fence_destroy(f);
		return rc;
	});
	return 0;
}

GO_API int go_stream_submit_allreduce_f32(go_stream_t *s, go_comm_t *comm,
					  uint64_t dst_va, uint64_t src_va, size_t count)
{
	if (!s || !comm) return -1;
	go_device_t *dev = s->dev;
	s->enqueue([dev, comm, dst_va, src_va, count](double *us) -> int {
		struct timespec t0, t1;
		clock_gettime(CLOCK_MONOTONIC, &t0);
		int rc = go_comm_allreduce_f32(comm, dev, dst_va, src_va, count);
		clock_gettime(CLOCK_MONOTONIC, &t1);
		if (us) *us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3);
		return rc;
	});
	return 0;
}

GO_API int go_stream_submit_alltoall(go_stream_t *s, go_comm_t *comm,
				     uint64_t dst_va, uint64_t src_va, size_t bytes_per_peer)
{
	if (!s || !comm) return -1;
	go_device_t *dev = s->dev;
	s->enqueue([dev, comm, dst_va, src_va, bytes_per_peer](double *us) -> int {
		struct timespec t0, t1;
		clock_gettime(CLOCK_MONOTONIC, &t0);
		int rc = go_comm_alltoall(comm, dev, dst_va, src_va, bytes_per_peer);
		clock_gettime(CLOCK_MONOTONIC, &t1);
		if (us) *us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3);
		return rc;
	});
	return 0;
}

GO_API int go_stream_submit_pdma_h2d(go_stream_t *s, uint64_t dst_va,
				     const void *src_host, size_t bytes)
{
	if (!s || !src_host) return -1;
	go_device_t *dev = s->dev;
	s->enqueue([dev, dst_va, src_host, bytes](double *us) -> int {
		struct timespec t0, t1;
		clock_gettime(CLOCK_MONOTONIC, &t0);
		int rc = go_memcpy_h2d(dev, dst_va, src_host, bytes);
		clock_gettime(CLOCK_MONOTONIC, &t1);
		if (us) *us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3);
		return rc;
	});
	return 0;
}

GO_API int go_stream_submit_pdma_d2h(go_stream_t *s, void *dst_host,
				     uint64_t src_va, size_t bytes)
{
	if (!s || !dst_host) return -1;
	go_device_t *dev = s->dev;
	s->enqueue([dev, dst_host, src_va, bytes](double *us) -> int {
		struct timespec t0, t1;
		clock_gettime(CLOCK_MONOTONIC, &t0);
		int rc = go_memcpy_d2h(dev, dst_host, src_va, bytes);
		clock_gettime(CLOCK_MONOTONIC, &t1);
		if (us) *us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3);
		return rc;
	});
	return 0;
}

GO_API int go_stream_sync(go_stream_t *s, double *last_us_out)
{
	if (!s) return -1;
	std::unique_lock<std::mutex> lk(s->mu);
	s->cv_idle.wait(lk, [s]() { return !s->busy && s->queue.empty(); });
	if (last_us_out) *last_us_out = s->last_us;
	int rc = s->last_rc;
	s->last_rc = 0;
	return rc;
}

} /* extern "C" */
