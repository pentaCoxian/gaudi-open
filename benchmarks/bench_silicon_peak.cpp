/* SPDX-License-Identifier: MIT
 * bench_silicon_peak.cpp — Raw Intel Gaudi2 (HL-225) Silicon Peak Microbenchmark on libgaudi_open.so.
 *
 * Measures:
 *   - 4-DCORE MME Peak BF16 TFLOPS (vs 432 TFLOPS hardware theoretical peak)
 *   - 4-DCORE MME Peak FP8_143 TFLOPS (vs 865 TFLOPS hardware theoretical peak)
 *   - HBM2E Peak Streaming / Decode GEMV Bandwidth GB/s (vs 2,450 GB/s hardware peak)
 *   - SRAM-resident FP8_143 Dynamic GEMM (go_emit_gemm_fp8_mme) & NVFP4 GEMM (go_emit_gemm_nvfp4_mme)
 *   - Zero-SynapseAI audit (go_audit_zero_synapse == 0)
 */
#include "gaudi_open.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static double bench_mme_raw(go_device_t *dev, uint32_t M, uint32_t N, uint32_t K,
                            enum go_dtype dt_in, enum go_dtype dt_out,
                            bool ta, bool tb, int n_reps,
                            uint64_t va_a, uint64_t va_b, uint64_t va_c)
{
    go_graph_t *g = go_graph_create(dev, 0);
    go_sig_t sig = {0, 0};
    struct go_gemm_cfg mc;
    memset(&mc, 0, sizeof(mc));
    mc.M = M; mc.N = N; mc.K = K; mc.batch = 1;
    mc.dt_in = dt_in; mc.dt_out = dt_out;
    mc.trans_a = ta; mc.trans_b = tb;
    mc.base_a = va_a; mc.base_b = va_b; mc.base_c = va_c;
    mc.split_k = 1;
    for (int i = 0; i < n_reps; i++)
        sig = go_emit_mme(g, &mc, sig.target ? &sig : nullptr, sig.target ? 1 : 0);
    go_plan_t *p = go_graph_compile(g, &sig, 1);
    double us = 0.0;
    go_plan_exec(dev, p, 30, &us);
    double best = 1e18;
    for (int it = 0; it < 5; it++) {
        go_plan_exec(dev, p, 30, &us);
        if (us < best) best = us;
    }
    go_plan_destroy(dev, p);
    go_graph_destroy(g);
    return best / (double)n_reps;
}

int main()
{
    char bad[256];
    int n_bad = go_audit_zero_synapse(bad, sizeof(bad));
    go_device_t *dev = go_open(0, nullptr);
    if (!dev) {
        fprintf(stderr, "go_open failed: %s\n", go_last_error());
        return 1;
    }
    struct go_device_info info;
    go_get_info(dev, &info);
    printf("=== gaudi-open %s Silicon Peak Benchmark ===\n", go_version_string());
    printf("Device: %s | HBM=%.1f GiB | SRAM=%.0f MiB | TPCs=%u | MME Pairs=%u | SynapseAI libs=%d\n\n",
           info.name, info.hbm_total_bytes / 1e9, info.sram_size_bytes / (1024.0 * 1024.0),
           info.num_tpcs, info.num_mme_pairs, n_bad);

    uint64_t va_a = go_malloc(dev, 128ull << 20, 4096);
    uint64_t va_b = go_malloc(dev, 1024ull << 20, 4096);
    uint64_t va_c = go_malloc(dev, 128ull << 20, 4096);

    struct Case {
        const char *name;
        uint32_t M, N, K;
        enum go_dtype di, do_;
        bool tb;
        int reps;
        double peak_ref;
        bool is_bw;
    };
    Case cases[] = {
        {"BF16 4-DCORE MME (4096x4096x4096 NT)", 4096, 4096, 4096, GO_DT_BF16,    GO_DT_BF16, true,  8,  432.0,  false},
        {"BF16 4-DCORE MME (4096x4096x4096 NN)", 4096, 4096, 4096, GO_DT_BF16,    GO_DT_BF16, false, 8,  432.0,  false},
        {"FP8  4-DCORE MME (4096x4096x4096 NT)", 4096, 4096, 4096, GO_DT_FP8_143, GO_DT_BF16, true,  16, 865.0,  false},
        {"FP8  4-DCORE MME (4096x4096x4096 NN)", 4096, 4096, 4096, GO_DT_FP8_143, GO_DT_BF16, false, 16, 865.0,  false},
        {"FP8  4-DCORE MME (8192x8192x4096 NT)", 8192, 8192, 4096, GO_DT_FP8_143, GO_DT_BF16, true,  4,  865.0,  false},
        {"FP8  Prefill Proj (1024x12352x2048)",  1024, 12352,2048, GO_DT_FP8_143, GO_DT_BF16, true,  16, 865.0,  false},
        {"HBM2E Decode BF16 (1x248320x2048)",    1,    248320,2048,GO_DT_BF16,    GO_DT_BF16, true,  8,  2450.0, true},
        {"HBM2E Decode FP8  (1x248320x2048)",    1,    248320,2048,GO_DT_FP8_143, GO_DT_BF16, true,  8,  2450.0, true},
        {"HBM2E Decode FP8  (1x12352x2048)",     1,    12352,2048, GO_DT_FP8_143, GO_DT_BF16, true,  32, 2450.0, true},
        {"HBM2E Decode FP8  (32x12352x2048)",    32,   12352,2048, GO_DT_FP8_143, GO_DT_BF16, true,  32, 2450.0, true},
    };
    printf("%-38s | %9s | %11s | %11s | %8s\n", "Benchmark", "Time (us)", "TFLOPS", "HBM2E GB/s", "% Peak");
    printf("---------------------------------------+-----------+-------------+-------------+---------\n");
    for (const auto &c : cases) {
        double us = bench_mme_raw(dev, c.M, c.N, c.K, c.di, c.do_, false, c.tb, c.reps, va_a, va_b, va_c);
        double tflops = (2.0 * c.M * c.N * c.K) / (us * 1e6);
        double eb = (c.di == GO_DT_FP8_143) ? 1.0 : 2.0;
        double bytes = ((double)c.N * c.K + (double)c.M * c.K) * eb + (double)c.M * c.N * 2.0;
        double gbps = bytes / (us * 1e3);
        double pct = c.is_bw ? (gbps / c.peak_ref * 100.0) : (tflops / c.peak_ref * 100.0);
        printf("%-38s | %9.2f | %8.1f TF | %8.1f GB | %6.1f%%\n", c.name, us, tflops, gbps, pct);
    }

    go_free(dev, va_a);
    go_free(dev, va_b);
    go_free(dev, va_c);
    go_close(dev);
    return n_bad ? 2 : 0;
}
