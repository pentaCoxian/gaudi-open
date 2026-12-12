/* SPDX-License-Identifier: MIT
 * q4_model.cpp — Complete Zero-SynapseAI Qwen4-35B-A3B Inference Engine on Gaudi2.
 *
 * Uses ONLY:
 *   - Open habanalabs kernel driver (/dev/accel/accel0) via common/gd2.h
 *   - Open clean-room libgaudi-mme (all 4 DCORE MMEs, 417 BF16 / 766 FP8 TFLOPS)
 *   - Open tpc_llvm pure-ALU kernels (22 kernels, 0 LUT dependencies, 24 TPC cores)
 *   - 48 MB on-chip SRAM intermediates + CP-native SOB/Monitor/Fence single-submission .gplan
 *
 * ZERO libSynapse.so, ZERO libscal.so, ZERO habana_frameworks.torch, ZERO ARC firmware!
 */
#include "q4_model.h"
#include "q4_graph.h"
#include "q4_loader.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <unordered_map>
#include <vector>

enum KIdx {
	K_EMBED_REP4 = 0,
	K_RMS_NORM_GROUP,
	K_SILU_SCALE,
	K_HC_MIX_MEAN,
	K_HC_INJECT_SCALED,
	K_FP8_ROWS,
	K_MOE_ROUTE,
	K_FP8_MOE_GEMV,
	K_MOE_SILU_QUANT,
	K_MOE_COMBINE_INJECT,
	K_ARGMAX_P1,
	K_ARGMAX_P2,
	K_PLE_LUT,
	K_PLE_POST,
	K_GDN_CONV_GATE,
	K_GDN_QK_L2,
	K_GDN_REC_NORM,
	K_ATTN_PREP_KV,
	K_GQA_FLASH_ATTN,
	K_MOE_PREFILL_GATHER,
	K_MOE_PREFILL_SILU_Q,
	K_MOE_PREFILL_COMB_INJ,
	K_ATTN_PACK_KVH,
	K_ATTN_CAUSAL_SOFTMAX,
	K_ATTN_GATE_UNPACK,
	K_GDN_WY_PACK,
	K_GDN_WY_PREP,
	K_GDN_EYE_ADD,
	K_GDN_WY_VTILDE,
	K_GDN_WY_UPD_NORM,
	K_EMBED_NORM,
	K_MTP_FUSE_ADD,
	K_ARGMAX_P1_FP8,
	K_MTP_ACCEPT,
	K_MTP_SELECT_ROW,
	K_GDN_REC_NORM_SPEC,
	K_GDN_CONV_GATE_SPEC,
	K_PLE_POST_SPEC,
	K_REP4_BF16,
	K_COUNT
};

static const char *kKernelNames[K_COUNT] = {
	"k_embed_rep4",
	"k_rms_norm_group",
	"k_silu_scale",
	"k_hc_mix_mean",
	"k_hc_inject_scaled",
	"k_fp8_rows",
	"k_moe_route",
	"k_fp8_moe_gemv",
	"k_moe_silu_quant",
	"k_moe_combine_inject",
	"k_argmax_p1",
	"k_argmax_p2",
	"k_ple_lut",
	"k_ple_post",
	"k_gdn_conv_gate",
	"k_gdn_qk_l2",
	"k_gdn_rec_norm",
	"k_attn_prep_kv",
	"k_gqa_flash_attn",
	"k_moe_prefill_gather",
	"k_moe_prefill_silu_q",
	"k_moe_prefill_comb_inj",
	"k_attn_pack_kvh",
	"k_attn_causal_softmax",
	"k_attn_gate_unpack",
	"k_gdn_wy_pack",
	"k_gdn_wy_prep",
	"k_gdn_eye_add",
	"k_gdn_wy_vtilde",
	"k_gdn_wy_upd_norm",
	"k_embed_norm",
	"k_mtp_fuse_add",
	"k_argmax_p1_fp8",
	"k_mtp_accept",
	"k_mtp_select_row",
	"k_gdn_rec_norm_spec",
	"k_gdn_conv_gate_spec",
	"k_ple_post_spec",
	"k_rep4_bf16",
};

#define Q4_STATE_BANKS 5 /* 1 active slot + 4 candidate post-token slots per seq for zero-copy rollback */

struct q4_engine {
	struct gd2_dev dev;
	uint64_t dram_hdl;
	uint64_t dram_va;
	uint64_t dram_size;
	uint64_t sram_va;

	/* Host DMA staging buffers */
	void    *pdma_cb_host;
	uint64_t pdma_cb_va;
	void    *prefill_kick_host;
	uint64_t prefill_kick_va;
	void    *dma_host;
	uint64_t dma_va;
	size_t   dma_size;

	/* Loaded kernels & weights */
	uint64_t k_va[K_COUNT];
	struct q4_weights w;
	double load_sec;

	/* RoPE tables in HBM */
	uint64_t cos_tab_va; /* [max_seq_len, 64] bf16 */
	uint64_t sin_tab_va; /* [max_seq_len, 64] bf16 */

	/* Persistent inference caches in HBM */
	int max_seqs;
	int max_seq_len;
	int num_state_slots;          /* max_seqs * Q4_STATE_BANKS */
	std::vector<int32_t> seq_bank;/* [max_seqs] current bank 0..4 per seq_id */
	uint64_t ple_conv_cache_va;   /* [num_state_slots, 9, 8192] bf16 */
	uint64_t gdn_conv_va[30];     /* [num_state_slots, 3, 8192] bf16 */
	uint64_t gdn_ssm_va[30];      /* [num_state_slots, 32, 128, 128] bf16 */
	uint64_t attn_k_va[10];       /* [max_seqs, max_seq_len, 2, 256] bf16 */
	uint64_t attn_v_va[10];       /* [max_seqs, max_seq_len, 2, 256] bf16 */
	uint64_t mtp_k_va;            /* [max_seqs, max_seq_len, 2, 256] bf16 */
	uint64_t mtp_v_va;            /* [max_seqs, max_seq_len, 2, 256] bf16 */
	uint64_t kv_total_bytes;

	/* Fixed HBM runtime I/O slots for decode, prefill & MTP (PDMA accessible) */
	uint64_t io_tok_ids;    /* [4096] i32 */
	uint64_t io_positions;  /* [4096] i32 */
	uint64_t io_seq_ids;    /* [4096] i32 (per-token for attn) */
	uint64_t io_seq_slots;  /* [max_seqs] i32 (per-seq init slot for GDN/PLE) */
	uint64_t io_dst_slots;  /* [max_seqs * 4] i32 (per-token dst slot for spec rollback) */
	uint64_t io_seq_ids_b;  /* [max_seqs] i32 (per-seq sid for MTP pass 2/3) */
	uint64_t io_p2_pos;     /* [64] i32 (written by k_mtp_accept for MTP pass 2) */
	uint64_t io_p3_pos;     /* [64] i32 (written by k_mtp_accept for MTP pass 3) */
	uint64_t io_ple_codes;  /* [4096, 2048] u8 = 8 MB */
	uint64_t io_tok_out;    /* [max_seqs, 64] i32 */
	/* Contiguous MTP return block (0x8100 bytes -> 1 single D2H PDMA!):
	 *   +0x0000: io_n_acc       [64] i32
	 *   +0x0100: io_ver_toks    [32, 64] i32
	 *   +0x2100: io_draft_toks0 [32, 64] i32
	 *   +0x4100: io_draft_toks1 [32, 64] i32
	 *   +0x6100: io_draft_toks2 [32, 64] i32 */
	uint64_t io_mtp_ret_base;
	uint64_t io_n_acc;
	uint64_t io_ver_toks;
	uint64_t io_draft_toks[3];

	/* Prefill HBM scratch (up to N = 4096 tokens, S = N*9 = 36864 slots) */
	uint64_t p_Hs;          /* [4096, 8192] bf16 = 64 MB */
	uint64_t p_Hn;          /* [4096, 8192] bf16 = 64 MB */
	uint64_t p_z_hc;        /* [4096, 260]  bf16 */
	uint64_t p_down_act;    /* [4096, 256]  bf16 */
	uint64_t p_ij;          /* [4096, 4]    bf16 */
	uint64_t p_up_out;      /* [4096, 8192] bf16 = 64 MB */
	uint64_t p_x;           /* [4096, 2048] bf16 = 16 MB */
	uint64_t p_xq;          /* [4096, 4096] fp8  = 16 MB */
	uint64_t p_xsc;         /* [4096]       f32 */
	uint64_t p_raw;         /* [4096, 12352] bf16 = 101 MB */
	uint64_t p_ple_val;     /* [4096, 2048] bf16 */
	uint64_t p_qkv_conv;    /* [4096, 8192] bf16 = 64 MB */
	uint64_t p_z_gdn;       /* [4096, 4096] bf16 = 32 MB */
	uint64_t p_dec;         /* [4096, 32]   f32 */
	uint64_t p_bt;          /* [4096, 32]   f32 */
	uint64_t p_kq;          /* [4096, 16, 2, 128] bf16 = 32 MB */
	uint64_t p_kdq;         /* [4096, 16]   f32 */
	uint64_t p_core;        /* [4096, 4096] bf16 = 32 MB */
	uint64_t p_y_proj;      /* [4096, 2048] bf16 = 16 MB */
	uint64_t p_rsg;         /* [4096, 257]  bf16 */
	uint64_t p_ids;         /* [4096, 9]    i32 */
	uint64_t p_wts;         /* [4096, 9]    f32 */
	uint64_t p_src_tok;     /* [36864]      i32 */
	uint64_t p_exp_grp;     /* [36864]      i32 */
	uint64_t p_tok_map;     /* [4096, 9]    i32 */
	uint64_t p_xq_grp;      /* [36864, 2048] fp8 = 75 MB */
	uint64_t p_xsc_grp;     /* [36864]       f32 */
	uint64_t p_gu_grp;      /* [36864, 1024] bf16 = 75 MB */
	uint64_t p_h8_grp;      /* [36864, 512]  fp8  = 19 MB */
	uint64_t p_hsc_grp;     /* [36864]       f32 */
	uint64_t p_y2_grp;      /* [36864, 2048] bf16 = 150 MB */

	/* AOT .gplan HBM arena & cache per decode batch size */
	uint64_t gplan_arena_va;
	uint64_t gplan_arena_cur;
	uint64_t gplan_arena_end;
	uint64_t prefill_cb_va; /* reusable 52 MB CB slot for prefill/grouped-decode layers */
	struct q4_builder builder;
	struct q4_builder parta_builder; /* compact 128 KB/queue builder for pre-compiled Decode PartA */
	std::unordered_map<int, struct q4_gplan> decode_plans;
	std::unordered_map<int, std::vector<struct q4_gplan>> decode_parta;
	std::unordered_map<uint64_t, std::vector<struct q4_gplan>> prefill_parta;
	std::unordered_map<int, struct q4_gplan> mtp_plans; /* key = (B << 4) | spec_k */
	bool use_fp8_head = false;
	uint64_t last_xsc_va = 0;
	std::vector<float> lm_head_ws_host;

	/* Stats */
	uint32_t last_plan_sobs;
	uint32_t last_plan_mme_ops;
	uint32_t last_plan_tpc_launches;
	double last_step_us;
};

static inline uint16_t f32_to_bf16(float f)
{
	uint32_t u;
	memcpy(&u, &f, 4);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b)
{
	uint32_t u = (uint32_t)b << 16;
	float f;
	memcpy(&f, &u, 4);
	return f;
}

static int pdma_h2d(q4_engine_t *e, const void *src, uint64_t dst, size_t bytes)
{
	const uint8_t *p = (const uint8_t *)src;
	size_t off = 0;
	while (off < bytes) {
		size_t ch = bytes - off;
		if (ch > e->dma_size) ch = e->dma_size;
		size_t ach = (ch + 63u) & ~63u;
		memcpy(e->dma_host, p + off, ch);
		if (ach > ch) memset((uint8_t *)e->dma_host + ch, 0, ach - ch);
		struct gd2_cb cb;
		gd2_cb_init(&cb, e->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, e->dma_va, dst + off, (uint32_t)ach, 0, true, true);
		if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&cb), 10000000))
			return -1;
		off += ch;
	}
	return 0;
}

static int pdma_d2h(q4_engine_t *e, uint64_t src, void *dst, size_t bytes)
{
	uint8_t *p = (uint8_t *)dst;
	size_t off = 0;
	while (off < bytes) {
		size_t ch = bytes - off;
		if (ch > e->dma_size) ch = e->dma_size;
		size_t ach = (ch + 63u) & ~63u;
		struct gd2_cb cb;
		gd2_cb_init(&cb, e->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, src + off, e->dma_va, (uint32_t)ach, 0, true, true);
		if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_1_0, e->pdma_cb_va, gd2_cb_size(&cb), 10000000))
			return -1;
		memcpy(p + off, e->dma_host, ch);
		off += ch;
	}
	return 0;
}

static uint64_t bump_alloc(uint64_t *cur, uint64_t end, size_t bytes)
{
	uint64_t a = (*cur + 255ull) & ~255ull;
	if (a + bytes > end) {
		fprintf(stderr, "q4_model: HBM bump OOM (need %zu)\n", bytes);
		abort();
	}
	*cur = a + bytes;
	return a;
}

/* Helper to make a standard MME GEMM config (NT by default: A[M,K] x B[N,K]^T -> C[M,N]). */
static struct mme_gemm_cfg make_mme(uint32_t M, uint32_t N, uint32_t K,
				    enum mme_dtype dt_in, bool trans_b,
				    uint64_t a, uint64_t b, uint64_t c)
{
	struct mme_gemm_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.M = M; cfg.N = N; cfg.K = K; cfg.batch = 1;
	cfg.dt_in = dt_in;
	cfg.dt_out = MME_DT_BF16;
	cfg.trans_a = false;
	cfg.trans_b = trans_b;
	cfg.bias_a = (dt_in == MME_DT_FP8_143) ? 7 : -1;
	cfg.bias_b = (dt_in == MME_DT_FP8_143) ? 7 : -1;
	cfg.bias_out = -1;
	cfg.base_a = a; cfg.base_b = b; cfg.base_c = c;
	cfg.geom = MME_GEOM_AUTO;
	cfg.split_k = 1;
	return cfg;
}

/* ============================================================================
 * Shared Graph Emitters (used by BOTH Decode in SRAM and Prefill in HBM!)
 * ============================================================================ */

struct ScratchAddrs {
	uint64_t Hs, Hn, z_hc, down_act, ij, up_out, x, xq, xsc;
	uint64_t raw, ple_val, qkv_conv, z_gdn, dec, bt, kq, kdq, core, y_proj;
	uint64_t rsg, ids, wts, y13, h8, hsc, y2;
	uint64_t logits, am_val, am_idx;
};

static struct ScratchAddrs decode_sram_addrs(uint64_t sram)
{
	struct ScratchAddrs s;
	s.Hs       = sram + 0x0000000ull; /* 512 KB (B<=32) */
	s.Hn       = sram + 0x0100000ull; /* 512 KB */
	s.z_hc     = sram + 0x0200000ull; /*  17 KB */
	s.down_act = sram + 0x0210000ull; /*  16 KB */
	s.ij       = sram + 0x0220000ull; /* 256 B  */
	s.up_out   = sram + 0x0240000ull; /* 512 KB */
	s.x        = sram + 0x0300000ull; /* 128 KB */
	s.xq       = sram + 0x0340000ull; /* 128 KB */
	s.xsc      = sram + 0x0380000ull; /* 128 B  */
	s.raw      = sram + 0x0400000ull; /* 790 KB */
	s.ple_val  = sram + 0x0500000ull; /* 128 KB (aliased with qkv_conv) */
	s.qkv_conv = sram + 0x0500000ull; /* 512 KB */
	s.z_gdn    = sram + 0x0600000ull; /* 256 KB (aliased with q_attn) */
	s.dec      = sram + 0x0680000ull; /*   4 KB */
	s.bt       = sram + 0x0690000ull; /*   4 KB */
	s.kq       = sram + 0x0700000ull; /* 256 KB (aliased with gate_attn) */
	s.kdq      = sram + 0x0780000ull; /*   2 KB */
	s.core     = sram + 0x0800000ull; /* 256 KB */
	s.y_proj   = sram + 0x0880000ull; /* 128 KB */
	s.rsg      = sram + 0x0900000ull; /*  17 KB */
	s.ids      = sram + 0x0910000ull; /*   2 KB */
	s.wts      = sram + 0x0920000ull; /*   2 KB */
	s.y13      = sram + 0x0A00000ull; /* 1.2 MB */
	s.h8       = sram + 0x0C00000ull; /* 148 KB */
	s.hsc      = sram + 0x0C40000ull; /*   2 KB */
	s.y2       = sram + 0x0D00000ull; /* 2.4 MB */
	s.logits   = sram + 0x1000000ull; /* 15.9 MB (B<=32, V=248320) */
	s.am_val   = sram + 0x2000000ull; /* 196 KB */
	s.am_idx   = sram + 0x2040000ull; /* 196 KB */
	return s;
}

static struct ScratchAddrs prefill_hbm_addrs(const q4_engine_t *e)
{
	struct ScratchAddrs s;
	s.Hs = e->p_Hs; s.Hn = e->p_Hn; s.z_hc = e->p_z_hc; s.down_act = e->p_down_act;
	s.ij = e->p_ij; s.up_out = e->p_up_out; s.x = e->p_x; s.xq = e->p_xq; s.xsc = e->p_xsc;
	s.raw = e->p_raw; s.ple_val = e->p_ple_val; s.qkv_conv = e->p_qkv_conv;
	s.z_gdn = e->p_z_gdn; s.dec = e->p_dec; s.bt = e->p_bt; s.kq = e->p_kq;
	s.kdq = e->p_kdq; s.core = e->p_core; s.y_proj = e->p_y_proj;
	s.rsg = e->p_rsg; s.ids = e->p_ids; s.wts = e->p_wts;
	/* Reuse big prefill buffers for small-prompt GEMV MoE if needed */
	s.y13 = e->p_gu_grp; s.h8 = e->p_h8_grp; s.hsc = e->p_hsc_grp; s.y2 = e->p_y2_grp;
	s.logits = e->sram_va + 0x1000000ull; /* Final logits [B, 248320] always fit in SRAM! */
	s.am_val = e->sram_va + 0x2000000ull;
	s.am_idx = e->sram_va + 0x2040000ull;
	return s;
}

/* Emit HyperConnection forward: Hs [N, 8192] -> x [N, 2048], ij [N, 4] (if has_inject) */
static struct q4_sig emit_hc_fwd(q4_engine_t *e, struct q4_builder *b,
				 const struct q4_hc_weights *hc, bool has_inject,
				 uint32_t N, uint64_t Hs_va, const struct ScratchAddrs *s,
				 struct q4_sig dep)
{
	struct gd2_tpc_desc td;
	/* 1. k_rms_norm_group: Hs -> Hn */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], Hs_va,        GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], hc->norm_w1p, GD2_DT_BF16, Q4_4H, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->Hn,        GD2_DT_BF16, Q4_4H, N, 1, 1);
	td.srf[0] = Q4_HIDDEN;
	int sdim = (N >= 8) ? 1 : 0;
	struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_RMS_NORM_GROUP], &td, 4, N, sdim, 24, &dep, dep.target ? 1 : 0);

	/* 2. MME: Hn @ di^T -> z_hc [N, 260 or 256] */
	uint32_t z_cols = has_inject ? (Q4_HC_LOWRANK + Q4_HC_COUNT) : Q4_HC_LOWRANK;
	struct mme_gemm_cfg m_di = make_mme(N, z_cols, Q4_4H, MME_DT_BF16, true, s->Hn, hc->di, s->z_hc);
	sig = q4_emit_mme(b, &m_di, &sig, 1);

	/* 3. k_silu_scale: z_hc -> down_act [N, 256] (+ ij [N, 4]) */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->z_hc,     GD2_DT_BF16, z_cols, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->down_act, GD2_DT_BF16, Q4_HC_LOWRANK, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->ij,       GD2_DT_BF16, Q4_HC_COUNT, N, 1, 1);
	td.srf[0] = has_inject ? 1u : 0u;
	sig = q4_emit_tpc(b, e->k_va[K_SILU_SCALE], &td, N, 1, 0, 24, &sig, 1);

	/* 4. MME: down_act @ up^T -> up_out [N, 8192] */
	struct mme_gemm_cfg m_up = make_mme(N, Q4_4H, Q4_HC_LOWRANK, MME_DT_BF16, true, s->down_act, hc->up, s->up_out);
	sig = q4_emit_mme(b, &m_up, &sig, 1);

	/* 5. k_hc_mix_mean: up_out, Hn -> x [N, 2048] */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->up_out, GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->Hn,     GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->x,      GD2_DT_BF16, Q4_HIDDEN, N, 1, 1);
	sdim = (N >= 16) ? 1 : 0;
	sig = q4_emit_tpc(b, e->k_va[K_HC_MIX_MEAN], &td, Q4_HIDDEN / 128, N, sdim, 24, &sig, 1);
	return sig;
}

/* Emit Layer 1 PLE block (Hs += PLE(Hs, ple_codes)) */
static struct q4_sig emit_ple(q4_engine_t *e, struct q4_builder *b,
			      uint32_t B, uint32_t T, bool reset_state, bool spec_rollback,
			      const struct ScratchAddrs *s, struct q4_sig dep)
{
	uint32_t N = B * T;
	struct gd2_tpc_desc td;
	/* 1. k_ple_lut: io_ple_codes [N, 2048] u8 -> s->x [N, 2048] bf16 */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], e->io_ple_codes,  GD2_DT_UINT8, Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->w.ple.lut_u32, GD2_DT_UINT32, 256, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->x,             GD2_DT_BF16, Q4_HIDDEN, N, 1, 1);
	int sdim = (N >= 16) ? 1 : 0;
	struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_PLE_LUT], &td, Q4_HIDDEN / 128, N, sdim, 24, &dep, 1);

	/* 2. MME: emb @ key_proj^T -> s->raw [N, 8192] AND emb @ value_proj^T -> s->ple_val [N, 2048] */
	struct mme_gemm_cfg m_k = make_mme(N, Q4_4H, Q4_HIDDEN, MME_DT_BF16, true, s->x, e->w.ple.key_proj, s->raw);
	struct q4_sig sk = q4_emit_mme(b, &m_k, &sig, 1);
	struct mme_gemm_cfg m_v = make_mme(N, Q4_HIDDEN, Q4_HIDDEN, MME_DT_BF16, true, s->x, e->w.ple.value_proj, s->ple_val);
	struct q4_sig sv = q4_emit_mme(b, &m_v, &sk, 1);

	/* 3. k_ple_post or k_ple_post_spec: updates Hs & pconv_cache */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->Hs,                 GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->raw,                GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->ple_val,            GD2_DT_BF16, Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[3], e->w.ple.nk_w1p,       GD2_DT_BF16, Q4_4H, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[4], e->w.ple.nq_w1p,       GD2_DT_BF16, Q4_4H, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[5], e->w.ple.nc_w1p,       GD2_DT_BF16, Q4_4H, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[6], e->w.ple.conv_w_T,     GD2_DT_BF16, Q4_4H, 4, 1, 1);
	gd2_tensor_nd(&td.tensor[7], e->ple_conv_cache_va,  GD2_DT_BF16, Q4_4H, 9, (uint32_t)e->num_state_slots, 1);
	gd2_tensor_nd(&td.tensor[8], e->io_seq_slots,       GD2_DT_INT32, B, 1, 1, 1);
	sdim = (B >= 4) ? 1 : 0;
	if (spec_rollback) {
		gd2_tensor_nd(&td.tensor[9],  e->io_dst_slots, GD2_DT_INT32, N, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[10], s->Hs,           GD2_DT_BF16, Q4_4H, N, 1, 1);
		td.srf[0] = T;
		return q4_emit_tpc(b, e->k_va[K_PLE_POST_SPEC], &td, 4, B, sdim, 24, &sv, 1);
	}
	gd2_tensor_nd(&td.tensor[9], s->Hs, GD2_DT_BF16, Q4_4H, N, 1, 1);
	td.srf[0] = T;
	td.srf[1] = reset_state ? 1u : 0u;
	return q4_emit_tpc(b, e->k_va[K_PLE_POST], &td, 4, B, sdim, 24, &sv, 1);
}

/* Emit Attention sub-block (GDN or Full GQA Attn) + hc_a inject.
 * Supports custom layer weights / KV cache / pos / sid (for MTP layer 0) and spec_rollback! */
static struct q4_sig emit_attn_block_ex(q4_engine_t *e, struct q4_builder *b,
					const struct q4_layer_weights *lw,
					uint64_t k_cache_va, uint64_t v_cache_va,
					uint64_t pos_va, uint64_t sid_va, uint64_t seq_slots_va,
					uint32_t B, uint32_t T, bool reset_state, bool spec_rollback,
					const struct ScratchAddrs *s, struct q4_sig dep)
{
	uint32_t N = B * T;
	struct gd2_tpc_desc td;

	/* 1. hc_a forward: Hs -> x [N, 2048], ij [N, 4] */
	struct q4_sig sig = emit_hc_fwd(e, b, &lw->hc_a, true, N, s->Hs, s, dep);

	/* 2. k_fp8_rows: x [N, 2048] -> xq [N, 2048], xsc [N] */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->x,   GD2_DT_BF16,  Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->xq,  GD2_DT_UINT8, Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->xsc, GD2_DT_FP32,  1, N, 1, 1);
	sig = q4_emit_tpc(b, e->k_va[K_FP8_ROWS], &td, N, 1, 0, 24, &sig, 1);

	if (!lw->is_full_attn) {
		int gi = lw->type_idx;
		/* 3a. MME FP8: xq @ gdn_in_w8^T -> raw [N, 12352] */
		struct mme_gemm_cfg m_in = make_mme(N, Q4_GDN_IN_DIM, Q4_HIDDEN, MME_DT_FP8_143, true,
						    s->xq, lw->gdn_in_w8, s->raw);
		sig = q4_emit_mme(b, &m_in, &sig, 1);

		/* Place dec/bt in 48 MiB SRAM when running Chunked WY-GDN (eliminates 18.5 ms HBM scalar stalls!) */
		const bool wy_mode = (reset_state && T >= 64u && (T % 64u) == 0u);
		const uint64_t dec_va = (wy_mode && N <= 4096u) ? (e->sram_va + 0x2800000ull) : s->dec;
		const uint64_t bt_va  = (wy_mode && N <= 4096u) ? (e->sram_va + 0x2880000ull) : s->bt;

		/* 3b. k_gdn_conv_gate or k_gdn_conv_gate_spec */
		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], s->raw,             GD2_DT_BF16, Q4_GDN_IN_DIM, N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], s->xsc,             GD2_DT_FP32, N, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[2], lw->gdn_in_ws_eo,   GD2_DT_FP32, 12416, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[3], lw->gdn_conv_w_T,   GD2_DT_BF16, Q4_GDN_CONV_DIM, 4, 1, 1);
		gd2_tensor_nd(&td.tensor[4], lw->gdn_A_log_eo,   GD2_DT_FP32, 32, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[5], lw->gdn_dt_bias_eo, GD2_DT_FP32, 32, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[6], e->gdn_conv_va[gi], GD2_DT_BF16, Q4_GDN_CONV_DIM, 3, (uint32_t)e->num_state_slots, 1);
		gd2_tensor_nd(&td.tensor[7], e->io_seq_slots,    GD2_DT_INT32, B, 1, 1, 1);
		if (spec_rollback) {
			gd2_tensor_nd(&td.tensor[8],  e->io_dst_slots, GD2_DT_INT32, N, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[9],  s->qkv_conv,     GD2_DT_BF16, Q4_GDN_CONV_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[10], s->z_gdn,        GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[11], s->dec,          GD2_DT_FP32, 32, N, 1, 1);
			gd2_tensor_nd(&td.tensor[12], s->bt,           GD2_DT_FP32, 32, N, 1, 1);
			td.srf[0] = T;
			sig = q4_emit_tpc(b, e->k_va[K_GDN_CONV_GATE_SPEC], &td, 64, B, 0, 24, &sig, 1);
		} else {
			gd2_tensor_nd(&td.tensor[8],  s->qkv_conv, GD2_DT_BF16, Q4_GDN_CONV_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[9],  s->z_gdn,    GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[10], dec_va,      GD2_DT_FP32, 32, N, 1, 1);
			gd2_tensor_nd(&td.tensor[11], bt_va,       GD2_DT_FP32, 32, N, 1, 1);
			td.srf[0] = T;
			td.srf[1] = reset_state ? 1u : 0u;
			td.srf[2] = wy_mode ? 1u : 0u; /* output log(decay) g directly for WY-GDN! */
			sig = q4_emit_tpc(b, e->k_va[K_GDN_CONV_GATE], &td, 64, B, 0, 24, &sig, 1);
		}

		/* 3c. k_gdn_qk_l2 */
		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], s->qkv_conv, GD2_DT_BF16, Q4_GDN_CONV_DIM, N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], s->kq,       GD2_DT_BF16, 128, 2, 16, N);
		gd2_tensor_nd(&td.tensor[2], s->kdq,      GD2_DT_FP32, 1, 16, N, 1);
		int qk_sdim = (N >= 8) ? 1 : 0;
		sig = q4_emit_tpc(b, e->k_va[K_GDN_QK_L2], &td, 16, N, qk_sdim, 24, &sig, 1);

		/* 3d. GDN Recurrence + Fused Gated RMSNorm:
		 * For prefill T >= 64 (multiple of 64): 4-DCORE MME Chunked WY-GDN (C=64) in 48 MB SRAM!
		 * Otherwise: VLM-resident TPC recurrence k_gdn_rec_norm. */
		if (reset_state && T >= 64u && (T % 64u) == 0u) {
			const uint64_t s_K_blk = e->sram_va + 0x0000000ull; /* 2 MB [8, 16, 64, 128] bf16 */
			const uint64_t s_Q_blk = e->sram_va + 0x0200000ull; /* 2 MB [8, 16, 64, 128] bf16 */
			const uint64_t s_KK    = e->sram_va + 0x0400000ull; /* 2 MB [8, 16, 64, 64]  f32  */
			const uint64_t s_QK    = e->sram_va + 0x0600000ull; /* 2 MB [8, 16, 64, 64]  f32  */
			const uint64_t s_T_mat = e->sram_va + 0x0800000ull; /* 2 MB [8, 32, 64, 64]  bf16 */
			const uint64_t s_A_mat = e->sram_va + 0x0A00000ull; /* 2 MB [8, 32, 64, 64]  bf16 */
			const uint64_t s_K_bg  = e->sram_va + 0x0C00000ull; /* 4 MB [8, 32, 64, 128] bf16 */
			const uint64_t s_V_b   = e->sram_va + 0x1000000ull; /* 4 MB [8, 32, 64, 128] bf16 */
			const uint64_t s_W     = e->sram_va + 0x1400000ull; /* 4 MB [8, 32, 64, 128] bf16 */
			const uint64_t s_U     = e->sram_va + 0x1800000ull; /* 4 MB [8, 32, 64, 128] bf16 */
			const uint64_t s_K_sc  = e->sram_va + 0x1C00000ull; /* 4 MB [8, 32, 64, 128] bf16 */
			const uint64_t s_Q_sc  = e->sram_va + 0x2000000ull; /* 4 MB [8, 32, 64, 128] bf16 */
			const uint64_t s_g_end = e->sram_va + 0x2420000ull; /* 64KB [8, 32]          f32  */
			const uint64_t s_S     = e->sram_va + 0x2440000ull; /* 1 MB [32, 128, 128]   bf16 */
			const uint64_t s_dS    = e->sram_va + 0x2540000ull; /* 1 MB [32, 128, 128]   bf16 */
			const uint64_t s_WS    = e->sram_va + 0x2640000ull; /* 512K [32, 64, 128]    bf16 */
			const uint64_t s_QS    = e->sram_va + 0x26C0000ull; /* 512K [32, 64, 128]    bf16 */
			const uint64_t s_Vt    = e->sram_va + 0x2740000ull; /* 512K [32, 64, 128]    bf16 */
			const uint64_t s_AV    = e->sram_va + 0x27C0000ull; /* 512K [32, 64, 128]    bf16 */

			/* Block-8 Schur scratch (2 MB each, aliases dead/future slots with zero overlap!) */
			const uint64_t s_D0_bf  = s_W;                            /* 2 MB bf16 (aliases s_W[0..2M]) */
			const uint64_t s_E_all  = s_W + 0x200000ull;              /* 6 MB bf16 (s_W[2..4M] + s_U[0..4M]) */
			const uint64_t s_X_bf   = s_K_blk;                        /* 2 MB bf16 (aliases dead K_blk) */
			const uint64_t s_Y_bf   = s_Q_blk;                        /* 2 MB bf16 (aliases dead Q_blk) */
			const uint64_t s_D1_bf  = s_KK;                           /* 2 MB bf16 (aliases dead KK)    */
			const uint64_t s_D2_bf  = s_QK;                           /* 2 MB bf16 (aliases dead QK)    */
			/* Hoisted post-loop buffers (100% dead after W=T@K_bg, U=T@V_b -> zero extra SRAM!) */
			const uint64_t s_AV_all = s_K_bg;                         /* 4 MB [8, 32, 64, 128] bf16 */
			const uint64_t s_QS_all = s_V_b;                          /* 4 MB [8, 32, 64, 128] bf16 */

			const uint32_t NC_tot = T / 64u;
			const uint32_t NC_BLK = 8u;
			auto make_bgemm = [](uint32_t batch, uint32_t M, uint32_t N_o, uint32_t K,
					     enum mme_dtype dt_in, enum mme_dtype dt_out, bool ta, bool tb,
					     uint64_t a, uint64_t b_va, uint64_t c_va) {
				struct mme_gemm_cfg m;
				memset(&m, 0, sizeof(m));
				m.M = M; m.N = N_o; m.K = K; m.batch = batch;
				m.dt_in = dt_in; m.dt_out = dt_out;
				m.trans_a = ta; m.trans_b = tb;
				m.bias_a = m.bias_b = m.bias_out = -1;
				m.base_a = a; m.base_b = b_va; m.base_c = c_va;
				m.geom = MME_GEOM_AUTO;
				m.split_k = 1;
				return m;
			};

			auto emit_bgemm_pair = [&](struct mme_gemm_cfg m1, struct mme_gemm_cfg m2,
						   const struct q4_sig *deps, int nd) {
				uint32_t b1 = m1.batch / 2u, b2 = m2.batch / 2u;
				uint64_t e1_in = mme_dtype_bytes(m1.dt_in), e1_out = mme_dtype_bytes(m1.dt_out);
				uint64_t e2_in = mme_dtype_bytes(m2.dt_in), e2_out = mme_dtype_bytes(m2.dt_out);
				struct mme_gemm_cfg c[4] = { m1, m1, m2, m2 };
				c[0].batch = b1;
				c[1].batch = m1.batch - b1;
				c[1].base_a += (uint64_t)b1 * m1.M * m1.K * e1_in;
				c[1].base_b += (uint64_t)b1 * m1.K * m1.N * e1_in;
				c[1].base_c += (uint64_t)b1 * m1.M * m1.N * e1_out;
				c[2].batch = b2;
				c[3].batch = m2.batch - b2;
				c[3].base_a += (uint64_t)b2 * m2.M * m2.K * e2_in;
				c[3].base_b += (uint64_t)b2 * m2.K * m2.N * e2_in;
				c[3].base_c += (uint64_t)b2 * m2.M * m2.N * e2_out;
				return q4_emit_mme_grouped(b, c, 4, deps, nd);
			};

			for (uint32_t bi = 0; bi < B; bi++) {
				for (uint32_t c0 = 0; c0 < NC_tot; c0 += NC_BLK) {
					uint32_t nc = (NC_tot - c0 < NC_BLK) ? (NC_tot - c0) : NC_BLK;
					uint32_t row_base = bi * T + c0 * 64u;

					/* 1. Pack K/Q chunks into SRAM + init s_S on c0==0 */
					memset(&td, 0, sizeof(td));
					gd2_tensor_nd(&td.tensor[0], s->kq,             GD2_DT_BF16, 128, 2, 16, N);
					gd2_tensor_nd(&td.tensor[1], e->gdn_ssm_va[gi], GD2_DT_BF16, 128, 128, 32, (uint32_t)e->num_state_slots);
					gd2_tensor_nd(&td.tensor[2], e->io_seq_slots,   GD2_DT_INT32, B, 1, 1, 1);
					gd2_tensor_nd(&td.tensor[3], s_K_blk,           GD2_DT_BF16, 128, 64, 16, nc);
					gd2_tensor_nd(&td.tensor[4], s_Q_blk,           GD2_DT_BF16, 128, 64, 16, nc);
					gd2_tensor_nd(&td.tensor[5], s_S,               GD2_DT_BF16, 128, 128, 32, 1);
					td.srf[0] = row_base;
					td.srf[1] = bi;
					td.srf[2] = (c0 == 0) ? 1u : 0u; /* 1 = zero s_S */
					sig = q4_emit_tpc(b, e->k_va[K_GDN_WY_PACK], &td, 16, nc, 0, 24, &sig, 1);

					/* 2. Pipelined MME BGEMM pair: KK = K@K^T (f32) || QK = Q@K^T (f32), zero drain! */
					struct mme_gemm_cfg m_kk = make_bgemm(nc * 16u, 64, 64, 128, MME_DT_BF16, MME_DT_FP32, false, true, s_K_blk, s_K_blk, s_KK);
					struct mme_gemm_cfg m_qk = make_bgemm(nc * 16u, 64, 64, 128, MME_DT_BF16, MME_DT_FP32, false, true, s_Q_blk, s_K_blk, s_QK);
					sig = emit_bgemm_pair(m_kk, m_qk, &sig, 1);

					/* 3. Block-8 Exact FP32 Diagonal Inverse + 3-Level Schur Factors (E0, E1, E2) */
					uint32_t nb = nc * 32u;
					memset(&td, 0, sizeof(td));
					gd2_tensor_nd(&td.tensor[0],  s_KK,        GD2_DT_FP32, 64, 64, 16, nc);
					gd2_tensor_nd(&td.tensor[1],  s_QK,        GD2_DT_FP32, 64, 64, 16, nc);
					gd2_tensor_nd(&td.tensor[2],  s_K_blk,     GD2_DT_BF16, 128, 64, 16, nc);
					gd2_tensor_nd(&td.tensor[3],  s_Q_blk,     GD2_DT_BF16, 128, 64, 16, nc);
					gd2_tensor_nd(&td.tensor[4],  s->qkv_conv, GD2_DT_BF16, Q4_GDN_CONV_DIM, N, 1, 1);
					gd2_tensor_nd(&td.tensor[5],  dec_va,      GD2_DT_FP32, 32, N, 1, 1);
					gd2_tensor_nd(&td.tensor[6],  bt_va,       GD2_DT_FP32, 32, N, 1, 1);
					gd2_tensor_nd(&td.tensor[7],  s_D0_bf,     GD2_DT_BF16, 64, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[8],  s_E_all,     GD2_DT_BF16, 64, 64, nb, 3);
					gd2_tensor_nd(&td.tensor[9],  s_A_mat,     GD2_DT_BF16, 64, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[10], s_K_bg,      GD2_DT_BF16, 128, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[11], s_V_b,       GD2_DT_BF16, 128, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[12], s_K_sc,      GD2_DT_BF16, 128, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[13], s_Q_sc,      GD2_DT_BF16, 128, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[14], s_g_end,     GD2_DT_FP32, 32, nc, 1, 1);
					td.srf[0] = row_base;
					td.srf[1] = 1u; /* dec_va holds log(decay) g directly! */
					sig = q4_emit_tpc(b, e->k_va[K_GDN_WY_PREP], &td, nb, 1, 0, 24, &sig, 1);

					/* 3b. 3-Level Exact Block Schur Inversion on 4-DCORE MME (8->16->32->64, zero overflow!) */
					{
						uint64_t e_stride = (uint64_t)nb * 64ull * 64ull * 2ull;
						uint64_t D_in[3]  = { s_D0_bf, s_D1_bf, s_D2_bf };
						uint64_t D_out[3] = { s_D1_bf, s_D2_bf, s_T_mat };
						for (int lv = 0; lv < 3; lv++) {
							uint64_t E_va = s_E_all + (uint64_t)lv * e_stride;
							struct mme_gemm_cfg m_x = make_bgemm(nb, 64, 64, 64, MME_DT_BF16, MME_DT_BF16, false, false, D_in[lv], E_va, s_X_bf);
							sig = q4_emit_mme(b, &m_x, &sig, 1);
							struct mme_gemm_cfg m_y = make_bgemm(nb, 64, 64, 64, MME_DT_BF16, MME_DT_BF16, false, false, s_X_bf, D_in[lv], s_Y_bf);
							sig = q4_emit_mme(b, &m_y, &sig, 1);
							memset(&td, 0, sizeof(td));
							gd2_tensor_nd(&td.tensor[0], D_in[lv],  GD2_DT_BF16, 64, 64, nb, 1);
							gd2_tensor_nd(&td.tensor[1], s_Y_bf,    GD2_DT_BF16, 64, 64, nb, 1);
							gd2_tensor_nd(&td.tensor[2], D_out[lv], GD2_DT_BF16, 64, 64, nb, 1);
							sig = q4_emit_tpc(b, e->k_va[K_GDN_EYE_ADD], &td, nb, 1, 0, 24, &sig, 1);
						}
					}

					/* 4. Pipelined MME BGEMM pair: W = T@K_bg || U = T@V_b */
					struct mme_gemm_cfg m_w = make_bgemm(nc * 32u, 64, 128, 64, MME_DT_BF16, MME_DT_BF16, false, false, s_T_mat, s_K_bg, s_W);
					struct mme_gemm_cfg m_u = make_bgemm(nc * 32u, 64, 128, 64, MME_DT_BF16, MME_DT_BF16, false, false, s_T_mat, s_V_b, s_U);
					sig = emit_bgemm_pair(m_w, m_u, &sig, 1);

					/* 5. Lean SRAM-only Inter-chunk Recurrence (AV & gated RMSNorm hoisted OUT of loop!):
					 *    s_U[c] is overwritten in-place with Vt[c]; QS[c] goes directly into s_QS_all[c]. */
					const uint64_t ch32_128 = 32ull * 64ull * 128ull * 2ull; /* 512 KB per chunk */
					for (uint32_t c = 0; c < nc; c++) {
						uint64_t Wc  = s_W      + c * ch32_128;
						uint64_t Uc  = s_U      + c * ch32_128;
						uint64_t Ksc = s_K_sc   + c * ch32_128;
						uint64_t Qsc = s_Q_sc   + c * ch32_128;
						uint64_t QSc = s_QS_all + c * ch32_128;

						struct mme_gemm_cfg m_ws = make_bgemm(32, 64, 128, 128, MME_DT_BF16, MME_DT_BF16, false, true, Wc, s_S, s_WS);
						struct mme_gemm_cfg m_qs = make_bgemm(32, 64, 128, 128, MME_DT_BF16, MME_DT_BF16, false, true, Qsc, s_S, QSc);
						struct q4_sig s_wsqs = emit_bgemm_pair(m_ws, m_qs, &sig, 1);

						/* TPC: U_c = U_c - WS (in-place Vt_c in SRAM!) */
						memset(&td, 0, sizeof(td));
						gd2_tensor_nd(&td.tensor[0], Uc,   GD2_DT_BF16, 128, 64, 32, 1);
						gd2_tensor_nd(&td.tensor[1], s_WS, GD2_DT_BF16, 128, 64, 32, 1);
						gd2_tensor_nd(&td.tensor[2], Uc,   GD2_DT_BF16, 128, 64, 32, 1);
						struct q4_sig s_vt = q4_emit_tpc(b, e->k_va[K_GDN_WY_VTILDE], &td, 32, 64, 1, 24, &s_wsqs, 1);

						/* 4-DCORE MME: dS = Vt_c^T @ K_sc ONLY (2x faster on critical path!) */
						struct mme_gemm_cfg m_ds = make_bgemm(32, 128, 128, 64, MME_DT_BF16, MME_DT_BF16, true, false, Uc, Ksc, s_dS);
						struct q4_sig s_ds = q4_emit_mme(b, &m_ds, &s_vt, 1);

						/* Mode 0 TPC: SRAM-only S = g_end*S + dS (zero HBM reads/writes!) */
						memset(&td, 0, sizeof(td));
						gd2_tensor_nd(&td.tensor[0],  s_S,              GD2_DT_BF16, 128, 128, 32, 1);
						gd2_tensor_nd(&td.tensor[1],  s_dS,             GD2_DT_BF16, 128, 128, 32, 1);
						gd2_tensor_nd(&td.tensor[2],  s_QS_all,         GD2_DT_BF16, 128, 64, 32, nc);
						gd2_tensor_nd(&td.tensor[3],  s_AV_all,         GD2_DT_BF16, 128, 64, 32, nc);
						gd2_tensor_nd(&td.tensor[4],  s->z_gdn,         GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
						gd2_tensor_nd(&td.tensor[5],  lw->gdn_norm_w,   GD2_DT_BF16, 128, 1, 1, 1);
						gd2_tensor_nd(&td.tensor[6],  s_g_end,          GD2_DT_FP32, 32, nc, 1, 1);
						gd2_tensor_nd(&td.tensor[7],  e->io_seq_slots,  GD2_DT_INT32, B, 1, 1, 1);
						gd2_tensor_nd(&td.tensor[8],  s_S,              GD2_DT_BF16, 128, 128, 32, 1);
						gd2_tensor_nd(&td.tensor[9],  e->gdn_ssm_va[gi],GD2_DT_BF16, 128, 128, 32, (uint32_t)e->num_state_slots);
						gd2_tensor_nd(&td.tensor[10], s->core,          GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
						td.srf[0] = c;
						td.srf[1] = row_base;
						td.srf[2] = bi;
						td.srf[3] = (c0 + c == NC_tot - 1u) ? 1u : 0u;
						td.srf[4] = 0u; /* mode 0: state update only */
						sig = q4_emit_tpc(b, e->k_va[K_GDN_WY_UPD_NORM], &td, 64, 1, 0, 24, &s_ds, 1);
					}

					/* 6. Hoisted Parallel Batched MME: AV_all = A_mat @ Vt_all across ALL nc*32 chunks! */
					struct mme_gemm_cfg m_av_all = make_bgemm(nc * 32u, 64, 128, 64, MME_DT_BF16, MME_DT_BF16, false, false, s_A_mat, s_U, s_AV_all);
					sig = q4_emit_mme(b, &m_av_all, &sig, 1);

					/* 7. Hoisted Parallel 24-TPC Gated RMSNorm: core = rms_norm(QS_all + AV_all) * sigmoid(z)! */
					memset(&td, 0, sizeof(td));
					gd2_tensor_nd(&td.tensor[0],  s_S,              GD2_DT_BF16, 128, 128, 32, 1);
					gd2_tensor_nd(&td.tensor[1],  s_dS,             GD2_DT_BF16, 128, 128, 32, 1);
					gd2_tensor_nd(&td.tensor[2],  s_QS_all,         GD2_DT_BF16, 128, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[3],  s_AV_all,         GD2_DT_BF16, 128, 64, 32, nc);
					gd2_tensor_nd(&td.tensor[4],  s->z_gdn,         GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
					gd2_tensor_nd(&td.tensor[5],  lw->gdn_norm_w,   GD2_DT_BF16, 128, 1, 1, 1);
					gd2_tensor_nd(&td.tensor[6],  s_g_end,          GD2_DT_FP32, 32, nc, 1, 1);
					gd2_tensor_nd(&td.tensor[7],  e->io_seq_slots,  GD2_DT_INT32, B, 1, 1, 1);
					gd2_tensor_nd(&td.tensor[8],  s_S,              GD2_DT_BF16, 128, 128, 32, 1);
					gd2_tensor_nd(&td.tensor[9],  e->gdn_ssm_va[gi],GD2_DT_BF16, 128, 128, 32, (uint32_t)e->num_state_slots);
					gd2_tensor_nd(&td.tensor[10], s->core,          GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
					td.srf[0] = 0u;
					td.srf[1] = row_base;
					td.srf[2] = bi;
					td.srf[3] = 0u;
					td.srf[4] = 1u; /* mode 1: batched output norm across all nc chunks */
					sig = q4_emit_tpc(b, e->k_va[K_GDN_WY_UPD_NORM], &td, nc * 64u, 1, 0, 24, &sig, 1);
				}
			}
		} else if (spec_rollback) {
			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0],  s->kq,             GD2_DT_BF16, 128, 2, 16, N);
			gd2_tensor_nd(&td.tensor[1],  s->kdq,            GD2_DT_FP32, 16, N, 1, 1);
			gd2_tensor_nd(&td.tensor[2],  s->qkv_conv,       GD2_DT_BF16, Q4_GDN_CONV_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[3],  s->z_gdn,          GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[4],  s->dec,            GD2_DT_FP32, 32, N, 1, 1);
			gd2_tensor_nd(&td.tensor[5],  s->bt,             GD2_DT_FP32, 32, N, 1, 1);
			gd2_tensor_nd(&td.tensor[6],  lw->gdn_norm_w,    GD2_DT_BF16, 128, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[7],  e->gdn_ssm_va[gi], GD2_DT_BF16, 128, 128, 32, (uint32_t)e->num_state_slots);
			gd2_tensor_nd(&td.tensor[8],  e->io_seq_slots,   GD2_DT_INT32, B, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[9],  e->io_dst_slots,   GD2_DT_INT32, N, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[10], s->core,           GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
			td.srf[0] = T;
			sig = q4_emit_tpc(b, e->k_va[K_GDN_REC_NORM_SPEC], &td, 32, B, 0, 24, &sig, 1);
		} else {
			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s->kq,             GD2_DT_BF16, 128, 2, 16, N);
			gd2_tensor_nd(&td.tensor[1], s->kdq,            GD2_DT_FP32, 16, N, 1, 1);
			gd2_tensor_nd(&td.tensor[2], s->qkv_conv,       GD2_DT_BF16, Q4_GDN_CONV_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[3], s->z_gdn,          GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
			gd2_tensor_nd(&td.tensor[4], s->dec,            GD2_DT_FP32, 32, N, 1, 1);
			gd2_tensor_nd(&td.tensor[5], s->bt,             GD2_DT_FP32, 32, N, 1, 1);
			gd2_tensor_nd(&td.tensor[6], lw->gdn_norm_w,    GD2_DT_BF16, 128, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[7], e->gdn_ssm_va[gi], GD2_DT_BF16, 128, 128, 32, (uint32_t)e->num_state_slots);
			gd2_tensor_nd(&td.tensor[8], e->io_seq_slots,   GD2_DT_INT32, B, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[9], s->core,           GD2_DT_BF16, Q4_GDN_VAL_DIM, N, 1, 1);
			td.srf[0] = T;
			td.srf[1] = reset_state ? 1u : 0u;
			sig = q4_emit_tpc(b, e->k_va[K_GDN_REC_NORM], &td, 32, B, 0, 24, &sig, 1);
		}
	} else {
		/* 3a. MME FP8: xq @ attn_in_w8^T -> raw [N, 9216] */
		struct mme_gemm_cfg m_in = make_mme(N, Q4_ATTN_IN_DIM, Q4_HIDDEN, MME_DT_FP8_143, true,
						    s->xq, lw->attn_in_w8, s->raw);
		sig = q4_emit_mme(b, &m_in, &sig, 1);

		/* 3b. k_attn_prep_kv (z_gdn aliases q_attn, kq aliases gate_attn!) */
		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0],  s->raw,            GD2_DT_BF16, Q4_ATTN_IN_DIM, N, 1, 1);
		gd2_tensor_nd(&td.tensor[1],  s->xsc,            GD2_DT_FP32, N, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[2],  lw->attn_in_ws_eo, GD2_DT_FP32, Q4_ATTN_IN_DIM, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[3],  lw->attn_qn_w1p,   GD2_DT_BF16, Q4_ATTN_HD, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[4],  lw->attn_kn_w1p,   GD2_DT_BF16, Q4_ATTN_HD, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[5],  e->cos_tab_va,     GD2_DT_BF16, 64, (uint32_t)e->max_seq_len, 1, 1);
		gd2_tensor_nd(&td.tensor[6],  e->sin_tab_va,     GD2_DT_BF16, 64, (uint32_t)e->max_seq_len, 1, 1);
		gd2_tensor_nd(&td.tensor[7],  pos_va,            GD2_DT_INT32, N, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[8],  sid_va,            GD2_DT_INT32, N, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[9],  s->z_gdn,          GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
		gd2_tensor_nd(&td.tensor[10], s->kq,             GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
		gd2_tensor_nd(&td.tensor[11], k_cache_va,        GD2_DT_BF16, Q4_ATTN_HD, 2, (uint32_t)e->max_seq_len, (uint32_t)e->max_seqs);
		gd2_tensor_nd(&td.tensor[12], v_cache_va,        GD2_DT_BF16, Q4_ATTN_HD, 2, (uint32_t)e->max_seq_len, (uint32_t)e->max_seqs);
		int p_sdim = (N >= 16) ? 1 : 0;
		sig = q4_emit_tpc(b, e->k_va[K_ATTN_PREP_KV], &td, 18, N, p_sdim, 24, &sig, 1);

		/* 3c. Attention core -> s->core [N, 4096]
		 * For prefill T >= 64: 4-DCORE MME Causal GQA Flash Attention in 48 MB on-chip SRAM!
		 * For decode / verify / short prompt (T < 64): online-softmax TPC GQA Flash Attention. */
		if (reset_state && T >= 64u) {
			const uint64_t s_K = e->sram_va + 0x0000000ull; /* 2 MB  [T, 256] */
			const uint64_t s_V = e->sram_va + 0x0200000ull; /* 2 MB  [T, 256] */
			const uint64_t s_Q = e->sram_va + 0x0400000ull; /* 16 MB [8*T, 256] */
			const uint64_t s_S = e->sram_va + 0x1400000ull; /* 16 MB [8*Q_BLK, K_eff] */
			const uint64_t s_O = e->sram_va + 0x2400000ull; /* 4 MB  [8*Q_BLK, 256] */
			const uint32_t Q_BLK = (T <= 1024u) ? T : 256u;

			for (uint32_t bi = 0; bi < B; bi++) {
				for (uint32_t kvh = 0; kvh < 2u; kvh++) {
					memset(&td, 0, sizeof(td));
					gd2_tensor_nd(&td.tensor[0], s->z_gdn,     GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
					gd2_tensor_nd(&td.tensor[1], k_cache_va,   GD2_DT_BF16, Q4_ATTN_HD, 2, (uint32_t)e->max_seq_len, (uint32_t)e->max_seqs);
					gd2_tensor_nd(&td.tensor[2], v_cache_va,   GD2_DT_BF16, Q4_ATTN_HD, 2, (uint32_t)e->max_seq_len, (uint32_t)e->max_seqs);
					gd2_tensor_nd(&td.tensor[3], seq_slots_va, GD2_DT_INT32, B, 1, 1, 1);
					gd2_tensor_nd(&td.tensor[4], s_Q,          GD2_DT_BF16, Q4_ATTN_HD, 8u * T, 1, 1);
					gd2_tensor_nd(&td.tensor[5], s_K,          GD2_DT_BF16, Q4_ATTN_HD, T, 1, 1);
					gd2_tensor_nd(&td.tensor[6], s_V,          GD2_DT_BF16, Q4_ATTN_HD, T, 1, 1);
					td.srf[0] = bi;
					td.srf[1] = kvh;
					td.srf[2] = T;
					sig = q4_emit_tpc(b, e->k_va[K_ATTN_PACK_KVH], &td, T, 1, 0, 24, &sig, 1);

					for (uint32_t qt = 0; qt < T; qt += Q_BLK) {
						uint32_t qlen = (T - qt < Q_BLK) ? (T - qt) : Q_BLK;
						uint32_t M_tile = 8u * qlen;
						uint32_t K_eff = qt + qlen;
						uint64_t q_tile_va = s_Q + (uint64_t)(8u * qt) * Q4_ATTN_HD * 2ull;

						struct mme_gemm_cfg m_qk = make_mme(M_tile, K_eff, Q4_ATTN_HD,
										    MME_DT_BF16, true, q_tile_va, s_K, s_S);
						sig = q4_emit_mme(b, &m_qk, &sig, 1);

						memset(&td, 0, sizeof(td));
						gd2_tensor_nd(&td.tensor[0], s_S, GD2_DT_BF16, K_eff, M_tile, 1, 1);
						gd2_tensor_nd(&td.tensor[1], s_S, GD2_DT_BF16, K_eff, M_tile, 1, 1);
						td.srf[0] = qt;
						td.srf[1] = K_eff;
						sig = q4_emit_tpc(b, e->k_va[K_ATTN_CAUSAL_SOFTMAX], &td, M_tile, 1, 0, 24, &sig, 1);

						struct mme_gemm_cfg m_pv = make_mme(M_tile, Q4_ATTN_HD, K_eff,
										    MME_DT_BF16, false, s_S, s_V, s_O);
						sig = q4_emit_mme(b, &m_pv, &sig, 1);

						memset(&td, 0, sizeof(td));
						gd2_tensor_nd(&td.tensor[0], s_O,     GD2_DT_BF16, Q4_ATTN_HD, M_tile, 1, 1);
						gd2_tensor_nd(&td.tensor[1], s->kq,   GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
						gd2_tensor_nd(&td.tensor[2], s->core, GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
						td.srf[0] = bi * T + qt;
						td.srf[1] = kvh;
						sig = q4_emit_tpc(b, e->k_va[K_ATTN_GATE_UNPACK], &td, qlen, 1, 0, 24, &sig, 1);
					}
				}
			}
		} else {
			/* 1D flattened [16 * N] register-resident online-softmax GQA Flash Attention -> 24-TPC balanced! */
			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s->z_gdn,   GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
			gd2_tensor_nd(&td.tensor[1], s->kq,      GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
			gd2_tensor_nd(&td.tensor[2], k_cache_va, GD2_DT_BF16, Q4_ATTN_HD, 2, (uint32_t)e->max_seq_len, (uint32_t)e->max_seqs);
			gd2_tensor_nd(&td.tensor[3], v_cache_va, GD2_DT_BF16, Q4_ATTN_HD, 2, (uint32_t)e->max_seq_len, (uint32_t)e->max_seqs);
			gd2_tensor_nd(&td.tensor[4], pos_va,     GD2_DT_INT32, N, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[5], sid_va,     GD2_DT_INT32, N, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[6], s->core,    GD2_DT_BF16, Q4_ATTN_HD, 16, N, 1);
			sig = q4_emit_tpc(b, e->k_va[K_GQA_FLASH_ATTN], &td, 16u * N, 1, 0, 24, &sig, 1);
		}
	}

	/* 4. k_fp8_rows: core [N, 4096] -> xq [N, 4096], xsc [N] */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->core, GD2_DT_BF16,  4096, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->xq,   GD2_DT_UINT8, 4096, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->xsc,  GD2_DT_FP32,  1, N, 1, 1);
	sig = q4_emit_tpc(b, e->k_va[K_FP8_ROWS], &td, N, 1, 0, 24, &sig, 1);

	/* 5. MME FP8: xq @ out_proj^T -> y_proj [N, 2048] */
	uint64_t ow8 = lw->is_full_attn ? lw->attn_o_w8 : lw->gdn_out_w8;
	uint64_t ows = lw->is_full_attn ? lw->attn_o_ws_eo : lw->gdn_out_ws_eo;
	struct mme_gemm_cfg m_out = make_mme(N, Q4_HIDDEN, 4096, MME_DT_FP8_143, true, s->xq, ow8, s->y_proj);
	sig = q4_emit_mme(b, &m_out, &sig, 1);

	/* 6. k_hc_inject_scaled: Hs += 2*sigmoid(ij/4) * (y_proj * xsc * ows) */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->Hs,     GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->y_proj, GD2_DT_BF16, Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->xsc,    GD2_DT_FP32, N, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[3], ows,       GD2_DT_FP32, Q4_HIDDEN, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[4], s->ij,     GD2_DT_BF16, 4, N, 1, 1);
	gd2_tensor_nd(&td.tensor[5], s->Hs,     GD2_DT_BF16, Q4_4H, N, 1, 1);
	int inj_sdim = (N >= 16) ? 1 : 0;
	return q4_emit_tpc(b, e->k_va[K_HC_INJECT_SCALED], &td, Q4_HIDDEN / 128, N, inj_sdim, 24, &sig, 1);
}

static struct q4_sig emit_attn_block(q4_engine_t *e, struct q4_builder *b,
				     int layer_idx, uint32_t B, uint32_t T,
				     bool reset_state, bool spec_rollback,
				     const struct ScratchAddrs *s, struct q4_sig dep)
{
	const struct q4_layer_weights *lw = &e->w.layer[layer_idx];
	uint64_t kva = lw->is_full_attn ? e->attn_k_va[lw->type_idx] : 0;
	uint64_t vva = lw->is_full_attn ? e->attn_v_va[lw->type_idx] : 0;
	/* Note: for MME Causal Flash Attention (reset_state && T>=64), k_attn_pack_kvh expects
	 * seq_id (0..max_seqs-1), NOT the 5-bank state slot! So pass e->io_seq_ids_b! */
	return emit_attn_block_ex(e, b, lw, kva, vva,
				  e->io_positions, e->io_seq_ids, e->io_seq_ids_b,
				  B, T, reset_state, spec_rollback, s, dep);
}

/* Emit MoE sub-block using 24-TPC FP8 GEMV (decode/verify/MTP, zero host sync, zero weight copy!) */
static struct q4_sig emit_moe_gemv_lw(q4_engine_t *e, struct q4_builder *b,
				      const struct q4_layer_weights *lw, uint32_t N,
				      const struct ScratchAddrs *s, struct q4_sig dep)
{
	uint32_t S = N * Q4_K1; /* N * 9 slots */
	struct gd2_tpc_desc td;

	/* 1. hc_m forward: Hs -> x [N, 2048], ij [N, 4] */
	struct q4_sig s_xm = emit_hc_fwd(e, b, &lw->hc_m, true, N, s->Hs, s, dep);

	/* 2. MME: x @ rsg^T -> rsg [N, 257] bf16 AND in parallel k_fp8_rows(x) on TPC! */
	struct mme_gemm_cfg m_rsg = make_mme(N, Q4_E_ALL, Q4_HIDDEN, MME_DT_BF16, true, s->x, lw->moe_rsg, s->rsg);
	struct q4_sig s_rsg = q4_emit_mme(b, &m_rsg, &s_xm, 1);

	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->x,   GD2_DT_BF16,  Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->xq,  GD2_DT_UINT8, Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->xsc, GD2_DT_FP32,  1, N, 1, 1);
	struct q4_sig s_xq = q4_emit_tpc_range(b, e->k_va[K_FP8_ROWS], &td, N, 1, 0, 12, 12, &s_xm, 1);

	/* 3. k_moe_route: rsg [N, 257] -> ids [N, 9], wts [N, 9] (on TPCs 0..11) */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->rsg, GD2_DT_BF16,  Q4_E_ALL, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->ids, GD2_DT_INT32, Q4_K1, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->wts, GD2_DT_FP32,  Q4_K1, N, 1, 1);
	struct q4_sig s_rt = q4_emit_tpc_range(b, e->k_va[K_MOE_ROUTE], &td, N, 1, 0, 0, 12, &s_rsg, 1);

	/* 4. k_fp8_moe_gemv (w13): 1D flattened [S * 4] across ALL 24 TPCs! */
	struct q4_sig w13_deps[2] = { s_rt, s_xq };
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->ids,       GD2_DT_INT32, Q4_K1, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->xq,        GD2_DT_UINT8, Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->xsc,       GD2_DT_FP32,  N, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[3], lw->moe_w13_T,GD2_DT_UINT8, 2 * Q4_MOE_INTER, Q4_HIDDEN, Q4_E_ALL, 1);
	gd2_tensor_nd(&td.tensor[4], lw->moe_s13,  GD2_DT_FP32,  2 * Q4_MOE_INTER, Q4_E_ALL, 1, 1);
	gd2_tensor_nd(&td.tensor[5], s->y13,       GD2_DT_FP32,  2 * Q4_MOE_INTER, S, 1, 1);
	td.srf[0] = 0u; /* per_slot_x = 0 */
	struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_FP8_MOE_GEMV], &td, S * 4u, 1, 0, 24, w13_deps, 2);

	/* 5. k_moe_silu_quant: y13 [S, 1024] -> h8 [S, 512], hsc [S] */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->y13, GD2_DT_FP32,  2 * Q4_MOE_INTER, S, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->h8,  GD2_DT_UINT8, Q4_MOE_INTER, S, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->hsc, GD2_DT_FP32,  1, S, 1, 1);
	sig = q4_emit_tpc(b, e->k_va[K_MOE_SILU_QUANT], &td, S, 1, 0, 24, &sig, 1);

	/* 6. k_fp8_moe_gemv (w2): 1D flattened [S * 8] across ALL 24 TPCs! */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->ids,      GD2_DT_INT32, Q4_K1, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->h8,       GD2_DT_UINT8, Q4_MOE_INTER, S, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->hsc,      GD2_DT_FP32,  S, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[3], lw->moe_w2_T,GD2_DT_UINT8, Q4_HIDDEN, Q4_MOE_INTER, Q4_E_ALL, 1);
	gd2_tensor_nd(&td.tensor[4], lw->moe_s2,  GD2_DT_FP32,  Q4_HIDDEN, Q4_E_ALL, 1, 1);
	gd2_tensor_nd(&td.tensor[5], s->y2,       GD2_DT_FP32,  Q4_HIDDEN, S, 1, 1);
	td.srf[0] = 1u; /* per_slot_x = 1 */
	sig = q4_emit_tpc(b, e->k_va[K_FP8_MOE_GEMV], &td, S * 8u, 1, 0, 24, &sig, 1);

	/* 7. k_moe_combine_inject: y2, wts, Hs, ij -> Hs in-place */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->y2,  GD2_DT_FP32, Q4_HIDDEN, S, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->wts, GD2_DT_FP32, Q4_K1, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->Hs,  GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[3], s->ij,  GD2_DT_BF16, 4, N, 1, 1);
	gd2_tensor_nd(&td.tensor[4], s->Hs,  GD2_DT_BF16, Q4_4H, N, 1, 1);
	int c_sdim = (N >= 16) ? 1 : 0;
	return q4_emit_tpc(b, e->k_va[K_MOE_COMBINE_INJECT], &td, Q4_HIDDEN / 128, N, c_sdim, 24, &sig, 1);
}

static struct q4_sig emit_moe_gemv(q4_engine_t *e, struct q4_builder *b,
				   int layer_idx, uint32_t N,
				   const struct ScratchAddrs *s, struct q4_sig dep)
{
	return emit_moe_gemv_lw(e, b, &e->w.layer[layer_idx], N, s, dep);
}

/* Emit final mixer -> lm_head MME (exact BF16 default, or 2x faster FP8 when GAUDI_OPEN_FP8_HEAD=1) -> argmax */
static struct q4_sig emit_head_argmax_to(q4_engine_t *e, struct q4_builder *b,
					 uint32_t N, uint64_t Hs_last_va, uint64_t tok_out_va,
					 const struct ScratchAddrs *s, struct q4_sig dep)
{
	struct q4_sig sig = emit_hc_fwd(e, b, &e->w.mixer, false, N, Hs_last_va, s, dep);

	struct gd2_tpc_desc td;
	if (e->use_fp8_head && e->w.mtp.lm_head_w8 && e->w.mtp.lm_head_ws_eo) {
		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], s->x,   GD2_DT_BF16,  Q4_HIDDEN, N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], s->xq,  GD2_DT_UINT8, Q4_HIDDEN, N, 1, 1);
		gd2_tensor_nd(&td.tensor[2], s->xsc, GD2_DT_FP32,  1, N, 1, 1);
		sig = q4_emit_tpc(b, e->k_va[K_FP8_ROWS], &td, N, 1, 0, 24, &sig, 1);

		struct mme_gemm_cfg m_lm = make_mme(N, Q4_VOCAB, Q4_HIDDEN, MME_DT_FP8_143, true,
						    s->xq, e->w.mtp.lm_head_w8, s->logits);
		sig = q4_emit_mme(b, &m_lm, &sig, 1);

		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], s->logits,              GD2_DT_BF16,  Q4_VOCAB, N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], e->w.mtp.lm_head_ws_eo, GD2_DT_FP32,  Q4_VOCAB, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[2], s->am_val,              GD2_DT_FP32,  64, 24, N, 1);
		gd2_tensor_nd(&td.tensor[3], s->am_idx,              GD2_DT_INT32, 64, 24, N, 1);
		td.srf[0] = 81u;
		sig = q4_emit_tpc(b, e->k_va[K_ARGMAX_P1_FP8], &td, 24, N, 0, 24, &sig, 1);
	} else {
		struct mme_gemm_cfg m_lm = make_mme(N, Q4_VOCAB, Q4_HIDDEN, MME_DT_BF16, true,
						    s->x, e->w.lm_head, s->logits);
		sig = q4_emit_mme(b, &m_lm, &sig, 1);

		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], s->logits, GD2_DT_BF16,  Q4_VOCAB, N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], s->am_val, GD2_DT_FP32,  64, 24, N, 1);
		gd2_tensor_nd(&td.tensor[2], s->am_idx, GD2_DT_INT32, 64, 24, N, 1);
		td.srf[0] = 81u;
		sig = q4_emit_tpc(b, e->k_va[K_ARGMAX_P1], &td, 24, N, 0, 24, &sig, 1);
	}

	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->am_val, GD2_DT_FP32,  64, 24, N, 1);
	gd2_tensor_nd(&td.tensor[1], s->am_idx, GD2_DT_INT32, 64, 24, N, 1);
	gd2_tensor_nd(&td.tensor[2], tok_out_va, GD2_DT_INT32, 64, N, 1, 1);
	td.srf[0] = 24u;
	return q4_emit_tpc(b, e->k_va[K_ARGMAX_P2], &td, N, 1, 0, 24, &sig, 1);
}

static struct q4_sig emit_head_argmax(q4_engine_t *e, struct q4_builder *b,
				      uint32_t B, uint64_t Hs_last_va,
				      const struct ScratchAddrs *s, struct q4_sig dep)
{
	return emit_head_argmax_to(e, b, B, Hs_last_va, e->io_tok_out, s, dep);
}

/* Emit MTP Pre-FC projection:
 *   e = fc_e(rms_norm_2048_w1p(embed(tok_va), pre_e_w1p))
 *   h = fc_h(rms_norm_8192_w1p(Hs_in_va, pre_h_w1p).view(4*N, 2048)).view(N, 8192)
 *   Hm_out_va = h + repeat_4(e) */
static struct q4_sig emit_mtp_pre_fc(q4_engine_t *e, struct q4_builder *b,
				     uint32_t N, uint64_t tok_va, uint32_t tok_stride,
				     uint64_t Hs_in_va, uint64_t e_scratch_va, uint64_t Hm_out_va,
				     const struct ScratchAddrs *s, struct q4_sig dep)
{
	struct gd2_tpc_desc td;
	/* 1. k_embed_norm -> s->x [N, 2048] */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], tok_va,              GD2_DT_INT32, tok_stride, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens,   GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
	gd2_tensor_nd(&td.tensor[2], e->w.mtp.pre_e_w1p,  GD2_DT_BF16,  Q4_HIDDEN, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[3], s->x,                GD2_DT_BF16,  Q4_HIDDEN, N, 1, 1);
	struct q4_sig s_en = q4_emit_tpc(b, e->k_va[K_EMBED_NORM], &td, N, 1, 0, 24, &dep, dep.target ? 1 : 0);

	/* 2. MME: s->x @ fc_e^T -> e_scratch_va [N, 2048] */
	struct mme_gemm_cfg m_fe = make_mme(N, Q4_HIDDEN, Q4_HIDDEN, MME_DT_BF16, true,
					    s->x, e->w.mtp.fc_e, e_scratch_va);
	struct q4_sig s_e = q4_emit_mme(b, &m_fe, &s_en, 1);

	/* 3. k_rms_norm_group(group_dim = 8192!): Hs_in_va [N, 8192] -> s->Hn [N, 8192] */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], Hs_in_va,           GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->w.mtp.pre_h_w1p, GD2_DT_BF16, Q4_4H, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->Hn,              GD2_DT_BF16, Q4_4H, N, 1, 1);
	td.srf[0] = Q4_4H; /* CRITICAL: MTP pre_fc_norm_hidden normalizes over ALL 8192 dims! */
	struct q4_sig s_hn = q4_emit_tpc(b, e->k_va[K_RMS_NORM_GROUP], &td, 1, N, 1, 24, &s_e, 1);

	/* 4. MME: s->Hn [4*N, 2048] @ fc_h^T -> s->up_out [4*N, 2048] (= [N, 8192]) */
	struct mme_gemm_cfg m_fh = make_mme(4u * N, Q4_HIDDEN, Q4_HIDDEN, MME_DT_BF16, true,
					    s->Hn, e->w.mtp.fc_h, s->up_out);
	struct q4_sig s_h = q4_emit_mme(b, &m_fh, &s_hn, 1);

	/* 5. k_mtp_fuse_add: Hm_out_va = s->up_out + repeat_4(e_scratch_va) */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->up_out,    GD2_DT_BF16, Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e_scratch_va, GD2_DT_BF16, Q4_HIDDEN, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], Hm_out_va,    GD2_DT_BF16, Q4_4H, N, 1, 1);
	int f_sdim = (N >= 16) ? 1 : 0;
	return q4_emit_tpc(b, e->k_va[K_MTP_FUSE_ADD], &td, Q4_HIDDEN / 128, N, f_sdim, 24, &s_h, 1);
}

/* Emit MTP mixer -> FP8 shared lm_head MME (2x faster!) -> FP8-scaled argmax -> tok_out_va [B, 64] i32 */
static struct q4_sig emit_mtp_head_argmax(q4_engine_t *e, struct q4_builder *b,
					  uint32_t B, uint64_t Hm_va, uint64_t tok_out_va,
					  const struct ScratchAddrs *s, struct q4_sig dep)
{
	/* 1. MTP hyper_connection_mixer -> s->x [B, 2048] */
	struct q4_sig sig = emit_hc_fwd(e, b, &e->w.mtp.mixer, false, B, Hm_va, s, dep);

	/* 2. k_fp8_rows: s->x [B, 2048] -> s->xq [B, 2048] FP8 */
	struct gd2_tpc_desc td;
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->x,   GD2_DT_BF16,  Q4_HIDDEN, B, 1, 1);
	gd2_tensor_nd(&td.tensor[1], s->xq,  GD2_DT_UINT8, Q4_HIDDEN, B, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->xsc, GD2_DT_FP32,  1, B, 1, 1);
	sig = q4_emit_tpc(b, e->k_va[K_FP8_ROWS], &td, B, 1, 0, 24, &sig, 1);

	/* 3. MME FP8: s->xq @ lm_head_w8^T -> s->logits [B, 248320] bf16 (in SRAM!) */
	struct mme_gemm_cfg m_lm = make_mme(B, Q4_VOCAB, Q4_HIDDEN, MME_DT_FP8_143, true,
					    s->xq, e->w.mtp.lm_head_w8, s->logits);
	sig = q4_emit_mme(b, &m_lm, &sig, 1);

	/* 4. k_argmax_p1_fp8 across 24 TPCs */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->logits,              GD2_DT_BF16,  Q4_VOCAB, B, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->w.mtp.lm_head_ws_eo, GD2_DT_FP32,  Q4_VOCAB, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s->am_val,              GD2_DT_FP32,  64, 24, B, 1);
	gd2_tensor_nd(&td.tensor[3], s->am_idx,              GD2_DT_INT32, 64, 24, B, 1);
	td.srf[0] = 81u;
	sig = q4_emit_tpc(b, e->k_va[K_ARGMAX_P1_FP8], &td, 24, B, 0, 24, &sig, 1);

	/* 5. k_argmax_p2 -> tok_out_va [B, 64] i32 */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s->am_val,  GD2_DT_FP32,  64, 24, B, 1);
	gd2_tensor_nd(&td.tensor[1], s->am_idx,  GD2_DT_INT32, 64, 24, B, 1);
	gd2_tensor_nd(&td.tensor[2], tok_out_va, GD2_DT_INT32, 64, B, 1, 1);
	td.srf[0] = 24u;
	return q4_emit_tpc(b, e->k_va[K_ARGMAX_P2], &td, B, 1, 0, 24, &sig, 1);
}

/* ============================================================================
 * Public Engine Lifecycle
 * ============================================================================ */

q4_engine_t *q4_engine_create(const char *model_dir,
			      const char *kernels_dir,
			      int max_seqs,
			      int max_seq_len)
{
	q4_engine_t *e = new q4_engine_t();
	memset(&e->dev, 0, sizeof(e->dev));
	e->max_seqs = max_seqs;
	e->max_seq_len = max_seq_len;
	const char *env_fp8h = getenv("GAUDI_OPEN_FP8_HEAD");
	e->use_fp8_head = (env_fp8h && strcmp(env_fp8h, "1") == 0);

	if (gd2_open(&e->dev, NULL)) {
		fprintf(stderr, "q4_engine: gd2_open failed\n");
		delete e;
		return nullptr;
	}
	e->sram_va = e->dev.ip.sram_base_address;

	/* Allocate 72 GiB HBM arena (fits 38 GB weights + caches + prefill scratch + .gplan CBs) */
	e->dram_size = 72ull << 30;
	if (e->dram_size > e->dev.ip.dram_size - (2ull << 30))
		e->dram_size = (e->dev.ip.dram_size - (2ull << 30)) & ~((1ull << 30) - 1ull);
	if (gd2_dram_alloc(&e->dev, e->dram_size, &e->dram_hdl) ||
	    gd2_dram_map(&e->dev, e->dram_hdl, &e->dram_va)) {
		fprintf(stderr, "q4_engine: HBM alloc (%llu GiB) failed\n",
			(unsigned long long)(e->dram_size >> 30));
		gd2_close(&e->dev);
		delete e;
		return nullptr;
	}

	e->dma_size = 64u << 20; /* 64 MB pinned host staging buffer */
	if (posix_memalign(&e->pdma_cb_host, 4096, 4096) ||
	    posix_memalign(&e->prefill_kick_host, 4096, 4096) ||
	    posix_memalign(&e->dma_host, 4096, e->dma_size) ||
	    gd2_host_map(&e->dev, e->pdma_cb_host, 4096, &e->pdma_cb_va) ||
	    gd2_host_map(&e->dev, e->prefill_kick_host, 4096, &e->prefill_kick_va) ||
	    gd2_host_map(&e->dev, e->dma_host, e->dma_size, &e->dma_va)) {
		fprintf(stderr, "q4_engine: host DMA map failed\n");
		q4_engine_destroy(e);
		return nullptr;
	}

	/* Clear all SOBs we might ever touch once at startup */
	if (q4_clear_sobs_now(&e->dev, e->pdma_cb_host, e->pdma_cb_va,
			      e->dev.sm0.first_available_sync_object, Q4_MAX_SOBS)) {
		fprintf(stderr, "q4_engine: initial SOB clear failed\n");
		q4_engine_destroy(e);
		return nullptr;
	}

	uint64_t hbm_cur = e->dram_va;
	uint64_t hbm_end = e->dram_va + e->dram_size;

	/* 1. Upload all 22 open TPC kernel binaries into first 1 MB of HBM */
	for (int k = 0; k < K_COUNT; k++) {
		char path[512];
		snprintf(path, sizeof(path), "%s/%s.bin", kernels_dir, kKernelNames[k]);
		FILE *f = fopen(path, "rb");
		if (!f) { perror(path); q4_engine_destroy(e); return nullptr; }
		fseek(f, 0, SEEK_END);
		size_t sz = (size_t)ftell(f);
		fseek(f, 0, SEEK_SET);
		std::vector<uint8_t> buf((sz + 255u) & ~255u, 0);
		if (fread(buf.data(), 1, sz, f) != sz) { fclose(f); q4_engine_destroy(e); return nullptr; }
		fclose(f);
		uint64_t va = bump_alloc(&hbm_cur, hbm_end, (buf.size() + 4095u) & ~4095u);
		if (pdma_h2d(e, buf.data(), va, buf.size())) { q4_engine_destroy(e); return nullptr; }
		e->k_va[k] = va;
	}

	/* 2. Build & upload partial RoPE cos/sin tables [max_seq_len, 64] BF16 */
	{
		std::vector<uint16_t> cos_t((size_t)max_seq_len * 64);
		std::vector<uint16_t> sin_t((size_t)max_seq_len * 64);
		for (int p = 0; p < max_seq_len; p++) {
			for (int d = 0; d < 32; d++) {
				double freq = (double)p / pow(10000000.0, (double)(2 * d) / 64.0);
				uint16_t c = f32_to_bf16((float)cos(freq));
				uint16_t sn = f32_to_bf16((float)sin(freq));
				cos_t[(size_t)p * 64 + d]      = c;
				cos_t[(size_t)p * 64 + 32 + d] = c;
				sin_t[(size_t)p * 64 + d]      = sn;
				sin_t[(size_t)p * 64 + 32 + d] = sn;
			}
		}
		e->cos_tab_va = bump_alloc(&hbm_cur, hbm_end, cos_t.size() * 2);
		e->sin_tab_va = bump_alloc(&hbm_cur, hbm_end, sin_t.size() * 2);
		if (pdma_h2d(e, cos_t.data(), e->cos_tab_va, cos_t.size() * 2) ||
		    pdma_h2d(e, sin_t.data(), e->sin_tab_va, sin_t.size() * 2)) {
			q4_engine_destroy(e);
			return nullptr;
		}
	}

	/* 3. Load all Qwen4-35B-A3B-FP8 weights directly from safetensors -> HBM */
	hbm_cur = (hbm_cur + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull);
	if (q4_load_weights(&e->dev, model_dir, hbm_cur, hbm_end - hbm_cur,
			    e->pdma_cb_host, e->pdma_cb_va,
			    e->dma_host, e->dma_va, e->dma_size,
			    &e->w, &e->load_sec)) {
		q4_engine_destroy(e);
		return nullptr;
	}
	hbm_cur += (e->w.hbm_used_bytes + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull);

	/* 4. Allocate KV / GDN SSM / GDN Conv / PLE Conv caches in HBM (5-bank zero-copy spec pool) */
	e->num_state_slots = max_seqs * Q4_STATE_BANKS;
	e->seq_bank.assign((size_t)max_seqs, 0);
	uint64_t kv_start = hbm_cur;
	e->ple_conv_cache_va = bump_alloc(&hbm_cur, hbm_end, (size_t)e->num_state_slots * 9 * Q4_4H * 2);
	for (int i = 0; i < 30; i++) {
		e->gdn_conv_va[i] = bump_alloc(&hbm_cur, hbm_end, (size_t)e->num_state_slots * 3 * Q4_GDN_CONV_DIM * 2);
		e->gdn_ssm_va[i]  = bump_alloc(&hbm_cur, hbm_end, (size_t)e->num_state_slots * 32 * 128 * 128 * 2);
	}
	for (int i = 0; i < 10; i++) {
		e->attn_k_va[i] = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * max_seq_len * 2 * 256 * 2);
		e->attn_v_va[i] = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * max_seq_len * 2 * 256 * 2);
	}
	if (e->w.mtp.loaded) {
		e->mtp_k_va = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * max_seq_len * 2 * 256 * 2);
		e->mtp_v_va = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * max_seq_len * 2 * 256 * 2);
	}
	e->kv_total_bytes = hbm_cur - kv_start;

	/* 5. Allocate fixed HBM I/O & prefill scratch buffers */
	const size_t MAX_P = 4096;
	const size_t MAX_S = MAX_P * Q4_K1;
	e->io_tok_ids    = bump_alloc(&hbm_cur, hbm_end, MAX_P * 4);
	e->io_positions  = bump_alloc(&hbm_cur, hbm_end, MAX_P * 4);
	e->io_seq_ids    = bump_alloc(&hbm_cur, hbm_end, MAX_P * 4);
	e->io_seq_slots  = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * 4 + 256);
	e->io_dst_slots  = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * 4 * 4 + 256);
	e->io_seq_ids_b  = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * 4 + 256);
	e->io_p2_pos     = bump_alloc(&hbm_cur, hbm_end, 256);
	e->io_p3_pos     = bump_alloc(&hbm_cur, hbm_end, 256);
	e->io_ple_codes  = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_HIDDEN);
	e->io_tok_out    = bump_alloc(&hbm_cur, hbm_end, (size_t)max_seqs * 64 * 4);
	e->io_mtp_ret_base  = bump_alloc(&hbm_cur, hbm_end, 0x10000ull);
	e->io_n_acc         = e->io_mtp_ret_base + 0x0000ull;
	e->io_ver_toks      = e->io_mtp_ret_base + 0x0100ull;
	e->io_draft_toks[0] = e->io_mtp_ret_base + 0x2100ull;
	e->io_draft_toks[1] = e->io_mtp_ret_base + 0x4100ull;
	e->io_draft_toks[2] = e->io_mtp_ret_base + 0x6100ull;

	e->p_Hs          = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_4H * 2);
	e->p_Hn          = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_4H * 2);
	e->p_z_hc        = bump_alloc(&hbm_cur, hbm_end, MAX_P * 260 * 2);
	e->p_down_act    = bump_alloc(&hbm_cur, hbm_end, MAX_P * 256 * 2);
	e->p_ij          = bump_alloc(&hbm_cur, hbm_end, MAX_P * 4 * 2);
	e->p_up_out      = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_4H * 2);
	e->p_x           = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_HIDDEN * 2);
	e->p_xq          = bump_alloc(&hbm_cur, hbm_end, MAX_P * 4096);
	e->p_xsc         = bump_alloc(&hbm_cur, hbm_end, MAX_P * 4);
	e->p_raw         = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_GDN_IN_DIM * 2);
	e->p_ple_val     = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_HIDDEN * 2);
	e->p_qkv_conv    = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_GDN_CONV_DIM * 2);
	e->p_z_gdn       = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_GDN_VAL_DIM * 2);
	e->p_dec         = bump_alloc(&hbm_cur, hbm_end, MAX_P * 32 * 4);
	e->p_bt          = bump_alloc(&hbm_cur, hbm_end, MAX_P * 32 * 4);
	e->p_kq          = bump_alloc(&hbm_cur, hbm_end, MAX_P * 16 * 2 * 128 * 2);
	e->p_kdq         = bump_alloc(&hbm_cur, hbm_end, MAX_P * 16 * 4);
	e->p_core        = bump_alloc(&hbm_cur, hbm_end, MAX_P * 4096 * 2);
	e->p_y_proj      = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_HIDDEN * 2);
	e->p_rsg         = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_E_ALL * 2);
	e->p_ids         = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_K1 * 4);
	e->p_wts         = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_K1 * 4);
	e->p_src_tok     = bump_alloc(&hbm_cur, hbm_end, MAX_S * 4);
	e->p_exp_grp     = bump_alloc(&hbm_cur, hbm_end, MAX_S * 4);
	e->p_tok_map     = bump_alloc(&hbm_cur, hbm_end, MAX_P * Q4_K1 * 4);
	e->p_xq_grp      = bump_alloc(&hbm_cur, hbm_end, MAX_S * Q4_HIDDEN);
	e->p_xsc_grp     = bump_alloc(&hbm_cur, hbm_end, MAX_S * 4);
	e->p_gu_grp      = bump_alloc(&hbm_cur, hbm_end, MAX_S * 2 * Q4_MOE_INTER * 2);
	e->p_h8_grp      = bump_alloc(&hbm_cur, hbm_end, MAX_S * Q4_MOE_INTER);
	e->p_hsc_grp     = bump_alloc(&hbm_cur, hbm_end, MAX_S * 4);
	e->p_y2_grp      = bump_alloc(&hbm_cur, hbm_end, MAX_S * Q4_HIDDEN * 2);

	/* 6. Reserve HBM arena for compiled .gplan CBs (2 MB per queue = 52 MB per plan) */
	const uint32_t CB_STRIDE = 2u << 20;
	e->prefill_cb_va   = bump_alloc(&hbm_cur, hbm_end, (size_t)Q4_NUM_QUEUES * CB_STRIDE);
	e->gplan_arena_va  = hbm_cur;
	e->gplan_arena_cur = hbm_cur;
	e->gplan_arena_end = hbm_end;

	if (q4_builder_init(&e->builder, &e->dev, CB_STRIDE) ||
	    q4_builder_init(&e->parta_builder, &e->dev, 512u << 10)) {
		q4_engine_destroy(e);
		return nullptr;
	}

	printf("[q4_engine] Initialized: weights=%.2f GB, KV/SSM=%.2f GB, free HBM=%.2f GB (0 SynapseAI!)\n",
	       (double)e->w.hbm_used_bytes / 1e9,
	       (double)e->kv_total_bytes / 1e9,
	       (double)(hbm_end - hbm_cur) / 1e9);
	return e;
}

void q4_engine_destroy(q4_engine_t *e)
{
	if (!e) return;
	for (auto &kv : e->decode_plans)
		q4_gplan_destroy(&e->dev, &kv.second);
	e->decode_plans.clear();
	for (auto &kv : e->decode_parta)
		for (auto &p : kv.second)
			q4_gplan_destroy(&e->dev, &p);
	e->decode_parta.clear();
	for (auto &kv : e->prefill_parta)
		for (auto &p : kv.second)
			q4_gplan_destroy(&e->dev, &p);
	e->prefill_parta.clear();
	for (auto &kv : e->mtp_plans)
		q4_gplan_destroy(&e->dev, &kv.second);
	e->mtp_plans.clear();
	q4_builder_destroy(&e->parta_builder);
	q4_builder_destroy(&e->builder);
	q4_weights_destroy(&e->w);
	if (e->pdma_cb_va)      gd2_unmap(&e->dev, e->pdma_cb_va);
	if (e->prefill_kick_va) gd2_unmap(&e->dev, e->prefill_kick_va);
	if (e->dma_va)          gd2_unmap(&e->dev, e->dma_va);
	free(e->pdma_cb_host);
	free(e->prefill_kick_host);
	free(e->dma_host);
	if (e->dram_va)  gd2_unmap(&e->dev, e->dram_va);
	if (e->dram_hdl) gd2_dram_free(&e->dev, e->dram_hdl);
	gd2_close(&e->dev);
	delete e;
}

void q4_engine_get_stats(const q4_engine_t *e, struct q4_engine_stats *out)
{
	memset(out, 0, sizeof(*out));
	out->load_sec = e->load_sec;
	out->hbm_weights_gb = (double)e->w.hbm_used_bytes / 1e9;
	out->hbm_kv_gb = (double)e->kv_total_bytes / 1e9;
	out->last_plan_sobs = e->last_plan_sobs;
	out->last_plan_mme_ops = e->last_plan_mme_ops;
	out->last_plan_tpc_launches = e->last_plan_tpc_launches;
	out->last_step_us = e->last_step_us;
}

/* ============================================================================
 * AOT Whole-Step Decode .gplan Compilation & Execution (ONE CS for all 40 layers!)
 * ============================================================================ */

double q4_engine_compile_decode(q4_engine_t *e, int B)
{
	if (B > 16) {
		/* For large decode batches (B > 16, e.g. B=32): pre-compile 40 compact PartA .gplan layers in HBM
		 * and execute MoE via pipelined 4-DCORE MME Grouped MoE in 48 MB SRAM (deduplicates active experts!). */
		if (e->decode_parta.count(B))
			return 0.0;
		double t0 = gd2_now();
		struct ScratchAddrs s = decode_sram_addrs(e->sram_va);
		s.ids = e->p_ids; /* only tiny [B, 9] i32 = 1.15 KB goes to HBM for PDMA D2H readback! */
		struct q4_builder *b = &e->parta_builder;
		std::vector<struct q4_gplan> parts(Q4_NUM_LAYERS);
		uint32_t tot_mme = 0, tot_tpc = 0;

		for (int l = 0; l < Q4_NUM_LAYERS; l++) {
			const struct q4_layer_weights *lw = &e->w.layer[l];
			q4_builder_reset(b);
			struct q4_sig sig = {0, 0};
			struct gd2_tpc_desc td;
			if (l == 0) {
				memset(&td, 0, sizeof(td));
				gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, (uint32_t)B, 1, 1, 1);
				gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
				gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, (uint32_t)B, 1, 1);
				sig = q4_emit_tpc(b, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, (uint32_t)B, 1, 24, nullptr, 0);
			}
			if (l == Q4_PLE_LAYER)
				sig = emit_ple(e, b, (uint32_t)B, 1, false, false, &s, sig);
			sig = emit_attn_block(e, b, l, (uint32_t)B, 1, false, false, &s, sig);

			struct q4_sig s_xm = emit_hc_fwd(e, b, &lw->hc_m, true, (uint32_t)B, s.Hs, &s, sig);
			struct mme_gemm_cfg m_rsg = make_mme((uint32_t)B, Q4_E_ALL, Q4_HIDDEN, MME_DT_BF16, true,
							     s.x, lw->moe_rsg, s.rsg);
			struct q4_sig s_rsg = q4_emit_mme(b, &m_rsg, &s_xm, 1);

			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s.x,   GD2_DT_BF16,  Q4_HIDDEN, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[1], s.xq,  GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[2], s.xsc, GD2_DT_FP32,  1, (uint32_t)B, 1, 1);
			struct q4_sig s_xq = q4_emit_tpc_range(b, e->k_va[K_FP8_ROWS], &td, (uint32_t)B, 1, 0, 12, 12, &s_xm, 1);

			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s.rsg, GD2_DT_BF16,  Q4_E_ALL, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[1], s.ids, GD2_DT_INT32, Q4_K1, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[2], s.wts, GD2_DT_FP32,  Q4_K1, (uint32_t)B, 1, 1);
			struct q4_sig s_rt = q4_emit_tpc_range(b, e->k_va[K_MOE_ROUTE], &td, (uint32_t)B, 1, 0, 0, 12, &s_rsg, 1);

			struct q4_sig deps[2] = { s_rt, s_xq };
			uint64_t pva = bump_alloc(&e->gplan_arena_cur, e->gplan_arena_end,
						  (size_t)Q4_NUM_QUEUES * b->cb_stride);
			if (q4_builder_finalize(b, deps, 2, pva,
						e->pdma_cb_host, e->pdma_cb_va,
						e->dma_host, e->dma_va, e->dma_size, &parts[l])) {
				fprintf(stderr, "q4_engine_compile_decode(B=%d, L=%d): finalize failed\n", B, l);
				abort();
			}
			tot_mme += parts[l].n_mme_ops;
			tot_tpc += parts[l].n_tpc_launches;
		}
		e->decode_parta[B] = std::move(parts);
		double ms = (gd2_now() - t0) * 1e3;
		printf("[gaudi-ir] Compiled Decode PartA .gplan B=%d (40L + 4-DCORE MME Grouped MoE) in %.1f ms: %u MME ops, %u TPC launches\n",
		       B, ms, tot_mme, tot_tpc);
		return ms;
	}

	if (e->decode_plans.count(B))
		return 0.0;
	double t0 = gd2_now();
	struct q4_builder *b = &e->builder;
	q4_builder_reset(b);
	struct ScratchAddrs s = decode_sram_addrs(e->sram_va);

	/* 0. k_embed_rep4: io_tok_ids [B] -> s.Hs [B, 8192] */
	struct gd2_tpc_desc td;
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, (uint32_t)B, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, (uint32_t)B, 1, 1);
	struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, (uint32_t)B,
					(B >= 16) ? 1 : 0, 24, nullptr, 0);

	/* 1..40. All 40 decoder layers chained via CP-native SOB -> Monitor -> Fence in SRAM! */
	for (int l = 0; l < Q4_NUM_LAYERS; l++) {
		if (l == Q4_PLE_LAYER)
			sig = emit_ple(e, b, (uint32_t)B, 1, false, false, &s, sig);
		sig = emit_attn_block(e, b, l, (uint32_t)B, 1, false, false, &s, sig);
		sig = emit_moe_gemv(e, b, l, (uint32_t)B, &s, sig);
	}

	/* Final mixer -> lm_head MME -> argmax -> io_tok_out */
	sig = emit_head_argmax(e, b, (uint32_t)B, s.Hs, &s, sig);

	uint64_t plan_va = bump_alloc(&e->gplan_arena_cur, e->gplan_arena_end,
				      (size_t)Q4_NUM_QUEUES * b->cb_stride);
	struct q4_gplan plan;
	if (q4_builder_finalize(b, &sig, 1, plan_va,
				e->pdma_cb_host, e->pdma_cb_va,
				e->dma_host, e->dma_va, e->dma_size, &plan)) {
		fprintf(stderr, "q4_engine_compile_decode(B=%d): finalize failed\n", B);
		abort();
	}
	e->decode_plans[B] = plan;
	e->last_plan_sobs = plan.n_sobs_used;
	e->last_plan_mme_ops = plan.n_mme_ops;
	e->last_plan_tpc_launches = plan.n_tpc_launches;

	double ms = (gd2_now() - t0) * 1e3;
	printf("[gaudi-ir] Compiled Decode .gplan B=%d in %.1f ms: %u SOBs, %u MME ops, %u TPC launches, %u HW queues (1 CS/step!)\n",
	       B, ms, plan.n_sobs_used, plan.n_mme_ops, plan.n_tpc_launches, plan.n_chunks);
	return ms;
}

int q4_engine_decode_step(q4_engine_t *e,
			  int B,
			  const int64_t *tokens,
			  const int64_t *prev_tokens,
			  const int32_t *positions,
			  const int32_t *seq_ids,
			  int32_t *out_next_tokens,
			  double *step_us_out)
{
	if (B > 16) {
		if (!e->decode_parta.count(B))
			q4_engine_compile_decode(e, B);
	} else {
		if (!e->decode_plans.count(B))
			q4_engine_compile_decode(e, B);
	}

	double t_st0 = gd2_now();
	/* 1. Prepare tiny runtime inputs in host DMA staging buffer and upload via 1 multi-DMA CB! */
	uint8_t *st = (uint8_t *)e->dma_host;
	int32_t *h_tok  = (int32_t *)(st + 0x0000);
	int32_t *h_pos  = (int32_t *)(st + 0x1000);
	int32_t *h_sid  = (int32_t *)(st + 0x2000);
	int32_t *h_slot = (int32_t *)(st + 0x3000);
	uint8_t *h_ple  = (uint8_t *)(st + 0x4000);

	for (int b = 0; b < B; b++) {
		h_tok[b]  = (int32_t)tokens[b];
		h_pos[b]  = positions[b];
		h_sid[b]  = seq_ids[b];
		h_slot[b] = seq_ids[b] * Q4_STATE_BANKS + e->seq_bank[seq_ids[b]];
		q4_ple_gather(&e->w.ple_host, &tokens[b], 1, &prev_tokens[b * 2], 2,
			      h_ple + (size_t)b * Q4_HIDDEN);
	}
	double t_ple = (gd2_now() - t_st0) * 1e6;
	/* Single PDMA_0_0 CB uploads all runtime arrays in ~5 us! */
	double t_h2d0 = gd2_now();
	{
		uint32_t b4 = ((uint32_t)(B * 4) + 63u) & ~63u;
		uint32_t bp = ((uint32_t)(B * Q4_HIDDEN) + 63u) & ~63u;
		struct gd2_cb cb;
		gd2_cb_init(&cb, e->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x0000, e->io_tok_ids,   b4, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x1000, e->io_positions, b4, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x2000, e->io_seq_ids,   b4, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x3000, e->io_seq_slots, b4, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x4000, e->io_ple_codes, bp, 0, true,  true);
		if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&cb), 5000000))
			return -1;
	}
	double t_h2d = (gd2_now() - t_h2d0) * 1e6;

	/* 2. Execute! */
	double us = 0.0;
	e->last_xsc_va = decode_sram_addrs(e->sram_va).xsc;
	if (B <= 16) {
		const struct q4_gplan &plan = e->decode_plans[B];
		if (q4_gplan_exec(&e->dev, &plan, 10, &us))
			return -2;
	} else {
		/* Pre-compiled PartA + 4-DCORE MME Grouped MoE in 48 MB SRAM (deduplicates active experts!) */
		double t_g0 = gd2_now();
		const auto &parta = e->decode_parta[B];
		struct ScratchAddrs s = decode_sram_addrs(e->sram_va);
		s.ids = e->p_ids;
		const uint64_t s_gu_grp  = s.y13;                     /* 590 KB in SRAM */
		const uint64_t s_xq_grp  = e->sram_va + 0x0B00000ull; /* 590 KB in SRAM */
		const uint64_t s_xsc_grp = e->sram_va + 0x0BE0000ull; /*   2 KB in SRAM */
		const uint64_t s_h8_grp  = s.h8;                      /* 148 KB in SRAM */
		const uint64_t s_hsc_grp = s.hsc;                     /*   2 KB in SRAM */
		const uint64_t s_y2_grp  = s.y2;                      /* 1.2 MB in SRAM */

		const int S = B * Q4_K1;
		int32_t h_ids[512], h_src_tok[512], h_exp_grp[512], h_tok_map[512];
		int exp_cnt[Q4_E_ALL], exp_off[Q4_E_ALL], exp_cur[Q4_E_ALL];
		struct mme_gemm_cfg w13_cfgs[Q4_E_ALL], w2_cfgs[Q4_E_ALL];
		struct q4_builder *b = &e->builder;
		uint32_t sbytes = ((uint32_t)((size_t)S * 4) + 63u) & ~63u;

		for (int l = 0; l < Q4_NUM_LAYERS; l++) {
			const struct q4_layer_weights *lw = &e->w.layer[l];
			if (q4_gplan_exec(&e->dev, &parta[l], 10, nullptr))
				return -2;
			if (pdma_d2h(e, e->p_ids, h_ids, (size_t)S * 4))
				return -21;
			memset(exp_cnt, 0, sizeof(exp_cnt));
			for (int i = 0; i < S; i++) {
				int eid = h_ids[i];
				if (eid < 0 || eid >= Q4_E_ALL) {
					fprintf(stderr, "ERROR decode B=%d layer=%d i=%d/%d bad eid=%d (0x%x)\n",
						B, l, i, S, eid, (unsigned)eid);
					return -23;
				}
				exp_cnt[eid]++;
			}
			int running = 0;
			for (int ei = 0; ei < Q4_E_ALL; ei++) {
				exp_off[ei] = running;
				exp_cur[ei] = running;
				running += exp_cnt[ei];
			}
			for (int i = 0; i < S; i++) {
				int ei = h_ids[i];
				int g = exp_cur[ei]++;
				h_src_tok[g] = i / Q4_K1;
				h_exp_grp[g] = ei;
				h_tok_map[i] = g;
			}
			uint8_t *dst_h = (uint8_t *)e->dma_host;
			memcpy(dst_h,              h_src_tok, (size_t)S * 4);
			memcpy(dst_h + sbytes,     h_exp_grp, (size_t)S * 4);
			memcpy(dst_h + 2 * sbytes, h_tok_map, (size_t)S * 4);
			{
				struct gd2_cb pcb;
				gd2_cb_init(&pcb, e->pdma_cb_host, 4096);
				gd2_pk_lin_dma(&pcb, e->dma_va,              e->p_src_tok, sbytes, 0, false, false);
				gd2_pk_lin_dma(&pcb, e->dma_va + sbytes,     e->p_exp_grp, sbytes, 0, false, false);
				gd2_pk_lin_dma(&pcb, e->dma_va + 2 * sbytes, e->p_tok_map, sbytes, 0, true,  true);
				if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&pcb), 5000000))
					return -22;
			}

			q4_builder_reset(b);
			struct gd2_tpc_desc td;
			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s.xq,         GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[1], s.xsc,        GD2_DT_FP32,  (uint32_t)B, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[2], e->p_src_tok, GD2_DT_INT32, (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[3], s_xq_grp,     GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[4], s_xsc_grp,    GD2_DT_FP32,  1, (uint32_t)S, 1, 1);
			struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_GATHER], &td, (uint32_t)S, 1, 0, 24, nullptr, 0);

			int n_act = 0;
			for (int ei = 0; ei < Q4_E_ALL; ei++) {
				if (exp_cnt[ei] == 0) continue;
				uint32_t M = (uint32_t)exp_cnt[ei];
				uint64_t off = (uint64_t)exp_off[ei];
				w13_cfgs[n_act] = make_mme(
					M, 2 * Q4_MOE_INTER, Q4_HIDDEN, MME_DT_FP8_143, false,
					s_xq_grp + off * Q4_HIDDEN,
					lw->moe_w13_T + (uint64_t)ei * Q4_HIDDEN * (2 * Q4_MOE_INTER),
					s_gu_grp + off * (2 * Q4_MOE_INTER) * 2);
				w2_cfgs[n_act] = make_mme(
					M, Q4_HIDDEN, Q4_MOE_INTER, MME_DT_FP8_143, false,
					s_h8_grp + off * Q4_MOE_INTER,
					lw->moe_w2_T + (uint64_t)ei * Q4_MOE_INTER * Q4_HIDDEN,
					s_y2_grp + off * Q4_HIDDEN * 2);
				n_act++;
			}

			sig = q4_emit_mme_grouped(b, w13_cfgs, n_act, &sig, 1);

			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s_gu_grp,     GD2_DT_BF16,  2 * Q4_MOE_INTER, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[1], s_xsc_grp,    GD2_DT_FP32,  (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[2], e->p_exp_grp, GD2_DT_INT32, (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[3], lw->moe_s13_eo, GD2_DT_FP32, 2 * Q4_MOE_INTER, Q4_E_ALL, 1, 1);
			gd2_tensor_nd(&td.tensor[4], s_h8_grp,     GD2_DT_UINT8, Q4_MOE_INTER, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[5], s_hsc_grp,    GD2_DT_FP32,  1, (uint32_t)S, 1, 1);
			sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_SILU_Q], &td, (uint32_t)S, 1, 0, 24, &sig, 1);

			sig = q4_emit_mme_grouped(b, w2_cfgs, n_act, &sig, 1);

			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s_y2_grp,     GD2_DT_BF16,  Q4_HIDDEN, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[1], s_hsc_grp,    GD2_DT_FP32,  (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[2], lw->moe_s2_eo, GD2_DT_FP32, Q4_HIDDEN, Q4_E_ALL, 1, 1);
			gd2_tensor_nd(&td.tensor[3], e->p_tok_map, GD2_DT_INT32, Q4_K1, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[4], s.ids,        GD2_DT_INT32, Q4_K1, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[5], s.wts,        GD2_DT_FP32,  Q4_K1, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[6], s.Hs,         GD2_DT_BF16,  Q4_4H, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[7], s.ij,         GD2_DT_BF16,  4, (uint32_t)B, 1, 1);
			gd2_tensor_nd(&td.tensor[8], s.Hs,         GD2_DT_BF16,  Q4_4H, (uint32_t)B, 1, 1);
			sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_COMB_INJ], &td, Q4_HIDDEN / 128, (uint32_t)B, 1, 24, &sig, 1);

			if (l == Q4_NUM_LAYERS - 1)
				sig = emit_head_argmax(e, b, (uint32_t)B, s.Hs, &s, sig);

			struct q4_gplan planB;
			if (q4_builder_finalize_ex(b, &sig, 1, e->prefill_cb_va,
						   e->pdma_cb_host, e->pdma_cb_va,
						   e->dma_host, e->dma_va, e->dma_size,
						   e->prefill_kick_host, e->prefill_kick_va, &planB))
				return -23;
			int rcb = q4_gplan_exec(&e->dev, &planB, 10, nullptr);
			q4_gplan_destroy(&e->dev, &planB);
			if (rcb) return -24;
		}
		us = (gd2_now() - t_g0) * 1e6;
	}
	e->last_step_us = us;
	if (step_us_out) *step_us_out = us;

	/* 3. Read back B token IDs (B * 64 * 4 bytes) */
	double t_d2h0 = gd2_now();
	std::vector<int32_t> tmp((size_t)B * 64);
	if (pdma_d2h(e, e->io_tok_out, tmp.data(), tmp.size() * 4))
		return -3;
	double t_d2h = (gd2_now() - t_d2h0) * 1e6;
	static int prof_en = -1;
	if (prof_en < 0) prof_en = (getenv("Q4_PROFILE") != nullptr) ? 1 : 0;
	if (prof_en) {
		static int cnt = 0;
		if ((cnt++ % 32) == 0)
			printf("[PROF decode B=%d] ple=%.1fus h2d=%.1fus dev=%.1fus d2h=%.1fus\n",
			       B, t_ple, t_h2d, us, t_d2h);
	}
	for (int b = 0; b < B; b++)
		out_next_tokens[b] = tmp[(size_t)b * 64];
	return 0;
}

/* ============================================================================
 * Prefill Engine (4-DCORE MME Dense + Zero-Copy Exact-M MME Grouped MoE!)
 * ============================================================================ */

static int run_ephemeral_plan(q4_engine_t *e, struct q4_sig final_sig,
			      double *fin_ms_out = nullptr, double *exec_ms_out = nullptr,
			      uint32_t *mme_cb_sz_out = nullptr)
{
	double t0 = gd2_now();
	struct q4_gplan plan;
	if (q4_builder_finalize_ex(&e->builder, &final_sig, 1, e->prefill_cb_va,
				   e->pdma_cb_host, e->pdma_cb_va,
				   e->dma_host, e->dma_va, e->dma_size,
				   e->prefill_kick_host, e->prefill_kick_va, &plan))
		return -1;
	double t1 = gd2_now();
	double exec_us = 0.0;
	int rc = q4_gplan_exec(&e->dev, &plan, 30, &exec_us);
	if (fin_ms_out) *fin_ms_out += (t1 - t0) * 1e3;
	if (exec_ms_out) *exec_ms_out += exec_us * 1e-3;
	if (mme_cb_sz_out) *mme_cb_sz_out = plan.cb_size[0] + plan.cb_size[1];
	q4_gplan_destroy(&e->dev, &plan);
	return rc;
}

static int q4_engine_prefill_impl(q4_engine_t *e,
				  int B, int L,
				  const int64_t *tokens,
				  const uint16_t *embeds_bf16,
				  const int32_t *seq_ids,
				  int32_t *out_next_tokens,
				  double *prefill_us_out)
{
	double t0 = gd2_now();
	const int N = B * L;
	const int S = N * Q4_K1;
	struct ScratchAddrs s = prefill_hbm_addrs(e);
	e->last_xsc_va = s.xsc;

	/* 1. Upload prompt inputs + host-gathered PLE codes (reset state bank to 0 for each seq) */
	std::vector<int32_t> h_tok(N), h_pos(N), h_sid(N), h_slots(B);
	std::vector<uint8_t> h_ple((size_t)N * Q4_HIDDEN);
	for (int b = 0; b < B; b++) {
		e->seq_bank[seq_ids[b]] = 0;
		h_slots[b] = seq_ids[b] * Q4_STATE_BANKS;
		for (int t = 0; t < L; t++) {
			int idx = b * L + t;
			h_tok[idx] = (int32_t)tokens[idx];
			h_pos[idx] = t;
			h_sid[idx] = seq_ids[b];
		}
		q4_ple_gather(&e->w.ple_host, &tokens[(size_t)b * L], L, nullptr, 0,
			      h_ple.data() + (size_t)b * L * Q4_HIDDEN);
	}
	if (pdma_h2d(e, h_tok.data(),   e->io_tok_ids,   (size_t)N * 4) ||
	    pdma_h2d(e, h_pos.data(),   e->io_positions, (size_t)N * 4) ||
	    pdma_h2d(e, h_sid.data(),   e->io_seq_ids,   (size_t)N * 4) ||
	    pdma_h2d(e, h_slots.data(), e->io_seq_slots, (size_t)B * 4) ||
	    pdma_h2d(e, seq_ids,        e->io_seq_ids_b, (size_t)B * 4) ||
	    pdma_h2d(e, h_ple.data(),   e->io_ple_codes, h_ple.size()))
		return -1;

	/* If caller supplied pre-merged multimodal embeddings [N, 2048] BF16, upload them to s.x! */
	const bool use_embeds = (embeds_bf16 != nullptr);
	if (use_embeds) {
		if (pdma_h2d(e, embeds_bf16, s.x, (size_t)N * Q4_HIDDEN * 2))
			return -1;
	}

	struct q4_builder *b = &e->builder;

	/* Fast path for small prompts (N <= 64): run ALL 40 layers in ONE single CS using TPC FP8 MoE GEMV! */
	if (N <= 64) {
		q4_builder_reset(b);
		struct gd2_tpc_desc td;
		memset(&td, 0, sizeof(td));
		struct q4_sig sig;
		if (use_embeds) {
			gd2_tensor_nd(&td.tensor[0], s.x,  GD2_DT_BF16, Q4_HIDDEN, (uint32_t)N, 1, 1);
			gd2_tensor_nd(&td.tensor[1], s.Hs, GD2_DT_BF16, Q4_4H,     (uint32_t)N, 1, 1);
			sig = q4_emit_tpc(b, e->k_va[K_REP4_BF16], &td, Q4_HIDDEN / 128, (uint32_t)N,
					  (N >= 16) ? 1 : 0, 24, nullptr, 0);
		} else {
			gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, (uint32_t)N, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
			gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, (uint32_t)N, 1, 1);
			sig = q4_emit_tpc(b, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, (uint32_t)N,
					  (N >= 16) ? 1 : 0, 24, nullptr, 0);
		}
		for (int l = 0; l < Q4_NUM_LAYERS; l++) {
			if (l == Q4_PLE_LAYER)
				sig = emit_ple(e, b, (uint32_t)B, (uint32_t)L, true, false, &s, sig);
			sig = emit_attn_block(e, b, l, (uint32_t)B, (uint32_t)L, true, false, &s, sig);
			sig = emit_moe_gemv(e, b, l, (uint32_t)N, &s, sig);
		}
		if (B == 1) {
			uint64_t hs_last = s.Hs + (uint64_t)(L - 1) * Q4_4H * 2;
			sig = emit_head_argmax(e, b, 1, hs_last, &s, sig);
		}
		if (run_ephemeral_plan(e, sig))
			return -2;
		if (B > 1) {
			/* Copy last token row of each sequence into sram_va + 0 and run head + argmax */
			struct gd2_cb cb;
			gd2_cb_init(&cb, e->pdma_cb_host, 4096);
			for (int bi = 0; bi < B; bi++) {
				uint64_t src = s.Hs + (uint64_t)(bi * L + L - 1) * Q4_4H * 2;
				uint64_t dst = e->p_Hn + (uint64_t)bi * Q4_4H * 2;
				gd2_pk_lin_dma(&cb, src, dst, Q4_4H * 2, 0, false, false);
			}
			gd2_pk_nop(&cb, true, true);
			if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&cb), 5000000))
				return -3;
			q4_builder_reset(b);
			struct q4_sig zero_dep = {0, 0};
			sig = emit_head_argmax(e, b, (uint32_t)B, e->p_Hn, &s, zero_dep);
			if (run_ephemeral_plan(e, sig))
				return -4;
		}
	} else {
		/* Large prefill (N > 32, e.g. L=1024): Zero-Copy Exact-M 4-DCORE MME Grouped MoE! */
		std::vector<int32_t> h_ids(S), h_src_tok(S), h_exp_grp(S), h_tok_map(S);
		int exp_cnt[Q4_E_ALL], exp_off[Q4_E_ALL], exp_cur[Q4_E_ALL];
		std::vector<struct mme_gemm_cfg> w13_cfgs, w2_cfgs;
		w13_cfgs.reserve(Q4_E_ALL);
		w2_cfgs.reserve(Q4_E_ALL);

		double t_a_gdn = 0, t_a_attn = 0, t_cpu = 0, t_b_build = 0, t_b_fin = 0, t_b_exec = 0;
		uint32_t last_mme_cb = 0;
		uint64_t pkey = ((uint64_t)(use_embeds ? 1 : 0) << 48) | ((uint64_t)B << 16) | (uint64_t)L;
		/* Pre-compile & cache all 40 PartA .gplan layers for this (B, L) shape when HBM headroom permits! */
		bool use_cached_parta = false;
		if (e->prefill_parta.count(pkey)) {
			use_cached_parta = true;
		} else if (e->prefill_parta.size() < 12 &&
			   (e->gplan_arena_end - e->gplan_arena_cur) >= (uint64_t)Q4_NUM_LAYERS * Q4_NUM_QUEUES * e->parta_builder.cb_stride + (512ull << 20)) {
			double tc0 = gd2_now();
			struct q4_builder *pb = &e->parta_builder;
			std::vector<struct q4_gplan> parts(Q4_NUM_LAYERS);
			bool ok = true;
			for (int l = 0; l < Q4_NUM_LAYERS; l++) {
				const struct q4_layer_weights *lw = &e->w.layer[l];
				q4_builder_reset(pb);
				struct q4_sig sig = {0, 0};
				struct gd2_tpc_desc td;
				if (l == 0) {
					memset(&td, 0, sizeof(td));
					if (use_embeds) {
						gd2_tensor_nd(&td.tensor[0], s.x,  GD2_DT_BF16, Q4_HIDDEN, (uint32_t)N, 1, 1);
						gd2_tensor_nd(&td.tensor[1], s.Hs, GD2_DT_BF16, Q4_4H,     (uint32_t)N, 1, 1);
						sig = q4_emit_tpc(pb, e->k_va[K_REP4_BF16], &td, Q4_HIDDEN / 128, (uint32_t)N, 1, 24, nullptr, 0);
					} else {
						gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, (uint32_t)N, 1, 1, 1);
						gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
						gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, (uint32_t)N, 1, 1);
						sig = q4_emit_tpc(pb, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, (uint32_t)N, 1, 24, nullptr, 0);
					}
				}
				if (l == Q4_PLE_LAYER)
					sig = emit_ple(e, pb, (uint32_t)B, (uint32_t)L, true, false, &s, sig);
				sig = emit_attn_block(e, pb, l, (uint32_t)B, (uint32_t)L, true, false, &s, sig);
				struct q4_sig s_xm = emit_hc_fwd(e, pb, &lw->hc_m, true, (uint32_t)N, s.Hs, &s, sig);
				struct mme_gemm_cfg m_rsg = make_mme((uint32_t)N, Q4_E_ALL, Q4_HIDDEN, MME_DT_BF16, true,
								     s.x, lw->moe_rsg, s.rsg);
				struct q4_sig s_rsg = q4_emit_mme(pb, &m_rsg, &s_xm, 1);
				memset(&td, 0, sizeof(td));
				gd2_tensor_nd(&td.tensor[0], s.x,   GD2_DT_BF16,  Q4_HIDDEN, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[1], s.xq,  GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[2], s.xsc, GD2_DT_FP32,  1, (uint32_t)N, 1, 1);
				struct q4_sig s_xq = q4_emit_tpc_range(pb, e->k_va[K_FP8_ROWS], &td, (uint32_t)N, 1, 0, 12, 12, &s_xm, 1);
				memset(&td, 0, sizeof(td));
				gd2_tensor_nd(&td.tensor[0], s.rsg, GD2_DT_BF16,  Q4_E_ALL, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[1], s.ids, GD2_DT_INT32, Q4_K1, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[2], s.wts, GD2_DT_FP32,  Q4_K1, (uint32_t)N, 1, 1);
				struct q4_sig s_rt = q4_emit_tpc_range(pb, e->k_va[K_MOE_ROUTE], &td, (uint32_t)N, 1, 0, 0, 12, &s_rsg, 1);
				struct q4_sig a_deps[2] = { s_rt, s_xq };
				uint64_t pva = bump_alloc(&e->gplan_arena_cur, e->gplan_arena_end,
							  (size_t)Q4_NUM_QUEUES * pb->cb_stride);
				if (q4_builder_finalize(pb, a_deps, 2, pva,
							e->pdma_cb_host, e->pdma_cb_va,
							e->dma_host, e->dma_va, e->dma_size, &parts[l])) {
					ok = false;
					break;
				}
			}
			if (ok) {
				e->prefill_parta[pkey] = std::move(parts);
				use_cached_parta = true;
				if (getenv("Q4_PROFILE"))
					printf("[gaudi-ir] Cached Prefill PartA .gplan (B=%d, L=%d, 40L) in %.1f ms\n",
					       B, L, (gd2_now() - tc0) * 1e3);
			}
		}

		for (int l = 0; l < Q4_NUM_LAYERS; l++) {
			double tl0 = gd2_now();
			const struct q4_layer_weights *lw = &e->w.layer[l];
			struct gd2_tpc_desc td;
			struct q4_sig sig = {0, 0};

			if (use_cached_parta) {
				if (q4_gplan_exec(&e->dev, &e->prefill_parta[pkey][l], 30, nullptr))
					return -6;
			} else {
				q4_builder_reset(b);
				/* Part A: (embed on L0) -> (PLE on L1) -> Attn/GDN -> hc_m -> rsg MME -> route + fp8_rows */
				if (l == 0) {
					memset(&td, 0, sizeof(td));
					if (use_embeds) {
						gd2_tensor_nd(&td.tensor[0], s.x,  GD2_DT_BF16, Q4_HIDDEN, (uint32_t)N, 1, 1);
						gd2_tensor_nd(&td.tensor[1], s.Hs, GD2_DT_BF16, Q4_4H,     (uint32_t)N, 1, 1);
						sig = q4_emit_tpc(b, e->k_va[K_REP4_BF16], &td, Q4_HIDDEN / 128, (uint32_t)N, 1, 24, nullptr, 0);
					} else {
						gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, (uint32_t)N, 1, 1, 1);
						gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
						gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, (uint32_t)N, 1, 1);
						sig = q4_emit_tpc(b, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, (uint32_t)N, 1, 24, nullptr, 0);
					}
				}
				if (l == Q4_PLE_LAYER)
					sig = emit_ple(e, b, (uint32_t)B, (uint32_t)L, true, false, &s, sig);
				sig = emit_attn_block(e, b, l, (uint32_t)B, (uint32_t)L, true, false, &s, sig);

				struct q4_sig s_xm = emit_hc_fwd(e, b, &lw->hc_m, true, (uint32_t)N, s.Hs, &s, sig);
				struct mme_gemm_cfg m_rsg = make_mme((uint32_t)N, Q4_E_ALL, Q4_HIDDEN, MME_DT_BF16, true,
								     s.x, lw->moe_rsg, s.rsg);
				struct q4_sig s_rsg = q4_emit_mme(b, &m_rsg, &s_xm, 1);

				memset(&td, 0, sizeof(td));
				gd2_tensor_nd(&td.tensor[0], s.x,   GD2_DT_BF16,  Q4_HIDDEN, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[1], s.xq,  GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[2], s.xsc, GD2_DT_FP32,  1, (uint32_t)N, 1, 1);
				struct q4_sig s_xq = q4_emit_tpc_range(b, e->k_va[K_FP8_ROWS], &td, (uint32_t)N, 1, 0, 12, 12, &s_xm, 1);

				memset(&td, 0, sizeof(td));
				gd2_tensor_nd(&td.tensor[0], s.rsg, GD2_DT_BF16,  Q4_E_ALL, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[1], s.ids, GD2_DT_INT32, Q4_K1, (uint32_t)N, 1, 1);
				gd2_tensor_nd(&td.tensor[2], s.wts, GD2_DT_FP32,  Q4_K1, (uint32_t)N, 1, 1);
				struct q4_sig s_rt = q4_emit_tpc_range(b, e->k_va[K_MOE_ROUTE], &td, (uint32_t)N, 1, 0, 0, 12, &s_rsg, 1);

				struct q4_sig a_deps[2] = { s_rt, s_xq };
				struct q4_gplan planA;
				if (q4_builder_finalize_ex(b, a_deps, 2, e->prefill_cb_va,
							   e->pdma_cb_host, e->pdma_cb_va,
							   e->dma_host, e->dma_va, e->dma_size,
							   e->prefill_kick_host, e->prefill_kick_va, &planA))
					return -5;
				int rca = q4_gplan_exec(&e->dev, &planA, 30, nullptr);
				q4_gplan_destroy(&e->dev, &planA);
				if (rca) return -6;
			}
			double tl1 = gd2_now();
			if (lw->is_full_attn) t_a_attn += (tl1 - tl0) * 1e3;
			else t_a_gdn += (tl1 - tl0) * 1e3;

			/* Read back ids [N, 9] (36 KB for L=1024 -> ~5 us!) and exact-bucket by expert on CPU */
			if (pdma_d2h(e, s.ids, h_ids.data(), (size_t)S * 4))
				return -7;
			memset(exp_cnt, 0, sizeof(exp_cnt));
			for (int i = 0; i < S; i++) {
				int eid = h_ids[i];
				if (eid < 0 || eid >= Q4_E_ALL) {
					fprintf(stderr, "ERROR prefill B=%d L=%d layer=%d (full_attn=%d) i=%d/%d bad eid=%d (0x%x)\n",
						B, L, l, lw->is_full_attn, i, S, eid, (unsigned)eid);
					return -71;
				}
				exp_cnt[eid]++;
			}
			int running = 0;
			for (int ei = 0; ei < Q4_E_ALL; ei++) {
				exp_off[ei] = running;
				exp_cur[ei] = running;
				running += exp_cnt[ei];
			}
			for (int i = 0; i < S; i++) {
				int ei = h_ids[i];
				int g = exp_cur[ei]++;
				h_src_tok[g] = i / Q4_K1;
				h_exp_grp[g] = ei;
				h_tok_map[i] = g;
			}
			/* Upload src_tok, exp_grp, tok_map in ONE single PDMA_0_0 submission! */
			{
				uint32_t sbytes = ((uint32_t)((size_t)S * 4) + 63u) & ~63u;
				uint8_t *dst_h = (uint8_t *)e->dma_host;
				memcpy(dst_h,              h_src_tok.data(), (size_t)S * 4);
				memcpy(dst_h + sbytes,     h_exp_grp.data(), (size_t)S * 4);
				memcpy(dst_h + 2 * sbytes, h_tok_map.data(), (size_t)S * 4);
				struct gd2_cb pcb;
				gd2_cb_init(&pcb, e->pdma_cb_host, 4096);
				gd2_pk_lin_dma(&pcb, e->dma_va,              e->p_src_tok, sbytes, 0, false, false);
				gd2_pk_lin_dma(&pcb, e->dma_va + sbytes,     e->p_exp_grp, sbytes, 0, false, false);
				gd2_pk_lin_dma(&pcb, e->dma_va + 2 * sbytes, e->p_tok_map, sbytes, 0, true,  true);
				if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&pcb), 5000000))
					return -8;
			}
			double tl2 = gd2_now();
			t_cpu += (tl2 - tl1) * 1e3;

			/* Part B: Gather -> 4-DCORE MME Grouped w13 (ZERO weight copy!) -> SiLU+FP8 ->
			 *         4-DCORE MME Grouped w2 (ZERO weight copy!) -> Combine+HC Inject! */
			q4_builder_reset(b);
			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], s.xq,         GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)N, 1, 1);
			gd2_tensor_nd(&td.tensor[1], s.xsc,        GD2_DT_FP32,  (uint32_t)N, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[2], e->p_src_tok, GD2_DT_INT32, (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[3], e->p_xq_grp,  GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[4], e->p_xsc_grp, GD2_DT_FP32,  1, (uint32_t)S, 1, 1);
			sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_GATHER], &td, (uint32_t)S, 1, 0, 24, nullptr, 0);

			w13_cfgs.clear();
			w2_cfgs.clear();
			for (int ei = 0; ei < Q4_E_ALL; ei++) {
				if (exp_cnt[ei] == 0) continue;
				uint32_t M = (uint32_t)exp_cnt[ei];
				uint64_t off = (uint64_t)exp_off[ei];
				/* trans_b = false (NN) reads directly from W_T[ei, K, N]! ZERO COPY! */
				w13_cfgs.push_back(make_mme(
					M, 2 * Q4_MOE_INTER, Q4_HIDDEN, MME_DT_FP8_143, false,
					e->p_xq_grp + off * Q4_HIDDEN,
					lw->moe_w13_T + (uint64_t)ei * Q4_HIDDEN * (2 * Q4_MOE_INTER),
					e->p_gu_grp + off * (2 * Q4_MOE_INTER) * 2));
				w2_cfgs.push_back(make_mme(
					M, Q4_HIDDEN, Q4_MOE_INTER, MME_DT_FP8_143, false,
					e->p_h8_grp + off * Q4_MOE_INTER,
					lw->moe_w2_T + (uint64_t)ei * Q4_MOE_INTER * Q4_HIDDEN,
					e->p_y2_grp + off * Q4_HIDDEN * 2));
			}

			sig = q4_emit_mme_grouped(b, w13_cfgs.data(), (int)w13_cfgs.size(), &sig, 1);

			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], e->p_gu_grp,  GD2_DT_BF16,  2 * Q4_MOE_INTER, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[1], e->p_xsc_grp, GD2_DT_FP32,  (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[2], e->p_exp_grp, GD2_DT_INT32, (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[3], lw->moe_s13_eo, GD2_DT_FP32, 2 * Q4_MOE_INTER, Q4_E_ALL, 1, 1);
			gd2_tensor_nd(&td.tensor[4], e->p_h8_grp,  GD2_DT_UINT8, Q4_MOE_INTER, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[5], e->p_hsc_grp, GD2_DT_FP32,  1, (uint32_t)S, 1, 1);
			sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_SILU_Q], &td, (uint32_t)S, 1, 0, 24, &sig, 1);

			sig = q4_emit_mme_grouped(b, w2_cfgs.data(), (int)w2_cfgs.size(), &sig, 1);

			memset(&td, 0, sizeof(td));
			gd2_tensor_nd(&td.tensor[0], e->p_y2_grp,   GD2_DT_BF16,  Q4_HIDDEN, (uint32_t)S, 1, 1);
			gd2_tensor_nd(&td.tensor[1], e->p_hsc_grp,  GD2_DT_FP32,  (uint32_t)S, 1, 1, 1);
			gd2_tensor_nd(&td.tensor[2], lw->moe_s2_eo, GD2_DT_FP32,  Q4_HIDDEN, Q4_E_ALL, 1, 1);
			gd2_tensor_nd(&td.tensor[3], e->p_tok_map,  GD2_DT_INT32, Q4_K1, (uint32_t)N, 1, 1);
			gd2_tensor_nd(&td.tensor[4], s.ids,         GD2_DT_INT32, Q4_K1, (uint32_t)N, 1, 1);
			gd2_tensor_nd(&td.tensor[5], s.wts,         GD2_DT_FP32,  Q4_K1, (uint32_t)N, 1, 1);
			gd2_tensor_nd(&td.tensor[6], s.Hs,          GD2_DT_BF16,  Q4_4H, (uint32_t)N, 1, 1);
			gd2_tensor_nd(&td.tensor[7], s.ij,          GD2_DT_BF16,  4, (uint32_t)N, 1, 1);
			gd2_tensor_nd(&td.tensor[8], s.Hs,          GD2_DT_BF16,  Q4_4H, (uint32_t)N, 1, 1);
			sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_COMB_INJ], &td, Q4_HIDDEN / 128, (uint32_t)N, 1, 24, &sig, 1);

			/* On last layer (l == 39) with B == 1, chain head + argmax directly! */
			if (l == Q4_NUM_LAYERS - 1 && B == 1) {
				uint64_t hs_last = s.Hs + (uint64_t)(L - 1) * Q4_4H * 2;
				sig = emit_head_argmax(e, b, 1, hs_last, &s, sig);
			}
			double tl3 = gd2_now();
			t_b_build += (tl3 - tl2) * 1e3;
			if (run_ephemeral_plan(e, sig, &t_b_fin, &t_b_exec, &last_mme_cb))
				return -9;
		}
		if (getenv("Q4_PROFILE"))
			printf("[PROF prefill N=%d] partA_gdn(30L)=%.1fms partA_attn(10L)=%.1fms cpu+dma=%.1fms "
			       "partB(build=%.1fms fin=%.1fms exec=%.1fms mme_cb=%uB)\n",
			       N, t_a_gdn, t_a_attn, t_cpu, t_b_build, t_b_fin, t_b_exec, last_mme_cb);
		if (B > 1) {
			struct gd2_cb cb;
			gd2_cb_init(&cb, e->pdma_cb_host, 4096);
			for (int bi = 0; bi < B; bi++) {
				uint64_t src = s.Hs + (uint64_t)(bi * L + L - 1) * Q4_4H * 2;
				uint64_t dst = e->p_Hn + (uint64_t)bi * Q4_4H * 2;
				gd2_pk_lin_dma(&cb, src, dst, Q4_4H * 2, 0, false, false);
			}
			gd2_pk_nop(&cb, true, true);
			if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&cb), 5000000))
				return -10;
			q4_builder_reset(b);
			struct q4_sig zero_dep = {0, 0};
			struct q4_sig sig = emit_head_argmax(e, b, (uint32_t)B, e->p_Hn, &s, zero_dep);
			if (run_ephemeral_plan(e, sig))
				return -11;
		}
	}

	std::vector<int32_t> tmp((size_t)B * 64);
	if (pdma_d2h(e, e->io_tok_out, tmp.data(), tmp.size() * 4))
		return -12;
	for (int b = 0; b < B; b++)
		out_next_tokens[b] = tmp[(size_t)b * 64];

	double us = (gd2_now() - t0) * 1e6;
	if (prefill_us_out) *prefill_us_out = us;
	return 0;
}

int q4_engine_prefill(q4_engine_t *e,
		      int B, int L,
		      const int64_t *tokens,
		      const int32_t *seq_ids,
		      int32_t *out_next_tokens,
		      double *prefill_us_out)
{
	return q4_engine_prefill_impl(e, B, L, tokens, nullptr, seq_ids, out_next_tokens, prefill_us_out);
}

int q4_engine_prefill_embeds(q4_engine_t *e,
			     int B, int L,
			     const uint16_t *embeds_bf16,
			     const int64_t *ple_tokens,
			     const int32_t *seq_ids,
			     int32_t *out_next_tokens,
			     double *prefill_us_out)
{
	if (!e || !embeds_bf16 || !ple_tokens || B <= 0 || L <= 0) return -1;
	return q4_engine_prefill_impl(e, B, L, ple_tokens, embeds_bf16, seq_ids, out_next_tokens, prefill_us_out);
}

int q4_engine_get_embed_rows(q4_engine_t *e,
			     const int64_t *token_ids,
			     int N,
			     uint16_t *out_bf16)
{
	if (!e || !token_ids || !out_bf16 || N <= 0) return -1;
	struct ScratchAddrs s = prefill_hbm_addrs(e);
	struct q4_builder *b = &e->builder;
	const int max_chunk = 512;
	std::vector<int32_t> h_tok(max_chunk);
	std::vector<uint16_t> h_hs((size_t)max_chunk * Q4_4H);

	for (int off = 0; off < N; off += max_chunk) {
		int cur = (N - off < max_chunk) ? (N - off) : max_chunk;
		for (int i = 0; i < cur; i++) h_tok[i] = (int32_t)token_ids[off + i];
		if (pdma_h2d(e, h_tok.data(), e->io_tok_ids, (size_t)cur * 4)) return -1;

		q4_builder_reset(b);
		struct gd2_tpc_desc td;
		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, (uint32_t)cur, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
		gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, (uint32_t)cur, 1, 1);
		struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, (uint32_t)cur,
						(cur >= 16) ? 1 : 0, 24, nullptr, 0);
		if (run_ephemeral_plan(e, sig)) return -2;
		if (pdma_d2h(e, s.Hs, h_hs.data(), (size_t)cur * Q4_4H * 2)) return -3;
		for (int i = 0; i < cur; i++) {
			memcpy(out_bf16 + (size_t)(off + i) * Q4_HIDDEN,
			       h_hs.data() + (size_t)i * Q4_4H,
			       (size_t)Q4_HIDDEN * 2);
		}
	}
	return 0;
}

int q4_engine_get_last_logits_f32(q4_engine_t *e, int B, float *out_f32)
{
	if (!e || !out_f32 || B <= 0 || B > 32) return -1;
	const uint64_t logits_va = e->sram_va + 0x1000000ull;
	std::vector<uint16_t> h_bf16((size_t)B * Q4_VOCAB);
	if (pdma_d2h(e, logits_va, h_bf16.data(), h_bf16.size() * 2)) return -2;

	if (e->use_fp8_head && e->w.mtp.lm_head_w8 && e->w.mtp.lm_head_ws_eo) {
		if (e->lm_head_ws_host.empty()) {
			std::vector<float> eo(Q4_VOCAB);
			if (pdma_d2h(e, e->w.mtp.lm_head_ws_eo, eo.data(), (size_t)Q4_VOCAB * 4)) return -3;
			e->lm_head_ws_host.resize(Q4_VOCAB);
			for (int blk = 0; blk < Q4_VOCAB / 128; blk++) {
				const float *src = eo.data() + blk * 128;
				float *dst = e->lm_head_ws_host.data() + blk * 128;
				for (int j = 0; j < 64; j++) {
					dst[2 * j]     = src[j];
					dst[2 * j + 1] = src[64 + j];
				}
			}
		}
		std::vector<float> h_xsc((size_t)B, 1.0f);
		if (e->last_xsc_va) {
			if (pdma_d2h(e, e->last_xsc_va, h_xsc.data(), (size_t)B * 4)) return -4;
		}
		const float *ws = e->lm_head_ws_host.data();
		for (int b = 0; b < B; b++) {
			float xs = h_xsc[(size_t)b];
			const uint16_t *row_in = h_bf16.data() + (size_t)b * Q4_VOCAB;
			float *row_out = out_f32 + (size_t)b * Q4_VOCAB;
			for (int v = 0; v < Q4_VOCAB; v++) {
				row_out[v] = bf16_to_f32(row_in[v]) * ws[v] * xs;
			}
		}
	} else {
		for (size_t i = 0; i < h_bf16.size(); i++) out_f32[i] = bf16_to_f32(h_bf16[i]);
	}
	return 0;
}

int q4_engine_debug_layer0(q4_engine_t *e, int L, const int64_t *tokens, float *out_hs_l0_f32)
{
	struct ScratchAddrs s = prefill_hbm_addrs(e);
	std::vector<int32_t> h_tok(L), h_pos(L), h_sid(L, 0);
	int32_t slot0 = 0;
	for (int t = 0; t < L; t++) { h_tok[t] = (int32_t)tokens[t]; h_pos[t] = t; }
	if (pdma_h2d(e, h_tok.data(), e->io_tok_ids,   (size_t)L * 4) ||
	    pdma_h2d(e, h_pos.data(), e->io_positions, (size_t)L * 4) ||
	    pdma_h2d(e, h_sid.data(), e->io_seq_ids,   (size_t)L * 4) ||
	    pdma_h2d(e, &slot0,       e->io_seq_slots, 4))
		return -1;

	struct q4_builder *b = &e->builder;
	q4_builder_reset(b);
	struct gd2_tpc_desc td;
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, (uint32_t)L, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, (uint32_t)L, 1, 1);
	struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, (uint32_t)L, 0, 24, nullptr, 0);
	sig = emit_attn_block(e, b, 0, 1, (uint32_t)L, true, false, &s, sig);
	sig = emit_moe_gemv(e, b, 0, (uint32_t)L, &s, sig);
	if (run_ephemeral_plan(e, sig))
		return -2;
	std::vector<uint16_t> raw((size_t)L * Q4_4H);
	if (pdma_d2h(e, s.Hs, raw.data(), raw.size() * 2))
		return -3;
	for (size_t i = 0; i < raw.size(); i++)
		out_hs_l0_f32[i] = bf16_to_f32(raw[i]);
	return 0;
}

/* ============================================================================
 * MTP (Multi-Token Prediction, k = 1..3) Zero-Host-Sync Single-CS Speculative Engine
 * ============================================================================ */

bool q4_engine_has_mtp(const q4_engine_t *e)
{
	return e && e->w.mtp.loaded;
}

double q4_engine_compile_mtp(q4_engine_t *e, int B, int spec_k)
{
	if (!e->w.mtp.loaded) {
		fprintf(stderr, "q4_engine_compile_mtp: checkpoint has no MTP weights!\n");
		abort();
	}
	if (spec_k < 1 || spec_k > 3 || B < 1 || B * (spec_k + 1) > 32) {
		fprintf(stderr, "q4_engine_compile_mtp: unsupported B=%d spec_k=%d (require B*(k+1)<=32, k in 1..3)\n",
			B, spec_k);
		abort();
	}
	int key = (B << 4) | spec_k;
	if (e->mtp_plans.count(key))
		return 0.0;

	double t0 = gd2_now();
	const uint32_t T = (uint32_t)(spec_k + 1);
	const uint32_t N = (uint32_t)B * T;
	struct q4_builder *b = &e->builder;
	q4_builder_reset(b);

	struct ScratchAddrs s = decode_sram_addrs(e->sram_va);
	/* Dedicated non-overlapping SRAM buffers for MTP passes (above am_idx at 0x2080000, < 48 MB!) */
	const uint64_t s_mtp_Hs     = e->sram_va + 0x2100000ull; /* 512 KB [<=32, 8192] bf16 */
	const uint64_t s_mtp_e      = e->sram_va + 0x2180000ull; /* 128 KB [<=32, 2048] bf16 */
	const uint64_t s_mtp_sel_hs = e->sram_va + 0x2200000ull; /* 512 KB [<=32, 8192] bf16 */

	/* ── Phase A: Target Verify (ALL 40 layers, T = spec_k + 1, 5-bank zero-copy GDN/PLE rollback!) ── */
	struct gd2_tpc_desc td;
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,     GD2_DT_INT32, N, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->w.embed_tokens, GD2_DT_BF16,  Q4_HIDDEN, Q4_VOCAB, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s.Hs,              GD2_DT_BF16,  Q4_4H, N, 1, 1);
	struct q4_sig sig = q4_emit_tpc(b, e->k_va[K_EMBED_REP4], &td, Q4_HIDDEN / 128, N,
					(N >= 16) ? 1 : 0, 24, nullptr, 0);

	for (int l = 0; l < Q4_NUM_LAYERS; l++) {
		if (l == Q4_PLE_LAYER)
			sig = emit_ple(e, b, (uint32_t)B, T, false, true, &s, sig);
		sig = emit_attn_block(e, b, l, (uint32_t)B, T, false, true, &s, sig);
		sig = emit_moe_gemv(e, b, l, N, &s, sig);
	}

	/* Exact BF16 target lm_head + argmax -> e->io_ver_toks [64, N] (100% lossless!) */
	sig = emit_head_argmax_to(e, b, N, s.Hs, e->io_ver_toks, &s, sig);

	/* ── Phase B: On-Device Greedy Acceptance Check (1 TPC core, ~1 us!) ── */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], e->io_tok_ids,  GD2_DT_INT32, N, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->io_ver_toks, GD2_DT_INT32, 64, N, 1, 1);
	gd2_tensor_nd(&td.tensor[2], e->io_positions,GD2_DT_INT32, N, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[3], e->io_n_acc,    GD2_DT_INT32, 64, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[4], e->io_p2_pos,   GD2_DT_INT32, 64, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[5], e->io_p3_pos,   GD2_DT_INT32, 64, 1, 1, 1);
	td.srf[0] = (uint32_t)B;
	td.srf[1] = T;
	td.srf[2] = (uint32_t)e->max_seq_len;
	sig = q4_emit_tpc(b, e->k_va[K_MTP_ACCEPT], &td, 1, 1, 0, 1, &sig, 1);

	/* ── Phase C: MTP Draft Pass 1 over all N = B*T target verify rows (causal -> exact for 0..n_acc!) ── */
	sig = emit_mtp_pre_fc(e, b, N, e->io_ver_toks, 64, s.Hs, s_mtp_e, s_mtp_Hs, &s, sig);
	{
		struct ScratchAddrs sm = s;
		sm.Hs = s_mtp_Hs;
		sig = emit_attn_block_ex(e, b, &e->w.mtp.layer0, e->mtp_k_va, e->mtp_v_va,
					 e->io_positions, e->io_seq_ids, e->io_seq_ids_b,
					 (uint32_t)B, T, false, false, &sm, sig);
		sig = emit_moe_gemv_lw(e, b, &e->w.mtp.layer0, N, &sm, sig);
	}
	/* Select accepted last row (b*T + n_acc[b]) -> s_mtp_sel_hs [B, 8192] */
	memset(&td, 0, sizeof(td));
	gd2_tensor_nd(&td.tensor[0], s_mtp_Hs,     GD2_DT_BF16,  Q4_4H, N, 1, 1);
	gd2_tensor_nd(&td.tensor[1], e->io_n_acc,  GD2_DT_INT32, 64, 1, 1, 1);
	gd2_tensor_nd(&td.tensor[2], s_mtp_sel_hs, GD2_DT_BF16,  Q4_4H, (uint32_t)B, 1, 1);
	td.srf[0] = T;
	sig = q4_emit_tpc(b, e->k_va[K_MTP_SELECT_ROW], &td, Q4_4H / 128, (uint32_t)B, 0, 24, &sig, 1);

	/* MTP Pass 1 FP8 head + argmax -> io_draft_toks[0] (d'_1) */
	sig = emit_mtp_head_argmax(e, b, (uint32_t)B, s_mtp_sel_hs, e->io_draft_toks[0], &s, sig);

	/* ── Phase D: MTP Draft Pass 2 (1 token/seq at cur_pos + n_acc + 1 -> overwrites rejected KV!) ── */
	if (spec_k >= 2) {
		sig = emit_mtp_pre_fc(e, b, (uint32_t)B, e->io_draft_toks[0], 64,
				      s_mtp_sel_hs, s_mtp_e, s_mtp_Hs, &s, sig);
		struct ScratchAddrs sm = s;
		sm.Hs = s_mtp_Hs;
		sig = emit_attn_block_ex(e, b, &e->w.mtp.layer0, e->mtp_k_va, e->mtp_v_va,
					 e->io_p2_pos, e->io_seq_ids_b, e->io_seq_ids_b,
					 (uint32_t)B, 1, false, false, &sm, sig);
		sig = emit_moe_gemv_lw(e, b, &e->w.mtp.layer0, (uint32_t)B, &sm, sig);
		sig = emit_mtp_head_argmax(e, b, (uint32_t)B, s_mtp_Hs, e->io_draft_toks[1], &s, sig);
	}

	/* ── Phase E: MTP Draft Pass 3 (1 token/seq at cur_pos + n_acc + 2 -> overwrites rejected KV!) ── */
	if (spec_k >= 3) {
		sig = emit_mtp_pre_fc(e, b, (uint32_t)B, e->io_draft_toks[1], 64,
				      s_mtp_Hs, s_mtp_e, s_mtp_sel_hs, &s, sig);
		struct ScratchAddrs sm = s;
		sm.Hs = s_mtp_sel_hs;
		sig = emit_attn_block_ex(e, b, &e->w.mtp.layer0, e->mtp_k_va, e->mtp_v_va,
					 e->io_p3_pos, e->io_seq_ids_b, e->io_seq_ids_b,
					 (uint32_t)B, 1, false, false, &sm, sig);
		sig = emit_moe_gemv_lw(e, b, &e->w.mtp.layer0, (uint32_t)B, &sm, sig);
		sig = emit_mtp_head_argmax(e, b, (uint32_t)B, s_mtp_sel_hs, e->io_draft_toks[2], &s, sig);
	}

	uint64_t plan_va = bump_alloc(&e->gplan_arena_cur, e->gplan_arena_end,
				      (size_t)Q4_NUM_QUEUES * b->cb_stride);
	struct q4_gplan plan;
	if (q4_builder_finalize(b, &sig, 1, plan_va,
				e->pdma_cb_host, e->pdma_cb_va,
				e->dma_host, e->dma_va, e->dma_size, &plan)) {
		fprintf(stderr, "q4_engine_compile_mtp(B=%d, k=%d): finalize failed\n", B, spec_k);
		abort();
	}
	e->mtp_plans[key] = plan;
	e->last_plan_sobs = plan.n_sobs_used;
	e->last_plan_mme_ops = plan.n_mme_ops;
	e->last_plan_tpc_launches = plan.n_tpc_launches;

	double ms = (gd2_now() - t0) * 1e3;
	printf("[gaudi-ir] Compiled Fused MTP k=%d .gplan B=%d (T=%u, 40L Verify + Accept + %d-Pass Draft) "
	       "in %.1f ms: %u SOBs, %u MME ops, %u TPC launches (1 CS/step!)\n",
	       spec_k, B, T, spec_k, ms, plan.n_sobs_used, plan.n_mme_ops, plan.n_tpc_launches);
	return ms;
}

static int q4_engine_prefill_mtp_impl(q4_engine_t *e,
				      int B, int L, int spec_k,
				      const int64_t *tokens,
				      const uint16_t *embeds_bf16,
				      const int32_t *seq_ids,
				      int32_t *out_next_tokens,
				      int32_t *out_draft_tokens,
				      double *prefill_us_out)
{
	if (!e->w.mtp.loaded || spec_k < 1 || spec_k > 3)
		return -1;
	double t0 = gd2_now();

	/* 1. Run target prefill (text or multimodal embeds) -> populates target KV/GDN/PLE caches, leaves Hs in e->p_Hs! */
	if (q4_engine_prefill_impl(e, B, L, tokens, embeds_bf16, seq_ids, out_next_tokens, nullptr))
		return -2;

	/* 2. Prepare shifted MTP prefill token ids: [p_1, ..., p_{L-1}, t_0] per sequence + pass 2/3 positions */
	const int N = B * L;
	const int S = N * Q4_K1;
	std::vector<int32_t> mtp_tok(N);
	int32_t h_p2[64] = {0}, h_p3[64] = {0};
	const int max_p = e->max_seq_len - 1;
	for (int bi = 0; bi < B; bi++) {
		for (int t = 0; t < L - 1; t++)
			mtp_tok[bi * L + t] = (int32_t)tokens[bi * L + t + 1];
		mtp_tok[bi * L + (L - 1)] = out_next_tokens[bi];
		h_p2[bi] = (L <= max_p) ? L : max_p;
		h_p3[bi] = (L + 1 <= max_p) ? (L + 1) : max_p;
	}
	if (pdma_h2d(e, mtp_tok.data(), e->io_tok_ids, (size_t)N * 4) ||
	    pdma_h2d(e, h_p2,           e->io_p2_pos,  256) ||
	    pdma_h2d(e, h_p3,           e->io_p3_pos,  256))
		return -3;

	/* 3. Run MTP Prefill Layer 0 on e->p_Hs [N, 8192] -> populates mtp_k_va/mtp_v_va for 0..L-1! */
	struct ScratchAddrs sp = prefill_hbm_addrs(e);
	struct q4_builder *b = &e->builder;
	const struct q4_layer_weights *lw = &e->w.mtp.layer0;

	if (N <= 64) {
		q4_builder_reset(b);
		struct q4_sig zero_dep = {0, 0};
		struct q4_sig sig = emit_mtp_pre_fc(e, b, (uint32_t)N, e->io_tok_ids, 1,
						    e->p_Hs, sp.ple_val, e->p_Hs, &sp, zero_dep);
		sig = emit_attn_block_ex(e, b, lw, e->mtp_k_va, e->mtp_v_va,
					 e->io_positions, e->io_seq_ids, e->io_seq_ids_b,
					 (uint32_t)B, (uint32_t)L, true, false, &sp, sig);
		sig = emit_moe_gemv_lw(e, b, lw, (uint32_t)N, &sp, sig);
		if (run_ephemeral_plan(e, sig))
			return -4;
	} else {
		/* Large prompt MTP prefill: Part A (Pre-FC + 4-DCORE MME Flash Attn + Router) + Part B (MME Grouped MoE) */
		q4_builder_reset(b);
		struct q4_sig zero_dep = {0, 0};
		struct q4_sig sig = emit_mtp_pre_fc(e, b, (uint32_t)N, e->io_tok_ids, 1,
						    e->p_Hs, sp.ple_val, e->p_Hs, &sp, zero_dep);
		sig = emit_attn_block_ex(e, b, lw, e->mtp_k_va, e->mtp_v_va,
					 e->io_positions, e->io_seq_ids, e->io_seq_ids_b,
					 (uint32_t)B, (uint32_t)L, true, false, &sp, sig);
		struct q4_sig s_xm = emit_hc_fwd(e, b, &lw->hc_m, true, (uint32_t)N, sp.Hs, &sp, sig);
		struct mme_gemm_cfg m_rsg = make_mme((uint32_t)N, Q4_E_ALL, Q4_HIDDEN, MME_DT_BF16, true,
						     sp.x, lw->moe_rsg, sp.rsg);
		struct q4_sig s_rsg = q4_emit_mme(b, &m_rsg, &s_xm, 1);

		struct gd2_tpc_desc td;
		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], sp.x,   GD2_DT_BF16,  Q4_HIDDEN, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], sp.xq,  GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[2], sp.xsc, GD2_DT_FP32,  1, (uint32_t)N, 1, 1);
		struct q4_sig s_xq = q4_emit_tpc_range(b, e->k_va[K_FP8_ROWS], &td, (uint32_t)N, 1, 0, 12, 12, &s_xm, 1);

		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], sp.rsg, GD2_DT_BF16,  Q4_E_ALL, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], sp.ids, GD2_DT_INT32, Q4_K1, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[2], sp.wts, GD2_DT_FP32,  Q4_K1, (uint32_t)N, 1, 1);
		struct q4_sig s_rt = q4_emit_tpc_range(b, e->k_va[K_MOE_ROUTE], &td, (uint32_t)N, 1, 0, 0, 12, &s_rsg, 1);

		struct q4_sig a_deps[2] = { s_rt, s_xq };
		struct q4_gplan planA;
		if (q4_builder_finalize_ex(b, a_deps, 2, e->prefill_cb_va,
					   e->pdma_cb_host, e->pdma_cb_va,
					   e->dma_host, e->dma_va, e->dma_size,
					   e->prefill_kick_host, e->prefill_kick_va, &planA))
			return -5;
		int rca = q4_gplan_exec(&e->dev, &planA, 30, nullptr);
		q4_gplan_destroy(&e->dev, &planA);
		if (rca) return -6;

		std::vector<int32_t> h_ids(S), h_src_tok(S), h_exp_grp(S), h_tok_map(S);
		int exp_cnt[Q4_E_ALL], exp_off[Q4_E_ALL], exp_cur[Q4_E_ALL];
		if (pdma_d2h(e, sp.ids, h_ids.data(), (size_t)S * 4))
			return -7;
		memset(exp_cnt, 0, sizeof(exp_cnt));
		for (int i = 0; i < S; i++) exp_cnt[h_ids[i]]++;
		int running = 0;
		for (int ei = 0; ei < Q4_E_ALL; ei++) {
			exp_off[ei] = running; exp_cur[ei] = running; running += exp_cnt[ei];
		}
		for (int i = 0; i < S; i++) {
			int ei = h_ids[i], g = exp_cur[ei]++;
			h_src_tok[g] = i / Q4_K1; h_exp_grp[g] = ei; h_tok_map[i] = g;
		}
		{
			uint32_t sbytes = ((uint32_t)((size_t)S * 4) + 63u) & ~63u;
			uint8_t *dst_h = (uint8_t *)e->dma_host;
			memcpy(dst_h,              h_src_tok.data(), (size_t)S * 4);
			memcpy(dst_h + sbytes,     h_exp_grp.data(), (size_t)S * 4);
			memcpy(dst_h + 2 * sbytes, h_tok_map.data(), (size_t)S * 4);
			struct gd2_cb pcb;
			gd2_cb_init(&pcb, e->pdma_cb_host, 4096);
			gd2_pk_lin_dma(&pcb, e->dma_va,              e->p_src_tok, sbytes, 0, false, false);
			gd2_pk_lin_dma(&pcb, e->dma_va + sbytes,     e->p_exp_grp, sbytes, 0, false, false);
			gd2_pk_lin_dma(&pcb, e->dma_va + 2 * sbytes, e->p_tok_map, sbytes, 0, true,  true);
			if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&pcb), 5000000))
				return -8;
		}

		q4_builder_reset(b);
		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], sp.xq,        GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[1], sp.xsc,       GD2_DT_FP32,  (uint32_t)N, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[2], e->p_src_tok, GD2_DT_INT32, (uint32_t)S, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[3], e->p_xq_grp,  GD2_DT_UINT8, Q4_HIDDEN, (uint32_t)S, 1, 1);
		gd2_tensor_nd(&td.tensor[4], e->p_xsc_grp, GD2_DT_FP32,  1, (uint32_t)S, 1, 1);
		sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_GATHER], &td, (uint32_t)S, 1, 0, 24, nullptr, 0);

		std::vector<struct mme_gemm_cfg> w13_cfgs, w2_cfgs;
		w13_cfgs.reserve(Q4_E_ALL); w2_cfgs.reserve(Q4_E_ALL);
		for (int ei = 0; ei < Q4_E_ALL; ei++) {
			if (exp_cnt[ei] == 0) continue;
			uint32_t M = (uint32_t)exp_cnt[ei];
			uint64_t off = (uint64_t)exp_off[ei];
			w13_cfgs.push_back(make_mme(M, 2 * Q4_MOE_INTER, Q4_HIDDEN, MME_DT_FP8_143, false,
						    e->p_xq_grp + off * Q4_HIDDEN,
						    lw->moe_w13_T + (uint64_t)ei * Q4_HIDDEN * (2 * Q4_MOE_INTER),
						    e->p_gu_grp + off * (2 * Q4_MOE_INTER) * 2));
			w2_cfgs.push_back(make_mme(M, Q4_HIDDEN, Q4_MOE_INTER, MME_DT_FP8_143, false,
						   e->p_h8_grp + off * Q4_MOE_INTER,
						   lw->moe_w2_T + (uint64_t)ei * Q4_MOE_INTER * Q4_HIDDEN,
						   e->p_y2_grp + off * Q4_HIDDEN * 2));
		}
		sig = q4_emit_mme_grouped(b, w13_cfgs.data(), (int)w13_cfgs.size(), &sig, 1);

		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], e->p_gu_grp,  GD2_DT_BF16,  2 * Q4_MOE_INTER, (uint32_t)S, 1, 1);
		gd2_tensor_nd(&td.tensor[1], e->p_xsc_grp, GD2_DT_FP32,  (uint32_t)S, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[2], e->p_exp_grp, GD2_DT_INT32, (uint32_t)S, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[3], lw->moe_s13_eo, GD2_DT_FP32, 2 * Q4_MOE_INTER, Q4_E_ALL, 1, 1);
		gd2_tensor_nd(&td.tensor[4], e->p_h8_grp,  GD2_DT_UINT8, Q4_MOE_INTER, (uint32_t)S, 1, 1);
		gd2_tensor_nd(&td.tensor[5], e->p_hsc_grp, GD2_DT_FP32,  1, (uint32_t)S, 1, 1);
		sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_SILU_Q], &td, (uint32_t)S, 1, 0, 24, &sig, 1);

		sig = q4_emit_mme_grouped(b, w2_cfgs.data(), (int)w2_cfgs.size(), &sig, 1);

		memset(&td, 0, sizeof(td));
		gd2_tensor_nd(&td.tensor[0], e->p_y2_grp,   GD2_DT_BF16,  Q4_HIDDEN, (uint32_t)S, 1, 1);
		gd2_tensor_nd(&td.tensor[1], e->p_hsc_grp,  GD2_DT_FP32,  (uint32_t)S, 1, 1, 1);
		gd2_tensor_nd(&td.tensor[2], lw->moe_s2_eo, GD2_DT_FP32,  Q4_HIDDEN, Q4_E_ALL, 1, 1);
		gd2_tensor_nd(&td.tensor[3], e->p_tok_map,  GD2_DT_INT32, Q4_K1, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[4], sp.ids,        GD2_DT_INT32, Q4_K1, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[5], sp.wts,        GD2_DT_FP32,  Q4_K1, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[6], sp.Hs,         GD2_DT_BF16,  Q4_4H, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[7], sp.ij,         GD2_DT_BF16,  4, (uint32_t)N, 1, 1);
		gd2_tensor_nd(&td.tensor[8], sp.Hs,         GD2_DT_BF16,  Q4_4H, (uint32_t)N, 1, 1);
		sig = q4_emit_tpc(b, e->k_va[K_MOE_PREFILL_COMB_INJ], &td, Q4_HIDDEN / 128, (uint32_t)N, 1, 24, &sig, 1);
		if (run_ephemeral_plan(e, sig))
			return -9;
	}

	/* 4. Copy last row Hm[bi*L + L - 1] of each sequence into SRAM s_mtp_sel_hs [B, 8192] */
	struct ScratchAddrs sd = decode_sram_addrs(e->sram_va);
	const uint64_t s_mtp_Hs     = e->sram_va + 0x2100000ull;
	const uint64_t s_mtp_e      = e->sram_va + 0x2180000ull;
	const uint64_t s_mtp_sel_hs = e->sram_va + 0x2200000ull;
	{
		struct gd2_cb cb;
		gd2_cb_init(&cb, e->pdma_cb_host, 4096);
		for (int bi = 0; bi < B; bi++) {
			uint64_t src = e->p_Hs + (uint64_t)(bi * L + L - 1) * Q4_4H * 2;
			uint64_t dst = s_mtp_sel_hs + (uint64_t)bi * Q4_4H * 2;
			gd2_pk_lin_dma(&cb, src, dst, Q4_4H * 2, 0, false, false);
		}
		gd2_pk_nop(&cb, true, true);
		if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&cb), 5000000))
			return -10;
	}

	/* 5. Run Pass 1 Head (d_1) + Pass 2 (d_2) + Pass 3 (d_3) in ONE SRAM ephemeral plan! */
	{
		q4_builder_reset(b);
		struct q4_sig sig = {0, 0};
		sig = emit_mtp_head_argmax(e, b, (uint32_t)B, s_mtp_sel_hs, e->io_draft_toks[0], &sd, sig);
		if (spec_k >= 2) {
			sig = emit_mtp_pre_fc(e, b, (uint32_t)B, e->io_draft_toks[0], 64,
					      s_mtp_sel_hs, s_mtp_e, s_mtp_Hs, &sd, sig);
			struct ScratchAddrs sm = sd;
			sm.Hs = s_mtp_Hs;
			sig = emit_attn_block_ex(e, b, lw, e->mtp_k_va, e->mtp_v_va,
						 e->io_p2_pos, e->io_seq_ids_b, e->io_seq_ids_b,
						 (uint32_t)B, 1, false, false, &sm, sig);
			sig = emit_moe_gemv_lw(e, b, lw, (uint32_t)B, &sm, sig);
			sig = emit_mtp_head_argmax(e, b, (uint32_t)B, s_mtp_Hs, e->io_draft_toks[1], &sd, sig);
		}
		if (spec_k >= 3) {
			sig = emit_mtp_pre_fc(e, b, (uint32_t)B, e->io_draft_toks[1], 64,
					      s_mtp_Hs, s_mtp_e, s_mtp_sel_hs, &sd, sig);
			struct ScratchAddrs sm = sd;
			sm.Hs = s_mtp_sel_hs;
			sig = emit_attn_block_ex(e, b, lw, e->mtp_k_va, e->mtp_v_va,
						 e->io_p3_pos, e->io_seq_ids_b, e->io_seq_ids_b,
						 (uint32_t)B, 1, false, false, &sm, sig);
			sig = emit_moe_gemv_lw(e, b, lw, (uint32_t)B, &sm, sig);
			sig = emit_mtp_head_argmax(e, b, (uint32_t)B, s_mtp_sel_hs, e->io_draft_toks[2], &sd, sig);
		}
		if (run_ephemeral_plan(e, sig))
			return -11;
	}

	/* 6. Read back all spec_k initial drafts in 1 single PDMA D2H! */
	uint8_t ret_buf[0x8100];
	if (pdma_d2h(e, e->io_mtp_ret_base, ret_buf, sizeof(ret_buf)))
		return -12;
	for (int k = 0; k < spec_k; k++) {
		const int32_t *dk = (const int32_t *)(ret_buf + 0x2100 + k * 0x2000);
		for (int bi = 0; bi < B; bi++)
			out_draft_tokens[bi * spec_k + k] = dk[bi * 64];
	}

	double us = (gd2_now() - t0) * 1e6;
	if (prefill_us_out) *prefill_us_out = us;
	return 0;
}

int q4_engine_prefill_mtp(q4_engine_t *e,
			  int B, int L, int spec_k,
			  const int64_t *tokens,
			  const int32_t *seq_ids,
			  int32_t *out_next_tokens,
			  int32_t *out_draft_tokens,
			  double *prefill_us_out)
{
	return q4_engine_prefill_mtp_impl(e, B, L, spec_k, tokens, nullptr, seq_ids,
					  out_next_tokens, out_draft_tokens, prefill_us_out);
}

int q4_engine_prefill_embeds_mtp(q4_engine_t *e,
				 int B, int L, int spec_k,
				 const uint16_t *embeds_bf16,
				 const int64_t *ple_tokens,
				 const int32_t *seq_ids,
				 int32_t *out_next_tokens,
				 int32_t *out_draft_tokens,
				 double *prefill_us_out)
{
	if (!e || !embeds_bf16 || !ple_tokens || B <= 0 || L <= 0) return -1;
	return q4_engine_prefill_mtp_impl(e, B, L, spec_k, ple_tokens, embeds_bf16, seq_ids,
					  out_next_tokens, out_draft_tokens, prefill_us_out);
}

int q4_engine_mtp_step(q4_engine_t *e,
		       int B, int spec_k,
		       const int64_t *in_tokens,
		       const int64_t *prev_tokens,
		       const int32_t *cur_positions,
		       const int32_t *seq_ids,
		       int32_t *out_emitted,
		       int32_t *out_n_emitted,
		       int32_t *out_next_drafts,
		       double *step_us_out)
{
	int key = (B << 4) | spec_k;
	if (!e->mtp_plans.count(key))
		q4_engine_compile_mtp(e, B, spec_k);

	const int T = spec_k + 1;
	const int N = B * T;
	const int max_p = e->max_seq_len - 1;

	/* 1. Prepare runtime inputs + 5-bank zero-copy rollback slot mapping in 1 host staging buffer */
	uint8_t *st = (uint8_t *)e->dma_host;
	int32_t *h_tok   = (int32_t *)(st + 0x0000);
	int32_t *h_pos   = (int32_t *)(st + 0x1000);
	int32_t *h_sid   = (int32_t *)(st + 0x2000);
	int32_t *h_init  = (int32_t *)(st + 0x3000);
	int32_t *h_dst   = (int32_t *)(st + 0x3400);
	int32_t *h_sid_b = (int32_t *)(st + 0x3800);
	uint8_t *h_ple   = (uint8_t *)(st + 0x4000);

	for (int b = 0; b < B; b++) {
		int sid = seq_ids[b];
		int cur_b = e->seq_bank[sid];
		h_sid_b[b] = sid;
		h_init[b]  = sid * Q4_STATE_BANKS + cur_b;
		for (int t = 0; t < T; t++) {
			int idx = b * T + t;
			h_tok[idx] = (int32_t)in_tokens[idx];
			int p = cur_positions[b] + t;
			h_pos[idx] = (p <= max_p) ? p : max_p;
			h_sid[idx] = sid;
			h_dst[idx] = sid * Q4_STATE_BANKS + ((cur_b + 1 + t) % Q4_STATE_BANKS);
		}
		q4_ple_gather(&e->w.ple_host, &in_tokens[(size_t)b * T], T, &prev_tokens[(size_t)b * 2], 2,
			      h_ple + (size_t)b * T * Q4_HIDDEN);
	}

	/* Single PDMA_0_0 CB uploads all 7 tiny arrays (~6 us)! */
	{
		uint32_t bn = ((uint32_t)(N * 4) + 63u) & ~63u;
		uint32_t bb = ((uint32_t)(B * 4) + 63u) & ~63u;
		uint32_t bp = ((uint32_t)(N * Q4_HIDDEN) + 63u) & ~63u;
		struct gd2_cb cb;
		gd2_cb_init(&cb, e->pdma_cb_host, 4096);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x0000, e->io_tok_ids,   bn, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x1000, e->io_positions, bn, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x2000, e->io_seq_ids,   bn, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x3000, e->io_seq_slots, bb, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x3400, e->io_dst_slots, bn, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x3800, e->io_seq_ids_b, bb, 0, false, false);
		gd2_pk_lin_dma(&cb, e->dma_va + 0x4000, e->io_ple_codes, bp, 0, true,  true);
		if (gd2_run(&e->dev, GAUDI2_QUEUE_ID_PDMA_0_0, e->pdma_cb_va, gd2_cb_size(&cb), 5000000))
			return -1;
	}

	/* 2. Execute ONE single CS: Target Verify(40L, T) + Accept + spec_k MTP Draft Passes! */
	double us = 0.0;
	const struct q4_gplan &plan = e->mtp_plans[key];
	if (q4_gplan_exec(&e->dev, &plan, 10, &us))
		return -2;
	e->last_step_us = us;
	if (step_us_out) *step_us_out = us;

	/* 3. Read back n_acc + ver_toks + draft_toks[0..2] in ONE single 33 KB D2H PDMA (~5 us)! */
	uint8_t ret_buf[0x8100];
	if (pdma_d2h(e, e->io_mtp_ret_base, ret_buf, sizeof(ret_buf)))
		return -3;
	const int32_t *h_nacc = (const int32_t *)(ret_buf + 0x0000);
	const int32_t *h_ver  = (const int32_t *)(ret_buf + 0x0100);

	for (int b = 0; b < B; b++) {
		int sid = seq_ids[b];
		int na = h_nacc[b];
		if (na < 0) na = 0;
		if (na > spec_k) na = spec_k;
		/* Zero-copy state commit: advance bank to post-token-na snapshot! */
		e->seq_bank[sid] = (e->seq_bank[sid] + 1 + na) % Q4_STATE_BANKS;
		out_n_emitted[b] = na + 1;
		for (int t = 0; t <= na; t++)
			out_emitted[b * T + t] = h_ver[(b * T + t) * 64];
		for (int k = 0; k < spec_k; k++) {
			const int32_t *dk = (const int32_t *)(ret_buf + 0x2100 + k * 0x2000);
			out_next_drafts[b * spec_k + k] = dk[b * 64];
		}
	}
	return 0;
}
