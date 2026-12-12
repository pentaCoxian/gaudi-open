/* SPDX-License-Identifier: MIT
 * q4_model.h — Complete Zero-SynapseAI Qwen4-35B-A3B Inference Engine (C API for Python/vLLM).
 */
#ifndef Q4_MODEL_H
#define Q4_MODEL_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_engine q4_engine_t;

struct q4_engine_stats {
	double load_sec;
	double hbm_weights_gb;
	double hbm_kv_gb;
	uint32_t last_plan_sobs;
	uint32_t last_plan_mme_ops;
	uint32_t last_plan_tpc_launches;
	double last_step_us;
};

/* Create engine, open Gaudi2 device directly (/dev/accel/accel0), load all 22 open TPC kernels,
 * load Qwen4-35B-A3B-FP8 weights directly into HBM via PDMA, and allocate KV/SSM/PLE caches. */
q4_engine_t *q4_engine_create(const char *model_dir,
			      const char *kernels_dir,
			      int max_seqs,
			      int max_seq_len);

void q4_engine_destroy(q4_engine_t *eng);

/* Get load/memory/last-step statistics. */
void q4_engine_get_stats(const q4_engine_t *eng, struct q4_engine_stats *out);

/* Pre-compile an AOT whole-step Decode .gplan for batch size B (1..max_seqs) into HBM.
 * Returns compile time in ms (typically ~15-30 ms, zero SynapseAI!). */
double q4_engine_compile_decode(q4_engine_t *eng, int batch_size);

/* Run prefill for B sequences of identical length L (or 1 sequence of length L):
 *   tokens: int64 [B * L] (row-major per sequence)
 *   seq_ids: int32 [B] (cache slots 0..max_seqs-1)
 *   out_next_tokens: int32 [B] (greedy argmax token after last prompt token of each sequence)
 *   prefill_us_out: optional timing in microseconds
 * Initializes KV/SSM/conv/PLE states cleanly (reset_state=1). */
int q4_engine_prefill(q4_engine_t *eng,
		      int B, int L,
		      const int64_t *tokens,
		      const int32_t *seq_ids,
		      int32_t *out_next_tokens,
		      double *prefill_us_out);

/* Run ONE single-submission decode step for B active sequences (1 token per sequence):
 *   tokens: int64 [B] (current token for each sequence)
 *   prev_tokens: int64 [B * 2] (last 2 preceding tokens for PLE n-gram hashing; use EOS if <2)
 *   positions: int32 [B] (position of current token in each sequence)
 *   seq_ids: int32 [B] (cache slots 0..max_seqs-1)
 *   out_next_tokens: int32 [B]
 *   step_us_out: optional device CS execution time in microseconds */
int q4_engine_decode_step(q4_engine_t *eng,
			  int B,
			  const int64_t *tokens,
			  const int64_t *prev_tokens,
			  const int32_t *positions,
			  const int32_t *seq_ids,
			  int32_t *out_next_tokens,
			  double *step_us_out);

/* Debug helper: run prefill for 1 sequence and copy out final logits [V] or layer-0 Hs [L, 8192]
 * for golden parity verification against PyTorch. */
int q4_engine_debug_layer0(q4_engine_t *eng,
			   int L, const int64_t *tokens,
			   float *out_hs_l0_f32);

/* ============================================================================
 * MTP (Multi-Token Prediction, k = 1..3) Speculative Decoding API
 * ============================================================================ */

/* Returns true if MTP drafter weights were loaded from the checkpoint. */
bool q4_engine_has_mtp(const q4_engine_t *eng);

/* Pre-compile an AOT whole-step fused MTP Verify(40L, T=spec_k+1) + Accept + spec_k Drafts .gplan.
 * Executes target verification, on-device greedy acceptance, and all spec_k MTP draft passes
 * in ONE single HL_IOCTL_CS submission with zero host sync and zero state-copy rollback!
 * Supports batch_size * (spec_k + 1) <= 32 (e.g. B=1..8 for spec_k=3). Returns compile time in ms. */
double q4_engine_compile_mtp(q4_engine_t *eng, int batch_size, int spec_k);

/* Run target prefill + MTP prefill + initial spec_k drafts for B sequences of length L:
 *   tokens: int64 [B * L]
 *   seq_ids: int32 [B] (0..max_seqs-1)
 *   out_next_tokens: int32 [B] (target greedy token t_0 at position L)
 *   out_draft_tokens: int32 [B * spec_k] (initial draft tokens d_1..d_k for positions L+1..L+k)
 *   prefill_us_out: optional total prefill timing in microseconds */
int q4_engine_prefill_mtp(q4_engine_t *eng,
			  int B, int L, int spec_k,
			  const int64_t *tokens,
			  const int32_t *seq_ids,
			  int32_t *out_next_tokens,
			  int32_t *out_draft_tokens,
			  double *prefill_us_out);

/* Run ONE single-submission fused MTP Verify + Accept + spec_k Drafts step for B active sequences:
 *   in_tokens: int64 [B * (spec_k + 1)] ([t_0, d_1..d_k] per seq)
 *   prev_tokens: int64 [B * 2] (last 2 preceding tokens before t_0 per seq, for PLE n-gram hashing)
 *   cur_positions: int32 [B] (position of t_0 for each seq)
 *   seq_ids: int32 [B] (0..max_seqs-1)
 *   out_emitted: int32 [B * (spec_k + 1)] (first out_n_emitted[b] entries are emitted tokens)
 *   out_n_emitted: int32 [B] (1 .. spec_k + 1; accepted drafts = out_n_emitted[b] - 1)
 *   out_next_drafts: int32 [B * spec_k] (next draft tokens d'_1..d'_k)
 *   step_us_out: optional device CS execution time in microseconds */
int q4_engine_mtp_step(q4_engine_t *eng,
		       int B, int spec_k,
		       const int64_t *in_tokens,
		       const int64_t *prev_tokens,
		       const int32_t *cur_positions,
		       const int32_t *seq_ids,
		       int32_t *out_emitted,
		       int32_t *out_n_emitted,
		       int32_t *out_next_drafts,
		       double *step_us_out);

/* ============================================================================
 * Multimodal Vision Embedding Prefill & Logits Extraction API (v0.7.0)
 * ============================================================================ */

/* Gather exact [N, 2048] BF16 text token embeddings directly from Gaudi2 HBM embed_tokens. */
int q4_engine_get_embed_rows(q4_engine_t *eng,
			     const int64_t *token_ids,
			     int N,
			     uint16_t *out_bf16);

/* Run full-silicon 40L prefill (Chunked WY-GDN + MME FA2 + LPT Grouped MME MoE) directly from
 * pre-merged multimodal BF16 embeddings [B * L, 2048] (e.g. text + Qwen4VisionEncoder image/video).
 * ple_tokens [B * L] supplies token IDs for Layer-1 PLE n-gram hashing (use pad/placeholder for vision slots). */
int q4_engine_prefill_embeds(q4_engine_t *eng,
			     int B, int L,
			     const uint16_t *embeds_bf16,
			     const int64_t *ple_tokens,
			     const int32_t *seq_ids,
			     int32_t *out_next_tokens,
			     double *prefill_us_out);

/* Same multimodal embedding prefill + MTP k=1..3 drafter initialization (209+ tok/s multimodal decode!). */
int q4_engine_prefill_embeds_mtp(q4_engine_t *eng,
				 int B, int L, int spec_k,
				 const uint16_t *embeds_bf16,
				 const int64_t *ple_tokens,
				 const int32_t *seq_ids,
				 int32_t *out_next_tokens,
				 int32_t *out_draft_tokens,
				 double *prefill_us_out);

/* Read back final [B, 248320] FP32 logits from the most recent prefill or decode step (with exact
 * FP8 lm_head de-scaling when use_fp8_head is enabled) for full vLLM sampling / logprobs. */
int q4_engine_get_last_logits_f32(q4_engine_t *eng,
				  int B,
				  float *out_f32);

#ifdef __cplusplus
}
#endif

#endif /* Q4_MODEL_H */
