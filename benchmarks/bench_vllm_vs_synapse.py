#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
bench_vllm_vs_synapse.py — Reproducible Head-to-Head Throughput, Latency, Validation & Power
Benchmark: gaudi-open CompiledHybridLLM (Zero SynapseAI) vs Official SynapseAI vllm-gaudi.

Usage examples:
  # 1. gaudi-open v0.6.1 (zero SynapseAI, zero PyTorch):
  python benchmarks/bench_vllm_vs_synapse.py --backend gaudi-open --model /path/to/Qwen4-35B-A3B-FP8 \
      --validate --bench --steady --power --batches 1,4,8,16,32 --spec-k 0

  # 2. gaudi-open v0.6.1 MTP k=3:
  python benchmarks/bench_vllm_vs_synapse.py --backend gaudi-open --model /path/to/Qwen4-35B-A3B-FP8 \
      --bench --steady --power --no-prefill --batches 1,4,8 --spec-k 3

  # 3. Official SynapseAI vllm-gaudi (run inside HPU environment):
  python benchmarks/bench_vllm_vs_synapse.py --backend synapse --model /path/to/Qwen4-35B-A3B-FP8 \
      --tokenizer /path/to/Qwen4-35B-A3B-FP8/tokenizer-compat \
      --bench --steady --power --batches 1,4,8,16,32 --spec-k 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_CORPUS = (
    "Modern AI accelerators pair systolic matrix multiplication engines with high-bandwidth "
    "HBM2E memory stacks and large on-chip SRAM scratchpads. In Gaudi2 HL-225, four DCORE MME "
    "engines deliver 432 TFLOPS in BF16 and 865 TFLOPS in FP8 E4M3 while 24 SIMD VLIW TPC "
    "cores execute elementwise activations, reductions, normalization, and state-space updates "
    "at up to 2.45 TB/s HBM2E bandwidth. Hybrid linear-attention plus sparse Mixture-of-Experts "
    "architectures combine gated delta-net recurrences with grouped full attention and multi-token "
    "prediction for lossless speculative decoding. "
) * 80


class HwmonPowerSampler:
    """20 Hz dual-rail (54V + 12V) habanalabs hwmon board power & telemetry sampler."""

    def __init__(self, accel_idx: int = 0, hz: float = 20.0):
        self.dt = 1.0 / hz
        self.dev_dir = Path(f"/sys/class/accel/accel{accel_idx}/device")
        self.hwmon: Optional[Path] = None
        for h in sorted(glob.glob(str(self.dev_dir / "hwmon/hwmon*"))):
            hp = Path(h)
            try:
                if (hp / "name").read_text().strip().startswith("HL"):
                    self.hwmon = hp
                    break
            except OSError:
                pass
        self.samples: List[Tuple[float, float, float, float, float]] = []
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    @staticmethod
    def _read_int(p: Path) -> int:
        try:
            return int(p.read_text().strip())
        except OSError:
            return 0

    def start(self) -> None:
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            ts = time.monotonic()
            if self.hwmon:
                p54 = self._read_int(self.hwmon / "power1_input") / 1000.0
                p12 = (self._read_int(self.hwmon / "in21_input") * self._read_int(self.hwmon / "curr2_input")) / 1e6
                tc = max((self._read_int(self.hwmon / f"temp{i}_input") for i in (1, 2, 3, 4)), default=0) / 1000.0
                th = max((self._read_int(self.hwmon / f"temp{i}_input") for i in range(5, 11)), default=0) / 1000.0
            else:
                p54 = p12 = tc = th = 0.0
            self.samples.append((ts, p54, p12, tc, th))
            time.sleep(self.dt)

    def summarize(self, t0: float, t1: float) -> Dict[str, float]:
        win = [s for s in self.samples if t0 <= s[0] <= t1]
        if not win:
            return {"p54_w": 0.0, "p12_w": 0.0, "p_tot_w": 0.0, "p_max_w": 0.0,
                    "energy_j": 0.0, "chip_max_c": 0.0, "hbm_max_c": 0.0, "n": 0}
        p54s = [s[1] for s in win]
        p12s = [s[2] for s in win]
        tots = [s[1] + s[2] for s in win]
        p54_m = sum(p54s) / len(p54s)
        p12_m = sum(p12s) / len(p12s)
        ptot_m = sum(tots) / len(tots)
        return {
            "p54_w": p54_m,
            "p12_w": p12_m,
            "p_tot_w": ptot_m,
            "p_max_w": max(tots),
            "energy_j": ptot_m * (t1 - t0),
            "chip_max_c": max(s[3] for s in win),
            "hbm_max_c": max(s[4] for s in win),
            "n": len(win),
        }


def chat_wrap(tok, user_text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def build_needle_prompt(tok, target_tokens: int) -> str:
    prefix = "Remember this secret dessert: cardamom pear tart.\n\n"
    filler = "The quick brown fox jumps over the lazy dog near the sunlit river valley every morning. "
    suffix = "\nQuestion: What is the secret dessert? Answer in 3 words."
    n = max(1, (target_tokens - 40) // 18)
    s = chat_wrap(tok, prefix + filler * n + suffix)
    while len(tok.encode(s)) > target_tokens and n > 1:
        n -= 1
        s = chat_wrap(tok, prefix + filler * n + suffix)
    pad = ""
    while len(tok.encode(chat_wrap(tok, prefix + filler * n + pad + suffix))) < target_tokens:
        pad += " ok"
    return chat_wrap(tok, prefix + filler * n + pad + suffix)


def measure_power_window(sampler: HwmonPowerSampler, step_fn, window_s: float = 12.0, soak_s: float = 2.0) -> Dict[str, float]:
    ts0 = time.monotonic()
    while time.monotonic() - ts0 < soak_s:
        step_fn()
    t0 = time.monotonic()
    units = 0.0
    iters = 0
    while (time.monotonic() - t0 < window_s) or (iters < 3):
        units += float(step_fn())
        iters += 1
    t1 = time.monotonic()
    st = sampler.summarize(t0, t1)
    dt = t1 - t0
    tps = units / dt
    st["tok_s"] = tps
    st["units"] = units
    st["secs"] = dt
    st["iters"] = iters
    st["j_per_tok"] = st["energy_j"] / units if units > 0 else 0.0
    st["tok_per_j"] = units / st["energy_j"] if st["energy_j"] > 0 else 0.0
    return st


def main() -> None:
    ap = argparse.ArgumentParser(description="gaudi-open vs SynapseAI vllm-gaudi benchmark")
    ap.add_argument("--backend", choices=["gaudi-open", "synapse"], required=True)
    ap.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B-FP8 model directory")
    ap.add_argument("--tokenizer", default=None, help="Tokenizer directory (for SynapseAI tokenizer-compat)")
    ap.add_argument("--prefill-text", default=None, help="Optional text file for prefill benchmark")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--spec-k", type=int, default=0)
    ap.add_argument("--batches", default="1,4,8,16,32")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--steady", action="store_true")
    ap.add_argument("--no-prefill", action="store_true")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--power-window", type=float, default=12.0)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    results: Dict[str, object] = {
        "backend": args.backend,
        "spec_k": args.spec_k,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
    }

    sampler: Optional[HwmonPowerSampler] = None
    if args.power:
        sampler = HwmonPowerSampler()
        sampler.start()
        t_i0 = time.monotonic()
        time.sleep(3.0)
        t_i1 = time.monotonic()
        idle = sampler.summarize(t_i0, t_i1)
        results["idle_power"] = idle
        print(f"[IDLE] P54={idle['p54_w']:.1f}W P12={idle['p12_w']:.1f}W Total={idle['p_tot_w']:.1f}W "
              f"Chip={idle['chip_max_c']:.1f}C HBM={idle['hbm_max_c']:.1f}C", flush=True)

    t0 = time.perf_counter()
    if args.backend == "gaudi-open":
        from vllm_gaudi_open import CompiledHybridLLM, SamplingParams, audit_loaded_libs
        llm = CompiledHybridLLM(
            args.model,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            spec_k=args.spec_k,
        )
        _ok, syn_libs = audit_loaded_libs()
        results["synapse_libs"] = syn_libs
        print(f"[AUDIT] SynapseAI libs loaded: {len(syn_libs)} {syn_libs}", flush=True)
    else:
        from vllm import LLM, SamplingParams
        kw = dict(
            model=args.model,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            mamba_ssm_cache_dtype="bfloat16",
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=False,
        )
        if args.tokenizer:
            kw["tokenizer"] = args.tokenizer
        if args.spec_k > 0:
            kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": args.spec_k}
        llm = LLM(**kw)

    startup_s = time.perf_counter() - t0
    results["startup_s"] = startup_s
    print(f"[STARTUP] {args.backend} (spec_k={args.spec_k}) ready in {startup_s:.2f}s", flush=True)
    tok = llm.get_tokenizer()

    if args.validate:
        val_res = {}
        sp_v = SamplingParams(temperature=0.0, max_tokens=48)
        for name, q in [
            ("math", "What is 17 * 23? Answer with just the number."),
            ("code", "Write a Python one-liner to check if a string s is a palindrome."),
        ]:
            out = llm.generate([chat_wrap(tok, q)], sp_v, use_tqdm=False)[0].outputs[0].text
            val_res[name] = out
            print(f"[VAL {name}] {out[:80]!r}", flush=True)
        for nlen in [1024, 4096]:
            if nlen + 32 > args.max_model_len:
                continue
            nprompt = build_needle_prompt(tok, nlen)
            out = llm.generate([nprompt], SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=False)[0].outputs[0].text
            ok = "cardamom" in out.lower() and "pear" in out.lower() and "tart" in out.lower()
            val_res[f"needle_{nlen}"] = {"pass": ok, "text": out}
            print(f"[VAL needle-{nlen}] PASS={ok} text={out!r}", flush=True)
        results["validation"] = val_res

    corpus = Path(args.prefill_text).read_text(encoding="utf-8") if args.prefill_text else DEFAULT_CORPUS
    corpus_ids = tok.encode(corpus)

    if args.bench:
        prefill_res = {}
        if not args.no_prefill:
            for plen in [1024, 4096]:
                if plen + 16 > args.max_model_len:
                    continue
                ids = (corpus_ids * ((plen // max(len(corpus_ids), 1)) + 2))[:plen]
                pstr = tok.decode(ids)
                sp1 = SamplingParams(temperature=0.0, max_tokens=1)
                if args.backend == "gaudi-open":
                    llm.prefill_ids(ids, slot=0)
                    ts = []
                    for _ in range(4):
                        tp0 = time.perf_counter()
                        llm.prefill_ids(ids, slot=0)
                        ts.append((time.perf_counter() - tp0) * 1e3)
                    best_ms = min(ts)
                else:
                    llm.generate([pstr], sp1, use_tqdm=False)
                    ts = []
                    for _ in range(3):
                        tp0 = time.perf_counter()
                        llm.generate([pstr], sp1, use_tqdm=False)
                        ts.append((time.perf_counter() - tp0) * 1e3)
                    best_ms = min(ts)
                tps = plen / (best_ms * 1e-3)
                prefill_res[str(plen)] = {"best_ms": best_ms, "tok_s": tps, "runs_ms": ts}
                print(f"[PREFILL {plen:4d}] {best_ms:6.2f} ms -> {tps:7.1f} tok/s (runs={[round(x,1) for x in ts]})", flush=True)
        results["prefill"] = prefill_res

        base_prompts = [
            chat_wrap(tok, f"Topic {i}: Explain how modern computer processors execute instructions in detail.")
            for i in range(64)
        ]
        sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_new, ignore_eos=True)
        sp_gen2 = SamplingParams(temperature=0.0, max_tokens=args.max_new * 2, ignore_eos=True) if args.steady else None
        decode_res = {}
        for bs in [int(x) for x in args.batches.split(",") if x.strip()]:
            if bs > args.max_num_seqs:
                continue
            batch = base_prompts[:bs]
            llm.generate(batch, sp_gen2 or sp_gen, use_tqdm=False)
            if sp_gen2 is not None:
                llm.generate(batch, sp_gen, use_tqdm=False)
            td0 = time.perf_counter()
            outs = llm.generate(batch, sp_gen, use_tqdm=False)
            dt = time.perf_counter() - td0
            tot_tok = sum(len(o.outputs[0].token_ids) for o in outs)
            e2e_tps = tot_tok / dt
            entry: Dict[str, float] = {"e2e_tok_s": e2e_tps, "e2e_s": dt, "tokens": tot_tok}
            if args.backend == "gaudi-open" and llm.last_decode_step_us:
                steps = llm.last_decode_step_us
                steady_s = sum(steps) * 1e-6
                steady_tps = (tot_tok - bs) / steady_s if steady_s > 0 else 0.0
                entry["steady_tok_s"] = steady_tps
                entry["ms_per_step"] = (steady_s / len(steps)) * 1e3
                entry["tok_per_step"] = (tot_tok - bs) / (bs * len(steps))
            if sp_gen2 is not None:
                td2 = time.perf_counter()
                outs2 = llm.generate(batch, sp_gen2, use_tqdm=False)
                dt2 = time.perf_counter() - td2
                dt_st = max(dt2 - dt, 1e-6)
                st_tok = sum(len(o.outputs[0].token_ids) for o in outs2) - tot_tok
                entry["diff_steady_tok_s"] = st_tok / dt_st
                if "steady_tok_s" not in entry:
                    entry["steady_tok_s"] = st_tok / dt_st
                    entry["ms_per_step"] = (dt_st / args.max_new) * 1e3
            decode_res[str(bs)] = entry
            print(f"[DECODE B={bs:2d} k={args.spec_k}] e2e={e2e_tps:7.1f} tok/s | "
                  f"steady={entry.get('steady_tok_s', 0):7.1f} tok/s ({entry.get('ms_per_step', 0):5.2f} ms/step)", flush=True)
        results["decode"] = decode_res

    if args.power and sampler is not None:
        pwr_res = {}
        base_prompts = [
            chat_wrap(tok, f"Topic {i}: Explain how modern computer processors execute instructions in detail.")
            for i in range(64)
        ]
        # 1. Prefill-1024 power (only when spec_k == 0 and not no_prefill)
        if args.spec_k == 0 and not args.no_prefill:
            ids1024 = (corpus_ids * ((1024 // max(len(corpus_ids), 1)) + 2))[:1024]
            pstr1024 = tok.decode(ids1024)
            sp1 = SamplingParams(temperature=0.0, max_tokens=1)
            def _pf_step() -> float:
                if args.backend == "gaudi-open":
                    llm.prefill_ids(ids1024, slot=0)
                else:
                    llm.generate([pstr1024], sp1, use_tqdm=False)
                return 1024.0
            pwr_res["prefill_1024"] = measure_power_window(sampler, _pf_step, args.power_window)
            p = pwr_res["prefill_1024"]
            print(f"[PWR prefill_1024] {p['tok_s']:7.1f} tok/s | Tot={p['p_tot_w']:5.1f}W (P54={p['p54_w']:.1f}W P12={p['p12_w']:.1f}W) "
                  f"| {p['j_per_tok']:.4f} J/tok ({p['tok_per_j']:.2f} tok/J) | HBM={p['hbm_max_c']:.1f}C", flush=True)

        # 2. Decode power for representative batch sizes
        sp_p = SamplingParams(temperature=0.0, max_tokens=args.max_new, ignore_eos=True)
        pwr_batches = [1, 8] if args.spec_k == 0 else [1, 4]
        for bs in pwr_batches:
            if bs > args.max_num_seqs:
                continue
            batch = base_prompts[:bs]
            def _dec_step(b=batch) -> float:
                outs = llm.generate(b, sp_p, use_tqdm=False)
                return float(sum(len(o.outputs[0].token_ids) for o in outs))
            key = f"decode_B{bs}_k{args.spec_k}"
            pwr_res[key] = measure_power_window(sampler, _dec_step, args.power_window)
            p = pwr_res[key]
            print(f"[PWR {key:14s}] {p['tok_s']:7.1f} tok/s | Tot={p['p_tot_w']:5.1f}W (P54={p['p54_w']:.1f}W P12={p['p12_w']:.1f}W) "
                  f"| {p['j_per_tok']:.3f} J/tok ({p['tok_per_j']:.2f} tok/J) | HBM={p['hbm_max_c']:.1f}C", flush=True)
        results["power"] = pwr_res
        sampler.stop()

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[SAVED] {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
