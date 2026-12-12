# SPDX-License-Identifier: Apache-2.0
"""Full-Silicon Compiled AOT .gplan Hybrid Engine (Zero-SynapseAI, Zero-PyTorch) for vllm-gaudi-open.

Drives Intel Gaudi2 (HL-225) at full 4-DCORE MME, 24-TPC, 48 MiB SRAM, and HBM2E potential via
libgaudi_open_hybrid.so (shared gaudi-open mme_gen + 26-queue Upper-CP graph engine + 38 pure-ALU
open TPC kernels with lookup=0).
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_PKG_DIR = Path(__file__).resolve().parent
DEFAULT_HYBRID_LIB = str(_PKG_DIR / "libgaudi_open_hybrid.so")
DEFAULT_HYBRID_KERNELS_DIR = str(_PKG_DIR / "hybrid_kernels")

FORBIDDEN_LIBS = (
    "libsynapse",
    "libscal",
    "libtpcfuser",
    "libcomplexguid",
    "libtpc_kernels",
    "habana_frameworks",
    "libhabanalabs",
    "libhlml",
    "libhcl",
)


def audit_loaded_libs() -> Tuple[bool, List[str]]:
    """Inspect /proc/self/maps to verify ZERO closed Intel/SynapseAI libraries are loaded."""
    found = set()
    with open("/proc/self/maps", "r", encoding="utf-8") as f:
        for line in f:
            low = line.lower()
            for pat in FORBIDDEN_LIBS:
                if pat in low:
                    parts = line.strip().split()
                    found.add(parts[-1] if len(parts) >= 6 else pat)
    return (len(found) == 0), sorted(found)


class HybridEngineStats(ctypes.Structure):
    _fields_ = [
        ("load_sec", ctypes.c_double),
        ("hbm_weights_gb", ctypes.c_double),
        ("hbm_kv_gb", ctypes.c_double),
        ("last_plan_sobs", ctypes.c_uint32),
        ("last_plan_mme_ops", ctypes.c_uint32),
        ("last_plan_tpc_launches", ctypes.c_uint32),
        ("last_step_us", ctypes.c_double),
    ]


class OpenTokenizer:
    """Zero-PyTorch tokenizer wrapping Rust `tokenizers` + Jinja2 chat template."""

    def __init__(self, tokenizer_dir: str):
        import jinja2
        import tokenizers

        tdir = Path(tokenizer_dir)
        self._tok = tokenizers.Tokenizer.from_file(str(tdir / "tokenizer.json"))
        cfg = json.loads((tdir / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.eos_token = cfg.get("eos_token", "<|im_end|>")
        self.eos_token_id = self._tok.token_to_id(self.eos_token)
        self.pad_token_id = self._tok.token_to_id("<|endoftext|>")
        if self.pad_token_id is None:
            self.pad_token_id = 248044
        self.stop_token_ids = {248044, 248046}
        if self.eos_token_id is not None:
            self.stop_token_ids.add(int(self.eos_token_id))
        tpl_path = tdir / "chat_template.jinja"
        if tpl_path.exists():
            src = tpl_path.read_text(encoding="utf-8")
            src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)
            env = jinja2.Environment(
                trim_blocks=True,
                lstrip_blocks=True,
                extensions=["jinja2.ext.loopcontrols"],
            )
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
            self._chat_tpl = env.from_string(src)
        else:
            self._chat_tpl = None

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode([int(x) for x in ids], skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        **kwargs,
    ):
        if self._chat_tpl is not None:
            rendered = self._chat_tpl.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                eos_token=self.eos_token,
                **kwargs,
            )
        else:
            parts = []
            if not enable_thinking:
                parts.append("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
                if not enable_thinking:
                    parts.append("<think></think>")
            rendered = "".join(parts)
        return self.encode(rendered) if tokenize else rendered


@dataclass
class SamplingParams:
    temperature: float = 0.0
    max_tokens: int = 128
    ignore_eos: bool = False
    stop_token_ids: Optional[List[int]] = None


@dataclass
class CompletionOutput:
    index: int
    text: str
    token_ids: List[int]
    finish_reason: str = "length"


@dataclass
class RequestOutput:
    request_id: str
    prompt: str
    prompt_token_ids: List[int]
    outputs: List[CompletionOutput] = field(default_factory=list)


class CompiledHybridLLM:
    """Drop-in vLLM-style LLM backed by gaudi-open's full-silicon libgaudi_open_hybrid.so."""

    def __init__(
        self,
        model: str,
        tokenizer: Optional[str] = None,
        kernels_dir: Optional[str] = None,
        lib_path: Optional[str] = None,
        max_num_seqs: int = 32,
        max_model_len: int = 8192,
        precompile_batches: Sequence[int] = (1, 4, 8, 16, 32),
        spec_k: int = 0,
        precompile_mtp_batches: Sequence[int] = (1, 4, 8),
        **kwargs,
    ):
        self.model_dir = model
        self.max_num_seqs = int(max_num_seqs)
        self.max_model_len = int(max_model_len)
        self.spec_k = int(spec_k)

        tok_dir = tokenizer or (
            str(Path(model) / "tokenizer-compat")
            if (Path(model) / "tokenizer-compat").is_dir()
            else model
        )
        self._tokenizer = OpenTokenizer(tok_dir)

        kdir = kernels_dir or os.environ.get("GAUDI_OPEN_HYBRID_KERNELS_DIR") or DEFAULT_HYBRID_KERNELS_DIR
        lpath = lib_path or os.environ.get("GAUDI_OPEN_HYBRID_LIB") or DEFAULT_HYBRID_LIB
        self._lib = ctypes.CDLL(lpath)
        self._bind_api()

        t0 = time.perf_counter()
        self._eng = self._lib.q4_engine_create(
            self.model_dir.encode("utf-8"),
            kdir.encode("utf-8"),
            self.max_num_seqs,
            self.max_model_len,
        )
        if not self._eng:
            raise RuntimeError("q4_engine_create failed")

        self.has_mtp = bool(self._lib.q4_engine_has_mtp(self._eng))
        if self.spec_k > 0 and not self.has_mtp:
            raise RuntimeError(f"spec_k={self.spec_k} requested, but checkpoint has no MTP weights")

        self.compile_times_ms: Dict[int, float] = {}
        for bs in precompile_batches:
            if 1 <= bs <= self.max_num_seqs:
                ms = float(self._lib.q4_engine_compile_decode(self._eng, int(bs)))
                if ms < 0:
                    raise RuntimeError(f"q4_engine_compile_decode(B={bs}) failed")
                self.compile_times_ms[int(bs)] = ms

        self.mtp_compile_times_ms: Dict[Tuple[int, int], float] = {}
        if self.spec_k > 0:
            for bs in precompile_mtp_batches:
                if 1 <= bs <= self.max_num_seqs and bs * (self.spec_k + 1) <= 32:
                    ms = float(self._lib.q4_engine_compile_mtp(self._eng, int(bs), self.spec_k))
                    if ms < 0:
                        raise RuntimeError(f"q4_engine_compile_mtp(B={bs}, k={self.spec_k}) failed")
                    self.mtp_compile_times_ms[(int(bs), self.spec_k)] = ms

        self.ready_sec = time.perf_counter() - t0
        self.last_prefill_us = 0.0
        self.last_decode_step_us: List[float] = []
        self.last_mtp_stats: Dict[str, float] = {}

    def _bind_api(self):
        L = self._lib
        L.q4_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        L.q4_engine_create.restype = ctypes.c_void_p
        L.q4_engine_destroy.argtypes = [ctypes.c_void_p]
        L.q4_engine_destroy.restype = None
        L.q4_engine_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(HybridEngineStats)]
        L.q4_engine_get_stats.restype = None
        L.q4_engine_compile_decode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q4_engine_compile_decode.restype = ctypes.c_double
        L.q4_engine_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ]
        L.q4_engine_prefill.restype = ctypes.c_int
        L.q4_engine_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ]
        L.q4_engine_decode_step.restype = ctypes.c_int
        L.q4_engine_has_mtp.argtypes = [ctypes.c_void_p]
        L.q4_engine_has_mtp.restype = ctypes.c_bool
        L.q4_engine_compile_mtp.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.q4_engine_compile_mtp.restype = ctypes.c_double
        L.q4_engine_prefill_mtp.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.q4_engine_prefill_mtp.restype = ctypes.c_int
        L.q4_engine_mtp_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ]
        L.q4_engine_mtp_step.restype = ctypes.c_int

    @property
    def tokenizer(self) -> OpenTokenizer:
        return self._tokenizer

    def get_tokenizer(self) -> OpenTokenizer:
        return self._tokenizer

    def prefill_ids(self, token_ids: Sequence[int], slot: int = 0) -> int:
        L = len(token_ids)
        tok_arr = (ctypes.c_int64 * L)(*token_ids)
        seq_arr = (ctypes.c_int32 * 1)(slot)
        out_arr = (ctypes.c_int32 * 1)()
        us = ctypes.c_double(0.0)
        rc = self._lib.q4_engine_prefill(
            self._eng, 1, L, tok_arr, seq_arr, out_arr, ctypes.byref(us)
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_prefill(L={L}) failed rc={rc}")
        self.last_prefill_us = us.value
        return int(out_arr[0])

    def get_stats(self) -> HybridEngineStats:
        st = HybridEngineStats()
        self._lib.q4_engine_get_stats(self._eng, ctypes.byref(st))
        return st

    def close(self):
        if getattr(self, "_eng", None):
            self._lib.q4_engine_destroy(self._eng)
            self._eng = None

    def __del__(self):
        self.close()

    def generate(
        self,
        prompts: Sequence[str],
        sampling_params: Optional[SamplingParams] = None,
        use_tqdm: bool = False,
        spec_k: Optional[int] = None,
    ) -> List[RequestOutput]:
        sp = sampling_params or SamplingParams()
        if sp.temperature > 0.0:
            raise NotImplementedError("Only greedy decoding (temperature=0.0) is currently implemented.")
        B = len(prompts)
        if B == 0:
            return []
        if B > self.max_num_seqs:
            raise ValueError(f"Batch size {B} exceeds max_num_seqs={self.max_num_seqs}")

        k = self.spec_k if spec_k is None else int(spec_k)
        use_mtp = k > 0 and sp.max_tokens > 1 and self.has_mtp and B * (k + 1) <= 32

        prompt_ids_list = [self._tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        stop_ids = set() if sp.ignore_eos else set(self._tokenizer.stop_token_ids)
        if sp.stop_token_ids and not sp.ignore_eos:
            stop_ids.update(sp.stop_token_ids)

        eos_pad = 248044
        first_tokens = [0] * B
        drafts: List[List[int]] = [[0] * max(k, 1) for _ in range(B)]
        positions = [0] * B
        prev2 = [[eos_pad, eos_pad] for _ in range(B)]
        total_prefill_us = 0.0

        by_len: Dict[int, List[int]] = {}
        for i, ids in enumerate(prompt_ids_list):
            by_len.setdefault(len(ids), []).append(i)

        for L, idxs in by_len.items():
            max_chunk_b = max(1, 4096 // max(L, 1))
            for off in range(0, len(idxs), max_chunk_b):
                grp = idxs[off : off + max_chunk_b]
                bg = len(grp)
                flat = [t for i in grp for t in prompt_ids_list[i]]
                tok_arr = (ctypes.c_int64 * (bg * L))(*flat)
                seq_arr = (ctypes.c_int32 * bg)(*grp)
                out_arr = (ctypes.c_int32 * bg)()
                us = ctypes.c_double(0.0)
                if use_mtp:
                    draft_arr = (ctypes.c_int32 * (bg * k))()
                    rc = self._lib.q4_engine_prefill_mtp(
                        self._eng, bg, L, k, tok_arr, seq_arr, out_arr, draft_arr, ctypes.byref(us)
                    )
                    if rc != 0:
                        raise RuntimeError(f"q4_engine_prefill_mtp(B={bg}, L={L}, k={k}) failed rc={rc}")
                    for j, i in enumerate(grp):
                        drafts[i] = [int(draft_arr[j * k + d]) for d in range(k)]
                else:
                    rc = self._lib.q4_engine_prefill(
                        self._eng, bg, L, tok_arr, seq_arr, out_arr, ctypes.byref(us)
                    )
                    if rc != 0:
                        raise RuntimeError(f"q4_engine_prefill(B={bg}, L={L}) failed rc={rc}")
                total_prefill_us += us.value
                for j, i in enumerate(grp):
                    first_tokens[i] = int(out_arr[j])
                    positions[i] = L
                    ids = prompt_ids_list[i]
                    prev2[i][0] = ids[-2] if L >= 2 else eos_pad
                    prev2[i][1] = ids[-1] if L >= 1 else eos_pad

        self.last_prefill_us = total_prefill_us
        self.last_decode_step_us = []
        self.last_mtp_stats = {}

        generated: List[List[int]] = [[] for _ in range(B)]
        finished = [False] * B
        cur_tok = list(first_tokens)
        finish_reason = ["length"] * B

        for i in range(B):
            if sp.max_tokens >= 1:
                t = cur_tok[i]
                if not sp.ignore_eos and t in stop_ids:
                    finished[i] = True
                    finish_reason[i] = "stop"
                else:
                    generated[i].append(t)
                    if len(generated[i]) >= sp.max_tokens:
                        finished[i] = True

        if sp.max_tokens > 1 and not all(finished):
            if use_mtp:
                if (B, k) not in self.mtp_compile_times_ms:
                    ms = float(self._lib.q4_engine_compile_mtp(self._eng, B, k))
                    if ms < 0:
                        raise RuntimeError(f"q4_engine_compile_mtp(B={B}, k={k}) failed")
                    self.mtp_compile_times_ms[(B, k)] = ms

                T = k + 1
                in_arr = (ctypes.c_int64 * (B * T))()
                prev_arr = (ctypes.c_int64 * (2 * B))()
                pos_arr = (ctypes.c_int32 * B)()
                seq_arr = (ctypes.c_int32 * B)(*range(B))
                em_arr = (ctypes.c_int32 * (B * T))()
                nem_arr = (ctypes.c_int32 * B)()
                ndraft_arr = (ctypes.c_int32 * (B * k))()
                us = ctypes.c_double(0.0)
                draft_calls = 0
                accepted_total = 0
                steps = 0

                while not all(finished):
                    in_copy = []
                    for i in range(B):
                        row = [cur_tok[i]] + drafts[i]
                        in_copy.append(row)
                        base = i * T
                        for t in range(T):
                            in_arr[base + t] = row[t]
                        prev_arr[2 * i] = prev2[i][0]
                        prev_arr[2 * i + 1] = prev2[i][1]
                        pos_arr[i] = positions[i]

                    rc = self._lib.q4_engine_mtp_step(
                        self._eng, B, k, in_arr, prev_arr, pos_arr, seq_arr,
                        em_arr, nem_arr, ndraft_arr, ctypes.byref(us),
                    )
                    if rc != 0:
                        raise RuntimeError(f"q4_engine_mtp_step(B={B}, k={k}) failed rc={rc}")
                    self.last_decode_step_us.append(us.value)
                    steps += 1

                    for i in range(B):
                        n_em = int(nem_arr[i])
                        em = [int(em_arr[i * T + t]) for t in range(n_em)]
                        hist = [prev2[i][0], prev2[i][1]] + in_copy[i][:n_em]
                        prev2[i][0] = hist[-2]
                        prev2[i][1] = hist[-1]
                        positions[i] += n_em
                        cur_tok[i] = em[-1]
                        drafts[i] = [int(ndraft_arr[i * k + d]) for d in range(k)]

                        if finished[i]:
                            continue
                        draft_calls += 1
                        accepted_total += n_em - 1
                        for tok_id in em:
                            if not sp.ignore_eos and tok_id in stop_ids:
                                finished[i] = True
                                finish_reason[i] = "stop"
                                break
                            generated[i].append(tok_id)
                            if len(generated[i]) >= sp.max_tokens:
                                finished[i] = True
                                break

                self.last_mtp_stats = {
                    "steps": steps,
                    "drafts": draft_calls,
                    "accepted": accepted_total,
                    "tok_per_step": (draft_calls + accepted_total) / max(draft_calls, 1),
                    "accept_rate": accepted_total / max(draft_calls * k, 1),
                }
            else:
                if B not in self.compile_times_ms:
                    ms = float(self._lib.q4_engine_compile_decode(self._eng, B))
                    if ms < 0:
                        raise RuntimeError(f"q4_engine_compile_decode(B={B}) failed")
                    self.compile_times_ms[B] = ms

                tok_arr = (ctypes.c_int64 * B)()
                prev_arr = (ctypes.c_int64 * (2 * B))()
                pos_arr = (ctypes.c_int32 * B)()
                seq_arr = (ctypes.c_int32 * B)(*range(B))
                out_arr = (ctypes.c_int32 * B)()
                us = ctypes.c_double(0.0)

                for _step in range(1, sp.max_tokens):
                    if all(finished):
                        break
                    for i in range(B):
                        tok_arr[i] = cur_tok[i]
                        prev_arr[2 * i] = prev2[i][0]
                        prev_arr[2 * i + 1] = prev2[i][1]
                        pos_arr[i] = positions[i]

                    rc = self._lib.q4_engine_decode_step(
                        self._eng, B, tok_arr, prev_arr, pos_arr, seq_arr, out_arr, ctypes.byref(us)
                    )
                    if rc != 0:
                        raise RuntimeError(f"q4_engine_decode_step(B={B}) failed rc={rc}")
                    self.last_decode_step_us.append(us.value)

                    for i in range(B):
                        if finished[i]:
                            continue
                        prev2[i][0] = prev2[i][1]
                        prev2[i][1] = cur_tok[i]
                        positions[i] += 1
                        nxt = int(out_arr[i])
                        cur_tok[i] = nxt
                        if not sp.ignore_eos and nxt in stop_ids:
                            finished[i] = True
                            finish_reason[i] = "stop"
                        else:
                            generated[i].append(nxt)

        outputs = []
        for i in range(B):
            text = self._tokenizer.decode(generated[i], skip_special_tokens=True)
            outputs.append(
                RequestOutput(
                    request_id=str(i),
                    prompt=prompts[i],
                    prompt_token_ids=prompt_ids_list[i],
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text=text,
                            token_ids=generated[i],
                            finish_reason=finish_reason[i],
                        )
                    ],
                )
            )
        return outputs


def chat_wrap(tok: OpenTokenizer, user_text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
