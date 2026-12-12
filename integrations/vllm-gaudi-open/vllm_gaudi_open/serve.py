# SPDX-License-Identifier: Apache-2.0
"""OpenAI-Compatible Multimodal Vision & Text HTTP Server for Intel Gaudi2 (HL-225, ZERO SynapseAI).

Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (text, OpenAI `image_url` base64/file/URL, and multi-frame `video_url`)

Powered by `CompiledHybridLLM` (`libgaudi_open_hybrid.so` — 161+ tok/s plain / 209+ tok/s lossless
MTP k=3 on Qwen4-35B-A3B-FP8) + `Qwen4VisionEncoder` (27-layer ViT) + `q4_engine_prefill_embeds`.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import torch

from .compiled_hybrid import CompiledHybridLLM, SamplingParams, audit_loaded_libs
from .multimodal import (
    build_multimodal_prompt_ids,
    merge_vision_embeddings,
    preprocess_image,
    preprocess_video,
)
from .vision_encoder import Qwen4VisionEncoder


class MultimodalServingEngine:
    """Thread-safe Multimodal + Text Serving Engine backed by gaudi-open full-silicon `.gplan`."""

    def __init__(
        self,
        model_dir: str,
        model_name: Optional[str] = None,
        max_num_seqs: int = 8,
        max_model_len: int = 4096,
        spec_k: int = 3,
        load_vision: bool = True,
    ):
        self.model_dir = model_dir
        self.model_name = model_name or model_dir
        self.lock = threading.Lock()
        self.llm = CompiledHybridLLM(
            model=model_dir,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            precompile_batches=(1, 4),
            spec_k=spec_k,
            precompile_mtp_batches=(1,) if spec_k > 0 else (),
        )
        self.vision: Optional[Qwen4VisionEncoder] = None
        if load_vision:
            self.vision = Qwen4VisionEncoder(None, model_dir)
            self.vision.load_weights()

    def _parse_openai_messages(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[Optional[str], str, List[Any], List[Any]]:
        sys_parts: List[str] = []
        text_parts: List[str] = []
        images: List[Any] = []
        videos: List[Any] = []

        for m in messages:
            role = str(m.get("role", "user")).lower()
            content = m.get("content", "")
            if role == "system":
                if isinstance(content, str):
                    sys_parts.append(content)
                continue
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    itype = str(item.get("type", "")).lower()
                    if itype == "text":
                        text_parts.append(str(item.get("text", "")))
                    elif itype == "image_url":
                        iu = item.get("image_url", {})
                        url = iu.get("url") if isinstance(iu, dict) else iu
                        if url:
                            images.append(url)
                    elif itype == "image":
                        val = item.get("image") or item.get("url")
                        if val is not None:
                            images.append(val)
                    elif itype in ("video_url", "video"):
                        vu = item.get("video_url") or item.get("video") or {}
                        if isinstance(vu, dict) and "frames" in vu:
                            videos.append(vu["frames"])
                        elif isinstance(vu, list):
                            videos.append(vu)

        sys_prompt = "\n".join(sys_parts) if sys_parts else None
        user_text = "\n".join(p for p in text_parts if p)
        return sys_prompt, user_text, images, videos

    def chat_completion(self, req: Dict[str, Any]) -> Dict[str, Any]:
        messages = req.get("messages", [])
        max_tokens = int(req.get("max_tokens", 128) or 128)
        temperature = float(req.get("temperature", 0.0) or 0.0)
        enable_thinking = bool(req.get("enable_thinking", False))
        spec_k = req.get("spec_k", None)

        sys_prompt, user_text, images, videos = self._parse_openai_messages(messages)
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)

        t_req0 = time.perf_counter()
        vision_ms = 0.0

        with self.lock:
            if images or videos:
                if self.vision is None:
                    self.vision = Qwen4VisionEncoder(None, self.model_dir)
                    self.vision.load_weights()

                img_pvs: List[torch.Tensor] = []
                img_grids: List[Tuple[int, int, int]] = []
                for im in images:
                    pv, gr = preprocess_image(im)
                    img_pvs.append(pv)
                    img_grids.append(gr)

                vid_pvs: List[torch.Tensor] = []
                vid_grids: List[Tuple[int, int, int]] = []
                for vid in videos:
                    pv, gr = preprocess_video(vid)
                    vid_pvs.append(pv)
                    vid_grids.append(gr)

                vis_embeds_list: List[torch.Tensor] = []
                if img_pvs:
                    ve, v_us = self.vision.encode(torch.cat(img_pvs, dim=0), img_grids)
                    vis_embeds_list.append(ve)
                    vision_ms += v_us / 1e3
                if vid_pvs:
                    ve, v_us = self.vision.encode(torch.cat(vid_pvs, dim=0), vid_grids)
                    vis_embeds_list.append(ve)
                    vision_ms += v_us / 1e3

                all_vis = torch.cat(vis_embeds_list, dim=0)
                prompt_ids = build_multimodal_prompt_ids(
                    self.llm.tokenizer,
                    user_text=user_text,
                    image_grids=img_grids,
                    video_grids=vid_grids,
                    system_prompt=sys_prompt,
                    enable_thinking=enable_thinking,
                )
                text_u16 = self.llm.get_embed_rows(prompt_ids)
                merged_u16 = merge_vision_embeddings(text_u16, prompt_ids, all_vis)
                out = self.llm.generate_multimodal(
                    merged_u16, prompt_ids, sampling_params=sp, slot=0, spec_k=spec_k
                )
            else:
                prompt_str = self.llm.tokenizer.apply_chat_template(
                    [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                out = self.llm.generate([prompt_str], sampling_params=sp, spec_k=spec_k)[0]

            comp = out.outputs[0]
            prompt_toks = len(out.prompt_token_ids)
            comp_toks = len(comp.token_ids)
            decode_us = sum(self.llm.last_decode_step_us)
            decode_tok_s = (
                (max(comp_toks - 1, 0) / (decode_us * 1e-6)) if decode_us > 0 else 0.0
            )
            mtp_stats = dict(self.llm.last_mtp_stats)
            prefill_ms = self.llm.last_prefill_us / 1e3

        clean, bad = audit_loaded_libs()
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": comp.text},
                    "finish_reason": comp.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
            },
            "gaudi_open_metrics": {
                "vision_ms": round(vision_ms, 2),
                "prefill_ms": round(prefill_ms, 2),
                "decode_tok_s": round(decode_tok_s, 1),
                "total_ms": round((time.perf_counter() - t_req0) * 1e3, 2),
                "mtp": mtp_stats,
                "synapseai_libs": 0 if clean else len(bad),
            },
        }

    def close(self) -> None:
        self.llm.close()


def create_server(engine: MultimodalServingEngine, host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                clean, bad = audit_loaded_libs()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "backend": "gaudi-open",
                        "version": "0.7.0",
                        "model": engine.model_name,
                        "vision_enabled": engine.vision is not None,
                        "has_mtp": engine.llm.has_mtp,
                        "synapseai_libs": 0 if clean else len(bad),
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_name,
                                "object": "model",
                                "owned_by": "gaudi-open",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                resp = engine.chat_completion(body)
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="gaudi-open OpenAI-Compatible Multimodal Vision Server (Zero SynapseAI)")
    ap.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B-FP8 model directory")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--spec-k", type=int, default=3, help="MTP speculative draft depth (0..3)")
    ap.add_argument("--no-vision", action="store_true", help="Disable vision encoder loading")
    args = ap.parse_args()

    engine = MultimodalServingEngine(
        model_dir=args.model,
        model_name=args.served_model_name or args.model,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        spec_k=args.spec_k,
        load_vision=not args.no_vision,
    )
    srv = create_server(engine, host=args.host, port=args.port)
    print(f"[gaudi-open v0.7.0] OpenAI Multimodal Server listening on http://{args.host}:{args.port} (0 SynapseAI libs)")
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        engine.close()


if __name__ == "__main__":
    main()
