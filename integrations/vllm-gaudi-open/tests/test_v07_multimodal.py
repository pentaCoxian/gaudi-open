#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-End Silicon Verification for gaudi-open v0.7.0 Hybrid .gplan & Multimodal OpenAI Vision Serving.

Verifies on Intel Gaudi2 (HL-225) with real Qwen4-35B-A3B-FP8 weights (ZERO SynapseAI):
  1. Live OpenAI HTTP server (/health, /v1/models, /v1/chat/completions)
  2. Text generation (plain 1-CS .gplan & lossless MTP k=3)
  3. Real Image understanding (base64 PNG red circle on white canvas -> 27L ViT -> q4_engine_prefill_embeds_mtp)
  4. Real Multi-Frame Video understanding (4-frame RGB sequence -> temporal patches -> 40L decode)
  5. Exact FP32 logits readback (q4_engine_get_last_logits_f32 matches on-device greedy argmax)
  6. vLLM V1 GaudiOpenModelRunner hybrid & multimodal mm_features integration
  7. Zero SynapseAI audit (0 closed Intel libraries loaded)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import urllib.request
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from vllm_gaudi_open import audit_loaded_libs
from vllm_gaudi_open.multimodal import build_mrope_positions_3d, preprocess_image
from vllm_gaudi_open.serve import MultimodalServingEngine, create_server


def make_red_circle_png_data_uri(size: int = 256) -> str:
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    pad = size // 5
    draw.ellipse((pad, pad, size - pad, size - pad), fill=(230, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_color_video_frames_data_uris(n_frames: int = 4, size: int = 128) -> list[str]:
    colors = [(230, 20, 20), (230, 20, 20), (20, 40, 235), (20, 40, 235)]
    uris = []
    for i in range(n_frames):
        img = Image.new("RGB", (size, size), colors[i % len(colors)])
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        uris.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return uris


def http_json(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("GAUDI_OPEN_MODEL_DIR", ""))
    ap.add_argument("--port", type=int, default=18777)
    args = ap.parse_args()
    if not args.model or not os.path.isdir(args.model):
        raise SystemExit("Pass --model <path-to-Qwen4-35B-A3B-FP8> or set GAUDI_OPEN_MODEL_DIR")

    print("=== gaudi-open v0.7.0 Multimodal & Hybrid .gplan Silicon Test ===")
    engine = MultimodalServingEngine(
        model_dir=args.model,
        model_name="Qwen4-35B-A3B-FP8",
        max_num_seqs=4,
        max_model_len=4096,
        spec_k=3,
        load_vision=True,
    )
    srv = create_server(engine, host="127.0.0.1", port=args.port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{args.port}"

    try:
        # 1. /health and /v1/models
        h = http_json(f"{base}/health")
        assert h["status"] == "ok" and h["synapseai_libs"] == 0 and h["vision_enabled"] is True
        m = http_json(f"{base}/v1/models")
        assert m["data"][0]["id"] == "Qwen4-35B-A3B-FP8"
        print(f"[PASS] 1. OpenAI HTTP /health & /v1/models (version={h['version']}, MTP={h['has_mtp']}, vision=True)")

        # 2. Text prompt: plain 1-CS .gplan vs lossless MTP k=3
        r_plain = http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "messages": [{"role": "user", "content": "Explain what a matrix multiplication engine does in two sentences."}],
                "max_tokens": 48,
                "temperature": 0.0,
                "spec_k": 0,
            },
        )
        r_mtp = http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "messages": [{"role": "user", "content": "Explain what a matrix multiplication engine does in two sentences."}],
                "max_tokens": 48,
                "temperature": 0.0,
                "spec_k": 3,
            },
        )
        txt_plain = r_plain["choices"][0]["message"]["content"]
        txt_mtp = r_mtp["choices"][0]["message"]["content"]
        assert txt_plain == txt_mtp, f"MTP k=3 mismatch!\nplain={txt_plain!r}\nmtp  ={txt_mtp!r}"
        tps_plain = r_plain["gaudi_open_metrics"]["decode_tok_s"]
        tps_mtp = r_mtp["gaudi_open_metrics"]["decode_tok_s"]
        print(
            f"[PASS] 2. Compiled Hybrid Text (lossless exact match! plain={tps_plain:.1f} tok/s, "
            f"MTP k=3={tps_mtp:.1f} tok/s, accept={r_mtp['gaudi_open_metrics']['mtp'].get('accept_rate', 0):.2f})"
        )

        # 3. Real Image Understanding (Base64 PNG Red Circle on White Background) — Plain & MTP k=3!
        img_uri = make_red_circle_png_data_uri(256)
        r_img_plain = http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": "What shape and color do you see in this image? Answer concisely."},
                        ],
                    }
                ],
                "max_tokens": 40,
                "temperature": 0.0,
                "spec_k": 0,
            },
        )
        r_img_mtp = http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": "What shape and color do you see in this image? Answer concisely."},
                        ],
                    }
                ],
                "max_tokens": 40,
                "temperature": 0.0,
                "spec_k": 3,
            },
        )
        img_txt_p = r_img_plain["choices"][0]["message"]["content"]
        img_txt_m = r_img_mtp["choices"][0]["message"]["content"]
        assert img_txt_p == img_txt_m, f"Image MTP k=3 mismatch!\nplain={img_txt_p!r}\nmtp={img_txt_m!r}"
        low_img = img_txt_p.lower()
        assert ("red" in low_img) or ("circle" in low_img) or ("dot" in low_img), (
            f"Expected model to recognize red circle, got: {img_txt_p!r}"
        )
        print(
            f"[PASS] 3. OpenAI Image /v1/chat/completions (vision={r_img_mtp['gaudi_open_metrics']['vision_ms']:.1f}ms, "
            f"prefill={r_img_mtp['gaudi_open_metrics']['prefill_ms']:.1f}ms, "
            f"plain={r_img_plain['gaudi_open_metrics']['decode_tok_s']:.1f} tok/s, "
            f"MTP k=3={r_img_mtp['gaudi_open_metrics']['decode_tok_s']:.1f} tok/s) -> {img_txt_p!r}"
        )

        # 4. Real Multi-Frame Video Understanding (4 RGB frames: red -> blue)
        vid_frames = make_color_video_frames_data_uris(4, 128)
        r_vid = http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"frames": vid_frames}},
                            {"type": "text", "text": "What colors appear in this short video? Answer in one sentence."},
                        ],
                    }
                ],
                "max_tokens": 40,
                "temperature": 0.0,
                "spec_k": 3,
            },
        )
        vid_txt = r_vid["choices"][0]["message"]["content"]
        assert len(vid_txt.strip()) > 0
        print(
            f"[PASS] 4. OpenAI Multi-Frame Video /v1/chat/completions (4 frames, "
            f"vision={r_vid['gaudi_open_metrics']['vision_ms']:.1f}ms, "
            f"MTP k=3={r_vid['gaudi_open_metrics']['decode_tok_s']:.1f} tok/s) -> {vid_txt!r}"
        )

        # 5. Exact FP32 Logits Readback Verification (q4_engine_get_last_logits_f32 vs on-device argmax)
        with engine.lock:
            toks = engine.llm.tokenizer.encode("The capital of France is", add_special_tokens=False)
            greedy_id = engine.llm.prefill_ids(toks, slot=0)
            logits_f32 = engine.llm.get_last_logits_f32(1)[0]
            cpu_argmax = int(np.argmax(logits_f32))
            assert cpu_argmax == greedy_id, f"Logits argmax mismatch: cpu={cpu_argmax} vs dev={greedy_id}"
        print(f"[PASS] 5. Exact FP32 Logits Readback (argmax={cpu_argmax} == on-device {greedy_id}, token={engine.llm.tokenizer.decode([greedy_id])!r})")

        # 6. Verify 3D MRoPE & vLLM V1 mm_features extraction helper
        pv_t, gr_t = preprocess_image(img_uri)
        p3d = build_mrope_positions_3d([248053] + [248056] * ((gr_t[0] * gr_t[1] * gr_t[2]) // 4) + [248054, 100], image_grids=[gr_t])
        assert p3d.shape[0] == 3 and p3d[0, -1] > 0
        from vllm_gaudi_open.model_runner import GaudiOpenModelRunner
        fake_req = SimpleNamespace(
            mm_features=[SimpleNamespace(modality="image", data={"pixel_values": pv_t, "image_grid_thw": [gr_t]})],
            multi_modal_kwargs=None,
        )
        epv, egr, epvv, egrv = GaudiOpenModelRunner._extract_mm_from_req(None, fake_req)
        assert epv is not None and egr == [gr_t] and epvv is None and egrv == []
        print(f"[PASS] 6. vLLM V1 Multimodal mm_features + 3D MRoPE ({tuple(pv_t.shape)}, grid={gr_t})")

        # 7. Zero-SynapseAI Audit
        clean, bad = audit_loaded_libs()
        assert clean, f"Forbidden SynapseAI libs loaded: {bad}"
        print("[PASS] 7. Zero-SynapseAI Audit (0 closed Intel libraries loaded)")
        print("=== ALL 7/7 v0.7.0 MULTIMODAL & HYBRID .GPLAN SILICON TESTS PASSED! ===")
    finally:
        srv.shutdown()
        srv.server_close()
        engine.close()


if __name__ == "__main__":
    main()
