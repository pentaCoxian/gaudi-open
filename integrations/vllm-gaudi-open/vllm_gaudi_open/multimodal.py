# SPDX-License-Identifier: Apache-2.0
"""Multimodal Image & Video Preprocessor + 3D MRoPE + Vision Embedding Merger for Qwen4-VL / Qwen2.5-VL.

Zero SynapseAI dependencies — converts PIL images, RGB NumPy arrays, file paths, or base64 data URIs
into exact Qwen4-VL `(pixel_values, grid_thw)` patch tensors ready for `Qwen4VisionEncoder` and
merges encoded vision tokens into `CompiledHybridLLM` / `HybridMoEEngine` BF16 embeddings.
"""

from __future__ import annotations

import base64
import io
import math
import os
import urllib.request
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

DEFAULT_IMAGE_TOKEN_ID = 248056
DEFAULT_VIDEO_TOKEN_ID = 248057
DEFAULT_VISION_START_ID = 248053
DEFAULT_VISION_END_ID = 248054

IMAGE_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
IMAGE_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def _to_rgb_array(image: Any) -> np.ndarray:
    """Convert PIL.Image, np.ndarray, local file path, base64 data URI, or URL into RGB uint8 [H, W, 3]."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    from PIL import Image

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    if isinstance(image, str):
        s = image.strip()
        if s.startswith("data:"):
            _, b64 = s.split(",", 1)
            raw = base64.b64decode(b64)
            with Image.open(io.BytesIO(raw)) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        if s.startswith("file://"):
            s = s[len("file://") :]
        if os.path.isfile(s):
            with Image.open(s) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        if s.startswith("http://") or s.startswith("https://"):
            with urllib.request.urlopen(s, timeout=15) as resp:
                raw = resp.read()
            with Image.open(io.BytesIO(raw)) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        # Fallback: raw base64 without data: header
        raw = base64.b64decode(s)
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    raise TypeError(f"Unsupported image input type: {type(image)}")


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 262144,
) -> Tuple[int, int]:
    """Compute `(new_h, new_w)` divisible by `factor` (patch_size * merge_size = 32) preserving aspect ratio."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, int(math.floor(height / beta / factor)) * factor)
        w_bar = max(factor, int(math.floor(width / beta / factor)) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / max(1, height * width))
        h_bar = max(factor, int(math.ceil(height * beta / factor)) * factor)
        w_bar = max(factor, int(math.ceil(width * beta / factor)) * factor)
    return int(h_bar), int(w_bar)


def _resize_rgb(arr: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    if arr.shape[0] == new_h and arr.shape[1] == new_w:
        return arr
    try:
        from PIL import Image

        im = Image.fromarray(arr, mode="RGB")
        return np.asarray(im.resize((new_w, new_h), resample=Image.BICUBIC), dtype=np.uint8)
    except Exception:
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
        t = torch.nn.functional.interpolate(t, size=(new_h, new_w), mode="bicubic", align_corners=False)
        return t.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()


def _patchify_frames(
    frames_rgb: Sequence[np.ndarray],
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = 65536,
    max_pixels: int = 262144,
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """Convert `[F, H, W, 3]` RGB uint8 frames -> Qwen4-VL `pixel_values [N, 3*2*16*16]` & `(T_g, H_p, W_p)`."""
    assert len(frames_rgb) >= 1
    h0, w0 = frames_rgb[0].shape[:2]
    factor = patch_size * merge_size
    new_h, new_w = smart_resize(h0, w0, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)

    norm_frames: List[np.ndarray] = []
    for fr in frames_rgb:
        rf = _resize_rgb(fr, new_h, new_w).astype(np.float32) / 255.0
        rf = (rf - IMAGE_MEAN) / IMAGE_STD
        norm_frames.append(rf.transpose(2, 0, 1))  # [3, H, W]

    while len(norm_frames) % temporal_patch_size != 0:
        norm_frames.append(norm_frames[-1].copy())

    patches = np.stack(norm_frames, axis=0)  # [F, C, H, W]
    F_tot, C, H, W = patches.shape
    grid_t = F_tot // temporal_patch_size
    grid_h = H // patch_size
    grid_w = W // patch_size

    # Exact Qwen2.5-VL / Qwen4-VL patch ordering matching spatial_merge 2x2 blocks:
    # [grid_t, t_p, C, grid_h//ms, ms, p, grid_w//ms, ms, p]
    # -> transpose to [grid_t, grid_h//ms, grid_w//ms, ms, ms, C, t_p, p, p]
    patches = patches.reshape(
        grid_t,
        temporal_patch_size,
        C,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = patches.reshape(
        grid_t * grid_h * grid_w,
        C * temporal_patch_size * patch_size * patch_size,
    )
    return torch.from_numpy(np.ascontiguousarray(flat, dtype=np.float32)), (grid_t, grid_h, grid_w)


def preprocess_image(
    image: Any,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = 65536,
    max_pixels: int = 262144,
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """Preprocess 1 image -> `(pixel_values [H_p*W_p, 1536], (1, H_p, W_p))`."""
    rgb = _to_rgb_array(image)
    return _patchify_frames(
        [rgb],
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )


def preprocess_video(
    frames: Union[Sequence[Any], np.ndarray],
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = 32768,
    max_pixels: int = 131072,
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """Preprocess multi-frame video (`[F, H, W, 3]` or list of images) -> `(pixel_values, (T_g, H_p, W_p))`."""
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        rgb_frames = [_to_rgb_array(frames[i]) for i in range(frames.shape[0])]
    else:
        rgb_frames = [_to_rgb_array(fr) for fr in frames]
    return _patchify_frames(
        rgb_frames,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )


def build_multimodal_prompt_ids(
    tokenizer: Any,
    user_text: str,
    image_grids: Sequence[Tuple[int, int, int]] = (),
    video_grids: Sequence[Tuple[int, int, int]] = (),
    system_prompt: Optional[str] = None,
    enable_thinking: bool = False,
    merge_size: int = 2,
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID,
    video_token_id: int = DEFAULT_VIDEO_TOKEN_ID,
    vision_start_id: int = DEFAULT_VISION_START_ID,
    vision_end_id: int = DEFAULT_VISION_END_ID,
) -> List[int]:
    """Build exact Qwen4-VL chat token IDs with expanded `<|vision_start|><|image_pad|>...<|vision_end|>` blocks."""
    ms2 = merge_size * merge_size
    parts: List[int] = []

    if system_prompt:
        sys_str = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    elif not enable_thinking:
        sys_str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
    else:
        sys_str = ""
    if sys_str:
        parts.extend(tokenizer.encode(sys_str, add_special_tokens=False))

    parts.extend(tokenizer.encode("<|im_start|>user\n", add_special_tokens=False))
    for t, h, w in image_grids:
        n_tok = (int(t) * int(h) * int(w)) // ms2
        parts.append(vision_start_id)
        parts.extend([image_token_id] * n_tok)
        parts.append(vision_end_id)
    for t, h, w in video_grids:
        n_tok = (int(t) * int(h) * int(w)) // ms2
        parts.append(vision_start_id)
        parts.extend([video_token_id] * n_tok)
        parts.append(vision_end_id)

    if user_text:
        parts.extend(tokenizer.encode(user_text, add_special_tokens=False))

    tail = "<|im_end|>\n<|im_start|>assistant\n"
    if not enable_thinking:
        tail += "<think>\n\n</think>\n\n"
    parts.extend(tokenizer.encode(tail, add_special_tokens=False))
    return parts


def build_mrope_positions_3d(
    input_ids: Sequence[int],
    image_grids: Sequence[Tuple[int, int, int]] = (),
    video_grids: Sequence[Tuple[int, int, int]] = (),
    merge_size: int = 2,
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID,
    video_token_id: int = DEFAULT_VIDEO_TOKEN_ID,
) -> np.ndarray:
    """Build `[3, L]` int32 3D MRoPE `(T, H, W)` positions for mixed text + image + video sequences."""
    L = len(input_ids)
    pos = np.zeros((3, L), dtype=np.int32)
    img_idx = 0
    vid_idx = 0
    cur_pos = 0
    i = 0
    while i < L:
        tok = int(input_ids[i])
        if tok == image_token_id and img_idx < len(image_grids):
            tg, hg, wg = image_grids[img_idx]
            img_idx += 1
            lm_t, lm_h, lm_w = int(tg), int(hg) // merge_size, int(wg) // merge_size
            n_tok = lm_t * lm_h * lm_w
            for tt in range(lm_t):
                for hh in range(lm_h):
                    for ww in range(lm_w):
                        if i < L:
                            pos[0, i] = cur_pos + tt
                            pos[1, i] = cur_pos + hh
                            pos[2, i] = cur_pos + ww
                            i += 1
            cur_pos += max(lm_t, lm_h, lm_w)
        elif tok == video_token_id and vid_idx < len(video_grids):
            tg, hg, wg = video_grids[vid_idx]
            vid_idx += 1
            lm_t, lm_h, lm_w = int(tg), int(hg) // merge_size, int(wg) // merge_size
            for tt in range(lm_t):
                for hh in range(lm_h):
                    for ww in range(lm_w):
                        if i < L:
                            pos[0, i] = cur_pos + tt
                            pos[1, i] = cur_pos + hh
                            pos[2, i] = cur_pos + ww
                            i += 1
            cur_pos += max(lm_t, lm_h, lm_w)
        else:
            pos[0, i] = cur_pos
            pos[1, i] = cur_pos
            pos[2, i] = cur_pos
            cur_pos += 1
            i += 1
    return pos


def merge_vision_embeddings(
    text_embeds_u16: np.ndarray,
    input_ids: Sequence[int],
    vision_embeds_bf16: torch.Tensor | np.ndarray,
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID,
    video_token_id: int = DEFAULT_VIDEO_TOKEN_ID,
) -> np.ndarray:
    """Scatter `[N_vis, H]` BF16 vision embeddings into `<|image_pad|>` / `<|video_pad|>` slots of `[L, H]`."""
    merged = np.ascontiguousarray(text_embeds_u16, dtype=np.uint16).copy()
    if isinstance(vision_embeds_bf16, torch.Tensor):
        vis_u16 = vision_embeds_bf16.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()
    else:
        vis_u16 = np.ascontiguousarray(vision_embeds_bf16, dtype=np.uint16)

    slots = [i for i, tid in enumerate(input_ids) if int(tid) in (image_token_id, video_token_id)]
    if len(slots) != int(vis_u16.shape[0]):
        raise ValueError(
            f"Vision token slot count ({len(slots)}) != vision embeddings ({vis_u16.shape[0]})"
        )
    for k, pos in enumerate(slots):
        merged[pos] = vis_u16[k]
    return merged
