"""Shared ONNXRuntime FashionSigLIP visual encoder, config, tokenizer, and
metadata encoding for Intermediate ViT Fusion and Late ViT Fusion (zero PyTorch).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("VIT_DATA_DIR", str(REPO_ROOT / "data")))
ONNX_DIR = Path(os.getenv("ONNX_MODELS_DIR", str(REPO_ROOT / "onnx_models")))

CROP_THRESHOLD = 245
BASE_SIZE = 448
PATCH_INPUT_SIZE = 224
PATCH_SIZE = 16
PATCH_GRID = PATCH_INPUT_SIZE // PATCH_SIZE  # 14


def resolve_onnx_path(stem: str) -> Path:
    """Prefer quantized `.int8.onnx` if present, otherwise `.onnx`."""
    int8_path = ONNX_DIR / f"{stem}.int8.onnx"
    if int8_path.is_file():
        return int8_path
    fp32_path = ONNX_DIR / f"{stem}.onnx"
    if fp32_path.is_file():
        return fp32_path
    raise FileNotFoundError(f"Missing ONNX model file for '{stem}' in {ONNX_DIR}")


def create_ort_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def load_vit_config() -> dict[str, Any]:
    config_path = DATA_DIR / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing ViT config file: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_vit_tokenizer() -> Tokenizer:
    tok_path = DATA_DIR / "tokenizer" / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing ViT tokenizer file: {tok_path}")
    return Tokenizer.from_file(str(tok_path))


@lru_cache(maxsize=1)
def load_cat_vocabs() -> dict[str, dict[str, int]]:
    vocab_path = DATA_DIR / "cat_vocabs.json"
    if not vocab_path.is_file():
        return {}
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return {
        col: {str(k).strip().lower(): int(v) for k, v in mapping.items()}
        for col, mapping in raw.items()
        if isinstance(mapping, dict)
    }


def encode_categories(values: dict[str, Any]) -> np.ndarray:
    cfg = load_vit_config()
    cat_cols: list[str] = cfg["CAT_COLS"]
    cat_cards: list[int] = cfg["CAT_CARDS"]
    vocabs = load_cat_vocabs()
    ids: list[int] = []
    for col, card in zip(cat_cols, cat_cards):
        raw_val = str(values.get(col, "Unknown") or "Unknown").strip()
        if not raw_val or raw_val.lower() == "unknown":
            ids.append(0)
            continue
        mapping = vocabs.get(col)
        if mapping is not None:
            idx = mapping.get(raw_val.lower(), 0)
            ids.append(idx if 0 <= idx < card else 0)
        else:
            ids.append(0)
    return np.array([ids], dtype=np.int64)


def pad_square(image: Image.Image) -> Image.Image:
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def crop_to_product(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    fg = (arr < CROP_THRESHOLD).any(axis=-1)
    fg_count = int(fg.sum())
    total = arr.shape[0] * arr.shape[1]
    if fg_count < 50 or fg_count > 0.90 * total:
        cropped = pad_square(rgb)
    else:
        ys, xs = np.where(fg)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        side = max(int(round(max(bw, bh) * 1.08)), 1)
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        sx0 = cx - side // 2
        sy0 = cy - side // 2
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        src_x0 = max(0, sx0)
        src_y0 = max(0, sy0)
        src_x1 = min(rgb.width, sx0 + side)
        src_y1 = min(rgb.height, sy0 + side)
        if src_x1 > src_x0 and src_y1 > src_y0:
            patch = rgb.crop((src_x0, src_y0, src_x1, src_y1))
            canvas.paste(patch, (src_x0 - sx0, src_y0 - sy0))
        cropped = canvas
    return cropped.resize((BASE_SIZE, BASE_SIZE), Image.Resampling.BICUBIC)


@lru_cache(maxsize=1)
def get_siglip_session() -> ort.InferenceSession:
    return create_ort_session(resolve_onnx_path("fashion_siglip_visual"))


def extract_vit_tokens(photo: Image.Image) -> np.ndarray:
    """Extract [1, 6, 768] float32 tokens: [global, TL, TR, BL, BR, fg_pooled]."""
    base = crop_to_product(photo)
    global_img = base.resize((PATCH_INPUT_SIZE, PATCH_INPUT_SIZE), Image.Resampling.BICUBIC)
    half = BASE_SIZE // 2
    views = [
        global_img,
        base.crop((0, 0, half, half)),
        base.crop((half, 0, BASE_SIZE, half)),
        base.crop((0, half, half, BASE_SIZE)),
        base.crop((half, half, BASE_SIZE, BASE_SIZE)),
    ]
    batch = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in views], axis=0)
    batch = np.transpose(batch, (0, 3, 1, 2))
    batch = ((batch - 0.5) / 0.5).astype(np.float32)

    sess = get_siglip_session()
    pooled, global_patches = sess.run(["pooled", "global_patches"], {"pixel_values": batch})

    global_arr = np.asarray(global_img)
    fg_mask = (global_arr < CROP_THRESHOLD).any(axis=-1).astype(np.float32)
    fg_grid = (
        fg_mask.reshape(PATCH_GRID, PATCH_SIZE, PATCH_GRID, PATCH_SIZE)
        .mean(axis=(1, 3))
        .reshape(-1)
    )
    selected = fg_grid > 0.02
    if int(selected.sum()) > 0:
        fg_vec = global_patches[selected].mean(axis=0, keepdims=True)
    else:
        fg_vec = global_patches.mean(axis=0, keepdims=True)

    return np.concatenate([pooled, fg_vec], axis=0)[None, ...].astype(np.float32)
