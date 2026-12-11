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
MODEL_STORE_DIR = Path(os.getenv("MODEL_STORE_DIR", "").strip() or str(REPO_ROOT))
DATA_DIR = Path(os.getenv("VIT_DATA_DIR", "").strip() or str(MODEL_STORE_DIR / "data"))
ONNX_DIR = Path(os.getenv("ONNX_MODELS_DIR", "").strip() or str(MODEL_STORE_DIR / "onnx_models"))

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


def _sunset_colormap(x: np.ndarray) -> np.ndarray:
    """Perceptual warm sunset/inferno LUT in pure NumPy (matches Vice Vogue palette)."""
    x = np.clip(x, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0.10, 0.04, 0.18],  # deep plum
            [0.48, 0.12, 0.44],  # orchid magenta
            [0.88, 0.30, 0.38],  # miami coral
            [0.99, 0.62, 0.34],  # sunset peach
            [0.99, 0.96, 0.72],  # warm highlight
        ],
        dtype=np.float32,
    )
    out = np.empty((*x.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(x, stops, colors[:, c])
    return out


def blend_saliency_overlay(
    photo: Image.Image,
    saliency_map: np.ndarray,
    *,
    max_opacity: float = 0.58,
    max_side: int = 768,
) -> Image.Image:
    """Blend a [H, W] float32 saliency map in [0, 1] onto an RGB PIL image."""
    rgb = photo.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    base = np.asarray(rgb, dtype=np.float32) / 255.0
    sal = np.clip(saliency_map.astype(np.float32), 0.0, 1.0)
    if sal.shape != (rgb.height, rgb.width):
        sal_img = Image.fromarray((sal * 255.0).round().astype(np.uint8), mode="L").resize(
            rgb.size, Image.Resampling.BICUBIC
        )
        sal = np.asarray(sal_img, dtype=np.float32) / 255.0
    heat = _sunset_colormap(sal)
    alpha = (max_opacity * sal)[..., None]
    blended = np.clip((1.0 - alpha) * base + alpha * heat, 0.0, 1.0)
    return Image.fromarray((blended * 255.0).round().astype(np.uint8), mode="RGB")


def pad_square(image: Image.Image) -> tuple[Image.Image, tuple[int, int, int]]:
    w, h = image.size
    side = max(w, h)
    ox = (side - w) // 2
    oy = (side - h) // 2
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(image, (ox, oy))
    return canvas, (-ox, -oy, side)


def crop_to_product_with_box(image: Image.Image) -> tuple[Image.Image, tuple[int, int, int]]:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    fg = (arr < CROP_THRESHOLD).any(axis=-1)
    fg_count = int(fg.sum())
    total = arr.shape[0] * arr.shape[1]
    if fg_count < 50 or fg_count > 0.90 * total:
        cropped, box = pad_square(rgb)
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
        box = (sx0, sy0, side)
    return cropped.resize((BASE_SIZE, BASE_SIZE), Image.Resampling.BICUBIC), box


def crop_to_product(image: Image.Image) -> Image.Image:
    base, _ = crop_to_product_with_box(image)
    return base


@lru_cache(maxsize=1)
def get_siglip_session() -> ort.InferenceSession:
    return create_ort_session(resolve_onnx_path("fashion_siglip_visual"))


def place_crop_saliency_on_photo(
    photo: Image.Image,
    crop_sal_grid: np.ndarray,
    crop_box: tuple[int, int, int],
    *,
    max_side: int = 768,
) -> np.ndarray:
    """Map a square [G, G] saliency grid in [0, 1] back onto <=max_side photo coordinates."""
    rgb = photo.convert("RGB")
    orig_w, orig_h = rgb.size
    if max(orig_w, orig_h) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    scale_x = rgb.width / max(orig_w, 1)
    scale_y = rgb.height / max(orig_h, 1)

    sx0, sy0, side = crop_box
    scaled_sx0 = int(round(sx0 * scale_x))
    scaled_sy0 = int(round(sy0 * scale_y))
    scaled_w = max(1, int(round(side * scale_x)))
    scaled_h = max(1, int(round(side * scale_y)))

    sal_clamped = np.clip(crop_sal_grid.astype(np.float32), 0.0, 1.0)
    crop_sal_img = Image.fromarray((sal_clamped * 255.0).round().astype(np.uint8), mode="L").resize(
        (scaled_w, scaled_h), Image.Resampling.BICUBIC
    )
    crop_sal = np.asarray(crop_sal_img, dtype=np.float32) / 255.0

    full_sal = np.zeros((rgb.height, rgb.width), dtype=np.float32)
    dst_x0 = max(0, scaled_sx0)
    dst_y0 = max(0, scaled_sy0)
    dst_x1 = min(rgb.width, scaled_sx0 + scaled_w)
    dst_y1 = min(rgb.height, scaled_sy0 + scaled_h)
    if dst_x1 > dst_x0 and dst_y1 > dst_y0:
        full_sal[dst_y0:dst_y1, dst_x0:dst_x1] = crop_sal[
            dst_y0 - scaled_sy0 : dst_y1 - scaled_sy0,
            dst_x0 - scaled_sx0 : dst_x1 - scaled_sx0,
        ]
    return full_sal


def _build_vit_saliency_overlay(
    photo: Image.Image,
    pooled_global: np.ndarray,
    global_patches: np.ndarray,
    crop_box: tuple[int, int, int],
) -> Image.Image:
    """Map 14x14 patch cosine saliency back into original photo coordinates."""
    g = pooled_global.astype(np.float32)
    g = g / (float(np.linalg.norm(g)) + 1e-8)
    p = global_patches.astype(np.float32)
    p_norms = np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8
    cos_sim = (p / p_norms) @ g  # [196]

    lo, hi = np.percentile(cos_sim, [5.0, 95.0])
    if hi - lo > 1e-6:
        sal_grid = np.clip((cos_sim - lo) / (hi - lo), 0.0, 1.0)
    else:
        sal_grid = np.zeros_like(cos_sim)
    sal_14 = sal_grid.reshape(PATCH_GRID, PATCH_GRID)

    full_sal = place_crop_saliency_on_photo(photo, sal_14, crop_box)
    return blend_saliency_overlay(photo, full_sal, max_opacity=0.58)


def extract_vit_tokens_and_overlay(photo: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """Extract [1, 6, 768] visual tokens AND 14x14 patch-saliency overlay (<10ms extra)."""
    base, crop_box = crop_to_product_with_box(photo)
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

    tokens = np.concatenate([pooled, fg_vec], axis=0)[None, ...].astype(np.float32)
    overlay = _build_vit_saliency_overlay(photo, pooled[0], global_patches, crop_box)
    return tokens, overlay


def extract_vit_tokens(photo: Image.Image) -> np.ndarray:
    """Extract [1, 6, 768] float32 tokens: [global, TL, TR, BL, BR, fg_pooled]."""
    tokens, _ = extract_vit_tokens_and_overlay(photo)
    return tokens
