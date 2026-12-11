"""Shared ONNXRuntime ResNet50 visual encoder, vocabulary, and beam search
for Early CNN Fusion and Late CNN Fusion (zero PyTorch dependency).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
from PIL import Image

from caption_models.vit_common import (
    blend_saliency_overlay,
    crop_to_product,
    crop_to_product_with_box,
    place_crop_saliency_on_photo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_STORE_DIR = Path(os.getenv("MODEL_STORE_DIR", "").strip() or str(REPO_ROOT))
CNN_DIR = Path(os.getenv("EARLY_CNN_DIR", "").strip() or str(REPO_ROOT / "fashion-cnn-phase2"))
ONNX_DIR = Path(os.getenv("ONNX_MODELS_DIR", "").strip() or str(MODEL_STORE_DIR / "onnx_models"))

IMAGE_SIZE = 224
PAD, BOS, EOS, UNK = 0, 1, 2, 3
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def create_ort_session(model_path: Path) -> ort.InferenceSession:
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing ONNX model file: {model_path}")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def get_resnet_session() -> ort.InferenceSession:
    return create_ort_session(ONNX_DIR / "resnet50_encoder.onnx")


@lru_cache(maxsize=1)
def load_cnn_vocab() -> tuple[list[str], int]:
    vocab_path = CNN_DIR / "vocabulary.json"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Missing CNN vocabulary file: {vocab_path}")
    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    return list(data["tokens"]), int(data["max_words"])


@lru_cache(maxsize=1)
def load_cnn_settings() -> dict:
    settings_path = CNN_DIR / "caption_settings.json"
    if not settings_path.is_file():
        raise FileNotFoundError(f"Missing CNN settings file: {settings_path}")
    return json.loads(settings_path.read_text(encoding="utf-8"))


def preprocess_resnet(photo: Image.Image, *, apply_crop: bool = True) -> np.ndarray:
    """Product-crop (matching late_expert.pt) then resize to 224x224 & ImageNet-normalize."""
    src = crop_to_product(photo) if apply_crop else photo.convert("RGB")
    rgb = src.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 224, 224]
    return ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


def extract_resnet_features(photo: Image.Image) -> np.ndarray:
    sess = get_resnet_session()
    tensor = preprocess_resnet(photo, apply_crop=True)
    return sess.run(["img_vec"], {"image": tensor})[0].astype(np.float32)  # [1, 2048]


def extract_resnet_features_and_overlay(
    photo: Image.Image, grid_size: int = 3
) -> tuple[np.ndarray, Image.Image]:
    """Extract [1, 2048] ResNet50 features (on product crop) + aligned occlusion overlay."""
    sess = get_resnet_session()
    cropped_448, crop_box = crop_to_product_with_box(photo)
    tensor = preprocess_resnet(cropped_448, apply_crop=False)  # [1, 3, 224, 224]
    orig_feat = sess.run(["img_vec"], {"image": tensor})[0].astype(np.float32)  # [1, 2048]

    mean_fill = tensor.mean(axis=(2, 3), keepdims=True)  # [1, 3, 1, 1]
    edges = np.linspace(0, IMAGE_SIZE, grid_size + 1, dtype=int)
    grid_scores = np.zeros((grid_size, grid_size), dtype=np.float32)

    for r in range(grid_size):
        y0, y1 = int(edges[r]), int(edges[r + 1])
        for c in range(grid_size):
            x0, x1 = int(edges[c]), int(edges[c + 1])
            occ = tensor.copy()
            occ[:, :, y0:y1, x0:x1] = mean_fill
            occ_feat = sess.run(["img_vec"], {"image": occ})[0].astype(np.float32)
            grid_scores[r, c] = float(np.linalg.norm(orig_feat - occ_feat))

    lo, hi = float(grid_scores.min()), float(grid_scores.max())
    if hi - lo > 1e-6:
        sal_grid = (grid_scores - lo) / (hi - lo)
    else:
        sal_grid = np.zeros_like(grid_scores)

    full_sal = place_crop_saliency_on_photo(photo, sal_grid, crop_box)
    overlay = blend_saliency_overlay(photo, full_sal, max_opacity=0.58)
    return orig_feat, overlay


def _log_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def beam_decode_cnn(
    img_vec: np.ndarray,
    step_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    is_log_probs: bool,
    beam_width: int,
    length_penalty: float,
) -> str:
    """Exact NumPy replica of the notebook's CNN beam search."""
    tokens, max_words = load_cnn_vocab()
    vocab_size = len(tokens)

    seqs = np.full((1, 1), BOS, dtype=np.int64)  # [width, steps]
    scores = np.zeros((1,), dtype=np.float32)
    ended = np.zeros((1,), dtype=bool)
    lengths = np.zeros((1,), dtype=np.int64)

    for step in range(max_words + 1):
        width = seqs.shape[0]
        tiled_img = np.repeat(img_vec, width, axis=0)
        raw = step_fn(tiled_img, seqs)  # [width, vocab_size]
        log_probs = raw.copy() if is_log_probs else _log_softmax(raw)

        log_probs[:, [PAD, BOS, UNK]] = -np.inf
        if step == 0:
            log_probs[:, EOS] = -np.inf
        elif step == max_words:
            eos_scores = log_probs[:, EOS].copy()
            log_probs.fill(-np.inf)
            log_probs[:, EOS] = eos_scores

        if np.any(ended):
            log_probs[ended, :] = -np.inf
            log_probs[ended, EOS] = 0.0

        cand_scores = scores[:, None] + log_probs  # [width, vocab_size]
        cand_lengths = lengths + (~ended).astype(np.int64)
        penalty = ((5.0 + cand_lengths.astype(np.float32)) / 6.0) ** length_penalty
        ranks = cand_scores / penalty[:, None]

        flat_ranks = ranks.reshape(-1)
        take = min(beam_width, flat_ranks.size)
        # argpartition + sort descending for exact top-k
        top_part = np.argpartition(flat_ranks, -take)[-take:]
        chosen = top_part[np.argsort(flat_ranks[top_part])[::-1]]

        parents = chosen // vocab_size
        words = chosen % vocab_size
        seqs = np.concatenate([seqs[parents], words[:, None]], axis=1)
        scores = cand_scores.reshape(-1)[chosen]
        lengths = cand_lengths[parents]
        ended = ended[parents] | (words == EOS)
        if np.all(ended):
            break

    best_ids = seqs[0].tolist()
    words_out: list[str] = []
    for idx in best_ids:
        if idx == EOS:
            break
        if idx not in (PAD, BOS, UNK) and 0 <= idx < vocab_size:
            words_out.append(tokens[idx])
    return " ".join(words_out).strip()
