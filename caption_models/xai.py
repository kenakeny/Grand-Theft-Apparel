"""Notebook-faithful Deep XAI engine for pure-ONNXRuntime fashion captioning models.

Implements:
- ViT models ("Intermediate ViT Fusion", "Late ViT Fusion"):
  * 3 spatial maps: main_view (14x14 patch cosine saliency), tiles (causal 4-quadrant
    ablation drop), and combined (normalized main_view + tiles)
  * Causal masking control: 25% foreground product vs. equal-area pure background
    masked with flat grey (RGB 128), measuring mean per-token log-prob drop
  * 6-visual-token importance (global, TL, TR, BL, BR, product)
  * Modality ablations (intact, attributes_hidden, image_hidden)
  * Per-word decoder confidence
- CNN models ("Early CNN Fusion", "Late CNN Fusion"):
  * 2 spatial maps (4x4 grid): caption_occlusion (mean caption log-prob drop per cell)
    and feature_sensitivity (ResNet-50 L2 feature shift per cell)
  * Causal masking control: 25% foreground product vs. equal-area pure background
    masked with flat grey (RGB 128)
  * Per-word decoder confidence

Zero PyTorch imports — runs purely on ONNXRuntime + NumPy + Pillow + tokenizers.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from caption_models.cnn_common import (
    BOS as CNN_BOS,
    EOS as CNN_EOS,
    IMAGE_SIZE as CNN_IMAGE_SIZE,
    ONNX_DIR as CNN_ONNX_DIR,
    PAD as CNN_PAD,
    UNK as CNN_UNK,
    beam_decode_cnn,
    create_ort_session as create_cnn_session,
    get_resnet_session,
    load_cnn_settings,
    load_cnn_vocab,
    preprocess_resnet,
)
from caption_models.vit_common import (
    BASE_SIZE,
    CROP_THRESHOLD,
    PATCH_GRID,
    PATCH_INPUT_SIZE,
    PATCH_SIZE,
    blend_saliency_overlay,
    create_ort_session as create_vit_session,
    crop_to_product_with_box,
    encode_categories,
    get_siglip_session,
    load_vit_config,
    load_vit_tokenizer,
    resolve_onnx_path,
)

VIT_MODEL_NAMES = {"Intermediate ViT Fusion", "Late ViT Fusion"}
CNN_MODEL_NAMES = {"Early CNN Fusion", "Intermediate CNN Fusion", "Late CNN Fusion"}
VISUAL_TOKEN_META = [
    ("global", "Global"),
    ("tl", "Tile 1 (TL)"),
    ("tr", "Tile 2 (TR)"),
    ("bl", "Tile 3 (BL)"),
    ("br", "Tile 4 (BR)"),
    ("product", "Product Pool"),
]


def _encode_jpeg_data_url(image: Image.Image) -> str:
    img = image.convert("RGB")
    img.thumbnail((768, 768), Image.Resampling.BILINEAR)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _log_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _place_crop_saliency_on_photo(
    photo: Image.Image,
    crop_sal_grid: np.ndarray,
    crop_box: tuple[int, int, int],
) -> np.ndarray:
    """Map a square [G, G] saliency grid in [0, 1] back onto <=768px photo coordinates."""
    rgb = photo.convert("RGB")
    orig_w, orig_h = rgb.size
    if max(orig_w, orig_h) > 768:
        rgb.thumbnail((768, 768), Image.Resampling.BILINEAR)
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


def _mask_patches_grey(base_img: Image.Image, patch_indices: np.ndarray, grid: int = PATCH_GRID) -> Image.Image:
    """Mask selected patch indices on a square RGB image with flat grey (RGB 128)."""
    arr = np.asarray(base_img.convert("RGB"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    edges_y = np.linspace(0, h, grid + 1, dtype=int)
    edges_x = np.linspace(0, w, grid + 1, dtype=int)
    for idx in patch_indices.tolist():
        r, c = divmod(int(idx), grid)
        arr[edges_y[r] : edges_y[r + 1], edges_x[c] : edges_x[c + 1], :] = 128
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# Cached ONNX decoder sessions for Deep XAI
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _get_late_vit_session():
    return create_vit_session(resolve_onnx_path("late_vit"))


@lru_cache(maxsize=1)
def _get_intermediate_s42_session():
    return create_vit_session(resolve_onnx_path("intermediate_vit_s42"))


@lru_cache(maxsize=1)
def _get_early_cnn_session():
    return create_cnn_session(CNN_ONNX_DIR / "early_cnn_decoder.onnx")


@lru_cache(maxsize=1)
def _get_intermediate_cnn_session():
    return create_cnn_session(CNN_ONNX_DIR / "intermediate_cnn_decoder.onnx")


@lru_cache(maxsize=1)
def _get_late_cnn_session():
    return create_cnn_session(CNN_ONNX_DIR / "late_cnn_decoder.onnx")


# ---------------------------------------------------------------------------
# ViT Deep XAI
# ---------------------------------------------------------------------------
def _extract_vit_from_base(base_448: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run FashionSigLIP on a 448x448 base image -> (tokens[1,6,768], pooled[5,768], patches[196,768], fg_grid[196])."""
    global_img = base_448.resize((PATCH_INPUT_SIZE, PATCH_INPUT_SIZE), Image.Resampling.BICUBIC)
    half = BASE_SIZE // 2
    views = [
        global_img,
        base_448.crop((0, 0, half, half)),
        base_448.crop((half, 0, BASE_SIZE, half)),
        base_448.crop((0, half, half, BASE_SIZE)),
        base_448.crop((half, half, BASE_SIZE, BASE_SIZE)),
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
    return tokens, pooled, global_patches, fg_grid


def _vit_decode_and_probs(
    model_name: str,
    img_tokens: np.ndarray,
    cats: np.ndarray,
) -> tuple[str, list[int], list[dict[str, Any]]]:
    """Greedy decode with per-token probabilities (uses seed-42 for Intermediate ViT)."""
    cfg = load_vit_config()
    tokenizer = load_vit_tokenizer()
    idx_to_token: list[int] = cfg["IDX_TO_TOKEN"]
    bos_id = int(cfg["BOS"])
    eos_idx = int(cfg["EOS_IDX"])
    oov_idx = int(cfg["VOCAB_SIZE"])
    max_length = int(cfg["MAX_LENGTH"])

    is_inter = model_name == "Intermediate ViT Fusion"
    sess = _get_intermediate_s42_session() if is_inter else _get_late_vit_session()

    seq = [bos_id]
    out_indices: list[int] = []
    out_probs: list[float] = []
    pk = np.zeros((12, 1, 12, 0, 64), dtype=np.float32)
    pv = np.zeros((12, 1, 12, 0, 64), dtype=np.float32)

    for step in range(max_length - 1):
        if is_inter:
            logits, pk, pv = sess.run(
                ["next_logits", "present_k", "present_v"],
                {
                    "img": img_tokens,
                    "cats": cats,
                    "input_ids": np.array([[seq[-1]]], dtype=np.int64),
                    "past_k": pk,
                    "past_v": pv,
                },
            )
            step_logits = logits[0].copy()
        else:
            step_logits = sess.run(
                ["next_logits"],
                {"img": img_tokens, "cats": cats, "input_ids": np.array([seq], dtype=np.int64)},
            )[0][0].copy()

        step_logits[oov_idx] = -np.inf
        if step == 0:
            step_logits[eos_idx] = -np.inf
        logp = _log_softmax(step_logits)
        nxt = int(np.argmax(logp))
        if nxt == eos_idx:
            break
        out_indices.append(nxt)
        out_probs.append(float(np.exp(logp[nxt])))
        seq.append(idx_to_token[nxt])

    caption = tokenizer.decode(seq[1:]).strip()
    # Group subword tokens into readable word attributions
    word_attrs: list[dict[str, Any]] = []
    for tok_idx, prob in zip(out_indices, out_probs):
        piece = tokenizer.decode([idx_to_token[tok_idx]])
        if not piece:
            continue
        if piece.startswith(" ") or not word_attrs:
            w = piece.strip()
            if w:
                word_attrs.append({"word": w, "prob": prob, "_count": 1})
        else:
            word_attrs[-1]["word"] += piece.strip()
            word_attrs[-1]["prob"] *= prob
            word_attrs[-1]["_count"] += 1
    cleaned_words = [
        {"word": item["word"], "prob": round(float(item["prob"] ** (1.0 / item["_count"])), 4)}
        for item in word_attrs
    ]
    return caption, out_indices, cleaned_words


def _vit_score_caption(
    model_name: str,
    img_tokens: np.ndarray,
    cats: np.ndarray,
    target_indices: list[int],
) -> float:
    """Mean per-token log-probability of target_indices under the ViT decoder."""
    if not target_indices:
        return 0.0
    cfg = load_vit_config()
    idx_to_token: list[int] = cfg["IDX_TO_TOKEN"]
    bos_id = int(cfg["BOS"])
    oov_idx = int(cfg["VOCAB_SIZE"])
    is_inter = model_name == "Intermediate ViT Fusion"
    sess = _get_intermediate_s42_session() if is_inter else _get_late_vit_session()

    seq = [bos_id]
    pk = np.zeros((12, 1, 12, 0, 64), dtype=np.float32)
    pv = np.zeros((12, 1, 12, 0, 64), dtype=np.float32)
    total_lp = 0.0

    for step, target_idx in enumerate(target_indices):
        if is_inter:
            logits, pk, pv = sess.run(
                ["next_logits", "present_k", "present_v"],
                {
                    "img": img_tokens,
                    "cats": cats,
                    "input_ids": np.array([[seq[-1]]], dtype=np.int64),
                    "past_k": pk,
                    "past_v": pv,
                },
            )
            step_logits = logits[0].copy()
        else:
            step_logits = sess.run(
                ["next_logits"],
                {"img": img_tokens, "cats": cats, "input_ids": np.array([seq], dtype=np.int64)},
            )[0][0].copy()
        step_logits[oov_idx] = -np.inf
        logp = _log_softmax(step_logits)
        total_lp += float(logp[target_idx])
        seq.append(idx_to_token[target_idx])

    return total_lp / len(target_indices)


def _run_vit_deep_xai(model_name: str, photo: Image.Image, values: dict[str, Any]) -> dict[str, Any]:
    t0 = perf_counter()
    base_448, crop_box = crop_to_product_with_box(photo)
    img_tokens, pooled, global_patches, fg_grid = _extract_vit_from_base(base_448)
    cats = encode_categories(values)

    caption, target_indices, word_attrs = _vit_decode_and_probs(model_name, img_tokens, cats)
    base_lp = _vit_score_caption(model_name, img_tokens, cats, target_indices)

    # 1. Main View 14x14 cosine saliency
    g = pooled[0].astype(np.float32)
    g = g / (float(np.linalg.norm(g)) + 1e-8)
    p = global_patches.astype(np.float32)
    cos_sim = (p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)) @ g
    lo, hi = np.percentile(cos_sim, [5.0, 95.0])
    sal_14 = np.clip((cos_sim - lo) / (hi - lo), 0.0, 1.0) if hi - lo > 1e-6 else np.zeros_like(cos_sim)
    sal_14_2d = sal_14.reshape(PATCH_GRID, PATCH_GRID)

    # 2. 6-Visual-Token Importance (zero each token, measure log-prob drop)
    visual_tokens_out: list[dict[str, Any]] = []
    tile_drops = np.zeros((2, 2), dtype=np.float32)
    for idx, (tok_id, tok_label) in enumerate(VISUAL_TOKEN_META):
        abl = img_tokens.copy()
        abl[:, idx, :] = 0.0
        abl_lp = _vit_score_caption(model_name, abl, cats, target_indices)
        drop = round(float(base_lp - abl_lp), 4)
        visual_tokens_out.append({"id": tok_id, "label": tok_label, "drop": drop})
        if idx == 1:
            tile_drops[0, 0] = max(0.0, drop)
        elif idx == 2:
            tile_drops[0, 1] = max(0.0, drop)
        elif idx == 3:
            tile_drops[1, 0] = max(0.0, drop)
        elif idx == 4:
            tile_drops[1, 1] = max(0.0, drop)

    tile_max = float(tile_drops.max())
    tile_sal_2d = tile_drops / tile_max if tile_max > 1e-6 else np.zeros_like(tile_drops)

    # Build 3 spatial overlays mapped to original photo coordinates
    main_full = _place_crop_saliency_on_photo(photo, sal_14_2d, crop_box)
    tiles_full = _place_crop_saliency_on_photo(photo, tile_sal_2d, crop_box)
    comb_raw = 0.5 * main_full + 0.5 * tiles_full
    comb_max = float(comb_raw.max())
    comb_full = comb_raw / comb_max if comb_max > 1e-6 else comb_raw

    spatial_maps = [
        {
            "id": "main_view",
            "label": "Main View (14×14 Saliency)",
            "description": "FashionSigLIP 14×14 patch-to-global cosine saliency mapped onto the garment photo.",
            "image": _encode_jpeg_data_url(blend_saliency_overlay(photo, main_full, max_opacity=0.58)),
        },
        {
            "id": "tiles",
            "label": "Quadrant Tiles (Causal Drop)",
            "description": "Caption log-probability drop when each 224×224 quadrant tile (TL, TR, BL, BR) is ablated.",
            "image": _encode_jpeg_data_url(blend_saliency_overlay(photo, tiles_full, max_opacity=0.58)),
        },
        {
            "id": "combined",
            "label": "Main + Tiles Combined",
            "description": "Normalized blend of 14×14 patch saliency and causal 4-quadrant tile attribution.",
            "image": _encode_jpeg_data_url(blend_saliency_overlay(photo, comb_full, max_opacity=0.58)),
        },
    ]

    # 3. Causal Masking Control (25% product patches vs equal-area pure background, flat grey 128)
    fg_indices = np.where(fg_grid > 0.02)[0]
    bg_indices = np.where(fg_grid <= 0.02)[0]
    if len(fg_indices) == 0:
        fg_indices = np.arange(PATCH_GRID * PATCH_GRID)
    k_mask = max(1, int(round(0.25 * len(fg_indices))))
    # Pick top-saliency 25% of foreground patches deterministically
    fg_order = fg_indices[np.argsort(sal_14[fg_indices])[::-1][:k_mask]]
    prod_masked_base = _mask_patches_grey(base_448, fg_order, grid=PATCH_GRID)
    prod_tokens, _, _, _ = _extract_vit_from_base(prod_masked_base)
    prod_lp = _vit_score_caption(model_name, prod_tokens, cats, target_indices)
    prod_drop = round(float(base_lp - prod_lp), 4)
    prod_cap, _, _ = _vit_decode_and_probs(model_name, prod_tokens, cats)

    background_eligible = len(bg_indices) >= k_mask
    if background_eligible:
        bg_sel = bg_indices[:k_mask]
        bg_masked_base = _mask_patches_grey(base_448, bg_sel, grid=PATCH_GRID)
        bg_tokens, _, _, _ = _extract_vit_from_base(bg_masked_base)
        bg_lp = _vit_score_caption(model_name, bg_tokens, cats, target_indices)
        bg_drop = round(float(base_lp - bg_lp), 4)
        delta = round(float(prod_drop - bg_drop), 4)
        bg_cap, _, _ = _vit_decode_and_probs(model_name, bg_tokens, cats)
    else:
        bg_drop = None
        delta = None
        bg_cap = None

    # 4. Modality Ablations (intact, attributes_hidden, image_hidden)
    zero_cats = np.zeros_like(cats)
    if np.array_equal(cats, zero_cats):
        attr_drop = 0.0
        attr_cap = caption
    else:
        attr_lp = _vit_score_caption(model_name, img_tokens, zero_cats, target_indices)
        attr_drop = round(float(base_lp - attr_lp), 4)
        attr_cap, _, _ = _vit_decode_and_probs(model_name, img_tokens, zero_cats)

    zero_img = np.zeros_like(img_tokens)
    img_hide_lp = _vit_score_caption(model_name, zero_img, cats, target_indices)
    img_hide_drop = round(float(base_lp - img_hide_lp), 4)
    img_hide_cap, _, _ = _vit_decode_and_probs(model_name, zero_img, cats)

    modality_ablations = [
        {"id": "intact", "label": "Intact (Image + Attributes)", "caption": caption, "drop": 0.0},
        {"id": "attributes_hidden", "label": "Attributes Hidden", "caption": attr_cap, "drop": attr_drop},
        {"id": "image_hidden", "label": "Image Hidden", "caption": img_hide_cap, "drop": img_hide_drop},
    ]

    return {
        "model": model_name,
        "family": "vit",
        "caption": caption,
        "elapsed_ms": round((perf_counter() - t0) * 1000.0, 1),
        "spatial_maps": spatial_maps,
        "causal_masking": {
            "mask_fraction": 0.25,
            "mask_fill": "flat grey (RGB 128)",
            "product_drop": prod_drop,
            "background_drop": bg_drop,
            "delta": delta,
            "background_eligible": background_eligible,
            "product_masked_caption": prod_cap,
            "background_masked_caption": bg_cap,
        },
        "visual_tokens": visual_tokens_out,
        "modality_ablations": modality_ablations,
        "word_attributions": word_attrs,
    }


# ---------------------------------------------------------------------------
# CNN Deep XAI
# ---------------------------------------------------------------------------
def _cnn_score_and_word_probs(
    img_vec: np.ndarray,
    word_ids: list[int],
    decoder,
    is_log_probs: bool,
) -> tuple[float, list[float]]:
    """Compute mean per-word log-prob and per-word probabilities for CNN decoder."""
    if not word_ids:
        return 0.0, []
    out_name = "next_log_probs" if is_log_probs else "next_logits"
    seq = [CNN_BOS]
    total_lp = 0.0
    probs: list[float] = []
    for wid in word_ids:
        raw = decoder.run([out_name], {"img_vec": img_vec, "seq": np.array([seq], dtype=np.int64)})[0][0]
        logp = raw if is_log_probs else _log_softmax(raw)
        lp = float(logp[wid])
        total_lp += lp
        probs.append(float(np.exp(lp)))
        seq.append(wid)
    return total_lp / len(word_ids), probs


def _run_cnn_deep_xai(model_name: str, photo: Image.Image) -> dict[str, Any]:
    t0 = perf_counter()
    resnet = get_resnet_session()
    is_late = model_name == "Late CNN Fusion"
    is_inter = model_name == "Intermediate CNN Fusion"
    if is_late:
        decoder = _get_late_cnn_session()
        beam_width, length_penalty = 5, 1.0
    elif is_inter:
        decoder = _get_intermediate_cnn_session()
        beam_width, length_penalty = 1, 0.7
    else:
        decoder = _get_early_cnn_session()
        settings = load_cnn_settings().get("decoding", {}).get("Early fusion", {})
        beam_width = int(settings.get("beam_width", 1))
        length_penalty = float(settings.get("length_penalty", 0.7))
    out_name = "next_log_probs" if is_late else "next_logits"
    tokens, _ = load_cnn_vocab()
    word2idx = {tok: i for i, tok in enumerate(tokens)}

    def step_fn(img_b, seq_b):
        return decoder.run([out_name], {"img_vec": img_b, "seq": seq_b})[0]

    cropped_448, crop_box = crop_to_product_with_box(photo)
    tensor = preprocess_resnet(cropped_448, apply_crop=False)
    orig_feat = resnet.run(["img_vec"], {"image": tensor})[0].astype(np.float32)
    caption = beam_decode_cnn(
        orig_feat,
        step_fn,
        is_log_probs=is_late,
        beam_width=beam_width,
        length_penalty=length_penalty,
    )
    words = caption.split()
    word_ids = [word2idx[w] for w in words if w in word2idx and word2idx[w] not in (CNN_PAD, CNN_BOS, CNN_EOS, CNN_UNK)]
    base_lp, word_probs = _cnn_score_and_word_probs(orig_feat, word_ids, decoder, is_late)
    word_attrs = [{"word": w, "prob": round(p, 4)} for w, p in zip(words, word_probs)]

    # 1. 4x4 Grid Occlusion Sensitivity (16 cells): caption log-prob drop + feature L2 shift
    grid_size = 4
    mean_fill = tensor.mean(axis=(2, 3), keepdims=True)
    edges = np.linspace(0, CNN_IMAGE_SIZE, grid_size + 1, dtype=int)
    cap_drop_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    feat_shift_grid = np.zeros((grid_size, grid_size), dtype=np.float32)

    for r in range(grid_size):
        y0, y1 = int(edges[r]), int(edges[r + 1])
        for c in range(grid_size):
            x0, x1 = int(edges[c]), int(edges[c + 1])
            occ = tensor.copy()
            occ[:, :, y0:y1, x0:x1] = mean_fill
            occ_feat = resnet.run(["img_vec"], {"image": occ})[0].astype(np.float32)
            feat_shift_grid[r, c] = float(np.linalg.norm(orig_feat - occ_feat))
            occ_lp, _ = _cnn_score_and_word_probs(occ_feat, word_ids, decoder, is_late)
            cap_drop_grid[r, c] = max(0.0, float(base_lp - occ_lp))

    def _norm_grid(g: np.ndarray) -> np.ndarray:
        lo, hi = float(g.min()), float(g.max())
        return (g - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(g)

    cap_full = _place_crop_saliency_on_photo(photo, _norm_grid(cap_drop_grid), crop_box)
    feat_full = _place_crop_saliency_on_photo(photo, _norm_grid(feat_shift_grid), crop_box)
    spatial_maps = [
        {
            "id": "caption_occlusion",
            "label": "Caption Occlusion (4×4)",
            "description": "Generated caption mean log-probability drop when each 4×4 cell of the product crop is occluded.",
            "image": _encode_jpeg_data_url(blend_saliency_overlay(photo, cap_full, max_opacity=0.58)),
        },
        {
            "id": "feature_sensitivity",
            "label": "Feature Shift (ResNet-50)",
            "description": "ResNet-50 2048-d embedding L2 shift when each 4×4 cell of the product crop is occluded.",
            "image": _encode_jpeg_data_url(blend_saliency_overlay(photo, feat_full, max_opacity=0.58)),
        },
    ]

    # 2. Causal Masking Test (25% product patches vs equal-area pure background, flat grey 128)
    img_224 = cropped_448.resize((CNN_IMAGE_SIZE, CNN_IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr_224 = np.asarray(img_224)
    fg_mask = (arr_224 < CROP_THRESHOLD).any(axis=-1).astype(np.float32)
    fg_grid = (
        fg_mask.reshape(PATCH_GRID, PATCH_SIZE, PATCH_GRID, PATCH_SIZE)
        .mean(axis=(1, 3))
        .reshape(-1)
    )
    fg_indices = np.where(fg_grid > 0.02)[0]
    bg_indices = np.where(fg_grid <= 0.02)[0]
    if len(fg_indices) == 0:
        fg_indices = np.arange(PATCH_GRID * PATCH_GRID)
    k_mask = max(1, int(round(0.25 * len(fg_indices))))

    # Rank foreground patches by upsampled caption-occlusion importance
    occ_14 = np.asarray(
        Image.fromarray((_norm_grid(cap_drop_grid) * 255.0).round().astype(np.uint8), mode="L").resize(
            (PATCH_GRID, PATCH_GRID), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ).reshape(-1)
    fg_sel = fg_indices[np.argsort(occ_14[fg_indices])[::-1][:k_mask]]
    prod_img = _mask_patches_grey(img_224, fg_sel, grid=PATCH_GRID)
    prod_feat = resnet.run(["img_vec"], {"image": preprocess_resnet(prod_img, apply_crop=False)})[0].astype(np.float32)
    prod_lp, _ = _cnn_score_and_word_probs(prod_feat, word_ids, decoder, is_late)
    prod_drop = round(float(base_lp - prod_lp), 4)
    prod_cap = beam_decode_cnn(
        prod_feat, step_fn, is_log_probs=is_late, beam_width=beam_width, length_penalty=length_penalty
    )

    background_eligible = len(bg_indices) >= k_mask
    if background_eligible:
        bg_sel = bg_indices[:k_mask]
        bg_img = _mask_patches_grey(img_224, bg_sel, grid=PATCH_GRID)
        bg_feat = resnet.run(["img_vec"], {"image": preprocess_resnet(bg_img, apply_crop=False)})[0].astype(np.float32)
        bg_lp, _ = _cnn_score_and_word_probs(bg_feat, word_ids, decoder, is_late)
        bg_drop = round(float(base_lp - bg_lp), 4)
        delta = round(float(prod_drop - bg_drop), 4)
        bg_cap = beam_decode_cnn(
            bg_feat, step_fn, is_log_probs=is_late, beam_width=beam_width, length_penalty=length_penalty
        )
    else:
        bg_drop = None
        delta = None
        bg_cap = None

    return {
        "model": model_name,
        "family": "cnn",
        "caption": caption,
        "elapsed_ms": round((perf_counter() - t0) * 1000.0, 1),
        "spatial_maps": spatial_maps,
        "causal_masking": {
            "mask_fraction": 0.25,
            "mask_fill": "flat grey (RGB 128)",
            "product_drop": prod_drop,
            "background_drop": bg_drop,
            "delta": delta,
            "background_eligible": background_eligible,
            "product_masked_caption": prod_cap,
            "background_masked_caption": bg_cap,
        },
        "visual_tokens": [],
        "modality_ablations": [],
        "word_attributions": word_attrs,
    }


def run_deep_xai(model_name: str, photo: Image.Image, values: dict[str, Any]) -> dict[str, Any]:
    """Run notebook-faithful Deep XAI for any of the 4 ONNX captioning models."""
    if model_name in VIT_MODEL_NAMES:
        return _run_vit_deep_xai(model_name, photo, values)
    if model_name in CNN_MODEL_NAMES:
        return _run_cnn_deep_xai(model_name, photo)
    raise ValueError(f"Deep XAI is not supported for model: {model_name!r}")
