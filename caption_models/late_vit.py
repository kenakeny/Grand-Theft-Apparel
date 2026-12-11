"""Late ViT Fusion pure-ONNXRuntime loader (``late_vit.onnx`` / ``late_vit.int8.onnx``)."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from caption_models.vit_common import (
    create_ort_session,
    encode_categories,
    extract_vit_tokens_and_overlay,
    get_siglip_session,
    load_vit_config,
    load_vit_tokenizer,
    resolve_onnx_path,
)


def load():
    """Load ONNX FashionSigLIP + Late ViT Fusion and return app.py predict callable."""
    cfg = load_vit_config()
    tokenizer = load_vit_tokenizer()
    idx_to_token: list[int] = cfg["IDX_TO_TOKEN"]
    bos_id = int(cfg["BOS"])
    eos_idx = int(cfg["EOS_IDX"])
    oov_idx = int(cfg["VOCAB_SIZE"])  # 6646
    max_length = int(cfg["MAX_LENGTH"])

    get_siglip_session()
    decoder = create_ort_session(resolve_onnx_path("late_vit"))

    def predict(photo: Image.Image, values: dict[str, Any]) -> tuple[str, Image.Image]:
        img_tokens, overlay = extract_vit_tokens_and_overlay(photo)
        cats = encode_categories(values)
        seq = [bos_id]
        for _ in range(max_length - 1):
            inp = np.array([seq], dtype=np.int64)
            logits = decoder.run(
                ["next_logits"],
                {"img": img_tokens, "cats": cats, "input_ids": inp},
            )[0][0]
            logits[oov_idx] = -np.inf
            if len(seq) == 1:
                logits[eos_idx] = -np.inf
            nxt = int(np.argmax(logits))
            if nxt == eos_idx:
                break
            seq.append(idx_to_token[nxt])
        return tokenizer.decode(seq[1:]).strip(), overlay

    return predict
