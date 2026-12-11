"""Late CNN Fusion pure-ONNXRuntime loader (ImageExpert + LanguageExpert, weight=0.75)."""

from __future__ import annotations

from typing import Any

from PIL import Image

from caption_models.cnn_common import (
    ONNX_DIR,
    beam_decode_cnn,
    create_ort_session,
    extract_resnet_features_and_overlay,
    get_resnet_session,
    load_cnn_settings,
)


def load():
    """Load ONNX ResNet50 + Late CNN Fusion decoder and return app.py predict callable."""
    get_resnet_session()
    decoder = create_ort_session(ONNX_DIR / "late_cnn_decoder.onnx")
    dec_cfg = load_cnn_settings().get("decoding", {}).get("Late fusion", {})
    beam_width = int(dec_cfg.get("beam_width", 3))
    length_penalty = float(dec_cfg.get("length_penalty", 0.7))

    def step_fn(img_batch, seq_batch):
        return decoder.run(["next_log_probs"], {"img_vec": img_batch, "seq": seq_batch})[0]

    def predict(photo: Image.Image, values: dict[str, Any]) -> tuple[str, Image.Image]:
        del values  # Late CNN Fusion uses image + language LSTM experts only.
        img_vec, overlay = extract_resnet_features_and_overlay(photo)
        caption = beam_decode_cnn(
            img_vec,
            step_fn,
            is_log_probs=True,
            beam_width=beam_width,
            length_penalty=length_penalty,
        )
        return caption, overlay

    return predict
