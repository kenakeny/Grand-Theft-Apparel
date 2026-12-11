"""Pure-ONNXRuntime fashion captioning model loaders for Hemline / Vice Vogue Studio.

Each submodule exposes ``load()`` returning a callable:
    (photo: PIL.Image.Image, values: dict[str, str]) -> str
"""

DEFAULT_CAPTION_MODELS: dict[str, str] = {
    "Intermediate ViT Fusion": "caption_models.intermediate_vit",
    "Late ViT Fusion": "caption_models.late_vit",
    "Early CNN Fusion": "caption_models.early_cnn",
    "Intermediate CNN Fusion": "caption_models.intermediate_cnn",
    "Late CNN Fusion": "caption_models.late_cnn",
}
