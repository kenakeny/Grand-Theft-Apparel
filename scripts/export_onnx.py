"""Export fashion captioning models and visual backbones to ONNX and verify
numerical parity against PyTorch.

Usage:
    uv run --group ml python scripts/export_onnx.py
    uv run --group ml python scripts/export_onnx.py --only resnet early_cnn late_cnn late_vit intermediate_vit siglip
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import GPT2Config, GPT2Model

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CNN_DIR = REPO_ROOT / "fashion-cnn-phase2"
CNN_MODELS_DIR = REPO_ROOT / "models" / "CNN-LSTM"
DATA_DIR = REPO_ROOT / "data"
CKPT_DIR = REPO_ROOT / "checkpoints"
OUT_DIR = REPO_ROOT / "onnx_models"

OPSET = 18
PAD, BOS, EOS, UNK = 0, 1, 2, 3


def _size_mb(path: Path) -> float:
    total = path.stat().st_size
    ext = path.with_suffix(path.suffix + ".data")
    if ext.is_file():
        total += ext.stat().st_size
    return total / (1024 * 1024)


def _export_single_file(
    module: nn.Module,
    args: tuple,
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> None:
    """Export using legacy TorchScript exporter (stable dynamic axes, single file)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove any stale external data sidecar
    data_file = out_path.with_suffix(out_path.suffix + ".data")
    if data_file.is_file():
        data_file.unlink()
    torch.onnx.export(
        module,
        args,
        str(out_path),
        export_params=True,
        opset_version=OPSET,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    # Ensure graph is valid
    onnx.checker.check_model(str(out_path))


# ---------------------------------------------------------------------------
# 1. Shared CNN Backbone: ResNet50 (IMAGENET1K_V2) -> 2048-d
# ---------------------------------------------------------------------------
class ResNet50Export(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.pool(self.backbone(image)).flatten(1)


def export_resnet() -> None:
    print("\n=== Exporting resnet50_encoder.onnx ===")
    model = ResNet50Export().eval()
    dummy = torch.randn(1, 3, 224, 224)
    out_path = OUT_DIR / "resnet50_encoder.onnx"
    with torch.inference_mode():
        ref = model(dummy).numpy()
        _export_single_file(
            model,
            (dummy,),
            out_path,
            input_names=["image"],
            output_names=["img_vec"],
        )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(["img_vec"], {"image": dummy.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    print(f"Saved {out_path.name} ({_size_mb(out_path):.2f} MB) | max_abs_diff={diff:.2e}")
    assert diff < 1e-4, f"ResNet50 parity failed: {diff}"


# ---------------------------------------------------------------------------
# 2. Early CNN Fusion Decoder
# ---------------------------------------------------------------------------
class EarlyFusionExport(nn.Module):
    def __init__(self, vocab_size: int, image_dim: int = 2048, embed_dim: int = 256, lstm_units: int = 256) -> None:
        super().__init__()
        self.img_project = nn.Linear(image_dim, embed_dim)
        self.img_dropout = nn.Dropout(0.3)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.txt_dropout = nn.Dropout(0.3)
        self.lstm = nn.LSTM(embed_dim, lstm_units, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(lstm_units, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, vocab_size),
        )

    def forward(self, img: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        img_emb = self.img_dropout(F.relu(self.img_project(img)))
        txt_emb = self.txt_dropout(self.embedding(seq))
        fused = img_emb.unsqueeze(1) + txt_emb
        out, _ = self.lstm(fused)
        return self.head(out)[:, -1, :]


def export_early_cnn() -> None:
    print("\n=== Exporting early_cnn_decoder.onnx ===")
    vocab = json.loads((CNN_DIR / "vocabulary.json").read_text(encoding="utf-8"))
    vocab_size = len(vocab["tokens"])
    model = EarlyFusionExport(vocab_size=vocab_size).eval()
    ckpt_path = CNN_MODELS_DIR / "early_fusion.pt" if (CNN_MODELS_DIR / "early_fusion.pt").is_file() else CNN_DIR / "early_fusion.pt"
    print(f"Loading Early CNN weights from {ckpt_path}")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)

    dummy_img = torch.randn(2, 2048)
    dummy_seq = torch.tensor([[1, 10, 20], [1, 5, 15]], dtype=torch.long)
    out_path = OUT_DIR / "early_cnn_decoder.onnx"
    with torch.inference_mode():
        ref = model(dummy_img, dummy_seq).numpy()
        _export_single_file(
            model,
            (dummy_img, dummy_seq),
            out_path,
            input_names=["img_vec", "seq"],
            output_names=["next_logits"],
            dynamic_axes={
                "img_vec": {0: "batch"},
                "seq": {0: "batch", 1: "steps"},
                "next_logits": {0: "batch"},
            },
        )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    # Verify both dummy shape and a different dynamic shape (batch=1, steps=5)
    got = sess.run(["next_logits"], {"img_vec": dummy_img.numpy(), "seq": dummy_seq.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    test_img = torch.randn(1, 2048)
    test_seq = torch.tensor([[1, 4, 9, 12, 30]], dtype=torch.long)
    with torch.inference_mode():
        ref2 = model(test_img, test_seq).numpy()
    got2 = sess.run(["next_logits"], {"img_vec": test_img.numpy(), "seq": test_seq.numpy()})[0]
    diff2 = float(np.abs(ref2 - got2).max())
    print(f"Saved {out_path.name} ({_size_mb(out_path):.2f} MB) | max_abs_diff={max(diff, diff2):.2e}")
    assert max(diff, diff2) < 1e-4, f"Early CNN parity failed: {diff}, {diff2}"


# ---------------------------------------------------------------------------
# 2b. Intermediate CNN Fusion Decoder (Concatenation of LSTM + ReLU(img_project))
# ---------------------------------------------------------------------------
class IntermediateCNNExport(nn.Module):
    def __init__(self, vocab_size: int, image_dim: int = 2048, embed_dim: int = 256, lstm_units: int = 256) -> None:
        super().__init__()
        self.img_project = nn.Linear(image_dim, embed_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.text_lstm = nn.LSTM(embed_dim, lstm_units, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(lstm_units + embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embed_dim, vocab_size),
        )

    def forward(self, img: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        img_emb = F.relu(self.img_project(img))
        txt_out, _ = self.text_lstm(self.embedding(seq))
        img_exp = img_emb.unsqueeze(1).expand(-1, txt_out.size(1), -1)
        fused = torch.cat([txt_out, img_exp], dim=-1)
        return self.head(fused)[:, -1, :]


def export_intermediate_cnn() -> None:
    print("\n=== Exporting intermediate_cnn_decoder.onnx ===")
    vocab = json.loads((CNN_DIR / "vocabulary.json").read_text(encoding="utf-8"))
    vocab_size = len(vocab["tokens"])
    ckpt_path = CNN_MODELS_DIR / "intermediate_fusion.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing Intermediate CNN checkpoint: {ckpt_path}")
    print(f"Loading Intermediate CNN weights from {ckpt_path}")
    model = IntermediateCNNExport(vocab_size=vocab_size).eval()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)

    dummy_img = torch.randn(2, 2048)
    dummy_seq = torch.tensor([[1, 10, 20], [1, 5, 15]], dtype=torch.long)
    out_path = OUT_DIR / "intermediate_cnn_decoder.onnx"
    with torch.inference_mode():
        ref = model(dummy_img, dummy_seq).numpy()
        _export_single_file(
            model,
            (dummy_img, dummy_seq),
            out_path,
            input_names=["img_vec", "seq"],
            output_names=["next_logits"],
            dynamic_axes={
                "img_vec": {0: "batch"},
                "seq": {0: "batch", 1: "steps"},
                "next_logits": {0: "batch"},
            },
        )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(["next_logits"], {"img_vec": dummy_img.numpy(), "seq": dummy_seq.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    test_img = torch.randn(1, 2048)
    test_seq = torch.tensor([[1, 4, 9, 12, 30]], dtype=torch.long)
    with torch.inference_mode():
        ref2 = model(test_img, test_seq).numpy()
    got2 = sess.run(["next_logits"], {"img_vec": test_img.numpy(), "seq": test_seq.numpy()})[0]
    diff2 = float(np.abs(ref2 - got2).max())
    print(f"Saved {out_path.name} ({_size_mb(out_path):.2f} MB) | max_abs_diff={max(diff, diff2):.2e}")
    assert max(diff, diff2) < 1e-4, f"Intermediate CNN parity failed: {diff}, {diff2}"


# ---------------------------------------------------------------------------
# 3. Late CNN Fusion Decoder (ImageExpert + LanguageExpert, image_weight=0.75)
# ---------------------------------------------------------------------------
class ImageExpert(nn.Module):
    def __init__(self, vocab_size: int, max_words: int, image_dim: int = 2048, hidden: int = 256) -> None:
        super().__init__()
        self.img_project = nn.Linear(image_dim, 2 * hidden)
        self.position = nn.Embedding(max_words + 1, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, vocab_size))

    def forward(self, img: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        h0, c0 = self.img_project(img).tanh().chunk(2, dim=1)
        positions = torch.arange(seq.shape[1], device=img.device)
        steps = self.position(positions).unsqueeze(0) + h0.unsqueeze(1)
        states, _ = self.decoder(steps, (h0.unsqueeze(0).contiguous(), c0.unsqueeze(0).contiguous()))
        return self.head(states)


class LanguageExpert(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256, lstm_units: int = 256) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, lstm_units, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(lstm_units, vocab_size))

    def forward(self, img: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        del img
        out, _ = self.lstm(self.embedding(seq))
        return self.head(out)


class LateCNNFusionExport(nn.Module):
    def __init__(self, image_model: ImageExpert, language_model: LanguageExpert, image_weight: float) -> None:
        super().__init__()
        self.image_model = image_model
        self.language_model = language_model
        self.image_weight = image_weight

    def forward(self, img: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        p_img = self.image_model(img, seq)[:, -1, :].softmax(dim=-1)
        p_txt = self.language_model(img, seq)[:, -1, :].softmax(dim=-1)
        probs = self.image_weight * p_img + (1.0 - self.image_weight) * p_txt
        return probs.clamp_min(1e-12).log()


def export_late_cnn() -> None:
    print("\n=== Exporting late_cnn_decoder.onnx ===")
    bundle_path = CNN_MODELS_DIR / "late_expert.pt"
    if bundle_path.is_file():
        print(f"Loading Late CNN bundle from {bundle_path}")
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        vocab_size = len(bundle["vocabulary"]["tokens"])
        max_words = int(bundle["vocabulary"]["max_words"])
        image_weight = float(bundle.get("image_weight", 0.65))
        img_expert = ImageExpert(vocab_size=vocab_size, max_words=max_words).eval()
        lang_expert = LanguageExpert(vocab_size=vocab_size).eval()
        model = LateCNNFusionExport(img_expert, lang_expert, image_weight=image_weight).eval()
        model.load_state_dict(bundle["model_state_dict"], strict=True)
    else:
        vocab = json.loads((CNN_DIR / "vocabulary.json").read_text(encoding="utf-8"))
        settings = json.loads((CNN_DIR / "caption_settings.json").read_text(encoding="utf-8"))
        vocab_size = len(vocab["tokens"])
        max_words = int(vocab["max_words"])
        image_weight = float(settings.get("image_weight", 0.75))

        img_expert = ImageExpert(vocab_size=vocab_size, max_words=max_words).eval()
        img_expert.load_state_dict(
            torch.load(CNN_DIR / "resnet_image.pt", map_location="cpu", weights_only=True), strict=True
        )
        lang_expert = LanguageExpert(vocab_size=vocab_size).eval()
        lang_expert.load_state_dict(
            torch.load(CNN_DIR / "lstm_text.pt", map_location="cpu", weights_only=True), strict=True
        )
        model = LateCNNFusionExport(img_expert, lang_expert, image_weight=image_weight).eval()

    dummy_img = torch.randn(3, 2048)
    dummy_seq = torch.tensor([[1, 10, 20], [1, 5, 15], [1, 7, 8]], dtype=torch.long)
    out_path = OUT_DIR / "late_cnn_decoder.onnx"
    with torch.inference_mode():
        ref = model(dummy_img, dummy_seq).numpy()
        _export_single_file(
            model,
            (dummy_img, dummy_seq),
            out_path,
            input_names=["img_vec", "seq"],
            output_names=["next_log_probs"],
            dynamic_axes={
                "img_vec": {0: "batch"},
                "seq": {0: "batch", 1: "steps"},
                "next_log_probs": {0: "batch"},
            },
        )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(["next_log_probs"], {"img_vec": dummy_img.numpy(), "seq": dummy_seq.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    test_img = torch.randn(1, 2048)
    test_seq = torch.tensor([[1, 4, 9, 12, 30]], dtype=torch.long)
    with torch.inference_mode():
        ref2 = model(test_img, test_seq).numpy()
    got2 = sess.run(["next_log_probs"], {"img_vec": test_img.numpy(), "seq": test_seq.numpy()})[0]
    diff2 = float(np.abs(ref2 - got2).max())
    print(f"Saved {out_path.name} ({_size_mb(out_path):.2f} MB) | max_abs_diff={max(diff, diff2):.2e}")
    assert max(diff, diff2) < 1e-4, f"Late CNN parity failed: {diff}, {diff2}"


# ---------------------------------------------------------------------------
# 4. Shared ViT Projections + Late ViT Fusion
# ---------------------------------------------------------------------------
class ImageProj(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))
        self.type_emb = nn.Embedding(6, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = torch.arange(x.size(1), device=x.device)
        return self.proj(x) + self.type_emb(idx)


class CatEnc(nn.Module):
    def __init__(self, cards: list[int], dim: int) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, dim) for c in cards])
        self.type_emb = nn.Embedding(len(cards), dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, cats: torch.Tensor) -> torch.Tensor:
        outs = [emb(cats[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.stack(outs, dim=1)
        idx = torch.arange(len(self.embs), device=cats.device)
        return self.norm(x + self.type_emb(idx))


class LateViTExport(nn.Module):
    def __init__(self, cat_cards: list[int], in_vocab: int, out_vocab: int) -> None:
        super().__init__()
        d = 512
        self.tok = nn.Embedding(in_vocab, d)
        self.pos = nn.Embedding(34, d)
        self.img_proj = ImageProj(768, d)
        self.cat_enc = CatEnc(cat_cards, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, out_vocab)

    @staticmethod
    def _run_layer(layer: nn.TransformerEncoderLayer, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Dynamic-shape-safe manual pre-norm TransformerEncoderLayer using exact layer weights
        bsz, seq_len, dim = x.shape
        nhead = layer.self_attn.num_heads
        head_dim = dim // nhead

        xn = layer.norm1(x)
        qkv = F.linear(xn, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(bsz, seq_len, nhead, head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, nhead, head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, nhead, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (head_dim ** -0.5)
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + F.linear(out, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias)

        xn2 = layer.norm2(x)
        ff = layer.linear2(F.gelu(layer.linear1(xn2)))
        return x + ff

    def forward(self, img: torch.Tensor, cats: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        prefix = torch.cat([self.img_proj(img), self.cat_enc(cats)], dim=1)
        p_len = prefix.size(1)
        t_len = input_ids.size(1)
        pos_ids = torch.arange(t_len, device=input_ids.device)
        txt = self.tok(input_ids) + self.pos(pos_ids)
        x = torch.cat([prefix, txt], dim=1)

        total = p_len + t_len
        idx = torch.arange(total, device=input_ids.device)
        row = idx.unsqueeze(1)
        col = idx.unsqueeze(0)
        # Disallow prefix->text (row < p_len & col >= p_len) and future text->text (col > row & col >= p_len)
        disallow = ((row < p_len) & (col >= p_len)) | ((row >= p_len) & (col > row))
        mask = torch.where(disallow, torch.tensor(-1e9, dtype=x.dtype, device=x.device), torch.tensor(0.0, dtype=x.dtype, device=x.device))

        h = x
        for layer in self.blocks.layers:
            h = self._run_layer(layer, h, mask)
        return self.head(self.norm(h[:, -1, :]))


def export_late_vit() -> None:
    print("\n=== Exporting late_vit.onnx ===")
    torch.backends.mha.set_fastpath_enabled(False)
    cfg = json.loads((DATA_DIR / "config.json").read_text(encoding="utf-8"))
    model = LateViTExport(
        cat_cards=cfg["CAT_CARDS"],
        in_vocab=int(cfg["IN_VOCAB"]),
        out_vocab=int(cfg["VOCAB_SIZE"]) + 1,
    ).eval()
    sd = torch.load(CKPT_DIR / "late_expert.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)

    dummy_img = torch.randn(1, 6, 768)
    dummy_cats = torch.zeros(1, 8, dtype=torch.long)
    dummy_ids = torch.tensor([[50256, 47, 7487]], dtype=torch.long)
    out_path = OUT_DIR / "late_vit.onnx"
    with torch.inference_mode():
        ref = model(dummy_img, dummy_cats, dummy_ids).numpy()
        _export_single_file(
            model,
            (dummy_img, dummy_cats, dummy_ids),
            out_path,
            input_names=["img", "cats", "input_ids"],
            output_names=["next_logits"],
            dynamic_axes={
                "input_ids": {1: "seq_len"},
            },
        )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(
        ["next_logits"],
        {"img": dummy_img.numpy(), "cats": dummy_cats.numpy(), "input_ids": dummy_ids.numpy()},
    )[0]
    diff = float(np.abs(ref - got).max())
    test_ids = torch.tensor([[50256, 47, 7487, 4403, 5181, 2619]], dtype=torch.long)
    with torch.inference_mode():
        ref2 = model(dummy_img, dummy_cats, test_ids).numpy()
    got2 = sess.run(
        ["next_logits"],
        {"img": dummy_img.numpy(), "cats": dummy_cats.numpy(), "input_ids": test_ids.numpy()},
    )[0]
    diff2 = float(np.abs(ref2 - got2).max())
    print(f"Saved {out_path.name} ({_size_mb(out_path):.2f} MB) | max_abs_diff={max(diff, diff2):.2e}")
    assert max(diff, diff2) < 1e-4, f"Late ViT parity failed: {diff}, {diff2}"


# ---------------------------------------------------------------------------
# 5. Intermediate ViT Fusion (3-seed GPT-2 + GatedXAttn at layers 8..11)
# ---------------------------------------------------------------------------
class GatedXAttn(nn.Module):
    def __init__(self, d: int = 768, nhead: int = 12) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, dropout=0.0, batch_first=True)
        self.nhead = nhead
        self.head_dim = d // nhead

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        bsz, q_len, dim = x.shape
        k_len = kv.size(1)
        q_in = self.norm(x)
        w = self.attn.in_proj_weight
        b = self.attn.in_proj_bias
        wq, wk, wv = w.chunk(3, dim=0)
        bq, bk, bv = b.chunk(3, dim=0)
        q = F.linear(q_in, wq, bq).reshape(bsz, q_len, self.nhead, self.head_dim).transpose(1, 2)
        k = F.linear(kv, wk, bk).reshape(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)
        v = F.linear(kv, wv, bv).reshape(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, q_len, dim)
        out = F.linear(out, self.attn.out_proj.weight, self.attn.out_proj.bias)
        return x + torch.tanh(self.gate) * out


class IntermediateGPT2Export(nn.Module):
    """Export-friendly IntermediateGPT2 with explicit stacked KV-cache tensors.

    Inputs:
      img:       [1, 6, 768] float32
      cats:      [1, 8] int64
      input_ids: [B, 1] int64 (single newest token per decoding step)
      past_k:    [12, B, 12, P, 64] float32 (P=0 on step 0)
      past_v:    [12, B, 12, P, 64] float32 (P=0 on step 0)
    Outputs:
      next_logits: [B, 6647] float32
      present_k:   [12, B, 12, P+1, 64] float32
      present_v:   [12, B, 12, P+1, 64] float32
    """

    def __init__(self, cat_cards: list[int], in_vocab: int, out_vocab: int) -> None:
        super().__init__()
        gcfg = GPT2Config(
            vocab_size=in_vocab,
            n_positions=1024,
            n_embd=768,
            n_layer=12,
            n_head=12,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
        self.gpt2 = GPT2Model(gcfg)
        self.img_proj = ImageProj(768, 768)
        self.cat_enc = CatEnc(cat_cards, 768)
        self.xattn = nn.ModuleList([GatedXAttn(768, 12) for _ in range(4)])
        self.lm_head = nn.Linear(768, out_vocab)
        self.xattn_map = {8: 0, 9: 1, 10: 2, 11: 3}

    @staticmethod
    def _run_gpt2_block(
        block: nn.Module,
        h: torch.Tensor,
        pk: torch.Tensor,
        pv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_len, dim = h.shape
        nhead = 12
        head_dim = 64

        residual = h
        xn = block.ln_1(h)
        qkv = block.attn.c_attn(xn)
        q, k, v = qkv.split(dim, dim=2)
        q = q.reshape(bsz, t_len, nhead, head_dim).transpose(1, 2)
        k = k.reshape(bsz, t_len, nhead, head_dim).transpose(1, 2)
        v = v.reshape(bsz, t_len, nhead, head_dim).transpose(1, 2)

        k_all = torch.cat([pk, k], dim=2)
        v_all = torch.cat([pv, v], dim=2)

        scores = torch.matmul(q, k_all.transpose(-2, -1)) * (head_dim ** -0.5)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_all).transpose(1, 2).reshape(bsz, t_len, dim)
        out = block.attn.c_proj(out)
        h = residual + out

        residual = h
        h = residual + block.mlp(block.ln_2(h))
        return h, k_all, v_all

    def forward(
        self,
        img: torch.Tensor,
        cats: torch.Tensor,
        input_ids: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = input_ids.size(0)
        past_len = past_k.size(3)
        pos = torch.arange(past_len, past_len + 1, device=input_ids.device).unsqueeze(0)
        h = self.gpt2.wte(input_ids) + self.gpt2.wpe(pos)
        kv = torch.cat([self.img_proj(img), self.cat_enc(cats)], dim=1).expand(bsz, -1, -1)

        present_ks: list[torch.Tensor] = []
        present_vs: list[torch.Tensor] = []
        for idx, block in enumerate(self.gpt2.h):
            h, k_all, v_all = self._run_gpt2_block(block, h, past_k[idx], past_v[idx])
            present_ks.append(k_all)
            present_vs.append(v_all)
            if idx in self.xattn_map:
                h = self.xattn[self.xattn_map[idx]](h, kv)

        h = self.gpt2.ln_f(h)
        logits = self.lm_head(h[:, -1, :])
        return logits, torch.stack(present_ks, dim=0), torch.stack(present_vs, dim=0)


def _quantize_int8(fp32_path: Path, int8_path: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)


def export_intermediate_vit() -> None:
    cfg = json.loads((DATA_DIR / "config.json").read_text(encoding="utf-8"))
    seeds = [
        ("intermediate.pt", "intermediate_vit_s42"),
        ("intermediate_s43.pt", "intermediate_vit_s43"),
        ("intermediate_s44.pt", "intermediate_vit_s44"),
    ]
    dummy_img = torch.randn(1, 6, 768)
    dummy_cats = torch.zeros(1, 8, dtype=torch.long)
    dummy_ids = torch.tensor([[47], [4403]], dtype=torch.long)
    dummy_pk = torch.randn(12, 2, 12, 3, 64)
    dummy_pv = torch.randn(12, 2, 12, 3, 64)

    for ckpt_name, stem in seeds:
        print(f"\n=== Exporting {stem} (KV-cached) from {ckpt_name} ===")
        model = IntermediateGPT2Export(
            cat_cards=cfg["CAT_CARDS"],
            in_vocab=int(cfg["IN_VOCAB"]),
            out_vocab=int(cfg["VOCAB_SIZE"]) + 1,
        ).eval()
        sd = torch.load(CKPT_DIR / ckpt_name, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)

        fp32_path = OUT_DIR / f"{stem}.onnx"
        int8_path = OUT_DIR / f"{stem}.int8.onnx"
        with torch.inference_mode():
            ref_lg, ref_pk, ref_pv = model(dummy_img, dummy_cats, dummy_ids, dummy_pk, dummy_pv)
            ref_lg_np = ref_lg.numpy()
            _export_single_file(
                model,
                (dummy_img, dummy_cats, dummy_ids, dummy_pk, dummy_pv),
                fp32_path,
                input_names=["img", "cats", "input_ids", "past_k", "past_v"],
                output_names=["next_logits", "present_k", "present_v"],
                dynamic_axes={
                    "input_ids": {0: "beam"},
                    "past_k": {1: "beam", 3: "past_len"},
                    "past_v": {1: "beam", 3: "past_len"},
                    "next_logits": {0: "beam"},
                    "present_k": {1: "beam", 3: "total_len"},
                    "present_v": {1: "beam", 3: "total_len"},
                },
            )
        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        # Verify both past_len=3 (beam=2) and past_len=0 (beam=1)
        got_lg, _, _ = sess.run(
            ["next_logits", "present_k", "present_v"],
            {
                "img": dummy_img.numpy(),
                "cats": dummy_cats.numpy(),
                "input_ids": dummy_ids.numpy(),
                "past_k": dummy_pk.numpy(),
                "past_v": dummy_pv.numpy(),
            },
        )
        diff = float(np.abs(ref_lg_np - got_lg).max())
        # Also test past_len=0, beam=1
        empty_k = np.zeros((12, 1, 12, 0, 64), dtype=np.float32)
        empty_v = np.zeros((12, 1, 12, 0, 64), dtype=np.float32)
        bos_id = np.array([[50256]], dtype=np.int64)
        with torch.inference_mode():
            ref0, _, _ = model(dummy_img, dummy_cats, torch.from_numpy(bos_id), torch.from_numpy(empty_k), torch.from_numpy(empty_v))
        got0, pk0, pv0 = sess.run(
            ["next_logits", "present_k", "present_v"],
            {"img": dummy_img.numpy(), "cats": dummy_cats.numpy(), "input_ids": bos_id, "past_k": empty_k, "past_v": empty_v},
        )
        diff0 = float(np.abs(ref0.numpy() - got0).max())
        assert max(diff, diff0) < 1e-3, f"Intermediate ViT KV-cache parity failed ({stem}): {diff}, {diff0}"
        assert pk0.shape == (12, 1, 12, 1, 64) and pv0.shape == (12, 1, 12, 1, 64)
        del sess

        _quantize_int8(fp32_path, int8_path)
        print(
            f"Saved {int8_path.name} ({_size_mb(int8_path):.2f} MB, fp32={_size_mb(fp32_path):.1f} MB) "
            f"| max_abs_diff={max(diff, diff0):.2e}"
        )
        del model, sd


# ---------------------------------------------------------------------------
# 6. Shared ViT Visual Encoder: Marqo/marqo-fashionSigLIP visual trunk
# ---------------------------------------------------------------------------
class FashionSigLIPVisualExport(nn.Module):
    def __init__(self, trunk: nn.Module) -> None:
        super().__init__()
        self.trunk = trunk
        self.num_prefix = int(getattr(trunk, "num_prefix_tokens", 0))

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.trunk.forward_features(pixel_values)  # [5, 196, 768]
        pooled = self.trunk.forward_head(feats)
        if pooled.ndim == 3:
            pooled = pooled[:, 0]
        global_patches = feats[0, self.num_prefix :]  # [196, 768]
        return pooled, global_patches


def export_siglip() -> None:
    import open_clip

    print("\n=== Exporting fashion_siglip_visual.onnx ===")
    clip_model, _, _ = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP")
    trunk = clip_model.visual.trunk.eval()
    del clip_model
    model = FashionSigLIPVisualExport(trunk).eval()
    dummy = torch.randn(5, 3, 224, 224)
    fp32_path = OUT_DIR / "fashion_siglip_visual.onnx"
    int8_path = OUT_DIR / "fashion_siglip_visual.int8.onnx"
    with torch.inference_mode():
        ref_pooled, ref_patches = model(dummy)
        ref_pooled_np = ref_pooled.numpy()
        ref_patches_np = ref_patches.numpy()
        _export_single_file(
            model,
            (dummy,),
            fp32_path,
            input_names=["pixel_values"],
            output_names=["pooled", "global_patches"],
        )
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    got_pooled, got_patches = sess.run(["pooled", "global_patches"], {"pixel_values": dummy.numpy()})
    diff1 = float(np.abs(ref_pooled_np - got_pooled).max())
    diff2 = float(np.abs(ref_patches_np - got_patches).max())
    assert max(diff1, diff2) < 1e-3, f"FashionSigLIP parity failed: {diff1}, {diff2}"
    del sess
    _quantize_int8(fp32_path, int8_path)
    print(
        f"Saved {int8_path.name} ({_size_mb(int8_path):.2f} MB, fp32={_size_mb(fp32_path):.1f} MB) | "
        f"pooled_diff={diff1:.2e} patches_diff={diff2:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fashion captioning models to ONNX.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["resnet", "early_cnn", "intermediate_cnn", "late_cnn", "late_vit", "intermediate_vit", "siglip"],
        default=["resnet", "early_cnn", "intermediate_cnn", "late_cnn", "late_vit", "intermediate_vit", "siglip"],
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runners = {
        "resnet": export_resnet,
        "early_cnn": export_early_cnn,
        "intermediate_cnn": export_intermediate_cnn,
        "late_cnn": export_late_cnn,
        "late_vit": export_late_vit,
        "intermediate_vit": export_intermediate_vit,
        "siglip": export_siglip,
    }
    for target in args.only:
        runners[target]()
    print("\n=== ONNX export complete ===")


if __name__ == "__main__":
    main()
