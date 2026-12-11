"""Intermediate ViT Fusion pure-ONNXRuntime loader (3-seed KV-cached GPT-2 + GatedXAttn)."""

from __future__ import annotations

import os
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

ENSEMBLE_STEMS = (
    "intermediate_vit_s42",
    "intermediate_vit_s43",
    "intermediate_vit_s44",
)
DEFAULT_BEAM_WIDTH = int(os.getenv("INTERMEDIATE_VIT_BEAM", "3"))
DEFAULT_LENGTH_PENALTY = float(os.getenv("INTERMEDIATE_VIT_LP", "1.0"))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def load():
    """Load ONNX FashionSigLIP + 3-seed KV-cached Intermediate ViT ensemble."""
    cfg = load_vit_config()
    tokenizer = load_vit_tokenizer()
    idx_to_token: list[int] = cfg["IDX_TO_TOKEN"]
    bos_id = int(cfg["BOS"])
    eos_idx = int(cfg["EOS_IDX"])
    oov_idx = int(cfg["VOCAB_SIZE"])  # 6646
    max_length = int(cfg["MAX_LENGTH"])

    get_siglip_session()
    sessions = [create_ort_session(resolve_onnx_path(stem)) for stem in ENSEMBLE_STEMS]
    beam_width = max(1, DEFAULT_BEAM_WIDTH)
    length_penalty = DEFAULT_LENGTH_PENALTY

    def predict(photo: Image.Image, values: dict[str, Any]) -> tuple[str, Image.Image]:
        img_tokens, overlay = extract_vit_tokens_and_overlay(photo)
        cats = encode_categories(values)

        seqs: list[list[int]] = [[bos_id]]
        scores = np.zeros((1,), dtype=np.float32)
        ended = np.zeros((1,), dtype=bool)
        lengths = np.zeros((1,), dtype=np.int64)
        pasts_k = [np.zeros((12, 1, 12, 0, 64), dtype=np.float32) for _ in sessions]
        pasts_v = [np.zeros((12, 1, 12, 0, 64), dtype=np.float32) for _ in sessions]

        for step in range(max_length - 1):
            last_tok = np.array([[s[-1]] for s in seqs], dtype=np.int64)  # [B, 1]
            probs_sum: np.ndarray | None = None
            next_pks: list[np.ndarray] = []
            next_pvs: list[np.ndarray] = []

            for m_idx, sess in enumerate(sessions):
                logits, pk, pv = sess.run(
                    ["next_logits", "present_k", "present_v"],
                    {
                        "img": img_tokens,
                        "cats": cats,
                        "input_ids": last_tok,
                        "past_k": pasts_k[m_idx],
                        "past_v": pasts_v[m_idx],
                    },
                )
                next_pks.append(pk)
                next_pvs.append(pv)
                step_logits = logits.copy()
                step_logits[:, oov_idx] = -np.inf
                if step == 0:
                    step_logits[:, eos_idx] = -np.inf
                step_probs = _softmax(step_logits)
                probs_sum = step_probs if probs_sum is None else probs_sum + step_probs

            assert probs_sum is not None
            log_probs = np.log(np.clip(probs_sum / len(sessions), 1e-12, 1.0))
            if np.any(ended):
                log_probs[ended, :] = -np.inf
                log_probs[ended, eos_idx] = 0.0

            cand_scores = scores[:, None] + log_probs  # [B, V]
            cand_lengths = lengths + (~ended).astype(np.int64)
            if length_penalty != 0.0:
                denom = ((5.0 + cand_lengths.astype(np.float32)) / 6.0) ** length_penalty
                ranks = cand_scores / denom[:, None]
            else:
                ranks = cand_scores

            flat_ranks = ranks.reshape(-1)
            k = min(beam_width, flat_ranks.size)
            top_part = np.argpartition(flat_ranks, -k)[-k:]
            top_indices = top_part[np.argsort(flat_ranks[top_part])[::-1]]

            vocab_out = log_probs.shape[1]
            parent_idx = top_indices // vocab_out
            tok_idx = top_indices % vocab_out

            new_seqs: list[list[int]] = []
            new_ended = np.zeros((k,), dtype=bool)
            new_lengths = np.zeros((k,), dtype=np.int64)
            new_scores = cand_scores.reshape(-1)[top_indices].astype(np.float32)

            for i in range(k):
                p = int(parent_idx[i])
                t = int(tok_idx[i])
                was_ended = bool(ended[p])
                if was_ended or t == eos_idx:
                    new_seqs.append(seqs[p] + [seqs[p][-1]])
                    new_ended[i] = True
                    new_lengths[i] = lengths[p]
                else:
                    new_seqs.append(seqs[p] + [idx_to_token[t]])
                    new_ended[i] = False
                    new_lengths[i] = cand_lengths[p]

            seqs = new_seqs
            scores = new_scores
            ended = new_ended
            lengths = new_lengths
            pasts_k = [pk[:, parent_idx] for pk in next_pks]
            pasts_v = [pv[:, parent_idx] for pv in next_pvs]

            if np.all(ended):
                break

        if length_penalty != 0.0:
            final_ranks = scores / (((5.0 + lengths.astype(np.float32)) / 6.0) ** length_penalty)
        else:
            final_ranks = scores
        best_idx = int(np.argmax(final_ranks))
        best_len = int(lengths[best_idx])
        gen_ids = seqs[best_idx][1 : 1 + best_len]
        return tokenizer.decode(gen_ids).strip(), overlay

    return predict
