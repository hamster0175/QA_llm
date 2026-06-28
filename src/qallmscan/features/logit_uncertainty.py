"""Logit-level uncertainty features for teacher-forced QA answers."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_logit_uncertainty_features(
    logits: Any,
    input_ids: Any,
    answer_token_mask: Any,
) -> dict[str, float]:
    """Summarize answer-token uncertainty from teacher-forced logits."""
    logits_array = _ensure_3d(logits, dtype=np.float64, name="logits")
    input_ids_array = _ensure_2d(input_ids, dtype=np.int64, name="input_ids")
    mask_array = _ensure_2d(answer_token_mask, dtype=bool, name="answer_token_mask")
    if logits_array.shape[:2] != input_ids_array.shape or input_ids_array.shape != mask_array.shape:
        raise ValueError("logits, input_ids, and answer_token_mask must align on batch and sequence dimensions")

    shifted_logits = logits_array[:, :-1, :]
    shifted_targets = input_ids_array[:, 1:]
    predictive_mask = mask_array.copy()
    predictive_mask[:, 0] = False
    predictive_mask = predictive_mask[:, 1:]
    if not predictive_mask.any():
        raise ValueError("answer_token_mask does not select any predictive answer tokens")

    logprobs = _log_softmax(shifted_logits)
    probs = np.exp(logprobs)
    gold_logprobs = np.take_along_axis(logprobs, shifted_targets[..., None], axis=-1).squeeze(-1)
    gold_probs = np.exp(gold_logprobs)
    nll = -gold_logprobs
    entropy = -(probs * logprobs).sum(axis=-1)
    top2_probs = _topk(probs, k=2)
    top1_probs = top2_probs[..., -1]
    top2_margin = top2_probs[..., -1] - top2_probs[..., -2]

    selected_nll = nll[predictive_mask]
    selected_entropy = entropy[predictive_mask]
    selected_gold_probs = gold_probs[predictive_mask]
    selected_top1_probs = top1_probs[predictive_mask]
    selected_top2_margin = top2_margin[predictive_mask]

    return {
        "answer_token_count": float(selected_nll.size),
        "nll_std": _safe_std(selected_nll),
        "nll_max": float(selected_nll.max()),
        "entropy_std": _safe_std(selected_entropy),
        "entropy_max": float(selected_entropy.max()),
        "gold_prob_mean": float(selected_gold_probs.mean()),
        "gold_prob_min": float(selected_gold_probs.min()),
        "top1_prob_mean": float(selected_top1_probs.mean()),
        "top1_prob_min": float(selected_top1_probs.min()),
        "top1_top2_margin_mean": float(selected_top2_margin.mean()),
        "top1_top2_margin_min": float(selected_top2_margin.min()),
    }


def _safe_std(values: np.ndarray) -> float:
    """Return a stable population standard deviation for selected token values."""
    if values.size <= 1:
        return 0.0
    return float(values.std())


def _topk(values: np.ndarray, k: int) -> np.ndarray:
    """Return unsorted top-k values along the final axis."""
    if values.shape[-1] < k:
        raise ValueError(f"Need at least {k} vocabulary entries to compute top-k probabilities")
    return np.partition(values, -k, axis=-1)[..., -k:]


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax over the vocabulary dimension."""
    max_logits = logits.max(axis=-1, keepdims=True)
    shifted = logits - max_logits
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _ensure_3d(value: Any, dtype: Any, name: str) -> np.ndarray:
    """Convert a tensor-like value to a 3D numpy array."""
    array = _to_numpy(value, dtype=dtype)
    if array.ndim != 3:
        raise ValueError(f"{name} must have shape [batch, seq_len, vocab_size]")
    return array


def _ensure_2d(value: Any, dtype: Any, name: str) -> np.ndarray:
    """Convert a tensor-like value to a 2D numpy array."""
    array = _to_numpy(value, dtype=dtype)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape [batch, seq_len]")
    return array


def _to_numpy(value: Any, dtype: Any) -> np.ndarray:
    """Convert numpy arrays or torch tensors into numpy arrays."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        tensor = value.detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            tensor = tensor.float()
        return np.asarray(tensor.numpy(), dtype=dtype)
    return np.asarray(value, dtype=dtype)
