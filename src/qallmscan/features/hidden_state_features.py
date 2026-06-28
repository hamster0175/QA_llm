"""Hidden-state summary features for QA answer factuality probes."""

from __future__ import annotations

from typing import Any

import numpy as np

_HIDDEN_VECTOR_KEYS = [
    "answer_last_norm",
    "answer_mean_norm",
    "question_mean_norm",
    "answer_question_cosine",
    "answer_token_std",
    "answer_mean_drift",
]


def compute_hidden_state_features(
    hidden_states: Any,
    answer_token_mask: Any,
    question_token_positions: list[int],
    selected_layers: list[int],
) -> dict[str, Any]:
    """Summarize selected-layer hidden states over question and answer tokens.

    HuggingFace causal LMs return ``hidden_states[0]`` for embeddings and
    ``hidden_states[layer + 1]`` after decoder layer ``layer``. This function
    follows that convention and stores one scalar vector per selected layer.
    """
    states = list(hidden_states or [])
    if not states:
        raise ValueError("Model outputs do not contain hidden states")
    selected = [int(layer) for layer in selected_layers]
    answer_mask = _ensure_2d_bool(answer_token_mask, name="answer_token_mask")
    question_mask = np.zeros_like(answer_mask, dtype=bool)
    for position in question_token_positions:
        if 0 <= int(position) < question_mask.shape[1]:
            question_mask[:, int(position)] = True
    if not answer_mask.any():
        raise ValueError("answer_token_mask must select at least one answer token")
    if not question_mask.any():
        raise ValueError("question_token_positions must select at least one question token")

    result: dict[str, Any] = {"selected_layers": selected}
    values = {key: [] for key in _HIDDEN_VECTOR_KEYS}
    previous_answer_mean: np.ndarray | None = None
    for layer_idx in selected:
        state = _layer_hidden_state(states, layer_idx)
        answer_tokens = state[answer_mask]
        question_tokens = state[question_mask]
        if answer_tokens.size == 0 or question_tokens.size == 0:
            raise ValueError("Question and answer masks must select non-empty hidden states")

        answer_last = state[0, np.where(answer_mask[0])[0][-1], :]
        answer_mean = answer_tokens.mean(axis=0)
        question_mean = question_tokens.mean(axis=0)
        values["answer_last_norm"].append(_norm(answer_last))
        values["answer_mean_norm"].append(_norm(answer_mean))
        values["question_mean_norm"].append(_norm(question_mean))
        values["answer_question_cosine"].append(_cosine(answer_mean, question_mean))
        values["answer_token_std"].append(float(answer_tokens.std(axis=0).mean()) if answer_tokens.shape[0] > 1 else 0.0)
        values["answer_mean_drift"].append(0.0 if previous_answer_mean is None else 1.0 - _cosine(answer_mean, previous_answer_mean))
        previous_answer_mean = answer_mean

    for key, vector in values.items():
        result[key] = np.asarray(vector, dtype=np.float64)
    return result


def hidden_vector_keys() -> list[str]:
    """Return hidden-state vector families in stable assembly order."""
    return list(_HIDDEN_VECTOR_KEYS)


def _layer_hidden_state(states: list[Any], layer_idx: int) -> np.ndarray:
    """Resolve a decoder layer hidden state from a HuggingFace hidden-state tuple."""
    state_index = layer_idx + 1 if len(states) > layer_idx + 1 else layer_idx
    if state_index < 0 or state_index >= len(states):
        raise ValueError(f"Selected layer {layer_idx} is not available in model hidden states")
    state = _to_numpy(states[state_index], dtype=np.float64)
    if state.ndim != 3:
        raise ValueError("hidden states must have shape [batch, seq_len, hidden_dim]")
    return state


def _ensure_2d_bool(value: Any, name: str) -> np.ndarray:
    """Convert a mask-like value to a 2D boolean numpy array."""
    array = _to_numpy(value, dtype=bool)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape [batch, seq_len]")
    return array


def _norm(value: np.ndarray) -> float:
    """Return the L2 norm of a vector."""
    return float(np.linalg.norm(value))


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    """Return cosine similarity, falling back to 0 for zero vectors."""
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    if denom == 0.0:
        return 0.0
    return float(np.dot(left, right) / denom)


def _to_numpy(value: Any, dtype: Any) -> np.ndarray:
    """Convert numpy arrays or torch tensors into numpy arrays."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        tensor = value.detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            tensor = tensor.float()
        return np.asarray(tensor.numpy(), dtype=dtype)
    return np.asarray(value, dtype=dtype)
