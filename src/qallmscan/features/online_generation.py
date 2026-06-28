"""Online generation-time feature assembly."""

from __future__ import annotations

from typing import Any

import numpy as np

_ONLINE_SCALAR_KEYS = [
    "step_index",
    "generated_token_count",
    "max_new_tokens",
    "prefix_fraction",
    "last_token_logprob",
    "last_token_nll",
    "last_token_entropy",
    "last_token_prob",
    "last_top1_prob",
    "last_top1_top2_margin",
    "mean_token_nll",
    "max_token_nll",
    "mean_token_entropy",
    "max_token_entropy",
    "min_token_prob",
    "mean_top1_top2_margin",
    "min_top1_top2_margin",
    "generated_eos",
]

_ONLINE_HIDDEN_KEYS = [
    "hidden_last_norm",
    "hidden_mean_norm",
    "hidden_token_std",
    "hidden_mean_drift",
    "hidden_prompt_cosine",
]


def compute_online_generation_features(
    *,
    step_index: int,
    max_new_tokens: int,
    token_logprobs: list[float],
    token_entropies: list[float],
    token_probs: list[float],
    top1_probs: list[float],
    top1_top2_margins: list[float],
    selected_layers: list[int],
    hidden_by_layer: dict[int, list[Any]],
    prompt_mean_by_layer: dict[int, Any],
    generated_eos: bool = False,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Build a stable online feature vector for one generated prefix."""
    if step_index <= 0:
        raise ValueError("step_index must be positive")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if not token_logprobs:
        raise ValueError("token_logprobs must contain at least one generated token")
    _validate_equal_lengths(
        token_logprobs,
        token_entropies,
        token_probs,
        top1_probs,
        top1_top2_margins,
    )
    selected = [int(layer) for layer in selected_layers]
    if not selected:
        raise ValueError("selected_layers must not be empty")

    logprobs = np.asarray(token_logprobs, dtype=np.float64)
    entropies = np.asarray(token_entropies, dtype=np.float64)
    probs = np.asarray(token_probs, dtype=np.float64)
    top1_margins = np.asarray(top1_top2_margins, dtype=np.float64)
    nll = -logprobs

    scalars = {
        "step_index": float(step_index),
        "generated_token_count": float(logprobs.size),
        "max_new_tokens": float(max_new_tokens),
        "prefix_fraction": float(min(1.0, step_index / max_new_tokens)),
        "last_token_logprob": float(logprobs[-1]),
        "last_token_nll": float(nll[-1]),
        "last_token_entropy": float(entropies[-1]),
        "last_token_prob": float(probs[-1]),
        "last_top1_prob": float(np.asarray(top1_probs, dtype=np.float64)[-1]),
        "last_top1_top2_margin": float(top1_margins[-1]),
        "mean_token_nll": float(nll.mean()),
        "max_token_nll": float(nll.max()),
        "mean_token_entropy": float(entropies.mean()),
        "max_token_entropy": float(entropies.max()),
        "min_token_prob": float(probs.min()),
        "mean_top1_top2_margin": float(top1_margins.mean()),
        "min_top1_top2_margin": float(top1_margins.min()),
        "generated_eos": 1.0 if generated_eos else 0.0,
    }

    values: list[float] = []
    names: list[str] = []
    for key in _ONLINE_SCALAR_KEYS:
        values.append(float(scalars[key]))
        names.append(f"online.{key}")

    hidden_diagnostics: dict[str, list[float]] = {key: [] for key in _ONLINE_HIDDEN_KEYS}
    for layer in selected:
        layer_vectors = _ensure_2d(hidden_by_layer.get(layer), name=f"hidden_by_layer[{layer}]")
        prompt_mean = _ensure_1d(prompt_mean_by_layer.get(layer), name=f"prompt_mean_by_layer[{layer}]")
        if layer_vectors.shape[1] != prompt_mean.shape[0]:
            raise ValueError("Generated-token and prompt hidden vectors must share hidden_dim")
        last_vector = layer_vectors[-1]
        mean_vector = layer_vectors.mean(axis=0)
        hidden_values = {
            "hidden_last_norm": _norm(last_vector),
            "hidden_mean_norm": _norm(mean_vector),
            "hidden_token_std": float(layer_vectors.std(axis=0).mean()) if layer_vectors.shape[0] > 1 else 0.0,
            "hidden_mean_drift": 0.0 if layer_vectors.shape[0] == 1 else 1.0 - _cosine(mean_vector, layer_vectors[:-1].mean(axis=0)),
            "hidden_prompt_cosine": _cosine(mean_vector, prompt_mean),
        }
        for key in _ONLINE_HIDDEN_KEYS:
            values.append(float(hidden_values[key]))
            names.append(f"online.{key}.layer_{layer}")
            hidden_diagnostics[key].append(float(hidden_values[key]))

    feature_vector = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(feature_vector)):
        raise ValueError("Online feature vector contains NaN or infinite values")
    diagnostics = {
        "scalars": scalars,
        "selected_layers": selected,
        "hidden": hidden_diagnostics,
    }
    return feature_vector, names, diagnostics


def online_scalar_keys() -> list[str]:
    """Return online scalar feature keys in stable order."""
    return list(_ONLINE_SCALAR_KEYS)


def online_hidden_keys() -> list[str]:
    """Return online hidden feature keys in stable order."""
    return list(_ONLINE_HIDDEN_KEYS)


def _validate_equal_lengths(*values: list[float]) -> None:
    lengths = {len(value) for value in values}
    if len(lengths) != 1:
        raise ValueError("Online token metric lists must have equal lengths")


def _ensure_2d(value: Any, name: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"{name} is missing")
    array = np.asarray([_to_numpy(row) for row in value], dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array-like")
    return array


def _ensure_1d(value: Any, name: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"{name} is missing")
    array = _to_numpy(value).astype(np.float64, copy=False)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D vector")
    return array


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        tensor = value.detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            tensor = tensor.float()
        array = np.asarray(tensor.numpy(), dtype=np.float64)
        return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.asarray(value, dtype=np.float64)
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def _norm(value: np.ndarray) -> float:
    norm = float(np.linalg.norm(value))
    return norm if np.isfinite(norm) else 0.0


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    if denom == 0.0 or not np.isfinite(denom):
        return 0.0
    cosine = float(np.dot(left, right) / denom)
    return cosine if np.isfinite(cosine) else 0.0
