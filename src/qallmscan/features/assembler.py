"""Feature vector assembly for QA-LLMScan scans."""

from __future__ import annotations

from typing import Any

import numpy as np

_SCORING_FEATURE_KEYS = [
    "answer_nll",
    "answer_entropy",
    "answer_margin",
    "answer_logprob_mean",
]
_UNCERTAINTY_FEATURE_KEYS = [
    "answer_token_count",
    "nll_std",
    "nll_max",
    "entropy_std",
    "entropy_max",
    "gold_prob_mean",
    "gold_prob_min",
    "top1_prob_mean",
    "top1_prob_min",
    "top1_top2_margin_mean",
    "top1_top2_margin_min",
]
_HIDDEN_VECTOR_KEYS = [
    "answer_last_norm",
    "answer_mean_norm",
    "question_mean_norm",
    "answer_question_cosine",
    "answer_token_std",
    "answer_mean_drift",
]
_LAYER_AGGREGATE_KEYS = [
    "ce_nll_mean",
    "ce_nll_max",
    "ce_margin_mean",
    "ce_margin_max",
]
_TOKEN_STAT_KEYS = [
    "mean",
    "std",
    "max",
    "entropy",
    "topk_mean",
    "sparsity",
    "key_support_ratio",
]
_EDGE_STAT_KEYS = [
    "mean",
    "max",
    "entropy",
    "sparsity",
    "key_q_to_f_ratio",
    "irrelevant_q_to_f_ratio",
]


def assemble_features(
    layer_scan_result: dict[str, Any] | None,
    token_scan_result: dict[str, Any] | None,
    edge_result: dict[str, Any] | None,
    scoring_result: dict[str, Any] | None,
    feature_options: dict[str, bool] | None = None,
    hidden_result: dict[str, Any] | None = None,
    uncertainty_result: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Assemble a stable 1D feature vector and aligned feature names."""
    feature_values: list[float] = []
    feature_names: list[str] = []
    options = resolve_feature_options(feature_options)

    if options["include_scoring"]:
        if scoring_result is None:
            raise ValueError("Scoring features are enabled but scoring_result is missing")
        scoring_keys = _SCORING_FEATURE_KEYS if options["include_margin"] else _without_margin(_SCORING_FEATURE_KEYS)
        _append_prefixed_scalars(
            target_values=feature_values,
            target_names=feature_names,
            payload=scoring_result,
            prefix="scoring",
            keys=scoring_keys,
        )
    if options["include_uncertainty"]:
        if uncertainty_result is None:
            raise ValueError("Uncertainty features are enabled but uncertainty_result is missing")
        _append_prefixed_scalars(
            target_values=feature_values,
            target_names=feature_names,
            payload=uncertainty_result,
            prefix="uncertainty",
            keys=_UNCERTAINTY_FEATURE_KEYS,
        )
    if options["include_hidden"]:
        if hidden_result is None:
            raise ValueError("Hidden-state features are enabled but hidden_result is missing")
        _append_hidden_vectors(
            target_values=feature_values,
            target_names=feature_names,
            hidden_result=hidden_result,
        )
    if options["include_layer"]:
        if layer_scan_result is None:
            raise ValueError("Layer features are enabled but layer_scan_result is missing")
        layer_keys = _LAYER_AGGREGATE_KEYS if options["include_margin"] else _without_margin(_LAYER_AGGREGATE_KEYS)
        _append_prefixed_scalars(
            target_values=feature_values,
            target_names=feature_names,
            payload=layer_scan_result,
            prefix="layer",
            keys=layer_keys,
        )
        _append_layer_vectors(
            target_values=feature_values,
            target_names=feature_names,
            layer_scan_result=layer_scan_result,
            include_margin=options["include_margin"],
        )
    if options["include_token"]:
        if token_scan_result is None:
            raise ValueError("Token features are enabled but token_scan_result is missing")
        _append_prefixed_scalars(
            target_values=feature_values,
            target_names=feature_names,
            payload=token_scan_result,
            prefix="token",
            keys=_TOKEN_STAT_KEYS,
        )
    if options["include_edge"]:
        _append_edge_features(
            target_values=feature_values,
            target_names=feature_names,
            edge_result=edge_result,
        )

    feature_vector = np.asarray(feature_values, dtype=np.float64)
    if feature_vector.size == 0:
        raise ValueError("Feature vector is empty; enable at least one feature group")
    if not np.all(np.isfinite(feature_vector)):
        raise ValueError("Feature vector contains NaN or infinite values")
    return feature_vector, feature_names


def resolve_feature_options(options: dict[str, bool] | None = None) -> dict[str, bool]:
    """Resolve feature group inclusion flags with backward-compatible defaults."""
    defaults = {
        "include_scoring": True,
        "include_layer": True,
        "include_token": True,
        "include_edge": True,
        "include_margin": True,
        "include_hidden": False,
        "include_uncertainty": False,
    }
    if options is None:
        return defaults
    resolved = dict(defaults)
    for key in defaults:
        if key in options:
            resolved[key] = bool(options[key])
    return resolved


def _append_prefixed_scalars(
    target_values: list[float],
    target_names: list[str],
    payload: dict[str, Any],
    prefix: str,
    keys: list[str],
) -> None:
    """Append a fixed set of scalar features in a stable order."""
    for key in keys:
        if key not in payload:
            raise KeyError(f"Missing required feature key: {key}")
        value = float(payload[key])
        target_values.append(value)
        target_names.append(f"{prefix}.{key}")


def _append_layer_vectors(
    target_values: list[float],
    target_names: list[str],
    layer_scan_result: dict[str, Any],
    include_margin: bool = True,
) -> None:
    """Append per-layer vectors using the configured layer order."""
    selected_layers = [int(layer) for layer in layer_scan_result["selected_layers"]]
    ce_nll = np.asarray(layer_scan_result["ce_nll"], dtype=np.float64)
    ce_margin = np.asarray(layer_scan_result["ce_margin"], dtype=np.float64)
    if ce_nll.shape != ce_margin.shape or ce_nll.ndim != 1:
        raise ValueError("Layer scan vectors must be aligned 1D arrays")
    if ce_nll.shape[0] != len(selected_layers):
        raise ValueError("Layer scan vectors must match selected_layers length")

    for layer_idx, value in zip(selected_layers, ce_nll):
        target_values.append(float(value))
        target_names.append(f"layer.ce_nll.layer_{layer_idx}")
    if include_margin:
        for layer_idx, value in zip(selected_layers, ce_margin):
            target_values.append(float(value))
            target_names.append(f"layer.ce_margin.layer_{layer_idx}")



def _append_hidden_vectors(
    target_values: list[float],
    target_names: list[str],
    hidden_result: dict[str, Any],
) -> None:
    """Append per-layer hidden-state summary vectors."""
    selected_layers = [int(layer) for layer in hidden_result["selected_layers"]]
    for key in _HIDDEN_VECTOR_KEYS:
        values = np.asarray(hidden_result[key], dtype=np.float64)
        if values.ndim != 1 or values.shape[0] != len(selected_layers):
            raise ValueError(f"Hidden feature vector {key!r} must match selected_layers length")
        for layer_idx, value in zip(selected_layers, values):
            target_values.append(float(value))
            target_names.append(f"hidden.{key}.layer_{layer_idx}")

def _append_edge_features(
    target_values: list[float],
    target_names: list[str],
    edge_result: dict[str, Any] | None,
) -> None:
    """Append edge-sensitivity features, filling zeros when edge results are absent."""
    if edge_result is None:
        for key in _EDGE_STAT_KEYS:
            target_values.append(0.0)
            target_names.append(f"edge.{key}")
        return

    _append_prefixed_scalars(
        target_values=target_values,
        target_names=target_names,
        payload=edge_result,
        prefix="edge",
        keys=_EDGE_STAT_KEYS,
    )


def _without_margin(keys: list[str]) -> list[str]:
    """Return feature keys with margin-related entries removed."""
    return [key for key in keys if "margin" not in key]
