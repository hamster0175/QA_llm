"""Incremental layer-feature refresh for existing feature caches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.config import load_config
from qallmscan.data.io import load_jsonl
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.scans.layer_scan import compute_layer_causal_effects
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import get_logger

LOGGER = get_logger(__name__)


def refresh_layer_features(
    config_path: Path,
    data_path: Path,
    feature_path: Path,
    requested_device: str = "auto",
    dtype: str = "auto",
) -> None:
    """Recompute only layer-scan features and merge them into an existing cache."""
    if not feature_path.exists():
        raise FileNotFoundError(f"Cannot refresh layer features because feature cache is missing: {feature_path}")

    config = load_config(config_path)
    samples = load_jsonl(data_path)
    records = load_feature_records(feature_path)
    records_by_id = {str(record["id"]): record for record in records}
    missing_ids = [sample.id for sample in samples if sample.id not in records_by_id]
    if missing_ids:
        raise ValueError(f"Feature cache is missing {len(missing_ids)} samples; first missing id: {missing_ids[0]}")

    device = resolve_device(requested_device)
    LOGGER.info("Refreshing layer features in %s using model %s on %s", feature_path, config.model_name, device)
    tokenizer = load_tokenizer(
        config.model_name,
        local_files_only=bool(config.detector_config.get("local_files_only", False)),
    )
    model = load_causal_lm(
        model_name=config.model_name,
        device=device,
        dtype=dtype,
        attn_implementation=config.detector_config.get("attn_implementation"),
        local_files_only=bool(config.detector_config.get("local_files_only", False)),
    )

    updated_records_by_id = dict(records_by_id)
    for sample in samples:
        LOGGER.info("Refreshing layer features for sample %s", sample.id)
        layer_result = compute_layer_causal_effects(model=model, tokenizer=tokenizer, sample=sample, config=config)
        layer_values, layer_names = build_layer_feature_values(layer_result)
        record = dict(updated_records_by_id[sample.id])
        updated_vector, updated_names = replace_feature_group(
            feature_vector=np.asarray(record["feature_vector"], dtype=np.float64),
            feature_names=[str(name) for name in record["feature_names"]],
            group_prefix="layer.",
            new_values=layer_values,
            new_names=layer_names,
            insert_after_prefix="scoring.",
        )
        record["feature_vector"] = updated_vector
        record["feature_names"] = updated_names
        diagnostics = dict(record.get("diagnostics", {}))
        diagnostics["layer"] = _serialize_result(layer_result)
        diagnostics["layer_refresh"] = {"selected_layers": list(config.selected_layers)}
        record["diagnostics"] = diagnostics
        updated_records_by_id[sample.id] = record

    updated_records = [updated_records_by_id[str(record["id"])] for record in records]
    save_feature_records(updated_records, feature_path)
    LOGGER.info("Saved refreshed layer features to %s", feature_path)


def build_layer_feature_values(layer_scan_result: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Build the stable layer-only feature block used by the feature assembler."""
    selected_layers = [int(layer) for layer in layer_scan_result["selected_layers"]]
    values: list[float] = [
        float(layer_scan_result["ce_nll_mean"]),
        float(layer_scan_result["ce_nll_max"]),
        float(layer_scan_result["ce_margin_mean"]),
        float(layer_scan_result["ce_margin_max"]),
    ]
    names = [
        "layer.ce_nll_mean",
        "layer.ce_nll_max",
        "layer.ce_margin_mean",
        "layer.ce_margin_max",
    ]

    ce_nll = np.asarray(layer_scan_result["ce_nll"], dtype=np.float64)
    ce_margin = np.asarray(layer_scan_result["ce_margin"], dtype=np.float64)
    if ce_nll.shape != ce_margin.shape or ce_nll.ndim != 1:
        raise ValueError("Layer scan vectors must be aligned 1D arrays")
    if ce_nll.shape[0] != len(selected_layers):
        raise ValueError("Layer scan vectors must match selected_layers length")

    for layer_idx, value in zip(selected_layers, ce_nll):
        values.append(float(value))
        names.append(f"layer.ce_nll.layer_{layer_idx}")
    for layer_idx, value in zip(selected_layers, ce_margin):
        values.append(float(value))
        names.append(f"layer.ce_margin.layer_{layer_idx}")
    return np.asarray(values, dtype=np.float64), names


def replace_feature_group(
    feature_vector: np.ndarray,
    feature_names: list[str],
    group_prefix: str,
    new_values: np.ndarray,
    new_names: list[str],
    insert_after_prefix: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Replace one prefixed feature group while preserving other feature order."""
    if feature_vector.shape[0] != len(feature_names):
        raise ValueError("feature_vector and feature_names must have the same length")
    if new_values.shape[0] != len(new_names):
        raise ValueError("new_values and new_names must have the same length")
    if any(not name.startswith(group_prefix) for name in new_names):
        raise ValueError(f"All replacement names must start with {group_prefix!r}")

    old_indices = [index for index, name in enumerate(feature_names) if name.startswith(group_prefix)]
    if old_indices:
        insert_at = min(old_indices)
    elif insert_after_prefix is not None:
        insert_at = 0
        for index, name in enumerate(feature_names):
            if name.startswith(insert_after_prefix):
                insert_at = index + 1
    else:
        insert_at = len(feature_names)

    kept_values = [float(value) for index, value in enumerate(feature_vector) if index not in set(old_indices)]
    kept_names = [name for index, name in enumerate(feature_names) if index not in set(old_indices)]
    updated_values = kept_values[:insert_at] + [float(value) for value in new_values] + kept_values[insert_at:]
    updated_names = kept_names[:insert_at] + list(new_names) + kept_names[insert_at:]
    vector = np.asarray(updated_values, dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise ValueError("Refreshed feature vector contains NaN or infinite values")
    return vector, updated_names


def _serialize_result(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy-heavy layer outputs into JSON-serializable values."""
    serialized: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, np.ndarray):
            serialized[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            serialized[key] = value.item()
        else:
            serialized[key] = value
    return serialized
