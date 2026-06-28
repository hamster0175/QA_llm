"""Counterfactual direction features estimated from paired training records."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

_DEFAULT_SOURCE_PREFIXES = ["hidden", "uncertainty", "scoring", "layer"]
_DEFAULT_GROUP_PREFIXES = ["hidden", "uncertainty", "scoring", "layer"]
_EPS = 1e-12


def augment_with_counterfactual_direction(
    train_records: list[dict[str, Any]],
    target_records: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Append wrongness-direction projection features to train and target records.

    The direction is estimated in z-scored feature space from training records.
    When paired synthetic records are available, each pair contributes
    ``wrong - correct``. If pairs are unavailable, the function falls back to the
    class-centroid difference ``label_1 - label_0``.
    """
    if not train_records:
        raise ValueError("Training records must not be empty")
    cfg = dict(config or {})
    source_prefixes = [str(item) for item in cfg.get("source_prefixes", _DEFAULT_SOURCE_PREFIXES)]
    source_feature_names = [str(item) for item in cfg.get("source_feature_names", [])]
    group_prefixes = [str(item) for item in cfg.get("group_prefixes", _DEFAULT_GROUP_PREFIXES)]
    feature_names = [str(name) for name in train_records[0]["feature_names"]]
    source_indices = (
        _indices_for_feature_names(feature_names, source_feature_names)
        if source_feature_names
        else _indices_for_prefixes(feature_names, source_prefixes)
    )
    if not source_indices:
        source_description = source_feature_names or source_prefixes
        raise ValueError(f"No source features found for direction source: {source_description}")

    train_matrix = _feature_matrix(train_records)[:, source_indices]
    mean = train_matrix.mean(axis=0)
    std = train_matrix.std(axis=0)
    std[std < _EPS] = 1.0
    train_z = (train_matrix - mean) / std
    direction = _estimate_wrongness_direction(train_records, train_z)
    if np.linalg.norm(direction) < _EPS:
        raise ValueError("Counterfactual direction has zero norm; check labels or paired training records")
    direction = direction / np.linalg.norm(direction)

    direction_names, group_specs = _direction_feature_names(feature_names, source_indices, group_prefixes)
    augmented_train = _append_direction_features(train_records, train_z, direction, direction_names, group_specs)

    target_matrix = _feature_matrix(target_records)[:, source_indices]
    target_z = (target_matrix - mean) / std
    augmented_target = _append_direction_features(target_records, target_z, direction, direction_names, group_specs)
    return augmented_train, augmented_target


def _estimate_wrongness_direction(records: list[dict[str, Any]], features: np.ndarray) -> np.ndarray:
    """Estimate a normalized-space wrongness direction from pairs or class centroids."""
    pair_diffs = _paired_wrong_minus_correct(records, features)
    if pair_diffs:
        return np.mean(np.stack(pair_diffs, axis=0), axis=0)
    labels = np.asarray([int(record["label"]) for record in records], dtype=np.int64)
    if not np.any(labels == 0) or not np.any(labels == 1):
        raise ValueError("Need both label 0 and label 1 records to estimate direction")
    return features[labels == 1].mean(axis=0) - features[labels == 0].mean(axis=0)


def _paired_wrong_minus_correct(records: list[dict[str, Any]], features: np.ndarray) -> list[np.ndarray]:
    """Return per-pair wrong-minus-correct differences when pair IDs are present."""
    by_pair: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        pair_id = record.get("pair_id")
        if pair_id is not None:
            by_pair[str(pair_id)].append(index)
    diffs: list[np.ndarray] = []
    for indices in by_pair.values():
        correct = [idx for idx in indices if int(records[idx]["label"]) == 0]
        wrong = [idx for idx in indices if int(records[idx]["label"]) == 1]
        if correct and wrong:
            diffs.append(features[wrong].mean(axis=0) - features[correct].mean(axis=0))
    return diffs


def _direction_feature_names(
    feature_names: list[str],
    source_indices: list[int],
    group_prefixes: list[str],
) -> tuple[list[str], list[tuple[str, np.ndarray]]]:
    """Build stable global and per-group direction feature names."""
    source_index_set = set(source_indices)
    names = ["direction.global_projection", "direction.global_cosine"]
    groups: list[tuple[str, np.ndarray]] = []
    for prefix in group_prefixes:
        relative_indices = [pos for pos, source_idx in enumerate(source_indices) if source_idx in source_index_set and feature_names[source_idx].startswith(f"{prefix}.")]
        if not relative_indices:
            continue
        groups.append((prefix, np.asarray(relative_indices, dtype=np.int64)))
        names.extend([f"direction.{prefix}_projection", f"direction.{prefix}_cosine"])
    return names, groups


def _append_direction_features(
    records: list[dict[str, Any]],
    z_features: np.ndarray,
    direction: np.ndarray,
    direction_names: list[str],
    group_specs: list[tuple[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """Append projection/cosine features to records without mutating inputs."""
    augmented: list[dict[str, Any]] = []
    for record, vector in zip(records, z_features):
        values = [_projection(vector, direction), _cosine(vector, direction)]
        for _, indices in group_specs:
            group_vector = vector[indices]
            group_direction = direction[indices]
            values.extend([_projection(group_vector, group_direction), _cosine(group_vector, group_direction)])
        new_record = dict(record)
        new_record["feature_names"] = list(record["feature_names"]) + direction_names
        new_record["feature_vector"] = np.concatenate([np.asarray(record["feature_vector"], dtype=np.float64), np.asarray(values, dtype=np.float64)])
        diagnostics = dict(record.get("diagnostics", {}))
        diagnostics["counterfactual_direction"] = {
            "feature_names": direction_names,
            "source": "paired_wrong_minus_correct_or_class_centroid",
        }
        new_record["diagnostics"] = diagnostics
        augmented.append(new_record)
    return augmented


def _feature_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    """Stack feature vectors after validating a stable feature-name order."""
    if not records:
        return np.empty((0, 0), dtype=np.float64)
    feature_names = [str(name) for name in records[0]["feature_names"]]
    vectors = []
    for record in records:
        if [str(name) for name in record["feature_names"]] != feature_names:
            raise ValueError("All records must share feature_names before direction augmentation")
        vectors.append(np.asarray(record["feature_vector"], dtype=np.float64))
    return np.stack(vectors, axis=0)


def _indices_for_feature_names(feature_names: list[str], requested_names: list[str]) -> list[int]:
    """Return indices for exact source feature names in requested order."""
    positions = {name: index for index, name in enumerate(feature_names)}
    missing = [name for name in requested_names if name not in positions]
    if missing:
        raise ValueError(f"Requested direction source features are missing: {missing}")
    return [positions[name] for name in requested_names]


def _indices_for_prefixes(feature_names: list[str], prefixes: list[str]) -> list[int]:
    """Return indices whose feature names start with one of the requested prefixes."""
    normalized = tuple(f"{prefix}." for prefix in prefixes)
    return [index for index, name in enumerate(feature_names) if name.startswith(normalized)]


def _projection(vector: np.ndarray, direction: np.ndarray) -> float:
    """Return signed projection on a direction, treating zero directions as 0."""
    denom = np.linalg.norm(direction)
    if denom < _EPS:
        return 0.0
    return float(np.dot(vector, direction / denom))


def _cosine(vector: np.ndarray, direction: np.ndarray) -> float:
    """Return cosine similarity between a vector and a direction."""
    denom = np.linalg.norm(vector) * np.linalg.norm(direction)
    if denom < _EPS:
        return 0.0
    return float(np.dot(vector, direction) / denom)
