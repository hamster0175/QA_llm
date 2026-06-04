"""Feature-file loading helpers shared by detector pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_feature_records(path: Path) -> list[dict[str, Any]]:
    """Load feature rows from `.npz` or `.parquet` files."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _load_npz(path)
    if suffix == ".parquet":
        return _load_parquet(path)
    raise ValueError("Unsupported feature file format. Use .npz or .parquet")


def save_feature_records(records: list[dict[str, Any]], path: Path) -> None:
    """Save feature rows to `.npz` or `.parquet` files."""
    suffix = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".npz":
        _save_npz(records, path)
        return
    if suffix == ".parquet":
        _save_parquet(records, path)
        return
    raise ValueError("Unsupported feature file format. Use .npz or .parquet")


def select_feature_groups(records: list[dict[str, Any]], selection: dict[str, Any]) -> list[dict[str, Any]]:
    """Return records containing only feature groups requested for detector training."""
    if not records:
        raise ValueError("Feature records must not be empty")
    feature_names = [str(name) for name in records[0]["feature_names"]]
    selected_indices = _select_feature_indices(feature_names, selection)
    if not selected_indices:
        available_groups = sorted({name.split(".", 1)[0] for name in feature_names if "." in name})
        requested_groups = [
            group
            for group, enabled in {
                "scoring": selection.get("use_scoring", True),
                "layer": selection.get("use_layer", True),
                "token": selection.get("use_token", True),
                "edge": selection.get("use_edge", True),
            }.items()
            if enabled
        ]
        raise ValueError(
            "Feature selection produced an empty feature vector. "
            f"Requested groups: {requested_groups}; available groups: {available_groups}. "
            "If you requested edge features, enable extraction.enable_edge_sensitivity "
            "and regenerate the full all/ feature cache."
        )

    selected_names = [feature_names[index] for index in selected_indices]
    selected_records: list[dict[str, Any]] = []
    for record in records:
        if [str(name) for name in record["feature_names"]] != feature_names:
            raise ValueError("All records must share the same feature_names order")
        vector = np.asarray(record["feature_vector"], dtype=np.float64)
        selected_record = dict(record)
        selected_record["feature_names"] = selected_names
        selected_record["feature_vector"] = vector[selected_indices]
        selected_record["diagnostics"] = dict(record.get("diagnostics", {}))
        selected_record["diagnostics"]["feature_selection"] = dict(selection)
        selected_records.append(selected_record)
    return selected_records


def _select_feature_indices(feature_names: list[str], selection: dict[str, Any]) -> list[int]:
    """Select feature indices by module prefix and optional fine-grained layer filters."""
    use_scoring = bool(selection.get("use_scoring", True))
    use_layer = bool(selection.get("use_layer", True))
    use_token = bool(selection.get("use_token", True))
    use_edge = bool(selection.get("use_edge", True))
    use_margin = bool(selection.get("use_margin", True))

    selected: list[int] = []
    for index, name in enumerate(feature_names):
        if not use_margin and "margin" in name:
            continue
        if name.startswith("scoring.") and use_scoring:
            selected.append(index)
        elif name.startswith("layer.") and use_layer:
            if _include_layer_feature(name=name, selection=selection, use_margin=use_margin):
                selected.append(index)
        elif name.startswith("token.") and use_token:
            selected.append(index)
        elif name.startswith("edge.") and use_edge:
            selected.append(index)
    return selected


def _include_layer_feature(name: str, selection: dict[str, Any], use_margin: bool) -> bool:
    """Return whether one layer feature passes fine-grained training filters."""
    metric = _layer_metric_name(name)
    if metric is None:
        return True
    if not use_margin and "margin" in metric:
        return False

    allowed_metrics = selection.get("layer_feature_types")
    if allowed_metrics is not None:
        normalized_metrics = {str(item) for item in _as_list(allowed_metrics)}
        if metric not in normalized_metrics:
            return False

    layer_idx = _layer_index(name)
    if layer_idx is None:
        return bool(selection.get("include_layer_aggregates", True))

    allowed_layers = selection.get("layer_indices")
    if allowed_layers is None:
        return True
    return layer_idx in {int(item) for item in _as_list(allowed_layers)}


def _layer_metric_name(name: str) -> str | None:
    """Extract the layer metric family from a feature name."""
    if name.startswith("layer.ce_nll"):
        return "ce_nll"
    if name.startswith("layer.ce_margin"):
        return "ce_margin"
    return None


def _layer_index(name: str) -> int | None:
    """Extract the concrete transformer layer index from a per-layer feature name."""
    marker = ".layer_"
    if marker not in name:
        return None
    try:
        return int(name.rsplit(marker, 1)[1])
    except ValueError as exc:
        raise ValueError(f"Invalid layer feature name: {name}") from exc


def _as_list(value: Any) -> list[Any]:
    """Normalize scalar or sequence config values into a list."""
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _load_npz(path: Path) -> list[dict[str, Any]]:
    """Load records from an NPZ feature cache."""
    with np.load(path, allow_pickle=True) as archive:
        ids = archive["ids"].tolist()
        labels = archive["labels"].tolist()
        datasets = archive["datasets"].tolist()
        features = archive["features"]
        feature_names = archive["feature_names"].tolist()
        diagnostics = archive["diagnostics"].tolist() if "diagnostics" in archive else ["{}"] * len(ids)
        pair_ids = archive["pair_ids"].tolist() if "pair_ids" in archive else [None] * len(ids)
        pair_labels = archive["pair_labels"].tolist() if "pair_labels" in archive else [None] * len(ids)

    return [
        {
            "id": str(sample_id),
            "label": int(label),
            "dataset": str(dataset),
            "feature_vector": np.asarray(feature_vector, dtype=np.float64),
            "feature_names": [str(name) for name in feature_names],
            "diagnostics": json.loads(diagnostic_json) if isinstance(diagnostic_json, str) else diagnostic_json,
            "pair_id": None if pair_id is None else str(pair_id),
            "pair_label": None if pair_label is None else int(pair_label),
        }
        for sample_id, label, dataset, feature_vector, diagnostic_json, pair_id, pair_label in zip(
            ids, labels, datasets, features, diagnostics, pair_ids, pair_labels
        )
    ]


def _save_npz(records: list[dict[str, Any]], path: Path) -> None:
    """Save records to an NPZ feature cache."""
    if not records:
        raise ValueError("Feature records must not be empty")
    feature_names = [str(name) for name in records[0]["feature_names"]]
    features = np.stack([np.asarray(record["feature_vector"], dtype=np.float64) for record in records], axis=0)
    if not np.all(np.isfinite(features)):
        raise ValueError("Feature matrix contains NaN or infinite values")
    np.savez(
        path,
        ids=np.asarray([record["id"] for record in records], dtype=object),
        labels=np.asarray([record["label"] for record in records], dtype=np.int64),
        datasets=np.asarray([record["dataset"] for record in records], dtype=object),
        pair_ids=np.asarray([record.get("pair_id") for record in records], dtype=object),
        pair_labels=np.asarray([record.get("pair_label") for record in records], dtype=object),
        features=features,
        feature_names=np.asarray(feature_names, dtype=object),
        diagnostics=np.asarray([json.dumps(record.get("diagnostics", {}), ensure_ascii=False) for record in records], dtype=object),
    )


def _load_parquet(path: Path) -> list[dict[str, Any]]:
    """Load records from a parquet feature cache."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Loading parquet requires pandas and pyarrow.") from exc

    frame = pd.read_parquet(path)
    metadata_columns = {"id", "label", "dataset", "diagnostics_json", "pair_id", "pair_label"}
    feature_names = [column for column in frame.columns if column not in metadata_columns]
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        diagnostics_json = row["diagnostics_json"] if "diagnostics_json" in frame.columns else "{}"
        pair_id = row["pair_id"] if "pair_id" in frame.columns else None
        pair_label = row["pair_label"] if "pair_label" in frame.columns else None
        records.append(
            {
                "id": str(row["id"]),
                "label": int(row["label"]),
                "dataset": str(row["dataset"]),
                "feature_vector": np.asarray([float(row[name]) for name in feature_names], dtype=np.float64),
                "feature_names": feature_names,
                "diagnostics": json.loads(diagnostics_json) if isinstance(diagnostics_json, str) else {},
                "pair_id": None if pair_id is None else str(pair_id),
                "pair_label": None if pair_label is None else int(pair_label),
            }
        )
    return records


def _save_parquet(records: list[dict[str, Any]], path: Path) -> None:
    """Save records to parquet using pandas and pyarrow when available."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Saving parquet requires pandas and pyarrow.") from exc

    if not records:
        raise ValueError("Feature records must not be empty")
    feature_names = [str(name) for name in records[0]["feature_names"]]
    rows: list[dict[str, Any]] = []
    for record in records:
        row = {
            "id": record["id"],
            "label": int(record["label"]),
            "dataset": record["dataset"],
            "pair_id": record.get("pair_id"),
            "pair_label": record.get("pair_label"),
            "diagnostics_json": json.dumps(record.get("diagnostics", {}), ensure_ascii=False),
        }
        for name, value in zip(feature_names, record["feature_vector"]):
            row[name] = float(value)
        rows.append(row)
    pd.DataFrame(rows).to_parquet(path, index=False)
