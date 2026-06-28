"""Project online generation prefixes onto synthetic contrastive wrongness directions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)
_EPS = 1e-12

_HIDDEN_ALIGNED_FEATURES = [
    ("hidden.answer_last_norm", "online.hidden_last_norm", "last_norm"),
    ("hidden.answer_mean_norm", "online.hidden_mean_norm", "mean_norm"),
    ("hidden.answer_token_std", "online.hidden_token_std", "token_std"),
    ("hidden.answer_mean_drift", "online.hidden_mean_drift", "mean_drift"),
]

_SCALAR_ALIGNED_FEATURES = [
    ("scoring.answer_nll", "online.mean_token_nll", "scalar_nll_mean"),
    ("uncertainty.nll_max", "online.max_token_nll", "scalar_nll_max"),
    ("scoring.answer_entropy", "online.mean_token_entropy", "scalar_entropy_mean"),
    ("uncertainty.entropy_max", "online.max_token_entropy", "scalar_entropy_max"),
    ("scoring.answer_margin", "online.mean_top1_top2_margin", "scalar_margin_mean"),
    ("uncertainty.top1_top2_margin_min", "online.min_top1_top2_margin", "scalar_margin_min"),
    ("uncertainty.gold_prob_mean", "online.last_token_prob", "scalar_gold_prob"),
    ("uncertainty.top1_prob_mean", "online.last_top1_prob", "scalar_top1_prob"),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.synthetic_online_direction_features",
        description="Estimate a synthetic contrastive wrongness direction and append projections to online features.",
    )
    parser.add_argument("--synthetic-train", required=True, help="Synthetic contrastive feature file with paired correct/incorrect rows.")
    parser.add_argument("--online-train", required=True, help="Online train feature file to augment.")
    parser.add_argument("--online-test", required=True, help="Online test feature file to augment.")
    parser.add_argument("--online-train-out", required=True, help="Output augmented online train feature file.")
    parser.add_argument("--online-test-out", required=True, help="Output augmented online test feature file.")
    parser.add_argument("--layers", nargs="*", type=int, default=None, help="Aligned transformer layers. Defaults to all common layers.")
    parser.add_argument("--feature-space", choices=["hidden", "scalar", "hidden_scalar"], default="hidden")
    parser.add_argument("--flip-direction", action="store_true", help="Use correct-minus-wrong instead of wrong-minus-correct.")
    parser.add_argument("--include-per-layer", action="store_true", help="Append per-layer hidden-direction projections.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_synthetic_online_direction_projection(
        synthetic_train_path=Path(args.synthetic_train),
        online_train_path=Path(args.online_train),
        online_test_path=Path(args.online_test),
        online_train_out_path=Path(args.online_train_out),
        online_test_out_path=Path(args.online_test_out),
        layers=args.layers,
        feature_space=args.feature_space,
        flip_direction=args.flip_direction,
        include_per_layer=args.include_per_layer,
    )
    LOGGER.info("Synthetic-to-online direction projection: %s", summary)
    return 0


def run_synthetic_online_direction_projection(
    synthetic_train_path: Path,
    online_train_path: Path,
    online_test_path: Path,
    online_train_out_path: Path,
    online_test_out_path: Path,
    layers: list[int] | None = None,
    feature_space: str = "hidden",
    flip_direction: bool = False,
    include_per_layer: bool = False,
) -> dict[str, Any]:
    synthetic_records = load_feature_records(synthetic_train_path)
    online_train = load_feature_records(online_train_path)
    online_test = load_feature_records(online_test_path)
    source_names = [str(name) for name in synthetic_records[0]["feature_names"]]
    target_names = [str(name) for name in online_train[0]["feature_names"]]
    mapping = _build_aligned_mapping(source_names, target_names, layers=layers, feature_space=feature_space)
    source_indices = [item["source_index"] for item in mapping]
    target_indices = [item["target_index"] for item in mapping]

    source_matrix = _feature_matrix(synthetic_records)[:, source_indices]
    mean = source_matrix.mean(axis=0)
    std = source_matrix.std(axis=0)
    std[std < _EPS] = 1.0
    source_z = (source_matrix - mean) / std
    direction = _estimate_wrongness_direction(synthetic_records, source_z)
    if np.linalg.norm(direction) < _EPS:
        raise ValueError("Synthetic contrastive direction has zero norm")
    if flip_direction:
        direction = -direction
    direction = direction / np.linalg.norm(direction)

    direction_names, group_specs = _direction_feature_names(mapping, include_per_layer=include_per_layer)
    augmented_train = _append_projection_features(online_train, target_indices, mean, std, direction, direction_names, group_specs)
    augmented_test = _append_projection_features(online_test, target_indices, mean, std, direction, direction_names, group_specs)
    save_feature_records(augmented_train, online_train_out_path)
    save_feature_records(augmented_test, online_test_out_path)
    return {
        "synthetic_rows": len(synthetic_records),
        "online_train_rows": len(online_train),
        "online_test_rows": len(online_test),
        "aligned_features": len(mapping),
        "input_dim": len(target_names),
        "output_dim": len(augmented_train[0]["feature_names"]),
        "added_features": len(direction_names),
        "layers": sorted({int(item["layer"]) for item in mapping if item["layer"] is not None}),
        "feature_groups": sorted({str(item["group"]) for item in mapping}),
        "feature_space": feature_space,
        "flip_direction": bool(flip_direction),
        "include_per_layer": bool(include_per_layer),
        "online_train_out": str(online_train_out_path),
        "online_test_out": str(online_test_out_path),
    }


def _build_aligned_mapping(
    source_names: list[str],
    target_names: list[str],
    layers: list[int] | None,
    feature_space: str,
) -> list[dict[str, Any]]:
    source_pos = {name: index for index, name in enumerate(source_names)}
    target_pos = {name: index for index, name in enumerate(target_names)}
    requested_layers = None if layers is None else {int(layer) for layer in layers}
    mapping: list[dict[str, Any]] = []
    specs: list[tuple[str, str, str]]
    if feature_space == "hidden":
        specs = list(_HIDDEN_ALIGNED_FEATURES)
    elif feature_space == "scalar":
        specs = list(_SCALAR_ALIGNED_FEATURES)
    elif feature_space == "hidden_scalar":
        specs = list(_HIDDEN_ALIGNED_FEATURES) + list(_SCALAR_ALIGNED_FEATURES)
    else:
        raise ValueError(f"Unsupported feature_space: {feature_space}")

    for source_prefix, target_prefix, group in specs:
        if not source_prefix.startswith("hidden."):
            if source_prefix in source_pos and target_prefix in target_pos:
                mapping.append(
                    {
                        "source_name": source_prefix,
                        "target_name": target_prefix,
                        "source_index": source_pos[source_prefix],
                        "target_index": target_pos[target_prefix],
                        "group": group,
                        "layer": None,
                    }
                )
            continue
        layer = 0
        while True:
            source_name = f"{source_prefix}.layer_{layer}"
            target_name = f"{target_prefix}.layer_{layer}"
            has_source = source_name in source_pos
            has_target = target_name in target_pos
            if not has_source and not has_target and layer > 128:
                break
            if has_source and has_target and (requested_layers is None or layer in requested_layers):
                mapping.append(
                    {
                        "source_name": source_name,
                        "target_name": target_name,
                        "source_index": source_pos[source_name],
                        "target_index": target_pos[target_name],
                        "group": group,
                        "layer": layer,
                    }
                )
            layer += 1
    if not mapping:
        raise ValueError("No aligned synthetic/online hidden features were found")
    mapped_layers = {int(item["layer"]) for item in mapping if item["layer"] is not None}
    missing_layers = [] if requested_layers is None else sorted(requested_layers - mapped_layers)
    if missing_layers:
        raise ValueError(f"Requested layers are missing from aligned features: {missing_layers}")
    return mapping


def _direction_feature_names(mapping: list[dict[str, Any]], include_per_layer: bool) -> tuple[list[str], list[tuple[str, np.ndarray]]]:
    names = ["direction.synthetic_global_projection", "direction.synthetic_global_cosine"]
    groups: list[tuple[str, np.ndarray]] = []
    for group in sorted({str(item["group"]) for item in mapping}):
        indices = np.asarray([index for index, item in enumerate(mapping) if str(item["group"]) == group], dtype=np.int64)
        groups.append((group, indices))
        names.extend([f"direction.synthetic_{group}_projection", f"direction.synthetic_{group}_cosine"])
    if include_per_layer:
        for layer in sorted({int(item["layer"]) for item in mapping if item["layer"] is not None}):
            indices = np.asarray([index for index, item in enumerate(mapping) if item["layer"] == layer], dtype=np.int64)
            groups.append((f"layer_{layer}", indices))
            names.extend([f"direction.synthetic_layer_{layer}_projection", f"direction.synthetic_layer_{layer}_cosine"])
    return names, groups


def _append_projection_features(
    records: list[dict[str, Any]],
    target_indices: list[int],
    mean: np.ndarray,
    std: np.ndarray,
    direction: np.ndarray,
    direction_names: list[str],
    group_specs: list[tuple[str, np.ndarray]],
) -> list[dict[str, Any]]:
    matrix = _feature_matrix(records)[:, target_indices]
    z_matrix = (matrix - mean) / std
    augmented: list[dict[str, Any]] = []
    for record, vector in zip(records, z_matrix):
        values = [_projection(vector, direction), _cosine(vector, direction)]
        for _, indices in group_specs:
            values.extend([_projection(vector[indices], direction[indices]), _cosine(vector[indices], direction[indices])])
        new_record = dict(record)
        new_record["feature_names"] = list(record["feature_names"]) + direction_names
        new_record["feature_vector"] = np.concatenate([np.asarray(record["feature_vector"], dtype=np.float64), np.asarray(values, dtype=np.float64)])
        diagnostics = dict(record.get("diagnostics", {}))
        diagnostics["synthetic_online_direction"] = {
            "feature_names": direction_names,
            "source": "synthetic_contrastive_aligned_hidden_wrong_minus_correct",
            "num_aligned_features": len(target_indices),
        }
        new_record["diagnostics"] = diagnostics
        augmented.append(new_record)
    return augmented


def _estimate_wrongness_direction(records: list[dict[str, Any]], features: np.ndarray) -> np.ndarray:
    pair_diffs = _paired_wrong_minus_correct(records, features)
    if pair_diffs:
        return np.mean(np.stack(pair_diffs, axis=0), axis=0)
    labels = np.asarray([int(record["label"]) for record in records], dtype=np.int64)
    if not np.any(labels == 0) or not np.any(labels == 1):
        raise ValueError("Need both label 0 and label 1 records to estimate synthetic direction")
    return features[labels == 1].mean(axis=0) - features[labels == 0].mean(axis=0)


def _paired_wrong_minus_correct(records: list[dict[str, Any]], features: np.ndarray) -> list[np.ndarray]:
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


def _feature_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    feature_names = [str(name) for name in records[0]["feature_names"]]
    vectors = []
    for record in records:
        if [str(name) for name in record["feature_names"]] != feature_names:
            raise ValueError("All records must share feature_names before synthetic-online direction projection")
        vectors.append(np.asarray(record["feature_vector"], dtype=np.float64))
    return np.stack(vectors, axis=0)


def _projection(vector: np.ndarray, direction: np.ndarray) -> float:
    denom = np.linalg.norm(direction)
    if denom < _EPS:
        return 0.0
    return float(np.dot(vector, direction / denom))


def _cosine(vector: np.ndarray, direction: np.ndarray) -> float:
    denom = np.linalg.norm(vector) * np.linalg.norm(direction)
    if denom < _EPS:
        return 0.0
    return float(np.dot(vector, direction) / denom)
