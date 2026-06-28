"""JSON-configured end-to-end experiment runner."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qallmscan.config import load_config
from qallmscan.data.converters import convert_dataset
from qallmscan.pipeline.evaluate_detector import run_evaluation
from qallmscan.pipeline.extract_features import run_feature_extraction
from qallmscan.features.truth_direction import augment_with_counterfactual_direction
from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records, select_feature_groups
from qallmscan.pipeline.train_detector import run_training
from qallmscan.pipeline.update_layer_features import refresh_layer_features
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Resolved settings for an end-to-end experiment."""

    experiment_name: str
    method_name: str
    model_name: str
    feature_config_path: Path | None
    detector_config_path: Path
    detector_config_paths: dict[str, Path]
    collection_config_path: Path | None
    training_config_path: Path | None
    max_length: int
    selected_layers: list[int]
    extraction_detector_config: dict[str, Any]
    feature_selection: dict[str, Any]
    dataset_name: str
    dataset_subtype: str
    raw_path: Path
    processed_dir: Path
    train_path: Path | None
    test_path: Path | None
    test_size: float
    split_seed: int
    overwrite_splits: bool
    run_preprocess: bool
    run_extract_features: bool
    run_update_layer_features: bool
    run_train: bool
    run_test: bool
    feature_root: Path
    checkpoint_root: Path
    result_root: Path
    device: str
    dtype: str
    resume_features: bool
    overwrite_features: bool


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for JSON-configured experiments."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.run_experiment",
        description="Run QA-LLMScan preprocessing, feature extraction, training, and testing from JSON.",
    )
    parser.add_argument("--config", required=True, help="Path to an experiment JSON config.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run an end-to-end experiment from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    run_experiment(Path(args.config))
    return 0


def run_experiment(config_path: Path) -> dict[str, Any]:
    """Run the stages requested by an experiment JSON config."""
    config = load_experiment_config(config_path)
    _validate_model_consistency(config)
    model_slug = _model_slug(config.model_name)
    dataset_slug = _slugify(config.dataset_name)
    method_slug = _slugify(config.method_name)

    train_jsonl = config.train_path or config.processed_dir / "train.jsonl"
    test_jsonl = config.test_path or config.processed_dir / "test.jsonl"
    if config.run_preprocess:
        train_jsonl, test_jsonl = convert_dataset(
            dataset_name=config.dataset_name,
            subtype=config.dataset_subtype,
            raw_path=config.raw_path,
            processed_dir=config.processed_dir,
            test_size=config.test_size,
            seed=config.split_seed,
            overwrite=config.overwrite_splits,
        )
        LOGGER.info("Prepared dataset splits: train=%s test=%s", train_jsonl, test_jsonl)
    elif not train_jsonl.exists() or not test_jsonl.exists():
        raise FileNotFoundError("Processed train/test JSONL files are missing and preprocess is disabled")

    all_train_features = config.feature_root / model_slug / dataset_slug / "all" / "train.npz"
    all_test_features = config.feature_root / model_slug / dataset_slug / "all" / "test.npz"
    train_features = config.feature_root / model_slug / dataset_slug / method_slug / "train.npz"
    test_features = config.feature_root / model_slug / dataset_slug / method_slug / "test.npz"
    feature_config_path = _ensure_feature_config(config)

    if config.run_extract_features:
        _extract_if_needed(config, feature_config_path, train_jsonl, all_train_features)
        _release_accelerator_cache()
        _extract_if_needed(config, feature_config_path, test_jsonl, all_test_features)
        _release_accelerator_cache()
    elif config.run_update_layer_features:
        refresh_layer_features(
            config_path=feature_config_path,
            data_path=train_jsonl,
            feature_path=all_train_features,
            requested_device=config.device,
            dtype=config.dtype,
        )
        _release_accelerator_cache()
        refresh_layer_features(
            config_path=feature_config_path,
            data_path=test_jsonl,
            feature_path=all_test_features,
            requested_device=config.device,
            dtype=config.dtype,
        )
        _release_accelerator_cache()

    if config.run_train or config.run_test:
        _prepare_selected_feature_files(
            train_source_path=all_train_features,
            test_source_path=all_test_features,
            train_target_path=train_features,
            test_target_path=test_features,
            selection=config.feature_selection,
            overwrite=config.overwrite_features or config.run_update_layer_features,
        )

    checkpoint_paths = {
        detector_slug: config.checkpoint_root / model_slug / dataset_slug / method_slug / f"{detector_slug}.pt"
        for detector_slug in config.detector_config_paths
    }
    metrics_paths = {
        detector_slug: config.result_root / model_slug / dataset_slug / method_slug / f"{detector_slug}_metrics.json"
        for detector_slug in config.detector_config_paths
    }

    training_metrics: dict[str, Any] = {}
    if config.run_train:
        for detector_slug, detector_config_path in config.detector_config_paths.items():
            metrics = run_training(
                config_path=detector_config_path,
                train_features_path=train_features,
                dev_features_path=test_features,
                out_path=checkpoint_paths[detector_slug],
                requested_device=config.device,
            )
            training_metrics[detector_slug] = metrics
            LOGGER.info("Training complete for %s. Dev metrics: %s", detector_slug, metrics)

    evaluation_metrics: dict[str, Any] = {}
    if config.run_test:
        for detector_slug in config.detector_config_paths:
            evaluation_metrics[detector_slug] = run_evaluation(
                checkpoint_path=checkpoint_paths[detector_slug],
                features_path=test_features,
                out_path=metrics_paths[detector_slug],
                requested_device=config.device,
            )
            LOGGER.info("Testing complete for %s. Metrics saved to %s", detector_slug, metrics_paths[detector_slug])

    return {
        "train_jsonl": str(train_jsonl),
        "test_jsonl": str(test_jsonl),
        "train_features": str(train_features),
        "test_features": str(test_features),
        "all_train_features": str(all_train_features),
        "all_test_features": str(all_test_features),
        "checkpoint": str(next(iter(checkpoint_paths.values()))),
        "metrics": str(next(iter(metrics_paths.values()))),
        "checkpoints": {key: str(value) for key, value in checkpoint_paths.items()},
        "metrics_paths": {key: str(value) for key, value in metrics_paths.items()},
        "training": training_metrics,
        "evaluation": evaluation_metrics,
        "method": config.method_name,
    }


def load_experiment_config(config_path: Path) -> ExperimentConfig:
    """Load and validate an experiment JSON config."""
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model = _resolve_model_payload(payload, base_dir=config_path.parent)
    collection = _resolve_collection_payload(payload, base_dir=config_path.parent)
    training = _resolve_training_payload(payload, base_dir=config_path.parent)
    detector = dict(payload.get("detector", {}))
    dataset = _dict(payload, "dataset")
    stages = dict(payload.get("stages", {}))
    outputs = dict(payload.get("outputs", {}))
    runtime = dict(payload.get("runtime", {}))
    method_name = str(payload.get("method", payload.get("experiment_name", "full")))

    return ExperimentConfig(
        experiment_name=str(payload.get("experiment_name", "experiment")),
        method_name=method_name,
        model_name=str(model["name"]),
        feature_config_path=Path(model["feature_config"]) if "feature_config" in model else None,
        detector_config_path=_resolve_detector_config_paths(detector, model)[0][1],
        detector_config_paths=dict(_resolve_detector_config_paths(detector, model)),
        collection_config_path=_resolve_optional_config_path(payload.get("collection_config"), base_dir=config_path.parent),
        training_config_path=_resolve_optional_config_path(payload.get("training_config"), base_dir=config_path.parent),
        max_length=int(model.get("max_length", 256)),
        selected_layers=[int(layer) for layer in model.get("selected_layers", [4, 8, 12])],
        extraction_detector_config=_build_extraction_detector_config(model, collection),
        feature_selection=_resolve_training_feature_selection(payload, training, legacy_collection_payload=collection),
        dataset_name=str(dataset["name"]),
        dataset_subtype=str(dataset.get("subtype", "default")),
        raw_path=Path(dataset["raw_path"]),
        processed_dir=Path(dataset.get("processed_dir", Path("data") / str(dataset["name"]).lower())),
        train_path=Path(dataset["train_path"]) if "train_path" in dataset else None,
        test_path=Path(dataset["test_path"]) if "test_path" in dataset else None,
        test_size=float(dataset.get("test_size", 0.2)),
        split_seed=int(dataset.get("split_seed", 42)),
        overwrite_splits=bool(dataset.get("overwrite_splits", False)),
        run_preprocess=bool(stages.get("preprocess", True)),
        run_extract_features=bool(stages.get("extract_features", True)),
        run_update_layer_features=bool(stages.get("update_layer_features", False)),
        run_train=bool(stages.get("train", True)),
        run_test=bool(stages.get("test", True)),
        feature_root=Path(outputs.get("feature_root", "outputs/features")),
        checkpoint_root=Path(outputs.get("checkpoint_root", "outputs/checkpoints")),
        result_root=Path(outputs.get("result_root", "outputs/results")),
        device=str(runtime.get("device", "auto")),
        dtype=str(runtime.get("dtype", "auto")),
        resume_features=bool(runtime.get("resume_features", True)),
        overwrite_features=bool(runtime.get("overwrite_features", False)),
    )


def _release_accelerator_cache() -> None:
    """Release cached accelerator memory between sequential large-model stages."""
    import gc

    gc.collect()
    try:
        import torch  # type: ignore
    except ImportError:
        return
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()



def _extract_if_needed(config: ExperimentConfig, feature_config_path: Path, data_path: Path, feature_path: Path) -> None:
    """Extract features unless an existing feature file should be reused."""
    if feature_path.exists() and not config.overwrite_features:
        LOGGER.info("Skipping feature extraction because %s already exists", feature_path)
        return
    run_feature_extraction(
        config_path=feature_config_path,
        data_path=data_path,
        out_path=feature_path,
        requested_device=config.device,
        dtype=config.dtype,
        resume=config.resume_features and not config.overwrite_features,
    )


def _validate_model_consistency(config: ExperimentConfig) -> None:
    """Ensure experiment model selection matches the feature extraction config."""
    if config.feature_config_path is None:
        return
    feature_config = load_config(config.feature_config_path)
    if feature_config.model_name != config.model_name:
        raise ValueError(
            "Experiment model.name must match feature config model_name: "
            f"{config.model_name!r} != {feature_config.model_name!r}"
        )


def _ensure_feature_config(config: ExperimentConfig) -> Path:
    """Return an extraction config path, generating one from JSON when needed."""
    if config.feature_config_path is not None:
        return config.feature_config_path
    generated_dir = Path("outputs/run_configs")
    generated_dir.mkdir(parents=True, exist_ok=True)
    config_path = generated_dir / f"{_slugify(config.experiment_name)}_feature.yaml"
    detector_config = dict(config.extraction_detector_config)
    detector_config["feature_set"] = "full"
    lines = [
        f"model_name: {config.model_name}",
        f"max_length: {config.max_length}",
        "selected_layers:",
    ]
    lines.extend(f"  - {layer}" for layer in config.selected_layers)
    lines.append(f"feature_output_path: outputs/features/{_slugify(config.experiment_name)}_features.jsonl")
    lines.append("detector_config:")
    lines.extend(_yaml_mapping_lines(detector_config, indent=2))
    lines.append(f"seed: {config.split_seed}")
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_path


def _yaml_mapping_lines(mapping: dict[str, Any], indent: int) -> list[str]:
    """Serialize a small mapping into the project's supported YAML subset."""
    prefix = " " * indent
    lines: list[str] = []
    for key, value in mapping.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.extend(_yaml_mapping_lines(value, indent=indent + 2))
        elif isinstance(value, list):
            lines.append(f"{prefix}{key}:")
            lines.extend(f"{prefix}  - {item}" for item in value)
        elif value is None:
            lines.append(f"{prefix}{key}: null")
        elif isinstance(value, bool):
            lines.append(f"{prefix}{key}: {'true' if value else 'false'}")
        else:
            lines.append(f"{prefix}{key}: {value}")
    return lines



def _prepare_selected_feature_files(
    train_source_path: Path,
    test_source_path: Path,
    train_target_path: Path,
    test_target_path: Path,
    selection: dict[str, Any],
    overwrite: bool,
) -> None:
    """Create detector-training feature files, including optional direction features."""
    if not bool(selection.get("use_direction", False)) or bool(selection.get("direction_already_augmented", False)):
        _prepare_selected_feature_file(
            source_path=train_source_path,
            target_path=train_target_path,
            selection=selection,
            overwrite=overwrite,
        )
        _prepare_selected_feature_file(
            source_path=test_source_path,
            target_path=test_target_path,
            selection=selection,
            overwrite=overwrite,
        )
        return

    if train_target_path.exists() and test_target_path.exists() and not overwrite:
        LOGGER.info("Skipping selected feature files because %s and %s already exist", train_target_path, test_target_path)
        return
    if not train_source_path.exists():
        raise FileNotFoundError(f"Full feature file is missing: {train_source_path}")
    if not test_source_path.exists():
        raise FileNotFoundError(f"Full feature file is missing: {test_source_path}")

    train_records = load_feature_records(train_source_path)
    test_records = load_feature_records(test_source_path)
    direction_config = _direction_config_from_selection(selection)
    train_records, test_records = augment_with_counterfactual_direction(
        train_records=train_records,
        target_records=test_records,
        config=direction_config,
    )
    selected_train = select_feature_groups(train_records, selection)
    selected_test = select_feature_groups(test_records, selection)
    save_feature_records(selected_train, train_target_path)
    save_feature_records(selected_test, test_target_path)
    LOGGER.info("Saved selected counterfactual-direction features to %s and %s", train_target_path, test_target_path)


def _direction_config_from_selection(selection: dict[str, Any]) -> dict[str, Any]:
    """Extract direction-estimation options from training feature selection."""
    config: dict[str, Any] = {}
    if "direction_source_prefixes" in selection:
        config["source_prefixes"] = selection["direction_source_prefixes"]
    if "direction_group_prefixes" in selection:
        config["group_prefixes"] = selection["direction_group_prefixes"]
    if "direction_source_feature_names" in selection:
        config["source_feature_names"] = selection["direction_source_feature_names"]
    return config

def _prepare_selected_feature_file(
    source_path: Path,
    target_path: Path,
    selection: dict[str, Any],
    overwrite: bool,
) -> None:
    """Create a detector-training feature file from a full feature cache."""
    if target_path.exists() and not overwrite:
        LOGGER.info("Skipping selected feature file because %s already exists", target_path)
        return
    if not source_path.exists():
        raise FileNotFoundError(f"Full feature file is missing: {source_path}")
    records = load_feature_records(source_path)
    selected_records = select_feature_groups(records, selection)
    save_feature_records(selected_records, target_path)
    LOGGER.info("Saved selected features to %s", target_path)


def _build_extraction_detector_config(
    model_payload: dict[str, Any],
    collection_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build detector_config used only for full LLM feature extraction."""
    extraction_config = dict(model_payload.get("extraction", {}))
    collection_payload = dict(collection_payload or {})
    collection_extraction = dict(collection_payload.get("extraction", {}))
    extraction_config.update(collection_extraction)
    detector_config = {
        "aggregation": extraction_config.get("aggregation", "mean"),
        "threshold": extraction_config.get("threshold", 0.5),
        "use_reference_overlap": extraction_config.get("use_reference_overlap", True),
        "enable_edge_sensitivity": extraction_config.get("enable_edge_sensitivity", False),
    }
    if "attn_implementation" in model_payload:
        detector_config["attn_implementation"] = model_payload["attn_implementation"]
    if "attn_implementation" in extraction_config:
        detector_config["attn_implementation"] = extraction_config["attn_implementation"]
    if "selected_heads" in extraction_config:
        detector_config["selected_heads"] = extraction_config["selected_heads"]
    if "feature_set" in extraction_config:
        detector_config["feature_set"] = extraction_config["feature_set"]
    if "feature_groups" in extraction_config:
        detector_config["feature_groups"] = extraction_config["feature_groups"]
    if "answer_mask_mode" in extraction_config:
        detector_config["answer_mask_mode"] = extraction_config["answer_mask_mode"]
    for key in ("top_k", "normalize_scores"):
        if key in extraction_config:
            detector_config[key] = extraction_config[key]
    if "local_files_only" in model_payload:
        detector_config["local_files_only"] = bool(model_payload["local_files_only"])
    if "local_files_only" in extraction_config:
        detector_config["local_files_only"] = bool(extraction_config["local_files_only"])
    return detector_config


def _resolve_training_feature_selection(
    payload: dict[str, Any],
    training_payload: dict[str, Any] | None = None,
    legacy_collection_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve training-time feature selection from JSON flags."""
    training_payload = dict(training_payload or {})
    legacy_collection_payload = dict(legacy_collection_payload or {})
    selection = dict(legacy_collection_payload.get("feature_selection", {}))
    selection.update(dict(training_payload.get("feature_selection", {})))
    selection.update(dict(payload.get("feature_selection", {})))
    method = str(payload.get("method", "")).lower()
    presets = {
        "layer_only": {"use_scoring": False, "use_layer": True, "use_token": False, "use_edge": False, "use_margin": True},
        "token_only": {"use_scoring": False, "use_layer": False, "use_token": True, "use_edge": False, "use_margin": True},
        "layer_token": {"use_scoring": False, "use_layer": True, "use_token": True, "use_edge": False, "use_margin": True},
        "full": {"use_scoring": True, "use_layer": True, "use_token": True, "use_edge": True, "use_margin": True},
        "internal": {
            "use_scoring": True,
            "use_layer": True,
            "use_token": False,
            "use_edge": False,
            "use_margin": True,
            "use_hidden": True,
            "use_uncertainty": True,
            "use_direction": False,
            "use_online": False,
        },
        "counterfactual_internal": {
            "use_scoring": True,
            "use_layer": True,
            "use_token": False,
            "use_edge": False,
            "use_margin": True,
            "use_hidden": True,
            "use_uncertainty": True,
            "use_direction": True,
            "use_online": False,
        },
        "online_generation": {
            "use_scoring": False,
            "use_layer": False,
            "use_token": False,
            "use_edge": False,
            "use_margin": True,
            "use_hidden": False,
            "use_uncertainty": False,
            "use_direction": False,
            "use_online": True,
        },
    }
    resolved = dict(presets.get(method, presets["full"]))
    aliases = {
        "train_with_scoring": "use_scoring",
        "train_with_layer": "use_layer",
        "train_with_token": "use_token",
        "train_with_edge": "use_edge",
        "train_with_margin": "use_margin",
        "train_with_hidden": "use_hidden",
        "train_with_uncertainty": "use_uncertainty",
        "train_with_direction": "use_direction",
        "train_with_online": "use_online",
    }
    passthrough_keys = {
        "layer_indices",
        "layer_feature_types",
        "include_layer_aggregates",
        "hidden_layer_indices",
        "hidden_feature_types",
        "direction_source_prefixes",
        "direction_group_prefixes",
        "direction_source_feature_names",
        "direction_already_augmented",
        "feature_names",
        "exclude_feature_names",
        "online_feature_groups",
        "online_feature_names",
        "online_exclude_feature_names",
        "online_feature_prefixes",
        "online_exclude_feature_prefixes",
    }
    for key, value in selection.items():
        resolved_key = aliases.get(key, key)
        if resolved_key in passthrough_keys:
            resolved[resolved_key] = value
        else:
            resolved[resolved_key] = bool(value)
    return resolved


def _resolve_training_payload(payload: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve optional training/evaluation feature-selection settings."""
    inline_training = payload.get("training")
    if inline_training is not None:
        if not isinstance(inline_training, dict):
            raise ValueError("Experiment config field 'training' must be an object")
        return dict(inline_training)

    training_config = payload.get("training_config")
    if training_config is None:
        return {}
    path = _resolve_optional_config_path(training_config, base_dir=base_dir)
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        training_payload = json.load(handle)
    if not isinstance(training_payload, dict):
        raise ValueError(f"Training config must be a JSON object: {path}")
    return training_payload


def _resolve_collection_payload(payload: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve optional feature-collection settings from an inline object or JSON file."""
    inline_collection = payload.get("collection")
    if inline_collection is not None:
        if not isinstance(inline_collection, dict):
            raise ValueError("Experiment config field 'collection' must be an object")
        return dict(inline_collection)

    collection_config = payload.get("collection_config")
    if collection_config is None:
        return {}
    path = _resolve_optional_config_path(collection_config, base_dir=base_dir)
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        collection_payload = json.load(handle)
    if not isinstance(collection_payload, dict):
        raise ValueError(f"Collection config must be a JSON object: {path}")
    return collection_payload


def _resolve_optional_config_path(value: Any, base_dir: Path) -> Path | None:
    """Resolve an optional config path relative to project root or the experiment file."""
    if value is None:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    project_relative = Path(path)
    config_relative = base_dir / path
    return project_relative if project_relative.exists() else config_relative


def _resolve_detector_config_paths(detector_payload: dict[str, Any], model_payload: dict[str, Any]) -> list[tuple[str, Path]]:
    """Resolve one or more detector config paths for detector training/evaluation."""
    if "configs" in detector_payload:
        configs = detector_payload["configs"]
        if isinstance(configs, dict):
            resolved = [(_slugify(str(name)), Path(str(path))) for name, path in configs.items()]
        elif isinstance(configs, list):
            resolved = [(_detector_slug_from_config_path(Path(str(path))), Path(str(path))) for path in configs]
        else:
            raise ValueError("detector.configs must be a mapping or list")
    else:
        path = Path(str(detector_payload.get("config", model_payload.get("detector_config", "configs/detector.yaml"))))
        resolved = [(_detector_slug_from_config_path(path), path)]

    if not resolved:
        raise ValueError("At least one detector config must be provided")
    seen: set[str] = set()
    unique: list[tuple[str, Path]] = []
    for slug, path in resolved:
        if slug in seen:
            raise ValueError(f"Duplicate detector slug: {slug}")
        seen.add(slug)
        unique.append((slug, path))
    return unique


def _detector_slug_from_config_path(path: Path) -> str:
    """Infer a stable detector output slug from a detector YAML file."""
    try:
        config = load_config(path)
    except FileNotFoundError:
        return _slugify(path.stem)
    detector_type = str(config.detector_config.get("detector_type", "mlp")).lower().replace("-", "_")
    aliases = {
        "logreg": "logistic_regression",
        "logistic": "logistic_regression",
        "linear": "logistic_regression",
    }
    return _slugify(aliases.get(detector_type, detector_type))


def _resolve_model_payload(payload: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve model settings from inline JSON or a selected model config file."""
    if "model" in payload:
        return _dict(payload, "model")

    selected_model = str(payload.get("selected_model", ""))
    if not selected_model:
        raise ValueError("Experiment config requires either 'model' or 'selected_model'")

    model_configs = payload.get("model_configs")
    if isinstance(model_configs, dict):
        if selected_model not in model_configs:
            available = ", ".join(sorted(str(key) for key in model_configs))
            raise ValueError(f"selected_model '{selected_model}' not found in model_configs. Available: {available}")
        model_config_path = Path(str(model_configs[selected_model]))
    else:
        model_config_dir = Path(str(payload.get("model_config_dir", "configs/models")))
        model_config_path = model_config_dir / f"{selected_model}.json"

    if not model_config_path.is_absolute():
        project_relative = Path(model_config_path)
        config_relative = base_dir / model_config_path
        model_config_path = project_relative if project_relative.exists() else config_relative
    with model_config_path.open("r", encoding="utf-8") as handle:
        model_payload = json.load(handle)
    if not isinstance(model_payload, dict):
        raise ValueError(f"Model config must be a JSON object: {model_config_path}")
    if "name" not in model_payload:
        raise ValueError(f"Model config must include 'name': {model_config_path}")
    return model_payload


def _dict(payload: dict[str, Any], key: str) -> dict[str, Any]:
    """Read a required nested JSON object."""
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Experiment config requires object field '{key}'")
    return value


def _model_slug(model_name: str) -> str:
    """Create the same compact model slug used in output folders."""
    leaf_name = model_name.rstrip("/").split("/")[-1]
    for suffix in ("-Instruct", "-instruct", "-Chat", "-chat"):
        if leaf_name.endswith(suffix):
            leaf_name = leaf_name[: -len(suffix)]
            break
    return _slugify(leaf_name)


def _slugify(value: str) -> str:
    """Convert a name into a stable lowercase filesystem slug."""
    import re

    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip().lower())
    slug = re.sub(r"-+", "-", slug).strip("-._")
    return slug or "unknown"
