"""Ablation experiment runner for QA-LLMScan."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

from qallmscan.config import load_config
from qallmscan.pipeline.evaluate_detector import run_evaluation
from qallmscan.pipeline.extract_features import _save_feature_records, run_feature_extraction
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.pipeline.train_detector import run_training
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for QA-LLMScan ablation experiments."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.ablation",
        description="Run a suite of QA-LLMScan ablation experiments.",
    )
    parser.add_argument("--configs", nargs="+", required=True, help="A list of ablation YAML configs.")
    parser.add_argument("--train-data", required=True, help="Train JSONL dataset path.")
    parser.add_argument("--dev-data", required=True, help="Dev JSONL dataset path.")
    parser.add_argument("--test-data", required=True, help="Test JSONL dataset path.")
    parser.add_argument("--out-dir", default="outputs/ablations", help="Output directory for ablation artifacts.")
    parser.add_argument("--device", default="auto", help="Execution device for feature extraction.")
    parser.add_argument("--dtype", default="auto", help="Model dtype for feature extraction.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run ablation experiments from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    run_ablation_suite(
        config_paths=[Path(path) for path in args.configs],
        train_data_path=Path(args.train_data),
        dev_data_path=Path(args.dev_data),
        test_data_path=Path(args.test_data),
        out_dir=Path(args.out_dir),
        requested_device=args.device,
        dtype=args.dtype,
    )
    return 0


def run_ablation_suite(
    config_paths: list[Path],
    train_data_path: Path,
    dev_data_path: Path,
    test_data_path: Path,
    out_dir: Path,
    requested_device: str = "auto",
    dtype: str = "auto",
) -> Path:
    """Run extraction, training, and evaluation for a set of ablation configs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for config_path in config_paths:
        config = load_config(config_path)
        method_name = str(config.detector_config.get("ablation_name", config_path.stem))
        method_dir = out_dir / method_name
        method_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Running ablation %s", method_name)
        start_time = time.perf_counter()

        train_features = _extract_and_filter_split(
            config_path=config_path,
            data_path=train_data_path,
            split_name="train",
            method_dir=method_dir,
            requested_device=requested_device,
            dtype=dtype,
        )
        dev_features = _extract_and_filter_split(
            config_path=config_path,
            data_path=dev_data_path,
            split_name="dev",
            method_dir=method_dir,
            requested_device=requested_device,
            dtype=dtype,
        )
        test_features = _extract_and_filter_split(
            config_path=config_path,
            data_path=test_data_path,
            split_name="test",
            method_dir=method_dir,
            requested_device=requested_device,
            dtype=dtype,
        )

        checkpoint_path = method_dir / "mlp.pt"
        train_metrics = run_training(
            config_path=config_path,
            train_features_path=train_features,
            dev_features_path=dev_features,
            out_path=checkpoint_path,
            requested_device="cpu",
        )
        evaluation = run_evaluation(
            checkpoint_path=checkpoint_path,
            features_path=test_features,
            out_path=method_dir / "test_metrics.json",
            requested_device="cpu",
        )
        runtime = time.perf_counter() - start_time
        feature_dim = _infer_feature_dim(train_features)

        summary_rows.append(
            _build_summary_row(
                method_name=method_name,
                dataset_name="overall",
                model_name=config.model_name,
                metrics=evaluation["overall"],
                feature_dim=feature_dim,
                runtime=runtime,
            )
        )
        for dataset_name, dataset_metrics in evaluation["by_dataset"].items():
            summary_rows.append(
                _build_summary_row(
                    method_name=method_name,
                    dataset_name=dataset_name,
                    model_name=config.model_name,
                    metrics=dataset_metrics,
                    feature_dim=feature_dim,
                    runtime=runtime,
                )
            )

    summary_path = out_dir / "summary.csv"
    _write_summary_csv(summary_rows, summary_path)
    LOGGER.info("Saved ablation summary to %s", summary_path)
    return summary_path


def _extract_and_filter_split(
    config_path: Path,
    data_path: Path,
    split_name: str,
    method_dir: Path,
    requested_device: str,
    dtype: str,
) -> Path:
    """Extract raw features for one split and write the ablation-filtered cache."""
    raw_path = method_dir / f"{split_name}.raw.npz"
    filtered_path = method_dir / f"{split_name}.npz"
    run_feature_extraction(
        config_path=config_path,
        data_path=data_path,
        out_path=raw_path,
        requested_device=requested_device,
        dtype=dtype,
        resume=True,
    )
    config = load_config(config_path)
    records = load_feature_records(raw_path)
    filtered_records = [_filter_feature_record(record, config) for record in records]
    _save_feature_records(filtered_records, filtered_path)
    return filtered_path


def _filter_feature_record(record: dict[str, Any], config: Any) -> dict[str, Any]:
    """Filter one feature record according to ablation config flags."""
    names = list(record["feature_names"])
    values = list(record["feature_vector"])
    keep_indices = [
        index
        for index, name in enumerate(names)
        if _should_keep_feature_name(name=name, config=config)
    ]
    filtered_names = [names[index] for index in keep_indices]
    filtered_values = [float(values[index]) for index in keep_indices]
    return {
        **record,
        "feature_names": filtered_names,
        "feature_vector": filtered_values,
    }


def _should_keep_feature_name(name: str, config: Any) -> bool:
    """Decide whether a feature survives a given ablation configuration."""
    include_layer_ce = bool(config.detector_config.get("include_layer_ce", True))
    include_token_ce = bool(config.detector_config.get("include_token_ce", True))
    include_edge = bool(config.detector_config.get("include_edge_features", True))
    include_margin = bool(config.detector_config.get("include_margin_features", True))

    if not include_layer_ce and name.startswith("layer."):
        return False
    if not include_token_ce and name.startswith("token."):
        return False
    if not include_edge and name.startswith("edge."):
        return False
    if not include_margin and "margin" in name:
        return False
    return True


def _infer_feature_dim(feature_path: Path) -> int:
    """Infer feature dimensionality from a cached split file."""
    records = load_feature_records(feature_path)
    if not records:
        raise ValueError(f"No feature records found in {feature_path}")
    return int(len(records[0]["feature_vector"]))


def _build_summary_row(
    method_name: str,
    dataset_name: str,
    model_name: str,
    metrics: dict[str, float],
    feature_dim: int,
    runtime: float,
) -> dict[str, Any]:
    """Build one ablation summary row."""
    return {
        "method": method_name,
        "dataset": dataset_name,
        "model_name": model_name,
        "AUROC": float(metrics["auroc"]),
        "AUPRC": float(metrics["auprc"]),
        "F1": float(metrics["f1"]),
        "feature_dim": int(feature_dim),
        "runtime": float(runtime),
    }


def _write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the ablation summary table to CSV."""
    fieldnames = ["method", "dataset", "model_name", "AUROC", "AUPRC", "F1", "feature_dim", "runtime"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
