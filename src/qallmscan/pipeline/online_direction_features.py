"""Append counterfactual wrongness-direction features to online generation records."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from qallmscan.features.truth_direction import augment_with_counterfactual_direction
from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for online direction feature augmentation."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_direction_features",
        description="Estimate a wrongness direction in online feature space and append projection features.",
    )
    parser.add_argument("--train", required=True, help="Input online train feature file.")
    parser.add_argument("--test", required=True, help="Input online test feature file.")
    parser.add_argument("--train-out", required=True, help="Output augmented train feature file.")
    parser.add_argument("--test-out", required=True, help="Output augmented test feature file.")
    parser.add_argument("--source-prefixes", nargs="*", default=["online"], help="Feature prefixes used to estimate the direction.")
    parser.add_argument("--group-prefixes", nargs="*", default=["online"], help="Feature groups receiving separate projection/cosine summaries.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run online direction feature augmentation from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_online_direction_feature_augmentation(
        train_path=Path(args.train),
        test_path=Path(args.test),
        train_out_path=Path(args.train_out),
        test_out_path=Path(args.test_out),
        source_prefixes=args.source_prefixes,
        group_prefixes=args.group_prefixes,
    )
    LOGGER.info("Online direction feature augmentation: %s", summary)
    return 0


def run_online_direction_feature_augmentation(
    train_path: Path,
    test_path: Path,
    train_out_path: Path,
    test_out_path: Path,
    source_prefixes: list[str] | None = None,
    group_prefixes: list[str] | None = None,
) -> dict[str, Any]:
    """Estimate and append online wrongness-direction projection features."""
    train_records = load_feature_records(train_path)
    test_records = load_feature_records(test_path)
    config = {
        "source_prefixes": [str(item) for item in (source_prefixes or ["online"])],
        "group_prefixes": [str(item) for item in (group_prefixes or ["online"])],
    }
    augmented_train, augmented_test = augment_with_counterfactual_direction(
        train_records=train_records,
        target_records=test_records,
        config=config,
    )
    save_feature_records(augmented_train, train_out_path)
    save_feature_records(augmented_test, test_out_path)
    added = len(augmented_train[0]["feature_names"]) - len(train_records[0]["feature_names"])
    return {
        "train_rows": len(augmented_train),
        "test_rows": len(augmented_test),
        "input_dim": len(train_records[0]["feature_names"]),
        "output_dim": len(augmented_train[0]["feature_names"]),
        "added_features": added,
        "train_out": str(train_out_path),
        "test_out": str(test_out_path),
    }
