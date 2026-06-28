"""Select feature subsets from saved QA-LLMScan feature files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records, select_feature_groups
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the feature-selection CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.select_features",
        description="Select configured feature groups from an existing .npz/.parquet feature file.",
    )
    parser.add_argument("--features", required=True, help="Input feature file.")
    parser.add_argument("--selection", required=True, help="Feature training JSON config.")
    parser.add_argument("--out", required=True, help="Output selected feature file.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run feature selection from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_feature_selection(
        features_path=Path(args.features),
        selection_path=Path(args.selection),
        out_path=Path(args.out),
    )
    LOGGER.info("Feature selection complete: %s", summary)
    return 0


def run_feature_selection(*, features_path: Path, selection_path: Path, out_path: Path) -> dict[str, Any]:
    """Apply a feature_training JSON selection file to saved feature records."""
    records = load_feature_records(features_path)
    selection_payload = json.loads(selection_path.read_text(encoding="utf-8"))
    selection = dict(selection_payload.get("feature_selection", selection_payload))
    selected = select_feature_groups(records, selection)
    save_feature_records(selected, out_path)
    return {
        "features": str(features_path),
        "selection": str(selection_path),
        "out": str(out_path),
        "rows": len(selected),
        "input_dim": len(records[0]["feature_names"]),
        "output_dim": len(selected[0]["feature_names"]),
    }
