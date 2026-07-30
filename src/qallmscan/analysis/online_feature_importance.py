"""Feature and group importance reports for standardized logistic online detectors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.pipeline.train_detector import _require_torch
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_feature_importance",
        description="Export coefficient and feature-group importance for logistic online detectors.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--top-k", type=int, default=80)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the feature-importance exporter."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_online_feature_importance(
        checkpoint_path=Path(args.checkpoint),
        out_dir=Path(args.out_dir),
        top_k=args.top_k,
    )
    LOGGER.info("Feature importance written to %s (%d features)", args.out_dir, summary["num_features"])
    return 0


def run_online_feature_importance(*, checkpoint_path: Path, out_dir: Path, top_k: int = 80) -> dict[str, Any]:
    """Export standardized logistic coefficients and grouped importance."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    torch = _require_torch()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    detector_type = str(checkpoint.get("detector_type", "")).lower()
    if detector_type not in {"logistic_regression", "logistic", "logreg"}:
        raise ValueError(f"Feature importance currently supports logistic checkpoints only, got {detector_type!r}")
    feature_names = [str(name) for name in checkpoint.get("feature_names", [])]
    weights = _extract_linear_weight(checkpoint.get("model_state_dict", {}), expected_dim=len(feature_names))
    if len(weights) != len(feature_names):
        raise ValueError("Checkpoint coefficient count does not match feature_names")

    feature_rows = []
    for rank, index in enumerate(np.argsort(-np.abs(weights)).tolist(), start=1):
        name = feature_names[index]
        coef = float(weights[index])
        feature_rows.append(
            {
                "rank": int(rank),
                "feature": name,
                "group": online_feature_group(name),
                "coefficient": coef,
                "abs_coefficient": abs(coef),
                "direction": "higher_risk" if coef > 0 else "lower_risk" if coef < 0 else "neutral",
            }
        )

    group_rows = _group_rows(feature_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "feature_importance.csv", feature_rows)
    (out_dir / "feature_importance.json").write_text(json.dumps(feature_rows[:top_k], ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(out_dir / "group_importance.csv", group_rows)
    (out_dir / "group_importance.json").write_text(json.dumps(group_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "checkpoint": str(checkpoint_path),
        "detector_type": detector_type,
        "num_features": len(feature_names),
        "top_k_json": int(top_k),
        "outputs": {
            "feature_importance": str(out_dir / "feature_importance.csv"),
            "group_importance": str(out_dir / "group_importance.csv"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _extract_linear_weight(state: Any, *, expected_dim: int) -> np.ndarray:
    """Extract a one-dimensional linear coefficient vector from a torch state dict."""
    if "linear.weight" in state:
        weight = state["linear.weight"]
    else:
        candidates = [value for key, value in state.items() if str(key).endswith("weight") and getattr(value, "ndim", 0) <= 2]
        if not candidates:
            raise ValueError("Could not find linear.weight in checkpoint")
        weight = candidates[0]
    arr = weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
    if arr.size != expected_dim:
        raise ValueError(f"Expected {expected_dim} coefficients, found {arr.size}")
    return arr


def online_feature_group(name: str) -> str:
    """Map a feature name to an interpretable ODD-HEW group."""
    if not name.startswith("online."):
        return "other"
    if any(token in name for token in ["prefix_fraction", "step_index", "generated_token_count", "max_new_tokens", "generated_eos"]):
        return "length_progress"
    if name.startswith("online.traj.early"):
        return "early_aggregates"
    if "nll" in name and name.startswith("online.traj."):
        return "nll_trajectory"
    if "entropy" in name and name.startswith("online.traj."):
        return "entropy_trajectory"
    if name.startswith("online.traj.") and any(token in name for token in ["margin", "top1_prob", "collapse", "drop"]):
        return "margin_confidence_trajectory"
    if name.startswith("online.traj."):
        return "other_trajectory"
    if name.startswith("online.hidden_"):
        return "hidden_state_summary"
    if any(token in name for token in ["nll", "entropy", "prob", "margin", "logprob"]):
        return "current_uncertainty"
    return "other_online"


def _group_rows(feature_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in feature_rows:
        grouped[str(row["group"])].append(row)
    total_abs = sum(float(row["abs_coefficient"]) for row in feature_rows)
    rows = []
    for group, items in grouped.items():
        values = np.asarray([float(item["abs_coefficient"]) for item in items], dtype=np.float64)
        signed = np.asarray([float(item["coefficient"]) for item in items], dtype=np.float64)
        rows.append(
            {
                "group": group,
                "num_features": int(len(items)),
                "sum_abs_coefficient": float(values.sum()),
                "mean_abs_coefficient": float(values.mean()),
                "max_abs_coefficient": float(values.max()),
                "signed_sum_coefficient": float(signed.sum()),
                "share_abs_coefficient": 0.0 if total_abs == 0 else float(values.sum() / total_abs),
            }
        )
    return sorted(rows, key=lambda item: item["sum_abs_coefficient"], reverse=True)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
