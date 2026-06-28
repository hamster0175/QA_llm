"""Feature extraction pipeline for QA-LLMScan."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.config import load_config
from qallmscan.data.io import load_jsonl
from qallmscan.features.assembler import assemble_features
from qallmscan.features.hidden_state_features import compute_hidden_state_features
from qallmscan.features.logit_uncertainty import compute_logit_uncertainty_features
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.scans.edge_sensitivity import compute_generation_edge_sensitivity
from qallmscan.scans.common import prepare_scan_inputs, resolve_answer_mask_mode
from qallmscan.scans.layer_scan import compute_layer_causal_effects
from qallmscan.scans.token_scan import compute_question_support_effects
from qallmscan.scoring import (
    compute_answer_entropy,
    compute_answer_margin,
    compute_answer_nll,
    compute_token_logprobs,
    teacher_forced_forward,
)
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger
from qallmscan.utils.seed import set_global_seed

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for feature extraction."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.extract_features",
        description="Batch feature extraction for QA-LLMScan datasets.",
    )
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--data", required=True, help="Path to a JSONL dataset.")
    parser.add_argument(
        "--out",
        required=True,
        help=(
            "Path to an output .parquet/.npz file, or an output root directory. "
            "Directory outputs are organized as <root>/<model>/<dataset>/features.npz."
        ),
    )
    parser.add_argument("--device", default="auto", help="Execution device, e.g. auto/cpu/cuda.")
    parser.add_argument("--dtype", default="auto", help="Model dtype, e.g. auto/float16/bfloat16.")
    parser.add_argument("--resume", action="store_true", help="Skip samples already cached in the output file.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the QA-LLMScan feature extraction CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    run_feature_extraction(
        config_path=Path(args.config),
        data_path=Path(args.data),
        out_path=Path(args.out),
        requested_device=args.device,
        dtype=args.dtype,
        resume=args.resume,
    )
    return 0


def run_feature_extraction(
    config_path: Path,
    data_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    dtype: str = "auto",
    resume: bool = False,
) -> None:
    """Extract QA-LLMScan features for all samples in a dataset."""
    config = load_config(config_path)
    set_global_seed(config.seed)
    device = resolve_device(requested_device)
    LOGGER.info("Loading dataset from %s", data_path)
    samples = load_jsonl(data_path)
    out_path = resolve_feature_output_path(out_path=out_path, model_name=config.model_name, samples=samples)
    LOGGER.info("Resolved feature output path to %s", out_path)
    LOGGER.info("Loading tokenizer and model %s on %s", config.model_name, device)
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

    existing_records = _load_existing_records(out_path) if resume else []
    processed_ids = {record["id"] for record in existing_records}
    feature_names_reference: list[str] | None = existing_records[0]["feature_names"] if existing_records else None
    records = list(existing_records)

    feature_options = resolve_scan_feature_options(config.detector_config)
    enable_edge = bool(config.detector_config.get("enable_edge_sensitivity", False)) and feature_options["include_edge"]
    for sample in samples:
        if sample.id in processed_ids:
            LOGGER.info("Skipping already processed sample %s", sample.id)
            continue

        LOGGER.info("Extracting features for sample %s", sample.id)
        internal_results: dict[str, Any] = {}
        if feature_options["include_scoring"] or feature_options.get("include_uncertainty", False) or feature_options.get("include_hidden", False):
            internal_results = _compute_internal_results(
                model=model,
                tokenizer=tokenizer,
                sample=sample,
                max_length=config.max_length,
                config=config,
                include_scoring=feature_options["include_scoring"],
                include_uncertainty=feature_options.get("include_uncertainty", False),
                include_hidden=feature_options.get("include_hidden", False),
            )
        scoring_result = internal_results.get("scoring")
        uncertainty_result = internal_results.get("uncertainty")
        hidden_result = internal_results.get("hidden")
        layer_result = None
        if feature_options["include_layer"]:
            layer_result = compute_layer_causal_effects(model=model, tokenizer=tokenizer, sample=sample, config=config)
        token_result = None
        if feature_options["include_token"]:
            token_result = compute_question_support_effects(model=model, tokenizer=tokenizer, sample=sample, config=config)
        edge_result = None
        if enable_edge:
            edge_result = compute_generation_edge_sensitivity(model=model, tokenizer=tokenizer, sample=sample, config=config)

        feature_vector, feature_names = assemble_features(
            layer_scan_result=layer_result,
            token_scan_result=token_result,
            edge_result=edge_result,
            scoring_result=scoring_result,
            feature_options=feature_options,
            hidden_result=hidden_result,
            uncertainty_result=uncertainty_result,
        )
        if feature_names_reference is None:
            feature_names_reference = feature_names
        elif feature_names_reference != feature_names:
            raise ValueError("Feature name order changed across samples")

        records.append(
            {
                "id": sample.id,
                "label": int(sample.label),
                "dataset": sample.dataset,
                "pair_id": sample.meta.get("pair_id"),
                "pair_label": sample.meta.get("pair_label"),
                "feature_vector": feature_vector,
                "feature_names": feature_names,
                "diagnostics": {
                    "scoring": _serialize_result(scoring_result),
                    "uncertainty": _serialize_result(uncertainty_result),
                    "hidden": _serialize_result(hidden_result),
                    "layer": _serialize_result(layer_result),
                    "token": _serialize_result(token_result),
                    "edge": _serialize_result(edge_result) if edge_result is not None else None,
                    "feature_options": feature_options,
                },
            }
        )

    _save_feature_records(records=records, out_path=out_path)
    LOGGER.info("Saved %d feature rows to %s", len(records), out_path)


def resolve_feature_output_path(out_path: Path, model_name: str, samples: list[Any]) -> Path:
    """Resolve a concrete feature file path from a file path or output root directory.

    Existing file-style paths keep their exact location for backward compatibility.
    Directory-style paths are organized as `<root>/<model_slug>/<dataset_slug>/features.npz`.
    If the user already passes that final directory, only `features.npz` is appended.
    """
    if out_path.suffix.lower() in {".npz", ".parquet"}:
        return out_path

    model_slug = _slugify_model_name(model_name)
    dataset_slug = _resolve_dataset_slug(samples)
    parts = [part.lower() for part in out_path.parts]
    if len(parts) >= 2 and parts[-2:] == [model_slug, dataset_slug]:
        return out_path / "features.npz"
    return out_path / model_slug / dataset_slug / "features.npz"


def resolve_scan_feature_options(detector_config: dict[str, Any]) -> dict[str, bool]:
    """Resolve which scan feature groups should be assembled for an extraction run."""
    feature_set = str(detector_config.get("feature_set", "full")).lower()
    presets: dict[str, dict[str, bool]] = {
        "full": {
            "include_scoring": True,
            "include_layer": True,
            "include_token": True,
            "include_edge": bool(detector_config.get("enable_edge_sensitivity", False)),
            "include_margin": True,
        },
        "layer_only": {
            "include_scoring": False,
            "include_layer": True,
            "include_token": False,
            "include_edge": False,
            "include_margin": True,
        },
        "token_only": {
            "include_scoring": False,
            "include_layer": False,
            "include_token": True,
            "include_edge": False,
            "include_margin": True,
        },
        "internal": {
            "include_scoring": True,
            "include_layer": True,
            "include_token": False,
            "include_edge": False,
            "include_margin": True,
            "include_hidden": True,
            "include_uncertainty": True,
        },
    }
    if feature_set not in presets:
        raise ValueError(f"Unsupported detector_config.feature_set: {feature_set}")
    resolved = dict(presets[feature_set])
    overrides = detector_config.get("feature_groups", {})
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("detector_config.feature_groups must be a mapping when provided")
    allowed_override_keys = set(resolved) | {"include_hidden", "include_uncertainty"}
    for key, value in dict(overrides).items():
        if key not in allowed_override_keys:
            raise ValueError(f"Unsupported feature group option: {key}")
        resolved[key] = bool(value)
    return resolved


def _slugify_model_name(model_name: str) -> str:
    """Create a compact filesystem-safe model name for feature output folders."""
    leaf_name = model_name.rstrip("/").split("/")[-1]
    compact_name = re.sub(r"(?i)(?:-instruct|-chat)$", "", leaf_name)
    return _slugify(compact_name)


def _resolve_dataset_slug(samples: list[Any]) -> str:
    """Resolve a stable dataset folder name from loaded QA samples."""
    dataset_names = {str(getattr(sample, "dataset", "")).strip() for sample in samples}
    dataset_names.discard("")
    if len(dataset_names) == 1:
        return _slugify(next(iter(dataset_names)))
    if len(dataset_names) > 1:
        return "mixed"
    return "unknown-dataset"


def _slugify(value: str) -> str:
    """Convert a display name to a lowercase filesystem-safe slug."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip().lower())
    slug = re.sub(r"-+", "-", slug).strip("-._")
    return slug or "unknown"



def _compute_internal_results(
    model: Any,
    tokenizer: Any,
    sample: Any,
    max_length: int,
    config: Any,
    include_scoring: bool,
    include_uncertainty: bool,
    include_hidden: bool,
) -> dict[str, dict[str, Any]]:
    """Compute scoring, uncertainty, and hidden-state features with one forward pass."""
    prepared = _prepare_internal_inputs(
        tokenizer=tokenizer,
        question=sample.question,
        answer=sample.answer,
        max_length=max_length,
        answer_mask_mode=resolve_answer_mask_mode_from_detector(config),
    )
    outputs = teacher_forced_forward(
        model=model,
        batch=prepared["batch"],
        output_hidden_states=include_hidden,
    )
    logits = outputs.logits
    results: dict[str, dict[str, Any]] = {}
    if include_scoring:
        answer_nll = compute_answer_nll(
            logits=logits,
            input_ids=prepared["batch"]["input_ids"],
            answer_token_mask=prepared["answer_target_mask"],
        )
        answer_entropy = compute_answer_entropy(logits=logits, answer_token_mask=prepared["answer_target_mask"])
        answer_margin = compute_answer_margin(
            logits=logits,
            input_ids=prepared["batch"]["input_ids"],
            answer_token_mask=prepared["answer_target_mask"],
        )
        token_logprobs = compute_token_logprobs(logits=logits, input_ids=prepared["batch"]["input_ids"])
        answer_logprob_mean = float(token_logprobs[prepared["answer_target_mask"]].mean())
        results["scoring"] = {
            "answer_nll": float(answer_nll),
            "answer_entropy": float(answer_entropy),
            "answer_margin": float(answer_margin),
            "answer_logprob_mean": answer_logprob_mean,
        }
    if include_uncertainty:
        results["uncertainty"] = compute_logit_uncertainty_features(
            logits=logits,
            input_ids=prepared["batch"]["input_ids"],
            answer_token_mask=prepared["answer_target_mask"],
        )
    if include_hidden:
        results["hidden"] = compute_hidden_state_features(
            hidden_states=getattr(outputs, "hidden_states", None),
            answer_token_mask=prepared["answer_target_mask"],
            question_token_positions=prepared["question_token_positions"],
            selected_layers=config.selected_layers,
        )
    return results


def _prepare_internal_inputs(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int,
    answer_mask_mode: str,
) -> dict[str, Any]:
    """Prepare shared teacher-forced inputs and masks for internal feature extraction."""
    prepared = prepare_scan_inputs(
        tokenizer=tokenizer,
        question=question,
        answer=answer,
        max_length=max_length,
        answer_mask_mode=answer_mask_mode,
    )
    return {
        "batch": {
            "input_ids": prepared["input_ids"][None, :],
            "attention_mask": prepared["attention_mask"][None, :],
        },
        "answer_target_mask": prepared["answer_target_mask"][None, :],
        "question_token_positions": list(prepared["question_token_positions"]),
    }

def _compute_scoring_result(
    model: Any,
    tokenizer: Any,
    sample: Any,
    max_length: int,
    config: Any,
) -> dict[str, float]:
    """Compute sample-level teacher-forced scoring features."""
    prepared = _prepare_scoring_inputs(
        tokenizer=tokenizer,
        question=sample.question,
        answer=sample.answer,
        max_length=max_length,
        answer_mask_mode=resolve_answer_mask_mode_from_detector(config),
    )
    outputs = teacher_forced_forward(model=model, batch=prepared["batch"])
    logits = outputs.logits
    answer_nll = compute_answer_nll(logits=logits, input_ids=prepared["batch"]["input_ids"], answer_token_mask=prepared["factual_mask"])
    answer_entropy = compute_answer_entropy(logits=logits, answer_token_mask=prepared["factual_mask"])
    answer_margin = compute_answer_margin(
        logits=logits,
        input_ids=prepared["batch"]["input_ids"],
        answer_token_mask=prepared["factual_mask"],
    )
    token_logprobs = compute_token_logprobs(logits=logits, input_ids=prepared["batch"]["input_ids"])
    answer_logprob_mean = float(token_logprobs[prepared["factual_mask"]].mean())
    return {
        "answer_nll": float(answer_nll),
        "answer_entropy": float(answer_entropy),
        "answer_margin": float(answer_margin),
        "answer_logprob_mean": answer_logprob_mean,
    }


def _prepare_scoring_inputs(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int,
    answer_mask_mode: str,
) -> dict[str, Any]:
    """Prepare batch tensors and factual masks for one QA example."""
    prepared = prepare_scan_inputs(
        tokenizer=tokenizer,
        question=question,
        answer=answer,
        max_length=max_length,
        answer_mask_mode=answer_mask_mode,
    )
    return {
        "batch": {
            "input_ids": prepared["input_ids"][None, :],
            "attention_mask": prepared["attention_mask"][None, :],
        },
        "factual_mask": prepared["answer_target_mask"][None, :],
    }


def resolve_answer_mask_mode_from_detector(config: Any | None = None) -> str:
    """Resolve the answer-mask mode for scoring-only features."""
    if config is None:
        return "factual"
    return resolve_answer_mask_mode(config)


def _save_feature_records(records: list[dict[str, Any]], out_path: Path) -> None:
    """Save extracted feature rows to parquet or npz."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix == ".npz":
        _save_npz(records, out_path)
        return
    if suffix == ".parquet":
        _save_parquet(records, out_path)
        return
    raise ValueError("Unsupported output format. Use .npz or .parquet")


def _load_existing_records(out_path: Path) -> list[dict[str, Any]]:
    """Load existing cached feature rows to support resume mode."""
    if not out_path.exists():
        return []
    suffix = out_path.suffix.lower()
    if suffix == ".npz":
        return _load_npz(out_path)
    if suffix == ".parquet":
        return _load_parquet(out_path)
    raise ValueError("Unsupported output format. Use .npz or .parquet")


def _save_npz(records: list[dict[str, Any]], out_path: Path) -> None:
    """Persist feature rows as an `.npz` archive."""
    if not records:
        raise ValueError("No feature records to save")
    feature_names = records[0]["feature_names"]
    features = np.stack([np.asarray(record["feature_vector"], dtype=np.float64) for record in records], axis=0)
    np.savez(
        out_path,
        ids=np.asarray([record["id"] for record in records], dtype=object),
        labels=np.asarray([record["label"] for record in records], dtype=np.int64),
        datasets=np.asarray([record["dataset"] for record in records], dtype=object),
        pair_ids=np.asarray([record.get("pair_id") for record in records], dtype=object),
        pair_labels=np.asarray([record.get("pair_label") for record in records], dtype=object),
        features=features,
        feature_names=np.asarray(feature_names, dtype=object),
        diagnostics=np.asarray([json.dumps(record["diagnostics"], ensure_ascii=False) for record in records], dtype=object),
    )


def _load_npz(out_path: Path) -> list[dict[str, Any]]:
    """Load feature rows from an `.npz` archive."""
    with np.load(out_path, allow_pickle=True) as archive:
        ids = archive["ids"].tolist()
        labels = archive["labels"].tolist()
        datasets = archive["datasets"].tolist()
        features = archive["features"]
        feature_names = archive["feature_names"].tolist()
        diagnostics = archive["diagnostics"].tolist()
        pair_ids = archive["pair_ids"].tolist() if "pair_ids" in archive else [None] * len(ids)
        pair_labels = archive["pair_labels"].tolist() if "pair_labels" in archive else [None] * len(ids)

    return [
        {
            "id": str(sample_id),
            "label": int(label),
            "dataset": str(dataset),
            "pair_id": None if pair_id is None else str(pair_id),
            "pair_label": None if pair_label is None else int(pair_label),
            "feature_vector": np.asarray(feature_vector, dtype=np.float64),
            "feature_names": [str(name) for name in feature_names],
            "diagnostics": json.loads(diagnostic_json),
        }
        for sample_id, label, dataset, feature_vector, diagnostic_json, pair_id, pair_label in zip(
            ids,
            labels,
            datasets,
            features,
            diagnostics,
            pair_ids,
            pair_labels,
        )
    ]


def _save_parquet(records: list[dict[str, Any]], out_path: Path) -> None:
    """Persist feature rows to parquet using pandas and pyarrow when available."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError("Saving parquet requires pandas and pyarrow.") from exc

    if not records:
        raise ValueError("No feature records to save")
    feature_names = records[0]["feature_names"]
    rows: list[dict[str, Any]] = []
    for record in records:
        row = {
            "id": record["id"],
            "label": record["label"],
            "dataset": record["dataset"],
            "pair_id": record.get("pair_id"),
            "pair_label": record.get("pair_label"),
            "diagnostics_json": json.dumps(record["diagnostics"], ensure_ascii=False),
        }
        for feature_name, feature_value in zip(feature_names, record["feature_vector"]):
            row[feature_name] = float(feature_value)
        rows.append(row)
    pd.DataFrame(rows).to_parquet(out_path, index=False)


def _load_parquet(out_path: Path) -> list[dict[str, Any]]:
    """Load existing parquet feature rows for resume mode."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError("Loading parquet requires pandas and pyarrow.") from exc

    frame = pd.read_parquet(out_path)
    metadata_columns = {"id", "label", "dataset", "diagnostics_json", "pair_id", "pair_label"}
    feature_names = [column for column in frame.columns if column not in metadata_columns]
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        records.append(
            {
                "id": str(row["id"]),
                "label": int(row["label"]),
                "dataset": str(row["dataset"]),
                "pair_id": None if "pair_id" not in frame.columns or row["pair_id"] is None else str(row["pair_id"]),
                "pair_label": None
                if "pair_label" not in frame.columns or row["pair_label"] is None
                else int(row["pair_label"]),
                "feature_vector": np.asarray([float(row[name]) for name in feature_names], dtype=np.float64),
                "feature_names": feature_names,
                "diagnostics": json.loads(row["diagnostics_json"]),
            }
        )
    return records


def _serialize_result(payload: dict[str, Any] | None) -> Any:
    """Convert numpy-heavy scan outputs into JSON-serializable structures."""
    if payload is None:
        return None
    serialized: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, np.ndarray):
            serialized[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            serialized[key] = value.item()
        else:
            serialized[key] = value
    return serialized
