"""Offline transforms for online generation feature files."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)

_BASE_FEATURES = {
    "prefix_fraction": "online.prefix_fraction",
    "last_token_nll": "online.last_token_nll",
    "last_token_entropy": "online.last_token_entropy",
    "last_top1_prob": "online.last_top1_prob",
    "last_margin": "online.last_top1_top2_margin",
    "mean_token_nll": "online.mean_token_nll",
    "generated_token_count": "online.generated_token_count",
}

_TRAJECTORY_HORIZONS = [0.25, 0.5, 0.75]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for online feature transforms."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_feature_transforms",
        description="Derive trajectory and confound feature files from saved online prefix features.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    trajectory = subparsers.add_parser("trajectory", help="Append online trajectory features.")
    trajectory.add_argument("--features", required=True)
    trajectory.add_argument("--out", required=True)
    trajectory.add_argument("--recent-window", type=int, default=3)
    trajectory.add_argument("--shuffle-prefix-order", action="store_true")
    trajectory.add_argument("--seed", type=int, default=42)
    trajectory.add_argument("--time-axis", choices=["fraction", "step"], default="fraction")
    trajectory.add_argument("--early-token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])

    shuffle = subparsers.add_parser("shuffle-labels", help="Shuffle final answer labels by online answer group.")
    shuffle.add_argument("--features", required=True)
    shuffle.add_argument("--out", required=True)
    shuffle.add_argument("--seed", type=int, default=42)

    split = subparsers.add_parser("split", help="Split online feature rows by answer or source question group.")
    split.add_argument("--features", required=True)
    split.add_argument("--train-out", required=True)
    split.add_argument("--dev-out", required=True)
    split.add_argument("--dev-fraction", type=float, default=0.2)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--group-by", choices=["answer", "question"], default="question")
    split.add_argument("--no-stratify-label", action="store_true")

    compact = subparsers.add_parser("compact-diagnostics", help="Keep only grouping-critical online diagnostics.")
    compact.add_argument("--features", required=True)
    compact.add_argument("--out", required=True)

    merge = subparsers.add_parser("merge", help="Merge compatible online feature files with dataset-prefixed ids.")
    merge.add_argument(
        "--input",
        action="append",
        required=True,
        help="Labeled input in the form DATASET=PATH. Repeat for each source.",
    )
    merge.add_argument("--out", required=True)
    merge.add_argument("--no-prefix-ids", action="store_true")

    generation_filter = subparsers.add_parser(
        "filter-generations",
        help="Filter complete online answer groups using saved generation text.",
    )
    generation_filter.add_argument("--features", required=True)
    generation_filter.add_argument("--generations", required=True)
    generation_filter.add_argument("--out", required=True)
    generation_filter.add_argument("--min-answer-words", type=int, default=1)
    generation_filter.add_argument("--require-all", action="store_true")

    effective_time = subparsers.add_parser(
        "effective-time",
        help="Trim post-answer rows and replace budget progress with judged-answer progress.",
    )
    effective_time.add_argument("--features", required=True)
    effective_time.add_argument("--generations", required=True)
    effective_time.add_argument("--out", required=True)
    effective_time.add_argument("--require-all", action="store_true")

    freeze_prefix = subparsers.add_parser(
        "freeze-prefix",
        help="Copy one visible-prefix feature vector across every row of the same answer group.",
    )
    freeze_prefix.add_argument("--features", required=True)
    freeze_prefix.add_argument("--out", required=True)
    freeze_prefix.add_argument("--source-step", type=int, default=1)

    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run online feature transforms from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    if args.command == "trajectory":
        summary = run_online_trajectory_feature_augmentation(
            features_path=Path(args.features),
            out_path=Path(args.out),
            recent_window=args.recent_window,
            shuffle_prefix_order=args.shuffle_prefix_order,
            seed=args.seed,
            time_axis=args.time_axis,
            early_token_checkpoints=args.early_token_checkpoints,
        )
    elif args.command == "shuffle-labels":
        summary = run_online_group_label_shuffle(
            features_path=Path(args.features),
            out_path=Path(args.out),
            seed=args.seed,
        )
    elif args.command == "split":
        summary = run_online_group_split(
            features_path=Path(args.features),
            train_out_path=Path(args.train_out),
            dev_out_path=Path(args.dev_out),
            dev_fraction=args.dev_fraction,
            seed=args.seed,
            group_by=args.group_by,
            stratify_label=not args.no_stratify_label,
        )
    elif args.command == "compact-diagnostics":
        summary = run_online_diagnostics_compaction(
            features_path=Path(args.features),
            out_path=Path(args.out),
        )
    elif args.command == "merge":
        summary = run_online_feature_merge(
            labeled_inputs=_parse_labeled_inputs(args.input),
            out_path=Path(args.out),
            prefix_ids=not args.no_prefix_ids,
        )
    elif args.command == "filter-generations":
        summary = run_online_generation_text_filter(
            features_path=Path(args.features),
            generations_path=Path(args.generations),
            out_path=Path(args.out),
            min_answer_words=args.min_answer_words,
            require_all=args.require_all,
        )
    elif args.command == "effective-time":
        summary = run_online_effective_time_alignment(
            features_path=Path(args.features),
            generations_path=Path(args.generations),
            out_path=Path(args.out),
            require_all=args.require_all,
        )
    else:
        summary = run_online_prefix_feature_freeze(
            features_path=Path(args.features),
            out_path=Path(args.out),
            source_step=args.source_step,
        )
    LOGGER.info("Online feature transform complete: %s", summary)
    return 0


def run_online_effective_time_alignment(
    *,
    features_path: Path,
    generations_path: Path,
    out_path: Path,
    require_all: bool = False,
) -> dict[str, Any]:
    """Align prefix rows to the exact answer text judged by the API.

    Earlier online runs used ``step / max_new_tokens`` as prefix progress and
    sometimes retained generation after the first visible answer line. This
    transform preserves the original budget progress in diagnostics, removes
    those post-answer rows, and makes ``online.prefix_fraction`` relative to
    the judged visible answer boundary.
    """
    records = load_feature_records(features_path)
    generations = _load_generation_lookup(generations_path)
    groups = _group_record_indices(records)
    aligned: list[dict[str, Any]] = []
    statuses: dict[str, int] = defaultdict(int)
    removed_rows = 0
    missing_generation_ids: list[str] = []

    for group_id, indices in groups.items():
        ordered = sorted(indices, key=lambda index: _sort_key(records[index]))
        generation = generations.get(group_id)
        if generation is None:
            missing_generation_ids.append(group_id)
            if require_all:
                continue
        if generation is not None and "generated_answer" in generation:
            final_answer = str(generation.get("generated_answer") or "")
        else:
            final_answer = _final_answer(records[ordered[-1]])
        # An empty response has no answer-token prefix. Retaining a fallback
        # first row would treat prompt-only state as a visible answer token.
        if not final_answer.strip():
            statuses["excluded_empty_answer"] += 1
            continue
        end_step, status = _resolve_effective_end_step(records, ordered, final_answer)
        statuses[status] += 1
        if require_all and status.startswith("fallback"):
            continue
        removed_rows += max(0, len(ordered) - end_step)
        for index in ordered[:end_step]:
            aligned.append(
                _with_effective_time(
                    records[index],
                    effective_answer_tokens=end_step,
                    alignment_status=status,
                    final_answer=final_answer,
                )
            )

    if require_all and missing_generation_ids:
        preview = ", ".join(missing_generation_ids[:5])
        raise ValueError(f"Missing generation rows for {len(missing_generation_ids)} answer groups: {preview}")
    if require_all and sum(count for status, count in statuses.items() if status.startswith("fallback")):
        raise ValueError(f"Effective-time alignment used fallback boundaries: {dict(statuses)}")
    if not aligned:
        raise ValueError("Effective-time alignment produced no feature rows")
    aligned.sort(key=lambda record: (_online_group_id(record), _sort_key(record)))
    save_feature_records(aligned, out_path)
    return {
        "input": str(features_path),
        "generations": str(generations_path),
        "out": str(out_path),
        "input_rows": len(records),
        "output_rows": len(aligned),
        "answers": len(groups),
        "post_answer_rows_removed": removed_rows,
        "missing_generation_groups": len(missing_generation_ids),
        "alignment_status_counts": dict(sorted(statuses.items())),
    }



def run_online_prefix_feature_freeze(
    *,
    features_path: Path,
    out_path: Path,
    source_step: int = 1,
) -> dict[str, Any]:
    """Freeze every answer group to a feature vector from one visible step.

    First-step entropy, top-1 probability, margin, and hidden state are
    available immediately before the first answer token is emitted. Copying the
    first vector to later rows preserves answer grouping and evaluation
    checkpoints without revealing later answer-dependent state.
    """
    if source_step <= 0:
        raise ValueError("source_step must be positive")
    records = load_feature_records(features_path)
    groups = _group_record_indices(records)
    frozen: list[dict[str, Any]] = []

    for group_id, indices in groups.items():
        ordered = sorted(indices, key=lambda index: _sort_key(records[index]))
        source_index = next(
            (index for index in ordered if _sort_key(records[index])[0] == source_step),
            None,
        )
        if source_index is None:
            raise ValueError(f"Answer group {group_id} has no prefix at source step {source_step}")
        source = records[source_index]
        source_vector = np.asarray(source["feature_vector"], dtype=np.float64).copy()
        source_id = str(source["id"])
        for index in ordered:
            record = records[index]
            new_record = dict(record)
            new_record["feature_vector"] = source_vector.copy()
            diagnostics = dict(record.get("diagnostics", {}))
            diagnostics["online_prefix_freeze"] = {
                "source_step": int(source_step),
                "source_record_id": source_id,
                "source_answer_group": group_id,
            }
            new_record["diagnostics"] = diagnostics
            frozen.append(new_record)

    frozen.sort(key=lambda record: (_online_group_id(record), _sort_key(record)))
    save_feature_records(frozen, out_path)
    return {
        "input": str(features_path),
        "out": str(out_path),
        "rows": len(frozen),
        "answers": len(groups),
        "source_step": int(source_step),
        "feature_dim": len(frozen[0]["feature_names"]) if frozen else 0,
    }


def run_online_trajectory_feature_augmentation(
    *,
    features_path: Path,
    out_path: Path,
    recent_window: int = 3,
    shuffle_prefix_order: bool = False,
    seed: int = 42,
    time_axis: str = "fraction",
    early_token_checkpoints: list[int] | None = None,
) -> dict[str, Any]:
    """Append causal-prefix trajectory features to an existing online feature file."""
    if recent_window <= 0:
        raise ValueError("recent_window must be positive")
    if time_axis not in {"fraction", "step"}:
        raise ValueError("time_axis must be 'fraction' or 'step'")
    token_checkpoints = sorted({int(value) for value in (early_token_checkpoints or [1, 2, 4, 8, 16])})
    if any(value <= 0 for value in token_checkpoints):
        raise ValueError("early_token_checkpoints must contain positive integers")
    records = load_feature_records(features_path)
    feature_names = [str(name) for name in records[0]["feature_names"]]
    name_to_index = _required_feature_indices(feature_names)
    groups = _group_record_indices(records)
    rng = np.random.default_rng(seed)
    trajectory_names = _trajectory_feature_names(
        recent_window=recent_window,
        time_axis=time_axis,
        token_checkpoints=token_checkpoints,
    )
    appended: dict[int, np.ndarray] = {}

    for indices in groups.values():
        sorted_indices = sorted(indices, key=lambda index: _sort_key(records[index]))
        calc_order = list(sorted_indices)
        if shuffle_prefix_order:
            rng.shuffle(calc_order)
        history: list[int] = []
        for index in calc_order:
            history.append(index)
            appended[index] = _trajectory_values(
                records=records,
                history_indices=history,
                current_index=index,
                name_to_index=name_to_index,
                recent_window=recent_window,
                time_axis=time_axis,
                token_checkpoints=token_checkpoints,
            )

    augmented: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        new_record = dict(record)
        new_record["feature_names"] = feature_names + trajectory_names
        new_record["feature_vector"] = np.concatenate(
            [
                np.asarray(record["feature_vector"], dtype=np.float64),
                appended[index],
            ]
        )
        diagnostics = dict(record.get("diagnostics", {}))
        diagnostics["online_trajectory_features"] = {
            "recent_window": recent_window,
            "shuffle_prefix_order": bool(shuffle_prefix_order),
            "feature_names": trajectory_names,
            "time_axis": time_axis,
            "early_token_checkpoints": token_checkpoints if time_axis == "step" else [],
        }
        new_record["diagnostics"] = diagnostics
        augmented.append(new_record)
    save_feature_records(augmented, out_path)
    return {
        "input": str(features_path),
        "out": str(out_path),
        "rows": len(records),
        "answers": len(groups),
        "input_dim": len(feature_names),
        "output_dim": len(augmented[0]["feature_names"]),
        "added_features": len(trajectory_names),
        "shuffle_prefix_order": bool(shuffle_prefix_order),
        "time_axis": time_axis,
        "early_token_checkpoints": token_checkpoints if time_axis == "step" else [],
    }


def run_online_group_label_shuffle(*, features_path: Path, out_path: Path, seed: int = 42) -> dict[str, Any]:
    """Shuffle labels across online answer groups while preserving group consistency and class counts."""
    records = load_feature_records(features_path)
    groups = _group_record_indices(records)
    group_ids = sorted(groups)
    original_labels = []
    for group_id in group_ids:
        labels = {int(records[index]["label"]) for index in groups[group_id]}
        if len(labels) != 1:
            raise ValueError(f"Inconsistent labels inside online answer group: {group_id}")
        original_labels.append(labels.pop())
    shuffled_labels = list(original_labels)
    np.random.default_rng(seed).shuffle(shuffled_labels)
    label_by_group = dict(zip(group_ids, shuffled_labels))

    shuffled_records: list[dict[str, Any]] = []
    for record in records:
        group_id = _online_group_id(record)
        new_record = dict(record)
        new_record["label"] = int(label_by_group[group_id])
        diagnostics = dict(record.get("diagnostics", {}))
        diagnostics["shuffled_group_label"] = {
            "source_label": int(record["label"]),
            "seed": int(seed),
        }
        new_record["diagnostics"] = diagnostics
        shuffled_records.append(new_record)
    save_feature_records(shuffled_records, out_path)
    return {
        "input": str(features_path),
        "out": str(out_path),
        "rows": len(records),
        "answers": len(groups),
        "original_positive_answers": int(sum(original_labels)),
        "shuffled_positive_answers": int(sum(shuffled_labels)),
        "seed": int(seed),
    }


def run_online_group_split(
    *,
    features_path: Path,
    train_out_path: Path,
    dev_out_path: Path,
    dev_fraction: float = 0.2,
    seed: int = 42,
    group_by: str = "question",
    stratify_label: bool = True,
) -> dict[str, Any]:
    """Split online feature rows while keeping all prefixes from the same unit together."""
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must be in the interval (0, 1)")
    if group_by not in {"answer", "question"}:
        raise ValueError("group_by must be 'answer' or 'question'")
    records = load_feature_records(features_path)
    units = _split_units(records, group_by=group_by)
    unit_ids = sorted(units)
    rng = np.random.default_rng(seed)
    dev_units: set[str] = set()
    if stratify_label:
        buckets: dict[str, list[str]] = defaultdict(list)
        for unit_id in unit_ids:
            buckets[_unit_label_bucket(records, units[unit_id])].append(unit_id)
        for bucket_ids in buckets.values():
            shuffled = list(bucket_ids)
            rng.shuffle(shuffled)
            dev_count = max(1, int(round(len(shuffled) * dev_fraction))) if len(shuffled) > 1 else 0
            dev_units.update(shuffled[:dev_count])
    else:
        shuffled = list(unit_ids)
        rng.shuffle(shuffled)
        dev_count = max(1, int(round(len(shuffled) * dev_fraction)))
        dev_units.update(shuffled[:dev_count])
    train_records = [record for record in records if _split_unit_id(record, group_by=group_by) not in dev_units]
    dev_records = [record for record in records if _split_unit_id(record, group_by=group_by) in dev_units]
    if not train_records or not dev_records:
        raise ValueError("Split produced an empty train or dev feature file")
    save_feature_records(train_records, train_out_path)
    save_feature_records(dev_records, dev_out_path)
    return {
        "input": str(features_path),
        "train_out": str(train_out_path),
        "dev_out": str(dev_out_path),
        "rows": len(records),
        "train_rows": len(train_records),
        "dev_rows": len(dev_records),
        "units": len(unit_ids),
        "train_units": len(unit_ids) - len(dev_units),
        "dev_units": len(dev_units),
        "group_by": group_by,
        "dev_fraction": float(dev_fraction),
        "stratify_label": bool(stratify_label),
        "seed": int(seed),
    }


def run_online_diagnostics_compaction(*, features_path: Path, out_path: Path) -> dict[str, Any]:
    """Drop bulky diagnostics while preserving online grouping and prefix metadata."""
    records = load_feature_records(features_path)
    compacted: list[dict[str, Any]] = []
    for record in records:
        new_record = dict(record)
        new_record["diagnostics"] = _compact_diagnostics(record)
        compacted.append(new_record)
    save_feature_records(compacted, out_path)
    return {
        "input": str(features_path),
        "out": str(out_path),
        "rows": len(compacted),
        "feature_dim": len(compacted[0]["feature_names"]),
    }


def run_online_feature_merge(
    *,
    labeled_inputs: list[tuple[str, Path]],
    out_path: Path,
    prefix_ids: bool = True,
) -> dict[str, Any]:
    """Merge compatible online feature files while making answer/question ids globally unique."""
    if len(labeled_inputs) < 2:
        raise ValueError("At least two labeled inputs are required for merge")
    merged: list[dict[str, Any]] = []
    expected_feature_names: list[str] | None = None
    summaries: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for source_label, path in labeled_inputs:
        if source_label in seen_labels:
            raise ValueError(f"Duplicate merge source label: {source_label}")
        seen_labels.add(source_label)
        records = load_feature_records(path)
        if not records:
            raise ValueError(f"Feature input is empty: {path}")
        feature_names = [str(name) for name in records[0]["feature_names"]]
        if expected_feature_names is None:
            expected_feature_names = feature_names
        elif feature_names != expected_feature_names:
            raise ValueError(f"Feature names do not match for merge input: {path}")
        for record in records:
            if [str(name) for name in record["feature_names"]] != feature_names:
                raise ValueError(f"All records must share feature_names order within {path}")
            merged.append(_merge_source_record(record, source_label=source_label, prefix_ids=prefix_ids))
        summaries.append({"source": source_label, "path": str(path), "rows": len(records)})
    save_feature_records(merged, out_path)
    return {
        "out": str(out_path),
        "rows": len(merged),
        "feature_dim": len(expected_feature_names or []),
        "prefix_ids": bool(prefix_ids),
        "inputs": summaries,
    }


def run_online_generation_text_filter(
    *,
    features_path: Path,
    generations_path: Path,
    out_path: Path,
    min_answer_words: int = 1,
    require_all: bool = False,
) -> dict[str, Any]:
    """Keep online answer groups whose final generated text meets a word-count threshold."""
    if min_answer_words < 0:
        raise ValueError("min_answer_words must be non-negative")
    records = load_feature_records(features_path)
    generation_lengths = _generation_word_counts(generations_path)
    groups = _group_record_indices(records)
    group_ids = set(groups)
    missing = sorted(group_ids - generation_lengths.keys())
    if require_all and missing:
        raise ValueError(f"Missing generation text for {len(missing)} feature groups; first missing id: {missing[0]}")
    kept_group_ids = {
        group_id for group_id in group_ids
        if generation_lengths.get(group_id, -1) >= min_answer_words
    }
    filtered = [record for record in records if _online_group_id(record) in kept_group_ids]
    if not filtered:
        raise ValueError("Generation text filter removed every feature group")
    save_feature_records(filtered, out_path)
    labels_by_group = {group_id: int(records[indices[0]]["label"]) for group_id, indices in groups.items()}
    positives = int(sum(labels_by_group[group_id] for group_id in kept_group_ids))
    return {
        "input": str(features_path),
        "generations": str(generations_path),
        "out": str(out_path),
        "min_answer_words": int(min_answer_words),
        "input_rows": len(records),
        "output_rows": len(filtered),
        "input_answers": len(group_ids),
        "output_answers": len(kept_group_ids),
        "removed_answers": len(group_ids) - len(kept_group_ids),
        "missing_generation_answers": len(missing),
        "output_positive_answers": positives,
        "output_negative_answers": int(len(kept_group_ids) - positives),
    }


def _generation_word_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            source_meta = payload.get("source_meta", {})
            keys = [
                payload.get("source_sample_id"),
                payload.get("id"),
                source_meta.get("generation_id") if isinstance(source_meta, dict) else None,
            ]
            word_count = len(str(payload.get("generated_answer") or "").strip().split())
            for key in keys:
                if key is not None:
                    counts[str(key)] = word_count
    return counts


def _split_units(records: list[dict[str, Any]], *, group_by: str) -> dict[str, list[int]]:
    units: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        units[_split_unit_id(record, group_by=group_by)].append(index)
    return dict(units)


def _split_unit_id(record: dict[str, Any], *, group_by: str) -> str:
    if group_by == "answer":
        return _online_group_id(record)
    return _online_question_group_id(record)


def _unit_label_bucket(records: list[dict[str, Any]], indices: list[int]) -> str:
    labels = sorted({int(records[index]["label"]) for index in indices})
    if len(labels) == 1:
        return str(labels[0])
    return "mixed"


def _compact_diagnostics(record: dict[str, Any]) -> dict[str, Any]:
    diagnostics = dict(record.get("diagnostics", {}))
    online = dict(diagnostics.get("online_generation", {}))
    scalars = dict(online.get("scalars", {}))
    step_index = int(online.get("step_index", scalars.get("step_index", 0)))
    prefix_fraction = float(scalars.get("prefix_fraction", 1.0))
    source_sample_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
    source_question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or source_sample_id)
    compact = {
        "online_generation": {
            "source_sample_id": source_sample_id,
            "source_question_id": source_question_id,
            "source_pair_id": online.get("source_pair_id"),
            "step_index": step_index,
            "scalars": {"prefix_fraction": prefix_fraction},
        }
    }
    for key in ("feature_selection", "online_trajectory_features", "shuffled_group_label"):
        if key in diagnostics:
            compact[key] = diagnostics[key]
    return compact


def _parse_labeled_inputs(values: list[str]) -> list[tuple[str, Path]]:
    labeled: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Merge input must use DATASET=PATH format: {value}")
        label, path = value.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"Merge input has an empty dataset label: {value}")
        labeled.append((label, Path(path)))
    return labeled


def _merge_source_record(record: dict[str, Any], *, source_label: str, prefix_ids: bool) -> dict[str, Any]:
    new_record = dict(record)
    original_dataset = str(record.get("dataset", ""))
    new_record["dataset"] = source_label
    if prefix_ids:
        new_record["id"] = _prefixed_id(source_label, str(record["id"]))
        if record.get("pair_id") is not None:
            new_record["pair_id"] = _prefixed_id(source_label, str(record["pair_id"]))

    diagnostics = dict(record.get("diagnostics", {}))
    online = dict(diagnostics.get("online_generation", {}))
    if prefix_ids:
        for key in ("source_sample_id", "source_question_id", "source_pair_id"):
            if online.get(key) is not None:
                online[key] = _prefixed_id(source_label, str(online[key]))
    diagnostics["online_generation"] = online
    diagnostics["pooled_source_dataset"] = {
        "source_label": source_label,
        "original_dataset": original_dataset,
        "prefix_ids": bool(prefix_ids),
    }
    new_record["diagnostics"] = diagnostics
    return new_record


def _prefixed_id(prefix: str, value: str) -> str:
    marker = f"{prefix}::"
    if value.startswith(marker):
        return value
    return f"{marker}{value}"


def _trajectory_feature_names(
    *,
    recent_window: int,
    time_axis: str = "fraction",
    token_checkpoints: list[int] | None = None,
) -> list[str]:
    slope_suffix = "_per_token" if time_axis == "step" else ""
    names = [
        f"online.traj.nll_slope{slope_suffix}",
        f"online.traj.entropy_slope{slope_suffix}",
        f"online.traj.margin_slope{slope_suffix}",
    ]
    for metric in ("nll", "entropy", "margin"):
        for stat in ("mean", "max", "std"):
            names.append(f"online.traj.recent{recent_window}_{metric}_{stat}")
    names.extend(
        [
            "online.traj.nll_spike_count",
            "online.traj.entropy_spike_count",
            "online.traj.top1_prob_drop",
            "online.traj.margin_collapse",
            "online.traj.cumulative_mean_nll",
        ]
    )
    boundaries: list[tuple[str, float]]
    if time_axis == "step":
        boundaries = [(f"online.traj.first{checkpoint}", float(checkpoint)) for checkpoint in token_checkpoints or []]
    else:
        boundaries = [(f"online.traj.early{int(horizon * 100)}", float(horizon)) for horizon in _TRAJECTORY_HORIZONS]
    for prefix, _ in boundaries:
        names.extend(
            [
                f"{prefix}_nll_mean",
                f"{prefix}_nll_max",
                f"{prefix}_entropy_mean",
                f"{prefix}_entropy_max",
                f"{prefix}_margin_mean",
                f"{prefix}_margin_min",
            ]
        )
    return names


def _trajectory_values(
    *,
    records: list[dict[str, Any]],
    history_indices: list[int],
    current_index: int,
    name_to_index: dict[str, int],
    recent_window: int,
    time_axis: str = "fraction",
    token_checkpoints: list[int] | None = None,
) -> np.ndarray:
    history = [_row_values(records[index], name_to_index) for index in history_indices]
    current = _row_values(records[current_index], name_to_index)
    recent = history[-recent_window:]
    nll = np.asarray([row["last_token_nll"] for row in history], dtype=np.float64)
    entropy = np.asarray([row["last_token_entropy"] for row in history], dtype=np.float64)
    margin = np.asarray([row["last_margin"] for row in history], dtype=np.float64)
    time_values = np.asarray(
        [row["generated_token_count"] if time_axis == "step" else row["prefix_fraction"] for row in history],
        dtype=np.float64,
    )
    recent_nll = np.asarray([row["last_token_nll"] for row in recent], dtype=np.float64)
    recent_entropy = np.asarray([row["last_token_entropy"] for row in recent], dtype=np.float64)
    recent_margin = np.asarray([row["last_margin"] for row in recent], dtype=np.float64)

    values = [
        _slope(time_values, nll),
        _slope(time_values, entropy),
        _slope(time_values, margin),
        float(recent_nll.mean()),
        float(recent_nll.max()),
        float(recent_nll.std()),
        float(recent_entropy.mean()),
        float(recent_entropy.max()),
        float(recent_entropy.std()),
        float(recent_margin.mean()),
        float(recent_margin.max()),
        float(recent_margin.std()),
        _spike_count(nll),
        _spike_count(entropy),
        max(0.0, float(max(row["last_top1_prob"] for row in history) - current["last_top1_prob"])),
        max(0.0, float(max(row["last_margin"] for row in history) - current["last_margin"])),
        float(current["mean_token_nll"] * current["generated_token_count"]),
    ]
    boundaries = [float(value) for value in (token_checkpoints or [])] if time_axis == "step" else _TRAJECTORY_HORIZONS
    for boundary in boundaries:
        key = "generated_token_count" if time_axis == "step" else "prefix_fraction"
        bounded = [row for row in history if row[key] <= boundary + 1e-12] or [history[0]]
        horizon_nll = np.asarray([row["last_token_nll"] for row in bounded], dtype=np.float64)
        horizon_entropy = np.asarray([row["last_token_entropy"] for row in bounded], dtype=np.float64)
        horizon_margin = np.asarray([row["last_margin"] for row in bounded], dtype=np.float64)
        values.extend(
            [
                float(horizon_nll.mean()),
                float(horizon_nll.max()),
                float(horizon_entropy.mean()),
                float(horizon_entropy.max()),
                float(horizon_margin.mean()),
                float(horizon_margin.min()),
            ]
        )
    vector = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise ValueError("Online trajectory feature vector contains NaN or infinite values")
    return vector


def _required_feature_indices(feature_names: list[str]) -> dict[str, int]:
    positions = {name: index for index, name in enumerate(feature_names)}
    missing = [name for name in _BASE_FEATURES.values() if name not in positions]
    if missing:
        raise ValueError(f"Online feature file is missing required scalar features: {missing}")
    return {key: positions[name] for key, name in _BASE_FEATURES.items()}


def _row_values(record: dict[str, Any], name_to_index: dict[str, int]) -> dict[str, float]:
    vector = np.asarray(record["feature_vector"], dtype=np.float64)
    return {key: float(vector[index]) for key, index in name_to_index.items()}


def _group_record_indices(records: list[dict[str, Any]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[_online_group_id(record)].append(index)
    return dict(groups)


def _online_group_id(record: dict[str, Any]) -> str:
    online = dict(record.get("diagnostics", {}).get("online_generation", {}))
    return str(online.get("source_sample_id") or record.get("pair_id") or record["id"])


def _online_question_group_id(record: dict[str, Any]) -> str:
    online = dict(record.get("diagnostics", {}).get("online_generation", {}))
    answer_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
    return str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or answer_id)


def _load_generation_lookup(path: Path) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            generation_id = str(row.get("id") or row.get("source_sample_id") or "")
            if not generation_id:
                raise ValueError(f"Generation row in {path} has no id")
            if generation_id in lookup:
                raise ValueError(f"Duplicate generation id in {path}: {generation_id}")
            lookup[generation_id] = row
    return lookup


def _final_answer(record: dict[str, Any]) -> str:
    online = dict(record.get("diagnostics", {}).get("online_generation", {}))
    return str(online.get("final_generated_answer") or "")


def _normalized_visible_text(value: str) -> str:
    return " ".join(str(value).strip().split()).casefold()


def _prefix_text(record: dict[str, Any]) -> str:
    online = dict(record.get("diagnostics", {}).get("online_generation", {}))
    return str(online.get("prefix_text") or "")


def _resolve_effective_end_step(
    records: list[dict[str, Any]],
    ordered_indices: list[int],
    final_answer: str,
) -> tuple[int, str]:
    target = _normalized_visible_text(final_answer)
    if not target:
        for position, index in enumerate(ordered_indices, start=1):
            online = dict(records[index].get("diagnostics", {}).get("online_generation", {}))
            if bool(online.get("generated_eos")):
                return position, "empty_eos"
        return 1, "fallback_empty_first_step"

    normalized_prefixes = [_normalized_visible_text(_prefix_text(records[index])) for index in ordered_indices]
    exact = [position for position, prefix in enumerate(normalized_prefixes, start=1) if prefix == target]
    if exact:
        return exact[0], "exact_visible_text"

    compatible = [
        position
        for position, prefix in enumerate(normalized_prefixes, start=1)
        if prefix and (target.startswith(prefix) or prefix.startswith(target))
    ]
    if compatible:
        return max(compatible), "fallback_longest_compatible_prefix"
    return len(ordered_indices), "fallback_last_captured_step"


def _with_effective_time(
    record: dict[str, Any],
    *,
    effective_answer_tokens: int,
    alignment_status: str,
    final_answer: str,
) -> dict[str, Any]:
    new_record = dict(record)
    names = [str(name) for name in record["feature_names"]]
    vector = np.asarray(record["feature_vector"], dtype=np.float64).copy()
    positions = {name: index for index, name in enumerate(names)}
    prefix_index = positions.get("online.prefix_fraction")
    step_index = positions.get("online.step_index")
    if prefix_index is None or step_index is None:
        raise ValueError("Effective-time alignment requires online.step_index and online.prefix_fraction")
    step = int(round(float(vector[step_index])))
    budget_fraction = float(vector[prefix_index])
    effective_fraction = float(min(1.0, step / max(effective_answer_tokens, 1)))
    vector[prefix_index] = effective_fraction

    diagnostics = dict(record.get("diagnostics", {}))
    online = dict(diagnostics.get("online_generation", {}))
    scalars = dict(online.get("scalars", {}))
    scalars["budget_prefix_fraction"] = budget_fraction
    scalars["prefix_fraction"] = effective_fraction
    scalars["effective_prefix_fraction"] = effective_fraction
    scalars["effective_answer_tokens"] = float(effective_answer_tokens)
    scalars["is_unfinished"] = 1.0 if step < effective_answer_tokens else 0.0
    online["scalars"] = scalars
    online["effective_time"] = {
        "effective_answer_tokens": int(effective_answer_tokens),
        "effective_step": step,
        "effective_prefix_fraction": effective_fraction,
        "budget_prefix_fraction": budget_fraction,
        "is_unfinished": bool(step < effective_answer_tokens),
        "lead_tokens": int(max(0, effective_answer_tokens - step)),
        "alignment_status": alignment_status,
        "final_visible_answer": final_answer,
    }
    diagnostics["online_generation"] = online
    new_record["feature_vector"] = vector
    new_record["diagnostics"] = diagnostics
    return new_record


def _sort_key(record: dict[str, Any]) -> tuple[int, float]:
    online = dict(record.get("diagnostics", {}).get("online_generation", {}))
    scalars = dict(online.get("scalars", {}))
    return (
        int(online.get("step_index", scalars.get("step_index", 0))),
        float(scalars.get("prefix_fraction", 1.0)),
    )


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.std(x) < 1e-12:
        return 0.0
    return float(np.polyfit(x, y, deg=1)[0])


def _spike_count(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    threshold = float(values.mean() + values.std())
    return float(np.sum(values > threshold))
