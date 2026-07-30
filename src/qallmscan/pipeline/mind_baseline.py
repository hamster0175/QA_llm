"""Feature extraction, training, and online scoring for the exact MIND baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.baselines.mind import build_mind_classifier, mind_prefix_vectors
from qallmscan.config import load_config
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.pipeline.online_generation_features import _format_prompt
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.pipeline.online_feature_transforms import (
    _group_record_indices,
    _resolve_effective_end_step,
    _sort_key,
)
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger
from qallmscan.utils.seed import set_global_seed

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the exact MIND hidden-vector baseline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract-pseudo-features")
    extract.add_argument("--config", required=True)
    extract.add_argument("--pairs", required=True)
    extract.add_argument("--out", required=True)
    extract.add_argument("--device", default="auto")
    extract.add_argument("--dtype", default="auto")
    extract.add_argument("--batch-size", type=int, default=2)
    extract.add_argument("--variant", default="official_layer_mean_last_token")
    extract.add_argument("--limit", type=int, default=None)

    train = subparsers.add_parser("train")
    train.add_argument("--train", required=True)
    train.add_argument(
        "--train-extra",
        nargs="*",
        default=[],
        help="Additional pseudo-feature files concatenated with --train before fitting.",
    )
    train.add_argument("--valid", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--device", default="auto")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--lr", type=float, default=5e-4)
    train.add_argument("--weight-decay", type=float, default=1e-5)
    train.add_argument("--dropout", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)

    score = subparsers.add_parser("score-qa")
    score.add_argument("--config", required=True)
    score.add_argument("--checkpoint", required=True)
    score.add_argument("--additional-checkpoints", nargs="*", default=[])
    score.add_argument("--generations", required=True)
    score.add_argument(
        "--online-features",
        default=None,
        help="Original online feature file containing exact generated_token_ids for faithful replay.",
    )
    score.add_argument("--out", required=True)
    score.add_argument("--device", default="auto")
    score.add_argument("--dtype", default="auto")
    score.add_argument("--batch-size", type=int, default=2)
    score.add_argument("--prompt-style", choices=["qa", "instruction", "chat"], default="qa")
    score.add_argument("--variant", default=None)
    score.add_argument("--limit", type=int, default=None)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--scores", required=True)
    analyze.add_argument("--calibration-scores", required=True)
    analyze.add_argument("--out", required=True)
    analyze.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    analyze.add_argument("--fixed-fprs", nargs="*", type=float, default=[0.05, 0.1, 0.2])
    analyze.add_argument(
        "--score-key",
        default="score",
        help="Step score field to analyze; use seed_<n> for a retained individual MIND seed.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    if args.command == "extract-pseudo-features":
        run_mind_pseudo_feature_extraction(
            config_path=Path(args.config),
            pairs_path=Path(args.pairs),
            out_path=Path(args.out),
            requested_device=args.device,
            dtype=args.dtype,
            batch_size=args.batch_size,
            variant=args.variant,
            limit=args.limit,
        )
    elif args.command == "train":
        run_mind_training(
            train_path=Path(args.train),
            train_extra_paths=[Path(path) for path in args.train_extra],
            valid_path=Path(args.valid),
            out_path=Path(args.out),
            requested_device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            seed=args.seed,
        )
    elif args.command == "score-qa":
        run_mind_qa_scoring(
            config_path=Path(args.config),
            checkpoint_path=Path(args.checkpoint),
            additional_checkpoint_paths=[Path(path) for path in args.additional_checkpoints],
            generations_path=Path(args.generations),
            online_features_path=Path(args.online_features) if args.online_features else None,
            out_path=Path(args.out),
            requested_device=args.device,
            dtype=args.dtype,
            batch_size=args.batch_size,
            prompt_style=args.prompt_style,
            variant=args.variant,
            limit=args.limit,
        )
    else:
        run_mind_score_analysis(
            scores_path=Path(args.scores),
            calibration_scores_path=Path(args.calibration_scores),
            out_path=Path(args.out),
            token_checkpoints=args.token_checkpoints,
            fixed_fprs=args.fixed_fprs,
            score_key=args.score_key,
        )
    return 0


def run_mind_pseudo_feature_extraction(
    *,
    config_path: Path,
    pairs_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    dtype: str = "auto",
    batch_size: int = 2,
    variant: str = "official_layer_mean_last_token",
    limit: int | None = None,
) -> dict[str, Any]:
    rows = _load_jsonl(pairs_path, limit=limit)
    examples = []
    for row in rows:
        examples.append((str(row.get("prompt") or ""), str(row["right_text"]), 0, str(row.get("id") or "")))
        examples.append((str(row.get("prompt") or ""), str(row["hallu_text"]), 1, str(row.get("id") or "")))
    runtime = _load_runtime(config_path, requested_device=requested_device, dtype=dtype)
    features: list[np.ndarray] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        prepared = [_prepare_prompt_answer(prompt, text, runtime["tokenizer"]) for prompt, text, _, _ in batch]
        vectors = _mind_vectors_for_batch(prepared, runtime=runtime, variant=variant, final_only=True)
        features.extend(np.asarray(vectors, dtype=np.float16))
        labels.extend(label for _, _, label, _ in batch)
        pair_ids.extend(pair_id for _, _, _, pair_id in batch)
        if start == 0 or start + len(batch) == len(examples) or (start // batch_size + 1) % 25 == 0:
            LOGGER.info("MIND pseudo features %d-%d/%d", start + 1, start + len(batch), len(examples))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        features=np.asarray(features, dtype=np.float16),
        labels=np.asarray(labels, dtype=np.int64),
        pair_ids=np.asarray(pair_ids, dtype=object),
        variant=np.asarray(variant),
    )
    return {"pairs": len(rows), "examples": len(examples), "input_dim": int(np.asarray(features[0]).size), "out": str(out_path)}


def run_mind_training(
    *,
    train_path: Path,
    train_extra_paths: list[Path] | None = None,
    valid_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 1e-5,
    dropout: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    torch = _require_torch()
    set_global_seed(seed)
    device = torch.device(resolve_device(requested_device))
    train_files = [np.load(train_path, allow_pickle=True)]
    train_files.extend(np.load(path, allow_pickle=True) for path in (train_extra_paths or []))
    valid = np.load(valid_path, allow_pickle=True)
    train_features = [item["features"].astype(np.float32) for item in train_files]
    train_labels = [item["labels"].astype(np.int64) for item in train_files]
    input_dims = {int(features.shape[1]) for features in train_features if features.ndim == 2}
    variants = {
        str(item["variant"].item()) if "variant" in item.files else "official_layer_mean_last_token"
        for item in train_files
    }
    if len(input_dims) != 1 or len(variants) != 1:
        raise ValueError("All MIND training files must have matching input dimensions and variants")
    train_x = torch.tensor(np.concatenate(train_features, axis=0))
    train_y = torch.tensor(np.concatenate(train_labels, axis=0))
    valid_x = torch.tensor(valid["features"].astype(np.float32), device=device)
    valid_y = torch.tensor(valid["labels"].astype(np.int64), device=device)
    if train_x.ndim != 2 or valid_x.ndim != 2 or train_x.shape[1] != valid_x.shape[1]:
        raise ValueError("MIND train/valid feature matrices must be rank-2 with matching input dimensions")
    variant = variants.pop()
    model = build_mind_classifier(int(train_x.shape[1]), dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    counts = torch.bincount(train_y, minlength=2).float()
    weights = (1.0 - counts / counts.sum()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    best_accuracy = -1.0
    best_state = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model(valid_x).argmax(dim=1)
            accuracy = float((prediction == valid_y).float().mean().item())
        LOGGER.info("MIND epoch %d/%d valid_accuracy=%.4f", epoch, epochs, accuracy)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "input_dim": int(train_x.shape[1]),
            "variant": variant,
            "dropout": float(dropout),
            "best_valid_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "seed": seed,
            "train_files": [str(train_path), *[str(path) for path in (train_extra_paths or [])]],
            "valid_file": str(valid_path),
            "num_train_examples": int(train_x.shape[0]),
            "num_valid_examples": int(valid_x.shape[0]),
        },
        out_path,
    )
    return {"best_valid_accuracy": best_accuracy, "best_epoch": best_epoch, "out": str(out_path)}


def run_mind_qa_scoring(
    *,
    config_path: Path,
    checkpoint_path: Path,
    additional_checkpoint_paths: list[Path] | None = None,
    generations_path: Path,
    online_features_path: Path | None = None,
    out_path: Path,
    requested_device: str = "auto",
    dtype: str = "auto",
    batch_size: int = 2,
    prompt_style: str = "qa",
    variant: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    torch = _require_torch()
    runtime = _load_runtime(config_path, requested_device=requested_device, dtype=dtype)
    checkpoint_paths = [checkpoint_path, *(additional_checkpoint_paths or [])]
    loaded = [torch.load(path, map_location=runtime["device"]) for path in checkpoint_paths]
    resolved_variant = str(variant or loaded[0].get("variant") or "official_layer_mean_last_token")
    classifiers: list[tuple[str, Any]] = []
    for path, checkpoint in zip(checkpoint_paths, loaded):
        checkpoint_variant = str(checkpoint.get("variant") or "official_layer_mean_last_token")
        if checkpoint_variant != resolved_variant or int(checkpoint["input_dim"]) != int(loaded[0]["input_dim"]):
            raise ValueError("All MIND checkpoints must have matching variants and input dimensions")
        classifier = build_mind_classifier(
            int(checkpoint["input_dim"]), dropout=float(checkpoint.get("dropout", 0.2))
        )
        classifier.load_state_dict(checkpoint["model_state_dict"])
        classifier.to(runtime["device"]).eval()
        label = f"seed_{int(checkpoint.get('seed', 0))}" if "seed" in checkpoint else path.stem
        classifiers.append((label, classifier))
    rows = _load_jsonl(generations_path, limit=limit)
    exact_token_ids = _load_exact_answer_token_ids(online_features_path, rows) if online_features_path else {}
    outputs: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prepared = []
        for row in batch:
            prompt = _format_prompt(str(row.get("question") or ""), prompt_style=prompt_style, tokenizer=runtime["tokenizer"])
            generation_id = str(row.get("id") or row.get("source_sample_id") or "")
            if generation_id in exact_token_ids:
                prepared.append(_prepare_prompt_token_ids(prompt, exact_token_ids[generation_id], runtime["tokenizer"]))
            else:
                prepared.append(_prepare_prompt_answer(prompt, str(row.get("generated_answer") or ""), runtime["tokenizer"]))
        vectors_by_answer = _mind_vectors_for_batch(prepared, runtime=runtime, variant=resolved_variant, final_only=False)
        for row, vectors in zip(batch, vectors_by_answer):
            with torch.no_grad():
                per_classifier = {
                    label: torch.softmax(classifier(vectors.to(runtime["device"])), dim=1)[:, 1]
                    .detach()
                    .cpu()
                    .numpy()
                    for label, classifier in classifiers
                }
            scores = np.mean(np.stack(list(per_classifier.values()), axis=0), axis=0)
            api_judge = row.get("api_judge") if isinstance(row.get("api_judge"), dict) else {}
            source_meta = row.get("source_meta") if isinstance(row.get("source_meta"), dict) else {}
            outputs.append(
                {
                    "id": str(row.get("id") or row.get("source_sample_id")),
                    "source_question_id": str(source_meta.get("source_question_id") or row.get("source_pair_id") or row.get("id")),
                    "label": 0 if bool(api_judge.get("correct", False)) else 1,
                    "effective_answer_tokens": int(len(scores)),
                    "score_aggregation": "mean_across_checkpoints",
                    "checkpoint_labels": list(per_classifier),
                    "steps": [
                        {
                            "step_index": index + 1,
                            "score": float(score),
                            "scores_by_checkpoint": {
                                label: float(values[index]) for label, values in per_classifier.items()
                            },
                            "lead_tokens": int(len(scores) - index - 1),
                        }
                        for index, score in enumerate(scores)
                    ],
                }
            )
        batch_number = start // batch_size + 1
        if start == 0 or start + len(batch) == len(rows) or batch_number % 25 == 0:
            LOGGER.info("MIND QA scores %d-%d/%d", start + 1, start + len(batch), len(rows))
    _write_jsonl(out_path, outputs)
    return {
        "answers": len(outputs),
        "variant": resolved_variant,
        "checkpoint_labels": [label for label, _ in classifiers],
        "out": str(out_path),
    }


def _load_exact_answer_token_ids(
    features_path: Path, generation_rows: list[dict[str, Any]]
) -> dict[str, list[int]]:
    """Recover the exact model-generated token sequence up to the judged answer boundary."""
    records = load_feature_records(features_path)
    generations = {
        str(row.get("id") or row.get("source_sample_id") or ""): row for row in generation_rows
    }
    result: dict[str, list[int]] = {}
    for group_id, indices in _group_record_indices(records).items():
        generation = generations.get(group_id)
        if generation is None:
            continue
        ordered = sorted(indices, key=lambda index: _sort_key(records[index]))
        end_step, status = _resolve_effective_end_step(
            records, ordered, str(generation.get("generated_answer") or "")
        )
        if status.startswith("fallback"):
            raise ValueError(f"Exact MIND replay could not align visible answer for {group_id}: {status}")
        online = dict(records[ordered[end_step - 1]].get("diagnostics", {}).get("online_generation", {}))
        token_ids = [int(value) for value in online.get("generated_token_ids", [])]
        if len(token_ids) < end_step:
            raise ValueError(f"Online feature group {group_id} does not contain exact generated_token_ids")
        result[group_id] = token_ids[:end_step]
    missing = sorted(set(generations) - set(result))
    if missing:
        raise ValueError(f"Exact generated token ids are missing for {len(missing)} answers; first: {missing[0]}")
    return result


def run_mind_score_analysis(
    *,
    scores_path: Path,
    calibration_scores_path: Path,
    out_path: Path,
    token_checkpoints: list[int],
    fixed_fprs: list[float],
    score_key: str = "score",
) -> dict[str, Any]:
    from qallmscan.analysis.online_generation_analysis import (
        _AGGREGATORS,
        _EARLY_AGGREGATORS,
        _fixed_fpr_token_alert_metrics,
        _metrics_for_groups,
        _metrics_for_groups_at_token_checkpoint,
    )

    groups = _mind_score_groups(_load_jsonl(scores_path), score_key=score_key)
    calibration = _mind_score_groups(_load_jsonl(calibration_scores_path), score_key=score_key)
    checkpoints = sorted({int(value) for value in token_checkpoints})
    result = {
        "scores": str(scores_path),
        "calibration_scores": str(calibration_scores_path),
        "num_answers": len(groups),
        "score_key": score_key,
        "answer_level": {name: _metrics_for_groups(groups, reducer) for name, reducer in _AGGREGATORS.items()},
        "token_checkpoint_metrics": {
            str(checkpoint): {
                name: _metrics_for_groups_at_token_checkpoint(groups, reducer, checkpoint=checkpoint)
                for name, reducer in _EARLY_AGGREGATORS.items()
            }
            for checkpoint in checkpoints
            if any(int(group["effective_answer_tokens"]) > checkpoint for group in groups.values())
        },
        "fixed_token_alerts": {
            str(checkpoint): {
                f"{fpr:.2f}": _fixed_fpr_token_alert_metrics(
                    groups,
                    target_fpr=float(fpr),
                    checkpoint=checkpoint,
                    calibration_groups=calibration,
                )
                for fpr in fixed_fprs
            }
            for checkpoint in checkpoints
            if any(int(group["effective_answer_tokens"]) > checkpoint for group in groups.values())
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _mind_vectors_for_batch(
    prepared: list[dict[str, Any]],
    *,
    runtime: dict[str, Any],
    variant: str,
    final_only: bool,
) -> list[Any] | np.ndarray:
    torch = _require_torch()
    max_len = max(len(item["full_ids"]) for item in prepared)
    pad_id = int(runtime["tokenizer"].pad_token_id)
    ids = [item["full_ids"] + [pad_id] * (max_len - len(item["full_ids"])) for item in prepared]
    masks = [[1] * len(item["full_ids"]) + [0] * (max_len - len(item["full_ids"])) for item in prepared]
    with torch.no_grad():
        output = runtime["model"](
            input_ids=torch.tensor(ids, dtype=torch.long, device=runtime["device"]),
            attention_mask=torch.tensor(masks, dtype=torch.long, device=runtime["device"]),
            output_hidden_states=True,
            use_cache=False,
        )
    vectors = []
    for batch_index, item in enumerate(prepared):
        positions = list(range(item["prompt_len"], item["prompt_len"] + len(item["answer_ids"])))
        value = mind_prefix_vectors(output.hidden_states, batch_index=batch_index, answer_positions=positions, variant=variant)
        vectors.append(value[-1].detach().cpu().numpy() if final_only else value.detach().cpu())
    return np.asarray(vectors, dtype=np.float32) if final_only else vectors


def _prepare_prompt_answer(prompt: str, answer: str, tokenizer: Any) -> dict[str, Any]:
    prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids if prompt else []
    if prompt:
        answer_ids = tokenizer(" " + answer.strip(), add_special_tokens=False).input_ids
    else:
        full = tokenizer(answer.strip(), add_special_tokens=True).input_ids
        special_prefix = 1 if full and full[0] in set(getattr(tokenizer, "all_special_ids", [])) else 0
        prompt_ids = full[:special_prefix]
        answer_ids = full[special_prefix:]
    if not answer_ids:
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is None:
            raise ValueError("Cannot score an empty answer without tokenizer.eos_token_id")
        answer_ids = [int(eos)]
    return {"prompt_len": len(prompt_ids), "answer_ids": list(answer_ids), "full_ids": list(prompt_ids) + list(answer_ids)}


def _prepare_prompt_token_ids(prompt: str, answer_ids: list[int], tokenizer: Any) -> dict[str, Any]:
    prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids if prompt else []
    resolved = [int(value) for value in answer_ids]
    if not resolved:
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is None:
            raise ValueError("Cannot score an empty answer without tokenizer.eos_token_id")
        resolved = [int(eos)]
    return {"prompt_len": len(prompt_ids), "answer_ids": resolved, "full_ids": list(prompt_ids) + resolved}


def _load_runtime(config_path: Path, *, requested_device: str, dtype: str) -> dict[str, Any]:
    config = load_config(config_path)
    device = resolve_device(requested_device)
    tokenizer = load_tokenizer(config.model_name, local_files_only=bool(config.detector_config.get("local_files_only", False)))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    model = load_causal_lm(
        model_name=config.model_name,
        device=device,
        dtype=dtype,
        attn_implementation=config.detector_config.get("attn_implementation"),
        local_files_only=bool(config.detector_config.get("local_files_only", False)),
    )
    model.eval()
    return {"config": config, "device": device, "tokenizer": tokenizer, "model": model}


def _mind_score_groups(rows: list[dict[str, Any]], *, score_key: str = "score") -> dict[str, dict[str, Any]]:
    groups = {}
    for row in rows:
        steps = [
            {
                "step_index": int(step["step_index"]),
                "score": float(
                    step["score"]
                    if score_key == "score"
                    else dict(step.get("scores_by_checkpoint", {}))[score_key]
                ),
                "prefix_fraction": float(step["step_index"] / max(int(row["effective_answer_tokens"]), 1)),
                "lead_tokens": float(step.get("lead_tokens", int(row["effective_answer_tokens"]) - int(step["step_index"]))),
            }
            for step in row["steps"]
        ]
        groups[str(row["id"])] = {
            "label": int(row["label"]),
            "question_group_id": str(row.get("source_question_id") or row["id"]),
            "effective_answer_tokens": int(row["effective_answer_tokens"]),
            "steps": steps,
        }
    return groups


def _load_jsonl(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _require_torch() -> Any:
    import torch  # type: ignore

    return torch


if __name__ == "__main__":
    raise SystemExit(main())
