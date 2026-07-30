"""Horizon-aware answer-level training for online hallucination early warning."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.config import load_config
from qallmscan.detectors.mlp import infer_input_dim_from_records
from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores, find_best_accuracy_threshold, find_best_f1_threshold
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.pipeline.train_detector import (
    _build_detector,
    _fit_feature_scaler,
    _records_to_tensors,
    _require_torch,
    _resolve_detector_model_config,
    _resolve_detector_type,
    _save_checkpoint,
)
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger
from qallmscan.utils.seed import set_global_seed

LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class OnlineAnswerGroup:
    """One generated answer represented by its captured prefix-step rows."""

    group_id: str
    label: int
    indices: list[int]
    step_indices: list[int]
    prefix_fractions: list[float]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for horizon-aware online detector training."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.train_horizon_detector",
        description="Train an online detector with answer-level horizon aggregation losses.",
    )
    parser.add_argument("--config", required=True, help="Detector YAML config.")
    parser.add_argument("--features", required=True, help="Train online feature file.")
    parser.add_argument("--dev", required=True, help="Dev online feature file.")
    parser.add_argument("--out", required=True, help="Output detector checkpoint.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--horizons", nargs="*", type=float, default=None)
    parser.add_argument("--horizon-weights", nargs="*", type=float, default=None)
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=None)
    parser.add_argument("--checkpoint-weights", nargs="*", type=float, default=None)
    parser.add_argument("--aggregator", choices=["topk_mean", "max", "mean", "last"], default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--monotonic-weight", type=float, default=None)
    parser.add_argument("--step-loss-weight", type=float, default=None)
    parser.add_argument("--alert-ranking-weight", type=float, default=None)
    parser.add_argument("--alert-ranking-margin", type=float, default=None)
    parser.add_argument("--alert-ranking-horizons", nargs="*", type=float, default=None)
    parser.add_argument("--alert-negative-fraction", type=float, default=None)
    parser.add_argument("--alert-aggregator", choices=["max", "topk_mean", "mean", "last"], default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run horizon-aware training from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    run_horizon_training(
        config_path=Path(args.config),
        train_features_path=Path(args.features),
        dev_features_path=Path(args.dev),
        out_path=Path(args.out),
        requested_device=args.device,
        horizons=args.horizons,
        horizon_weights=args.horizon_weights,
        token_checkpoints=args.token_checkpoints,
        checkpoint_weights=args.checkpoint_weights,
        aggregator=args.aggregator,
        top_k=args.top_k,
        monotonic_weight=args.monotonic_weight,
        step_loss_weight=args.step_loss_weight,
        alert_ranking_weight=args.alert_ranking_weight,
        alert_ranking_margin=args.alert_ranking_margin,
        alert_ranking_horizons=args.alert_ranking_horizons,
        alert_negative_fraction=args.alert_negative_fraction,
        alert_aggregator=args.alert_aggregator,
    )
    return 0


def run_horizon_training(
    *,
    config_path: Path,
    train_features_path: Path,
    dev_features_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    horizons: list[float] | None = None,
    horizon_weights: list[float] | None = None,
    token_checkpoints: list[int] | None = None,
    checkpoint_weights: list[float] | None = None,
    aggregator: str | None = None,
    top_k: int | None = None,
    monotonic_weight: float | None = None,
    step_loss_weight: float | None = None,
    alert_ranking_weight: float | None = None,
    alert_ranking_margin: float | None = None,
    alert_ranking_horizons: list[float] | None = None,
    alert_negative_fraction: float | None = None,
    alert_aggregator: str | None = None,
) -> dict[str, Any]:
    """Train a prefix scorer using answer-level horizon losses."""
    torch = _require_torch()
    config = load_config(config_path)
    set_global_seed(config.seed)
    device = torch.device(resolve_device(requested_device))

    train_records = load_feature_records(train_features_path)
    dev_records = load_feature_records(dev_features_path)
    _validate_feature_names(train_records, dev_records)

    horizon_cfg = dict(config.detector_config.get("horizon_training", {}))
    horizons = _normalize_horizons(_resolve_optional(horizons, horizon_cfg.get("horizons"), [0.25, 0.5, 0.75, 1.0]))
    weights = _normalize_horizon_weights(horizons, _resolve_optional(horizon_weights, horizon_cfg.get("horizon_weights"), None))
    token_checkpoints = _normalize_token_checkpoints(
        _resolve_optional(token_checkpoints, horizon_cfg.get("token_checkpoints"), [])
    )
    checkpoint_weights = _normalize_checkpoint_weights(
        token_checkpoints,
        _resolve_optional(checkpoint_weights, horizon_cfg.get("checkpoint_weights"), None),
    )
    aggregator = str(_resolve_optional(aggregator, horizon_cfg.get("aggregator"), "mean"))
    top_k = int(_resolve_optional(top_k, horizon_cfg.get("top_k"), 3))
    monotonic_weight = float(_resolve_optional(monotonic_weight, horizon_cfg.get("monotonic_weight"), 0.05))
    step_loss_weight = float(_resolve_optional(step_loss_weight, horizon_cfg.get("step_loss_weight"), 1.0))
    alert_ranking_weight = float(_resolve_optional(alert_ranking_weight, horizon_cfg.get("alert_ranking_weight"), 0.0))
    alert_ranking_margin = float(_resolve_optional(alert_ranking_margin, horizon_cfg.get("alert_ranking_margin"), 0.05))
    alert_ranking_horizons = _normalize_horizons(
        _resolve_optional(alert_ranking_horizons, horizon_cfg.get("alert_ranking_horizons"), [0.25, 0.5])
    )
    alert_negative_fraction = float(_resolve_optional(alert_negative_fraction, horizon_cfg.get("alert_negative_fraction"), 0.1))
    alert_aggregator = str(_resolve_optional(alert_aggregator, horizon_cfg.get("alert_aggregator"), "max"))
    if aggregator not in {"topk_mean", "max", "mean", "last"}:
        raise ValueError("aggregator must be one of: topk_mean, max, mean, last")
    if alert_aggregator not in {"topk_mean", "max", "mean", "last"}:
        raise ValueError("alert_aggregator must be one of: topk_mean, max, mean, last")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if alert_negative_fraction <= 0 or alert_negative_fraction > 1:
        raise ValueError("alert_negative_fraction must be in the interval (0, 1]")

    train_groups = group_online_answer_records(train_records)
    dev_groups = group_online_answer_records(dev_records)
    detector_type = _resolve_detector_type(config.detector_config)
    model_cfg = _resolve_detector_model_config(config.detector_config, detector_type)
    model = _build_detector(
        detector_type=detector_type,
        input_dim=infer_input_dim_from_records(train_records),
        model_cfg=model_cfg,
    ).to(device)

    feature_scaler = _fit_feature_scaler(train_records, config.detector_config)
    train_tensors = _records_to_tensors(train_records, device=device, torch=torch, feature_scaler=feature_scaler)
    dev_tensors = _records_to_tensors(dev_records, device=device, torch=torch, feature_scaler=feature_scaler)
    class_weight = _resolve_horizon_class_weight(
        value=_resolve_optional(None, horizon_cfg.get("class_weight"), model_cfg.get("class_weight", 1.0)),
        groups=train_groups,
    )
    lr = float(model_cfg.get("lr", 1e-3))
    epochs = int(model_cfg.get("epochs", 20))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    token_loss_plan = (
        _build_token_loss_plan(groups=train_groups, token_checkpoints=token_checkpoints, device=device, torch=torch)
        if token_checkpoints
        else None
    )

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(train_tensors["features"])
        scores = torch.sigmoid(logits)
        common_loss_args = {
            "scores": scores,
            "labels": train_tensors["labels"],
            "groups": train_groups,
            "aggregator": aggregator,
            "top_k": top_k,
            "monotonic_weight": monotonic_weight,
            "step_loss_weight": step_loss_weight,
            "alert_ranking_weight": alert_ranking_weight,
            "alert_ranking_margin": alert_ranking_margin,
            "alert_negative_fraction": alert_negative_fraction,
            "alert_aggregator": alert_aggregator,
            "class_weight": class_weight,
            "torch": torch,
        }
        if token_checkpoints:
            loss = _token_checkpoint_answer_loss(
                **common_loss_args,
                token_checkpoints=token_checkpoints,
                checkpoint_weights=checkpoint_weights,
                token_loss_plan=token_loss_plan,
            )
        else:
            loss = _horizon_answer_loss(
                **common_loss_args,
                horizons=horizons,
                horizon_weights=weights,
                alert_ranking_horizons=alert_ranking_horizons,
            )
        loss.backward()
        optimizer.step()
        LOGGER.info("Epoch %d/%d - horizon_loss=%.6f", epoch + 1, epochs, float(loss.detach().cpu().item()))

    metrics, best_threshold, best_accuracy_threshold = evaluate_horizon_detector(
        model=model,
        tensors=dev_tensors,
        records=dev_records,
        groups=dev_groups,
        horizons=horizons,
        aggregator=aggregator,
        top_k=top_k,
        token_checkpoints=token_checkpoints,
        torch=torch,
    )
    config_payload = config.to_dict()
    config_payload["horizon_training"] = {
        "horizons": horizons,
        "horizon_weights": weights,
        "aggregator": aggregator,
        "top_k": int(top_k),
        "monotonic_weight": float(monotonic_weight),
        "step_loss_weight": float(step_loss_weight),
        "alert_ranking_weight": float(alert_ranking_weight),
        "alert_ranking_margin": float(alert_ranking_margin),
        "alert_ranking_horizons": alert_ranking_horizons,
        "alert_negative_fraction": float(alert_negative_fraction),
        "alert_aggregator": alert_aggregator,
        "class_weight": horizon_cfg.get("class_weight", model_cfg.get("class_weight", 1.0)),
        "resolved_class_weight": float(class_weight),
        "time_axis": "fixed_token" if token_checkpoints else "fraction",
        "token_checkpoints": token_checkpoints,
        "checkpoint_weights": checkpoint_weights,
    }
    _save_checkpoint(
        model=model,
        out_path=out_path,
        feature_names=train_records[0]["feature_names"],
        config=config_payload,
        metrics=metrics,
        detector_type=detector_type,
        best_threshold=best_threshold,
        best_accuracy_threshold=best_accuracy_threshold,
        torch=torch,
        feature_scaler=feature_scaler,
    )
    LOGGER.info("Horizon dev metrics: %s", metrics)
    return metrics


def evaluate_horizon_detector(
    *,
    model: Any,
    tensors: dict[str, Any],
    records: list[dict[str, Any]],
    groups: list[OnlineAnswerGroup],
    horizons: list[float],
    aggregator: str,
    top_k: int,
    token_checkpoints: list[int] | None = None,
    torch: Any,
) -> tuple[dict[str, Any], float, float]:
    """Evaluate step and answer-level metrics for a horizon-trained detector."""
    model.eval()
    with torch.no_grad():
        logits = model(tensors["features"])
        scores_tensor = torch.sigmoid(logits)
    scores = scores_tensor.detach().cpu().numpy()
    labels = tensors["labels"].detach().cpu().numpy()
    step_metrics = compute_binary_metrics_from_scores(labels, scores)
    best_threshold, tuned = find_best_f1_threshold(labels, scores)
    best_accuracy_threshold, accuracy_tuned = find_best_accuracy_threshold(labels, scores)
    answer_level = {}
    for horizon in horizons:
        horizon_labels, horizon_scores = _answer_scores_numpy(
            scores=scores,
            groups=groups,
            horizon=horizon,
            aggregator=aggregator,
            top_k=top_k,
        )
        metrics = compute_binary_metrics_from_scores(horizon_labels, horizon_scores)
        answer_level[f"{horizon:.2f}"] = {
            "auroc": float(metrics.auroc),
            "auprc": float(metrics.auprc),
            "f1": float(metrics.f1),
            "accuracy": float(metrics.accuracy),
            "precision": float(metrics.precision),
            "recall": float(metrics.recall),
        }
    token_level = {}
    for checkpoint in token_checkpoints or []:
        checkpoint_labels, checkpoint_scores, eligible = _answer_scores_at_token_checkpoint(
            scores=scores,
            groups=groups,
            checkpoint=checkpoint,
            aggregator=aggregator,
            top_k=top_k,
            strict_unfinished=True,
        )
        metrics = compute_binary_metrics_from_scores(checkpoint_labels, checkpoint_scores)
        token_level[str(checkpoint)] = {
            "auroc": float(metrics.auroc),
            "auprc": float(metrics.auprc),
            "f1": float(metrics.f1),
            "accuracy": float(metrics.accuracy),
            "precision": float(metrics.precision),
            "recall": float(metrics.recall),
            "eligible_answers": int(eligible),
            "coverage": float(eligible / max(len(groups), 1)),
        }
    return {
        "auroc": step_metrics.auroc,
        "auprc": step_metrics.auprc,
        "f1": step_metrics.f1,
        "accuracy": step_metrics.accuracy,
        "precision": step_metrics.precision,
        "recall": step_metrics.recall,
        "threshold": 0.5,
        "threshold_tuned": {
            "best_threshold": best_threshold,
            "auroc": tuned.auroc,
            "auprc": tuned.auprc,
            "f1": tuned.f1,
            "accuracy": tuned.accuracy,
            "precision": tuned.precision,
            "recall": tuned.recall,
        },
        "threshold_tuned_accuracy": {
            "best_threshold": best_accuracy_threshold,
            "auroc": accuracy_tuned.auroc,
            "auprc": accuracy_tuned.auprc,
            "f1": accuracy_tuned.f1,
            "accuracy": accuracy_tuned.accuracy,
            "precision": accuracy_tuned.precision,
            "recall": accuracy_tuned.recall,
        },
        "answer_level_horizons": answer_level,
        "answer_level_token_checkpoints": token_level,
        "num_answers": len(groups),
        "num_step_rows": len(records),
        "score_diagnostics": _score_diagnostics(scores=scores, labels=labels),
    }, best_threshold, best_accuracy_threshold


def group_online_answer_records(records: list[dict[str, Any]]) -> list[OnlineAnswerGroup]:
    """Group online prefix-step feature rows by their source generated answer."""
    grouped: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        scalars = dict(online.get("scalars", {}))
        step_index = int(online.get("step_index", scalars.get("step_index", index + 1)))
        prefix_fraction = float(scalars.get("prefix_fraction", 1.0))
        group = grouped.setdefault(source_id, {"label": int(record["label"]), "items": []})
        if int(record["label"]) != int(group["label"]):
            raise ValueError(f"Inconsistent labels inside online answer group: {source_id}")
        group["items"].append((step_index, prefix_fraction, index))

    answer_groups: list[OnlineAnswerGroup] = []
    for group_id, payload in grouped.items():
        items = sorted(payload["items"], key=lambda item: (item[0], item[1]))
        answer_groups.append(
            OnlineAnswerGroup(
                group_id=group_id,
                label=int(payload["label"]),
                indices=[int(item[2]) for item in items],
                step_indices=[int(item[0]) for item in items],
                prefix_fractions=[float(item[1]) for item in items],
            )
        )
    answer_groups.sort(key=lambda group: group.group_id)
    return answer_groups


def _horizon_answer_loss(
    *,
    scores: Any,
    labels: Any,
    groups: list[OnlineAnswerGroup],
    horizons: list[float],
    horizon_weights: list[float],
    aggregator: str,
    top_k: int,
    monotonic_weight: float,
    step_loss_weight: float,
    alert_ranking_weight: float,
    alert_ranking_margin: float,
    alert_ranking_horizons: list[float],
    alert_negative_fraction: float,
    alert_aggregator: str,
    class_weight: float,
    torch: Any,
) -> Any:
    risks_by_horizon: list[list[Any]] = [[] for _ in horizons]
    answer_labels: list[float] = []
    monotonic_penalties: list[Any] = []

    for group in groups:
        label = float(group.label)
        group_risks: list[Any] = []
        for horizon_index, horizon in enumerate(horizons):
            indices = _bounded_group_indices(group, horizon)
            values = scores[torch.tensor(indices, dtype=torch.long, device=scores.device)]
            risk = _aggregate_scores(values, aggregator=aggregator, top_k=top_k, torch=torch)
            risks_by_horizon[horizon_index].append(risk)
            group_risks.append(risk)
        answer_labels.append(label)
        for left, right in zip(group_risks, group_risks[1:]):
            monotonic_penalties.append(torch.relu(left - right) ** 2)

    target = torch.tensor(answer_labels, dtype=scores.dtype, device=scores.device)
    losses: list[Any] = []
    for weight, risks in zip(horizon_weights, risks_by_horizon):
        risk_tensor = torch.stack(risks).clamp(1e-6, 1.0 - 1e-6)
        losses.append(float(weight) * _weighted_binary_cross_entropy(risk_tensor, target, class_weight=class_weight, torch=torch))
    loss = torch.stack(losses).sum() / max(sum(horizon_weights), 1e-12)

    if monotonic_weight > 0 and monotonic_penalties:
        loss = loss + float(monotonic_weight) * torch.stack(monotonic_penalties).mean()
    if step_loss_weight > 0:
        step_targets = labels.to(dtype=scores.dtype)
        loss = loss + float(step_loss_weight) * _weighted_binary_cross_entropy(
            scores.clamp(1e-6, 1.0 - 1e-6),
            step_targets,
            class_weight=class_weight,
            torch=torch,
        )
    if alert_ranking_weight > 0:
        alert_loss = _early_alert_ranking_loss(
            scores=scores,
            groups=groups,
            horizons=alert_ranking_horizons,
            margin=alert_ranking_margin,
            negative_fraction=alert_negative_fraction,
            aggregator=alert_aggregator,
            top_k=top_k,
            torch=torch,
        )
        loss = loss + float(alert_ranking_weight) * alert_loss
    return loss


def _token_checkpoint_answer_loss(
    *,
    scores: Any,
    labels: Any,
    groups: list[OnlineAnswerGroup],
    token_checkpoints: list[int],
    checkpoint_weights: list[float],
    token_loss_plan: list[dict[str, Any]] | None = None,
    aggregator: str,
    top_k: int,
    monotonic_weight: float,
    step_loss_weight: float,
    alert_ranking_weight: float,
    alert_ranking_margin: float,
    alert_negative_fraction: float,
    alert_aggregator: str,
    class_weight: float,
    torch: Any,
) -> Any:
    """Optimize risk at causal token checkpoints plus the final answer.

    A group contributes to checkpoint ``k`` only when its judged visible answer
    has more than ``k`` tokens. This keeps the early-warning loss from learning
    on answers that have already completed.
    """
    if token_loss_plan is not None:
        return _token_checkpoint_answer_loss_batched(
            scores=scores,
            labels=labels,
            plan=token_loss_plan,
            checkpoint_weights=checkpoint_weights,
            aggregator=aggregator,
            top_k=top_k,
            monotonic_weight=monotonic_weight,
            step_loss_weight=step_loss_weight,
            alert_ranking_weight=alert_ranking_weight,
            alert_ranking_margin=alert_ranking_margin,
            alert_negative_fraction=alert_negative_fraction,
            alert_aggregator=alert_aggregator,
            class_weight=class_weight,
            torch=torch,
        )

    losses: list[Any] = []
    monotonic_by_group: dict[str, list[Any]] = defaultdict(list)
    points: list[int | None] = [*token_checkpoints, None]
    for weight, checkpoint in zip(checkpoint_weights, points):
        risks: list[Any] = []
        targets: list[float] = []
        for group in groups:
            if checkpoint is not None and max(group.step_indices) <= checkpoint:
                continue
            indices = _bounded_group_token_indices(group, checkpoint)
            values = scores[torch.tensor(indices, dtype=torch.long, device=scores.device)]
            risk = _aggregate_scores(values, aggregator=aggregator, top_k=top_k, torch=torch)
            risks.append(risk)
            targets.append(float(group.label))
            monotonic_by_group[group.group_id].append(risk)
        if not risks:
            continue
        risk_tensor = torch.stack(risks).clamp(1e-6, 1.0 - 1e-6)
        target_tensor = torch.tensor(targets, dtype=scores.dtype, device=scores.device)
        losses.append(
            float(weight)
            * _weighted_binary_cross_entropy(risk_tensor, target_tensor, class_weight=class_weight, torch=torch)
        )
    if not losses:
        raise ValueError("No answer groups are eligible for the requested token checkpoints")
    loss = torch.stack(losses).sum() / max(sum(checkpoint_weights), 1e-12)

    penalties = []
    for risks in monotonic_by_group.values():
        penalties.extend(torch.relu(left - right) ** 2 for left, right in zip(risks, risks[1:]))
    if monotonic_weight > 0 and penalties:
        loss = loss + float(monotonic_weight) * torch.stack(penalties).mean()
    if step_loss_weight > 0:
        loss = loss + float(step_loss_weight) * _weighted_binary_cross_entropy(
            scores.clamp(1e-6, 1.0 - 1e-6),
            labels.to(dtype=scores.dtype),
            class_weight=class_weight,
            torch=torch,
        )
    if alert_ranking_weight > 0:
        ranking_losses = []
        for checkpoint in token_checkpoints:
            positive = []
            negative = []
            for group in groups:
                if max(group.step_indices) <= checkpoint:
                    continue
                values = scores[
                    torch.tensor(_bounded_group_token_indices(group, checkpoint), dtype=torch.long, device=scores.device)
                ]
                risk = _aggregate_scores(values, aggregator=alert_aggregator, top_k=top_k, torch=torch)
                (positive if group.label == 1 else negative).append(risk)
            if not positive or not negative:
                continue
            positive_tensor = torch.stack(positive)
            negative_tensor = torch.stack(negative)
            hard_count = max(1, min(len(negative), int(np.ceil(alert_negative_fraction * len(negative)))))
            hard_negatives = torch.topk(negative_tensor, k=hard_count).values
            ranking_losses.append(
                torch.nn.functional.softplus(
                    float(alert_ranking_margin) - (positive_tensor[:, None] - hard_negatives[None, :])
                ).mean()
            )
        if ranking_losses:
            loss = loss + float(alert_ranking_weight) * torch.stack(ranking_losses).mean()
    return loss


def _build_token_loss_plan(
    *, groups: list[OnlineAnswerGroup], token_checkpoints: list[int], device: Any, torch: Any
) -> list[dict[str, Any]]:
    """Precompile ragged answer-prefix indices once for all training epochs."""
    plan: list[dict[str, Any]] = []
    for checkpoint in [*token_checkpoints, None]:
        eligible = [
            group for group in groups if checkpoint is None or max(group.step_indices) > checkpoint
        ]
        if not eligible:
            continue
        sequences = [_bounded_group_token_indices(group, checkpoint) for group in eligible]
        lengths = [len(sequence) for sequence in sequences]
        width = max(lengths)
        padded = [sequence + [sequence[0]] * (width - len(sequence)) for sequence in sequences]
        mask = [[position < length for position in range(width)] for length in lengths]
        plan.append(
            {
                "checkpoint": checkpoint,
                "group_ids": [group.group_id for group in eligible],
                "group_labels": [int(group.label) for group in eligible],
                "indices": torch.tensor(padded, dtype=torch.long, device=device),
                "mask": torch.tensor(mask, dtype=torch.bool, device=device),
                "lengths": torch.tensor(lengths, dtype=torch.long, device=device),
                "targets": torch.tensor(
                    [float(group.label) for group in eligible], dtype=torch.float32, device=device
                ),
            }
        )
    return plan


def _token_checkpoint_answer_loss_batched(
    *,
    scores: Any,
    labels: Any,
    plan: list[dict[str, Any]],
    checkpoint_weights: list[float],
    aggregator: str,
    top_k: int,
    monotonic_weight: float,
    step_loss_weight: float,
    alert_ranking_weight: float,
    alert_ranking_margin: float,
    alert_negative_fraction: float,
    alert_aggregator: str,
    class_weight: float,
    torch: Any,
) -> Any:
    losses: list[Any] = []
    risks_by_group: dict[str, list[Any]] = defaultdict(list)
    ranking_losses: list[Any] = []
    for entry, weight in zip(plan, checkpoint_weights):
        risks = _aggregate_padded_scores(
            scores=scores, entry=entry, aggregator=aggregator, top_k=top_k, torch=torch
        )
        targets = entry["targets"].to(dtype=scores.dtype)
        losses.append(
            float(weight)
            * _weighted_binary_cross_entropy(
                risks.clamp(1e-6, 1.0 - 1e-6), targets, class_weight=class_weight, torch=torch
            )
        )
        if monotonic_weight > 0:
            for group_id, risk in zip(entry["group_ids"], risks):
                risks_by_group[group_id].append(risk)
        if alert_ranking_weight > 0 and entry["checkpoint"] is not None:
            alert_risks = _aggregate_padded_scores(
                scores=scores, entry=entry, aggregator=alert_aggregator, top_k=top_k, torch=torch
            )
            group_labels = torch.tensor(entry["group_labels"], dtype=torch.long, device=scores.device)
            positive = alert_risks[group_labels == 1]
            negative = alert_risks[group_labels == 0]
            if positive.numel() and negative.numel():
                hard_count = max(
                    1,
                    min(int(negative.numel()), int(np.ceil(alert_negative_fraction * int(negative.numel())))),
                )
                hard_negatives = torch.topk(negative, k=hard_count).values
                ranking_losses.append(
                    torch.nn.functional.softplus(
                        float(alert_ranking_margin) - (positive[:, None] - hard_negatives[None, :])
                    ).mean()
                )
    loss = torch.stack(losses).sum() / max(sum(checkpoint_weights[: len(losses)]), 1e-12)
    if monotonic_weight > 0:
        penalties = [
            torch.relu(left - right) ** 2
            for group_risks in risks_by_group.values()
            for left, right in zip(group_risks, group_risks[1:])
        ]
        if penalties:
            loss = loss + float(monotonic_weight) * torch.stack(penalties).mean()
    if step_loss_weight > 0:
        loss = loss + float(step_loss_weight) * _weighted_binary_cross_entropy(
            scores.clamp(1e-6, 1.0 - 1e-6),
            labels.to(dtype=scores.dtype),
            class_weight=class_weight,
            torch=torch,
        )
    if alert_ranking_weight > 0 and ranking_losses:
        loss = loss + float(alert_ranking_weight) * torch.stack(ranking_losses).mean()
    return loss


def _aggregate_padded_scores(
    *, scores: Any, entry: dict[str, Any], aggregator: str, top_k: int, torch: Any
) -> Any:
    values = scores[entry["indices"]]
    mask = entry["mask"]
    lengths = entry["lengths"]
    if aggregator == "last":
        return values[torch.arange(values.shape[0], device=scores.device), lengths - 1]
    if aggregator == "mean":
        return (values * mask).sum(dim=1) / lengths.to(dtype=values.dtype)
    masked = values.masked_fill(~mask, float("-inf"))
    if aggregator == "max":
        return masked.max(dim=1).values
    if aggregator == "topk_mean":
        k = min(int(top_k), int(values.shape[1]))
        selected = torch.topk(masked, k=k, dim=1).values
        selected = torch.where(torch.isfinite(selected), selected, torch.zeros_like(selected))
        counts = torch.minimum(lengths, torch.full_like(lengths, k)).to(dtype=values.dtype)
        return selected.sum(dim=1) / counts
    raise ValueError(f"Unsupported aggregator: {aggregator}")


def _bounded_group_token_indices(group: OnlineAnswerGroup, checkpoint: int | None) -> list[int]:
    if checkpoint is None:
        return list(group.indices)
    bounded = [index for index, step in zip(group.indices, group.step_indices) if step <= checkpoint]
    return bounded or [group.indices[0]]


def _answer_scores_at_token_checkpoint(
    *,
    scores: np.ndarray,
    groups: list[OnlineAnswerGroup],
    checkpoint: int,
    aggregator: str,
    top_k: int,
    strict_unfinished: bool,
) -> tuple[list[int], list[float], int]:
    labels: list[int] = []
    answer_scores: list[float] = []
    for group in groups:
        if strict_unfinished and max(group.step_indices) <= checkpoint:
            continue
        indices = _bounded_group_token_indices(group, checkpoint)
        values = np.asarray([float(scores[index]) for index in indices], dtype=np.float64)
        labels.append(group.label)
        if aggregator == "last":
            answer_scores.append(float(values[-1]))
        elif aggregator == "mean":
            answer_scores.append(float(values.mean()))
        elif aggregator == "max":
            answer_scores.append(float(values.max()))
        elif aggregator == "topk_mean":
            sorted_values = np.sort(values)[::-1]
            answer_scores.append(float(sorted_values[: min(top_k, sorted_values.size)].mean()))
        else:
            raise ValueError(f"Unsupported aggregator: {aggregator}")
    if not labels:
        raise ValueError(f"No unfinished answers are eligible at token checkpoint {checkpoint}")
    return labels, answer_scores, len(labels)


def _weighted_binary_cross_entropy(values: Any, targets: Any, *, class_weight: float, torch: Any) -> Any:
    """Binary cross entropy on probabilities with an explicit positive-class weight."""
    values = values.clamp(1e-6, 1.0 - 1e-6)
    targets = targets.to(dtype=values.dtype)
    positive = -float(class_weight) * targets * torch.log(values)
    negative = -(1.0 - targets) * torch.log(1.0 - values)
    return (positive + negative).mean()


def _resolve_horizon_class_weight(*, value: Any, groups: list[OnlineAnswerGroup]) -> float:
    """Resolve numeric or auto positive-class weighting for horizon losses."""
    if isinstance(value, str) and value.strip().lower() == "auto":
        positives = sum(1 for group in groups if int(group.label) == 1)
        negatives = sum(1 for group in groups if int(group.label) == 0)
        return float(negatives / max(positives, 1))
    if value is None:
        return 1.0
    weight = float(value)
    if weight <= 0:
        raise ValueError("class_weight must be positive or 'auto'")
    return weight


def _score_diagnostics(*, scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Summarize detector score distribution to catch saturation failures."""
    flat_scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    flat_labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    by_label: dict[str, dict[str, float]] = {}
    for label in sorted(set(int(value) for value in flat_labels.tolist())):
        values = flat_scores[flat_labels == label]
        by_label[str(label)] = {
            "count": int(values.size),
            "mean": float(values.mean()) if values.size else 0.0,
            "std": float(values.std()) if values.size else 0.0,
        }
    return {
        "min": float(flat_scores.min()),
        "max": float(flat_scores.max()),
        "mean": float(flat_scores.mean()),
        "std": float(flat_scores.std()),
        "unique_rounded_6": int(len(set(np.round(flat_scores, 6).tolist()))),
        "all_scores_ge_0_5": bool(np.all(flat_scores >= 0.5)),
        "all_scores_le_0_5": bool(np.all(flat_scores <= 0.5)),
        "by_label": by_label,
    }


def _early_alert_ranking_loss(
    *,
    scores: Any,
    groups: list[OnlineAnswerGroup],
    horizons: list[float],
    margin: float,
    negative_fraction: float,
    aggregator: str,
    top_k: int,
    torch: Any,
) -> Any:
    horizon_losses: list[Any] = []
    for horizon in horizons:
        positive_risks: list[Any] = []
        negative_risks: list[Any] = []
        for group in groups:
            indices = _bounded_group_indices(group, horizon)
            values = scores[torch.tensor(indices, dtype=torch.long, device=scores.device)]
            risk = _aggregate_scores(values, aggregator=aggregator, top_k=top_k, torch=torch)
            if int(group.label) == 1:
                positive_risks.append(risk)
            else:
                negative_risks.append(risk)
        if not positive_risks or not negative_risks:
            continue
        positive_tensor = torch.stack(positive_risks)
        negative_tensor = torch.stack(negative_risks)
        hard_count = max(1, min(int(negative_tensor.numel()), int(np.ceil(float(negative_fraction) * int(negative_tensor.numel())))))
        hard_negatives = torch.topk(negative_tensor, k=hard_count).values
        differences = positive_tensor[:, None] - hard_negatives[None, :]
        horizon_losses.append(torch.nn.functional.softplus(float(margin) - differences).mean())
    if not horizon_losses:
        return scores.new_tensor(0.0)
    return torch.stack(horizon_losses).mean()


def _aggregate_scores(values: Any, *, aggregator: str, top_k: int, torch: Any) -> Any:
    if aggregator == "last":
        return values[-1]
    if aggregator == "mean":
        return values.mean()
    if aggregator == "max":
        return values.max()
    if aggregator == "topk_mean":
        k = min(int(top_k), int(values.numel()))
        return torch.topk(values, k=k).values.mean()
    raise ValueError(f"Unsupported aggregator: {aggregator}")


def _bounded_group_indices(group: OnlineAnswerGroup, horizon: float) -> list[int]:
    bounded = [index for index, prefix in zip(group.indices, group.prefix_fractions) if float(prefix) <= float(horizon) + 1e-12]
    if bounded:
        return bounded
    return [group.indices[0]]


def _answer_scores_numpy(
    *,
    scores: np.ndarray,
    groups: list[OnlineAnswerGroup],
    horizon: float,
    aggregator: str,
    top_k: int,
) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    answer_scores: list[float] = []
    for group in groups:
        indices = _bounded_group_indices(group, horizon)
        values = np.asarray([float(scores[index]) for index in indices], dtype=np.float64)
        labels.append(group.label)
        if aggregator == "last":
            answer_scores.append(float(values[-1]))
        elif aggregator == "mean":
            answer_scores.append(float(values.mean()))
        elif aggregator == "max":
            answer_scores.append(float(values.max()))
        elif aggregator == "topk_mean":
            sorted_values = np.sort(values)[::-1]
            answer_scores.append(float(sorted_values[: min(top_k, sorted_values.size)].mean()))
        else:
            raise ValueError(f"Unsupported aggregator: {aggregator}")
    return labels, answer_scores


def _resolve_optional(value: Any, config_value: Any, default: Any) -> Any:
    """Resolve explicit CLI values before YAML values and method defaults."""
    if value is not None:
        return value
    if config_value is not None:
        return config_value
    return default


def _normalize_horizons(horizons: list[float]) -> list[float]:
    normalized = sorted({float(value) for value in horizons})
    if not normalized or any(value <= 0 or value > 1 for value in normalized):
        raise ValueError("horizons must be in the interval (0, 1]")
    if normalized[-1] < 1.0:
        normalized.append(1.0)
    return normalized


def _normalize_horizon_weights(horizons: list[float], weights: list[float] | None) -> list[float]:
    if weights is None:
        return [float(value) for value in horizons]
    normalized = [float(value) for value in weights]
    if len(normalized) != len(horizons):
        raise ValueError("horizon_weights must have the same length as horizons")
    if any(value < 0 for value in normalized) or sum(normalized) <= 0:
        raise ValueError("horizon_weights must be non-negative and sum to a positive value")
    return normalized


def _normalize_token_checkpoints(values: list[int] | None) -> list[int]:
    normalized = sorted({int(value) for value in values or []})
    if any(value <= 0 for value in normalized):
        raise ValueError("token_checkpoints must contain positive integers")
    return normalized


def _normalize_checkpoint_weights(checkpoints: list[int], weights: list[float] | None) -> list[float]:
    if not checkpoints:
        return []
    expected = len(checkpoints) + 1  # One final-answer objective follows the causal checkpoints.
    if weights is None:
        return [1.0] * expected
    normalized = [float(value) for value in weights]
    if len(normalized) != expected:
        raise ValueError("checkpoint_weights must contain one value per token checkpoint plus final")
    if any(value < 0 for value in normalized) or sum(normalized) <= 0:
        raise ValueError("checkpoint_weights must be non-negative and sum to a positive value")
    return normalized


def _validate_feature_names(train_records: list[dict[str, Any]], dev_records: list[dict[str, Any]]) -> None:
    if not train_records or not dev_records:
        raise ValueError("Train and dev feature records must not be empty")
    train_names = [str(name) for name in train_records[0]["feature_names"]]
    dev_names = [str(name) for name in dev_records[0]["feature_names"]]
    if train_names != dev_names:
        raise ValueError("Train and dev feature_names must match exactly")
