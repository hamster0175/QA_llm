"""Loss functions for QA-LLMScan detector training."""

from __future__ import annotations

from typing import Any


def compute_bce_loss(logits: Any, labels: Any, pos_weight: float | None = None) -> Any:
    """Compute binary cross-entropy loss from logits."""
    torch = _require_torch()
    labels = labels.float()
    weight_tensor = None
    if pos_weight is not None:
        weight_tensor = torch.tensor([float(pos_weight)], dtype=logits.dtype, device=logits.device)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight_tensor)


def compute_pairwise_ranking_loss(
    scores: Any,
    pair_ids: Any,
    pair_labels: Any,
    gamma: float = 0.2,
) -> Any:
    """Compute hinge-style pairwise ranking loss over paired examples.

    ``pair_labels`` should mark the positive example within each pair using 1,
    and the negative example using 0.
    """
    torch = _require_torch()
    unique_pair_ids = torch.unique(pair_ids)
    losses: list[Any] = []
    for pair_id in unique_pair_ids:
        pair_mask = pair_ids == pair_id
        pair_scores = scores[pair_mask]
        pair_targets = pair_labels[pair_mask]
        positive_scores = pair_scores[pair_targets == 1]
        negative_scores = pair_scores[pair_targets == 0]
        if positive_scores.numel() == 0 or negative_scores.numel() == 0:
            continue
        for positive_score in positive_scores:
            for negative_score in negative_scores:
                losses.append(torch.clamp(float(gamma) - positive_score + negative_score, min=0.0))
    if not losses:
        return scores.new_tensor(0.0)
    return torch.stack(losses).mean()


def compute_training_loss(
    logits: Any,
    labels: Any,
    pos_weight: float | None = None,
    pair_ids: Any | None = None,
    pair_labels: Any | None = None,
    gamma: float = 0.2,
    ranking_weight: float = 1.0,
) -> Any:
    """Combine BCE loss with optional pairwise ranking loss."""
    bce_loss = compute_bce_loss(logits=logits, labels=labels, pos_weight=pos_weight)
    if pair_ids is None or pair_labels is None:
        return bce_loss
    ranking_loss = compute_pairwise_ranking_loss(
        scores=logits,
        pair_ids=pair_ids,
        pair_labels=pair_labels,
        gamma=gamma,
    )
    return bce_loss + float(ranking_weight) * ranking_loss


def _require_torch() -> Any:
    """Import torch or raise a clear runtime error."""
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError("torch is required for detector losses.") from exc
    return torch
