"""Tests for detector training losses."""

from __future__ import annotations


def test_pairwise_ranking_loss_sign() -> None:
    """Ranking loss should be zero when the positive score wins by at least gamma."""
    try:
        import torch
    except ImportError:
        return

    from qallmscan.training.losses import compute_pairwise_ranking_loss

    scores = torch.tensor([1.0, 0.1], dtype=torch.float32, requires_grad=True)
    pair_ids = torch.tensor([0, 0], dtype=torch.long)
    pair_labels = torch.tensor([1, 0], dtype=torch.long)

    zero_loss = compute_pairwise_ranking_loss(scores=scores, pair_ids=pair_ids, pair_labels=pair_labels, gamma=0.2)
    positive_loss = compute_pairwise_ranking_loss(
        scores=torch.tensor([0.2, 0.1], dtype=torch.float32, requires_grad=True),
        pair_ids=pair_ids,
        pair_labels=pair_labels,
        gamma=0.5,
    )

    assert float(zero_loss.detach().cpu().item()) == 0.0
    assert float(positive_loss.detach().cpu().item()) > 0.0


def test_bce_plus_ranking_loss_backpropagates() -> None:
    """Combined BCE and ranking loss should support backward propagation."""
    try:
        import torch
    except ImportError:
        return

    from qallmscan.training.losses import compute_training_loss

    logits = torch.tensor([0.2, -0.3], dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([1.0, 0.0], dtype=torch.float32)
    pair_ids = torch.tensor([0, 0], dtype=torch.long)
    pair_labels = torch.tensor([1, 0], dtype=torch.long)

    loss = compute_training_loss(
        logits=logits,
        labels=labels,
        pos_weight=1.5,
        pair_ids=pair_ids,
        pair_labels=pair_labels,
        gamma=0.5,
        ranking_weight=0.75,
    )
    loss.backward()

    assert logits.grad is not None
    assert logits.grad.shape == logits.shape
