"""Faithful classifier and hidden-vector construction for the MIND baseline."""

from __future__ import annotations

from typing import Any


def build_mind_classifier(input_dim: int, *, dropout: float = 0.2) -> Any:
    """Build the MIND MLP architecture released by the paper authors."""
    if input_dim <= 0:
        raise ValueError("input_dim must be positive")
    torch = _require_torch()
    return torch.nn.Sequential(
        torch.nn.Dropout(float(dropout)),
        torch.nn.Linear(int(input_dim), 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 2),
    )


def mind_prefix_vectors(
    hidden_states: list[Any] | tuple[Any, ...],
    *,
    batch_index: int,
    answer_positions: list[int],
    variant: str = "official_layer_mean_last_token",
) -> Any:
    """Return one exact MIND vector for every answer prefix.

    The official repository concatenates (1) the current token hidden vector
    mean-pooled across decoder layers and (2) the cumulative mean of generated
    token hidden vectors from the final layer.
    """
    torch = _require_torch()
    states = list(hidden_states)
    if len(states) < 2:
        raise ValueError("MIND requires embedding output plus at least one decoder hidden state")
    if not answer_positions:
        raise ValueError("answer_positions must not be empty")
    positions = torch.tensor(answer_positions, dtype=torch.long, device=states[-1].device)
    final_layer_tokens = states[-1][batch_index, positions, :].float()
    cumulative = final_layer_tokens.cumsum(dim=0)
    divisors = torch.arange(1, len(answer_positions) + 1, device=cumulative.device, dtype=cumulative.dtype).unsqueeze(1)
    generated_mean = cumulative / divisors

    if variant == "official_layer_mean_last_token":
        layer_tokens = torch.stack([state[batch_index, positions, :].float() for state in states[1:]], dim=0)
        current_token = layer_tokens.mean(dim=0)
    elif variant == "paper_last_layer_last_token":
        current_token = final_layer_tokens
    else:
        raise ValueError(f"Unsupported MIND hidden variant: {variant}")
    return torch.cat([current_token, generated_mean], dim=1)


def _require_torch() -> Any:
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torch is required for the MIND baseline") from exc
    return torch
