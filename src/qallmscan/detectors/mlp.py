"""PyTorch MLP detector for QA-LLMScan features."""

from __future__ import annotations

from typing import Any


class MLPDetector:
    """Factory wrapper for a PyTorch MLP binary classifier."""

    def __new__(
        cls,
        input_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
        class_weight: float | None = None,
    ) -> Any:
        torch = _require_torch()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        hidden_dims = hidden_dims or [128, 64]

        class _Detector(torch.nn.Module):
            """Simple feed-forward binary classifier."""

            def __init__(self) -> None:
                super().__init__()
                layers: list[torch.nn.Module] = []
                current_dim = input_dim
                for hidden_dim in hidden_dims:
                    layers.append(torch.nn.Linear(current_dim, hidden_dim))
                    layers.append(torch.nn.ReLU())
                    if dropout > 0.0:
                        layers.append(torch.nn.Dropout(dropout))
                    current_dim = hidden_dim
                layers.append(torch.nn.Linear(current_dim, 1))
                self.network = torch.nn.Sequential(*layers)
                self.class_weight = class_weight

            def forward(self, features: Any) -> Any:
                """Return logits for binary classification."""
                return self.network(features).squeeze(-1)

        return _Detector()


def infer_input_dim_from_records(records: list[dict[str, Any]]) -> int:
    """Infer detector input dimensionality from loaded feature records."""
    if not records:
        raise ValueError("Feature records must not be empty")
    first_vector = records[0]["feature_vector"]
    return int(len(first_vector))


def _require_torch() -> Any:
    """Import torch or raise a clear runtime error."""
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError("torch is required for detector training.") from exc
    return torch
