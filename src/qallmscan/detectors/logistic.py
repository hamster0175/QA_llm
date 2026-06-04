"""PyTorch logistic regression detector for QA-LLMScan features."""

from __future__ import annotations

from typing import Any


class LogisticRegressionDetector:
    """Factory wrapper for a linear binary classifier."""

    def __new__(
        cls,
        input_dim: int,
        class_weight: float | None = None,
    ) -> Any:
        """Create a single-layer logistic regression model that returns logits."""
        torch = _require_torch()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")

        class _Detector(torch.nn.Module):
            """Linear binary classifier over fixed QA-LLMScan features."""

            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(input_dim, 1)
                self.class_weight = class_weight

            def forward(self, features: Any) -> Any:
                """Return unnormalized logits for binary classification."""
                return self.linear(features).squeeze(-1)

        return _Detector()


def _require_torch() -> Any:
    """Import torch or raise a clear runtime error."""
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError("torch is required for detector training.") from exc
    return torch
