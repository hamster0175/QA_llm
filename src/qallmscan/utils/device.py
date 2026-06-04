"""Device resolution helpers for QA-LLMScan."""

from __future__ import annotations


def resolve_device(requested: str = "auto") -> str:
    """Resolve a model execution device from a user request."""
    if requested != "auto":
        return requested
    try:
        import torch  # type: ignore
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
