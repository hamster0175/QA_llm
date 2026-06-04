"""HuggingFace causal LM loading helpers.

The functions in this module intentionally keep runtime dependencies optional.
Unit tests do not require downloading or importing large model packages; actual
loading happens only when ``transformers`` is available in the environment.
"""

from __future__ import annotations

from typing import Any


def load_tokenizer(model_name: str, local_files_only: bool = False) -> Any:
    """Load a HuggingFace tokenizer for a causal language model.

    For decoder-only families such as Llama, Mistral, and Qwen2, the tokenizer
    is normalized so that a padding token is always available.
    """
    transformers = _require_transformers()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        local_files_only=local_files_only,
    )

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"

    return tokenizer


def load_causal_lm(
    model_name: str,
    device: str,
    dtype: str | None,
    attn_implementation: str | None = None,
    local_files_only: bool = False,
) -> Any:
    """Load a HuggingFace causal LM with lightweight compatibility defaults."""
    transformers = _require_transformers()

    model_kwargs: dict[str, Any] = {
        "torch_dtype": _resolve_torch_dtype(dtype),
        "local_files_only": local_files_only,
    }
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation

    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if hasattr(model, "to"):
        model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()
    return model


def _require_transformers() -> Any:
    """Import and return the ``transformers`` package or raise a clear error."""
    try:
        import transformers  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise ImportError(
            "transformers is required for HuggingFace model loading. "
            "Install transformers and torch in the runtime environment."
        ) from exc
    return transformers


def _resolve_torch_dtype(dtype: str | None) -> Any:
    """Resolve a dtype string into a torch dtype when torch is available."""
    if dtype is None or dtype == "auto":
        return "auto"

    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise ImportError(
            "torch is required to resolve explicit model dtypes. "
            "Install torch or pass dtype='auto'."
        ) from exc

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]
