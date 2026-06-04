"""Teacher-forced answer scoring utilities.

Teacher forcing uses the logit at position ``t - 1`` to score the observed
token at position ``t``. Position ``0`` has no previous token and is therefore
excluded from token-level likelihood metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def teacher_forced_forward(
    model: Any,
    batch: dict[str, Any],
    output_attentions: bool = False,
    output_hidden_states: bool = False,
) -> Any:
    """Run a teacher-forced forward pass on a prepared batch."""
    prepared_batch = _prepare_model_batch(model=model, batch=batch)
    outputs = model(
        input_ids=prepared_batch["input_ids"],
        attention_mask=prepared_batch.get("attention_mask"),
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        use_cache=False,
    )
    if not hasattr(outputs, "logits"):
        raise ValueError("Model output must expose a logits attribute")
    return outputs


def compute_token_logprobs(logits: np.ndarray, input_ids: np.ndarray) -> np.ndarray:
    """Compute token log-probabilities aligned to input token positions.

    The returned array has shape ``[batch, seq_len]``. Entry ``[:, 0]`` is
    ``nan`` because the first token has no teacher-forcing predictor. For any
    later token position ``t``, the score uses ``logits[:, t - 1, :]`` to score
    ``input_ids[:, t]``.
    """
    logits_array = _ensure_3d_logits(logits)
    input_ids_array = _ensure_2d_input_ids(input_ids)
    _validate_batch_shapes(logits_array, input_ids_array)

    shifted_logits = logits_array[:, :-1, :]
    shifted_targets = input_ids_array[:, 1:]
    shifted_logprobs = _log_softmax(shifted_logits)
    gathered = np.take_along_axis(shifted_logprobs, shifted_targets[..., None], axis=-1).squeeze(-1)

    token_logprobs = np.full(input_ids_array.shape, np.nan, dtype=np.float64)
    token_logprobs[:, 1:] = gathered
    return token_logprobs


def compute_answer_nll(
    logits: np.ndarray,
    input_ids: np.ndarray,
    answer_token_mask: np.ndarray,
) -> float:
    """Compute mean negative log-likelihood over answer token positions only."""
    token_logprobs = compute_token_logprobs(logits, input_ids)
    valid_mask = _build_predictive_mask(answer_token_mask)
    selected_logprobs = token_logprobs[valid_mask]
    if selected_logprobs.size == 0:
        raise ValueError("answer_token_mask does not select any predictive answer tokens")
    return float(-selected_logprobs.mean())


def compute_answer_entropy(logits: np.ndarray, answer_token_mask: np.ndarray) -> float:
    """Compute mean predictive entropy for answer token positions only."""
    logits_array = _ensure_3d_logits(logits)
    answer_mask_array = _ensure_2d_mask(answer_token_mask)
    predictive_mask = _build_predictive_mask(answer_mask_array)[:, 1:]
    shifted_logits = logits_array[:, :-1, :]
    shifted_logprobs = _log_softmax(shifted_logits)
    probs = np.exp(shifted_logprobs)
    entropy = -(probs * shifted_logprobs).sum(axis=-1)
    selected = entropy[predictive_mask]
    if selected.size == 0:
        raise ValueError("answer_token_mask does not select any predictive answer tokens")
    return float(selected.mean())


def compute_answer_margin(
    logits: np.ndarray,
    input_ids: np.ndarray,
    answer_token_mask: np.ndarray,
) -> float:
    """Compute mean gold-vs-best-other logit margin on answer tokens only."""
    logits_array = _ensure_3d_logits(logits)
    input_ids_array = _ensure_2d_input_ids(input_ids)
    answer_mask_array = _ensure_2d_mask(answer_token_mask)
    _validate_batch_shapes(logits_array, input_ids_array)

    shifted_logits = logits_array[:, :-1, :].astype(np.float64, copy=True)
    shifted_targets = input_ids_array[:, 1:]
    predictive_mask = _build_predictive_mask(answer_mask_array)[:, 1:]

    gold_logits = np.take_along_axis(shifted_logits, shifted_targets[..., None], axis=-1).squeeze(-1)
    batch_indices = np.arange(shifted_logits.shape[0])[:, None]
    time_indices = np.arange(shifted_logits.shape[1])[None, :]
    shifted_logits[batch_indices, time_indices, shifted_targets] = -np.inf
    best_other_logits = shifted_logits.max(axis=-1)
    margins = gold_logits - best_other_logits
    selected = margins[predictive_mask]
    if selected.size == 0:
        raise ValueError("answer_token_mask does not select any predictive answer tokens")
    return float(selected.mean())


def _ensure_3d_logits(logits: np.ndarray) -> np.ndarray:
    """Convert logits into a float64 array with ``[batch, seq, vocab]`` shape."""
    logits_array = _to_numpy_array(logits, dtype=np.float64)
    if logits_array.ndim != 3:
        raise ValueError("logits must have shape [batch, seq_len, vocab_size]")
    return logits_array


def _ensure_2d_input_ids(input_ids: np.ndarray) -> np.ndarray:
    """Convert input IDs into an int64 array with ``[batch, seq]`` shape."""
    input_ids_array = _to_numpy_array(input_ids, dtype=np.int64)
    if input_ids_array.ndim == 1:
        input_ids_array = input_ids_array[None, :]
    if input_ids_array.ndim != 2:
        raise ValueError("input_ids must have shape [batch, seq_len]")
    return input_ids_array


def _ensure_2d_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a token mask into a boolean array with ``[batch, seq]`` shape."""
    mask_array = _to_numpy_array(mask, dtype=bool)
    if mask_array.ndim == 1:
        mask_array = mask_array[None, :]
    if mask_array.ndim != 2:
        raise ValueError("mask must have shape [batch, seq_len]")
    return mask_array


def _validate_batch_shapes(logits: np.ndarray, input_ids: np.ndarray) -> None:
    """Check that logits and input IDs agree on batch and sequence dimensions."""
    if logits.shape[0] != input_ids.shape[0] or logits.shape[1] != input_ids.shape[1]:
        raise ValueError("logits and input_ids must align on batch and sequence dimensions")


def _build_predictive_mask(answer_token_mask: np.ndarray) -> np.ndarray:
    """Mask out non-answer tokens and position ``0``, which has no predictor."""
    mask_array = _ensure_2d_mask(answer_token_mask).copy()
    mask_array[:, 0] = False
    return mask_array


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax over the vocabulary dimension."""
    max_logits = logits.max(axis=-1, keepdims=True)
    shifted = logits - max_logits
    logsumexp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return shifted - logsumexp


def _to_numpy_array(value: Any, dtype: Any) -> np.ndarray:
    """Convert numpy arrays or torch tensors into numpy arrays."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        tensor = value.detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            tensor = tensor.float()
        return np.asarray(tensor.numpy(), dtype=dtype)
    return np.asarray(value, dtype=dtype)


def _prepare_model_batch(model: Any, batch: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy batches to torch tensors when calling a torch model."""
    if not _is_torch_module(model):
        return batch

    torch = _import_torch()
    device = _infer_torch_model_device(model=model, torch=torch)
    prepared: dict[str, Any] = {}
    for key, value in batch.items():
        if value is None:
            prepared[key] = None
            continue
        if hasattr(value, "to") and hasattr(value, "dtype"):
            prepared[key] = value.to(device)
            continue
        dtype = torch.long if key in {"input_ids", "attention_mask"} else None
        prepared[key] = torch.as_tensor(value, dtype=dtype, device=device)
    return prepared


def _is_torch_module(model: Any) -> bool:
    """Return whether ``model`` is a torch module without requiring torch in tests."""
    try:
        torch = _import_torch()
    except ImportError:
        return False
    return isinstance(model, torch.nn.Module)


def _infer_torch_model_device(model: Any, torch: Any) -> Any:
    """Infer a torch model device, defaulting to CPU for parameterless modules."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _import_torch() -> Any:
    """Import torch lazily for environments that only run numpy-based tests."""
    import torch  # type: ignore

    return torch
