"""Generation-objective attention edge sensitivity for QA-LLMScan."""

from __future__ import annotations

from typing import Any

import numpy as np

from qallmscan.config import ExperimentConfig
from qallmscan.data.schema import QASample
from qallmscan.scans.common import prepare_scan_inputs, resolve_answer_mask_mode

_ATTENTION_GRAD_ERROR = (
    "Attention gradients unavailable. Try attn_implementation='eager' and disable flash attention."
)


def compute_generation_edge_sensitivity(
    model: Any,
    tokenizer: Any,
    sample: QASample,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Compute generation-loss edge sensitivity on question-to-factual edges.

    The generation objective is the teacher-forced factual answer-token NLL.
    For selected layers and heads, the sensitivity is:
    ``S = abs(attention * attention.grad)``.
    """
    torch = _require_torch()
    prepared = _prepare_edge_scan_inputs(
        tokenizer=tokenizer,
        question=sample.question,
        answer=sample.answer,
        max_length=config.max_length,
        answer_mask_mode=resolve_answer_mask_mode(config),
    )

    device = _infer_model_device(model=model, torch=torch)
    batch = {
        "input_ids": torch.as_tensor(prepared["input_ids"][None, :], dtype=torch.long, device=device),
        "attention_mask": torch.as_tensor(prepared["attention_mask"][None, :], dtype=torch.long, device=device),
    }
    factual_mask = torch.as_tensor(prepared["factual_mask"][None, :], dtype=torch.bool, device=device)

    if hasattr(model, "zero_grad"):
        model.zero_grad(set_to_none=True)

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        output_attentions=True,
        output_hidden_states=False,
        use_cache=False,
    )
    if not hasattr(outputs, "logits"):
        raise ValueError("Model output must expose a logits attribute")
    attentions = getattr(outputs, "attentions", None)
    if not attentions:
        raise RuntimeError(_ATTENTION_GRAD_ERROR)

    selected_layers = list(config.selected_layers)
    for layer_idx in selected_layers:
        attention_tensor = attentions[layer_idx]
        if not hasattr(attention_tensor, "retain_grad"):
            raise RuntimeError(_ATTENTION_GRAD_ERROR)
        attention_tensor.retain_grad()

    factual_nll = _compute_torch_factual_nll(
        torch=torch,
        logits=outputs.logits,
        input_ids=batch["input_ids"],
        factual_mask=factual_mask,
    )
    factual_nll.backward()

    selected_heads = _resolve_selected_heads(
        config=config,
        attentions=attentions,
    )
    q_to_f_sensitivities: list[np.ndarray] = []
    for layer_idx in selected_layers:
        attention_tensor = attentions[layer_idx]
        gradient_tensor = attention_tensor.grad
        if gradient_tensor is None:
            raise RuntimeError(_ATTENTION_GRAD_ERROR)
        sensitivity = _compute_attention_sensitivity(attention_tensor, gradient_tensor)
        q_to_f_sensitivities.append(
            _extract_q_to_f_sensitivity(
                sensitivity=sensitivity,
                selected_heads=selected_heads,
                question_token_positions=prepared["question_token_positions"],
                factual_token_positions=prepared["factual_token_positions"],
            )
        )

    sensitivity_array = np.stack(q_to_f_sensitivities, axis=0)
    feature_summary = _summarize_q_to_f_sensitivity(
        sensitivity=sensitivity_array,
        key_question_mask=prepared["key_question_mask"],
    )
    return {
        "sample_id": sample.id,
        "selected_layers": selected_layers,
        "selected_heads": selected_heads,
        "question_token_positions": prepared["question_token_positions"],
        "factual_token_positions": prepared["factual_token_positions"],
        "key_question_token_mask": prepared["key_question_mask"],
        "edge_sensitivity": sensitivity_array,
        **feature_summary,
    }


def _prepare_edge_scan_inputs(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int,
    answer_mask_mode: str,
) -> dict[str, Any]:
    """Encode QA inputs and derive factual and key-question token indices."""
    prepared = prepare_scan_inputs(
        tokenizer=tokenizer,
        question=question,
        answer=answer,
        max_length=max_length,
        answer_mask_mode=answer_mask_mode,
    )
    factual_token_positions = np.where(prepared["answer_target_mask"])[0].tolist()
    return {
        "input_ids": prepared["input_ids"],
        "attention_mask": prepared["attention_mask"],
        "question_token_positions": list(prepared["question_token_positions"]),
        "factual_mask": prepared["answer_target_mask"],
        "factual_token_positions": factual_token_positions,
        "key_question_mask": np.asarray(prepared["question_key_mask"], dtype=bool),
    }


def _compute_torch_factual_nll(
    torch: Any,
    logits: Any,
    input_ids: Any,
    factual_mask: Any,
) -> Any:
    """Compute differentiable factual answer-token NLL in torch."""
    shifted_logits = logits[:, :-1, :]
    shifted_targets = input_ids[:, 1:]
    shifted_mask = factual_mask[:, 1:]
    if not bool(shifted_mask.any()):
        raise ValueError("factual_mask does not select any predictive answer tokens")

    logprobs = torch.nn.functional.log_softmax(shifted_logits, dim=-1)
    gathered = logprobs.gather(dim=-1, index=shifted_targets.unsqueeze(-1)).squeeze(-1)
    selected = gathered[shifted_mask]
    return -selected.mean()


def _compute_attention_sensitivity(attention: Any, attention_grad: Any) -> np.ndarray:
    """Compute ``abs(attention * grad)`` and return it as a numpy array."""
    return np.abs(_to_numpy(attention) * _to_numpy(attention_grad))


def _extract_q_to_f_sensitivity(
    sensitivity: np.ndarray,
    selected_heads: list[int],
    question_token_positions: list[int],
    factual_token_positions: list[int],
) -> np.ndarray:
    """Slice attention sensitivity down to question-source to factual-target edges."""
    if sensitivity.ndim != 4:
        raise ValueError("attention sensitivity must have shape [batch, heads, tgt, src]")
    if sensitivity.shape[0] != 1:
        raise ValueError("Only batch size 1 is currently supported")
    return sensitivity[0][:, :, :][selected_heads][:, factual_token_positions, :][:, :, question_token_positions]


def _summarize_q_to_f_sensitivity(
    sensitivity: np.ndarray,
    key_question_mask: np.ndarray,
) -> dict[str, float]:
    """Summarize selected question-to-factual edge sensitivities."""
    if sensitivity.ndim != 4:
        raise ValueError(
            "sensitivity must have shape [num_layers, num_heads, num_factual_tokens, num_question_tokens]"
        )
    if sensitivity.shape[-1] != key_question_mask.shape[0]:
        raise ValueError("key_question_mask must align with the question-token dimension")

    flattened = sensitivity.reshape(-1)
    total = float(flattened.sum())
    if total > 0.0:
        probabilities = flattened / total
        non_zero = probabilities[probabilities > 0.0]
        entropy = float(-(non_zero * np.log(non_zero)).sum())
    else:
        entropy = 0.0

    key_edges = sensitivity[..., key_question_mask]
    irrelevant_edges = sensitivity[..., ~key_question_mask]
    key_sum = float(key_edges.sum())
    irrelevant_sum = float(irrelevant_edges.sum())
    if total > 0.0:
        key_ratio = key_sum / total
        irrelevant_ratio = irrelevant_sum / total
    else:
        key_ratio = 0.0
        irrelevant_ratio = 0.0

    return {
        "mean": float(flattened.mean()),
        "max": float(flattened.max()) if flattened.size else 0.0,
        "entropy": entropy,
        "sparsity": float(np.mean(flattened <= 0.0)) if flattened.size else 0.0,
        "key_q_to_f_ratio": float(key_ratio),
        "irrelevant_q_to_f_ratio": float(irrelevant_ratio),
    }


def _resolve_selected_heads(config: ExperimentConfig, attentions: Any) -> list[int]:
    """Resolve the head subset to aggregate."""
    first_attention = attentions[config.selected_layers[0]]
    head_count = int(first_attention.shape[1])
    configured = config.detector_config.get("selected_heads")
    if configured is None:
        return list(range(head_count))
    selected_heads = [int(head) for head in configured]
    for head_idx in selected_heads:
        if head_idx < 0 or head_idx >= head_count:
            raise IndexError(f"Head index {head_idx} is out of range for {head_count} heads")
    return selected_heads


def _infer_model_device(model: Any, torch: Any) -> Any:
    """Infer the model device from its parameters, defaulting to CPU."""
    if hasattr(model, "parameters"):
        try:
            parameter = next(model.parameters())
            return parameter.device
        except (StopIteration, TypeError):
            pass
    return torch.device("cpu")


def _require_torch() -> Any:
    """Import torch or raise a clear runtime error."""
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError("torch is required for generation edge sensitivity scanning.") from exc
    return torch


def _to_numpy(value: Any) -> np.ndarray:
    """Convert numpy arrays or torch tensors into numpy arrays."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        tensor = value.detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            tensor = tensor.float()
        return np.asarray(tensor.numpy(), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)
