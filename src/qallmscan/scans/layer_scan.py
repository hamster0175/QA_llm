"""Answer-level layer causal effect scanning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from qallmscan.config import ExperimentConfig
from qallmscan.data.schema import QASample
from qallmscan.interventions.layer_skip import skip_transformer_layer
from qallmscan.scoring import compute_answer_margin, compute_answer_nll, teacher_forced_forward
from qallmscan.scans.common import prepare_scan_inputs, resolve_answer_mask_mode


@dataclass(slots=True)
class LayerScanMetrics:
    """Container for factual-token teacher-forcing metrics."""

    nll: float
    margin: float


def compute_layer_causal_effects(
    model: Any,
    tokenizer: Any,
    sample: QASample,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Compute factual-token layer causal effects under layer-skip interventions.

    The causal effects follow the QA-LLMScan answer-level definitions:
    - ``CE_nll[layer] = NLL_factual_skipped - NLL_factual_original``
    - ``CE_margin[layer] = Margin_factual_original - Margin_factual_skipped``
    """
    batch, factual_mask = _prepare_layer_scan_inputs(
        tokenizer=tokenizer,
        question=sample.question,
        answer=sample.answer,
        max_length=config.max_length,
        answer_mask_mode=_resolve_layer_answer_mask_mode(config),
    )

    original_metrics = _compute_factual_metrics(model=model, batch=batch, factual_mask=factual_mask)
    ce_nll: list[float] = []
    ce_margin: list[float] = []

    for layer_idx in config.selected_layers:
        with skip_transformer_layer(model, layer_idx):
            skipped_metrics = _compute_factual_metrics(model=model, batch=batch, factual_mask=factual_mask)
        ce_nll.append(skipped_metrics.nll - original_metrics.nll)
        ce_margin.append(original_metrics.margin - skipped_metrics.margin)

    ce_nll_array = np.asarray(ce_nll, dtype=np.float64)
    ce_margin_array = np.asarray(ce_margin, dtype=np.float64)
    return {
        "sample_id": sample.id,
        "selected_layers": list(config.selected_layers),
        "factual_token_count": int(factual_mask.sum()),
        "original_nll": original_metrics.nll,
        "original_margin": original_metrics.margin,
        "ce_nll": ce_nll_array,
        "ce_margin": ce_margin_array,
        "ce_nll_mean": float(ce_nll_array.mean()) if ce_nll_array.size else 0.0,
        "ce_nll_max": float(ce_nll_array.max()) if ce_nll_array.size else 0.0,
        "ce_margin_mean": float(ce_margin_array.mean()) if ce_margin_array.size else 0.0,
        "ce_margin_max": float(ce_margin_array.max()) if ce_margin_array.size else 0.0,
    }


def _prepare_layer_scan_inputs(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int,
    answer_mask_mode: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Encode a QA sample and derive its factual answer-token mask."""
    prepared = prepare_scan_inputs(
        tokenizer=tokenizer,
        question=question,
        answer=answer,
        max_length=max_length,
        answer_mask_mode=answer_mask_mode,
    )
    batch = {
        "input_ids": prepared["input_ids"][None, :],
        "attention_mask": prepared["attention_mask"][None, :],
    }
    return batch, prepared["answer_target_mask"][None, :]


def _resolve_layer_answer_mask_mode(config: ExperimentConfig) -> str:
    """Resolve layer-scan target mode, including first-token baseline mode."""
    if str(config.detector_config.get("layer_scan_mode", "")) == "first_token_llmscan":
        return "first_answer_token"
    return resolve_answer_mask_mode(config)


def _compute_factual_metrics(
    model: Any,
    batch: dict[str, np.ndarray],
    factual_mask: np.ndarray,
) -> LayerScanMetrics:
    """Run teacher forcing and summarize factual-token NLL and margin."""
    outputs = teacher_forced_forward(model=model, batch=batch)
    logits = outputs.logits
    return LayerScanMetrics(
        nll=compute_answer_nll(logits=logits, input_ids=batch["input_ids"], answer_token_mask=factual_mask),
        margin=compute_answer_margin(
            logits=logits,
            input_ids=batch["input_ids"],
            answer_token_mask=factual_mask,
        ),
    )
