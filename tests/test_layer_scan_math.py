"""Tests for answer-level layer causal effect math."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from qallmscan.config import ExperimentConfig
from qallmscan.data.schema import QASample
from qallmscan.scans.layer_scan import compute_layer_causal_effects


class _FakeEncoding(dict):
    """Minimal encoding object with HuggingFace-like sequence ownership."""

    def __init__(self, payload: dict[str, Any], sequence_id_values: list[int | None]) -> None:
        super().__init__(payload)
        self._sequence_id_values = sequence_id_values

    def sequence_ids(self) -> list[int | None]:
        """Return token-to-sequence assignments."""
        return list(self._sequence_id_values)


class _FakeTokenizer:
    """A pair tokenizer that returns offsets relative to each sequence."""

    def __init__(self) -> None:
        self._vocab = {
            "<bos>": 0,
            "<sep>": 1,
            "Who": 2,
            "founded": 3,
            "Microsoft": 4,
            "1995": 5,
        }

    def __call__(
        self,
        question: str,
        answer: str,
        add_special_tokens: bool,
        truncation: bool,
        max_length: int,
        return_attention_mask: bool,
        return_offsets_mapping: bool = False,
    ) -> _FakeEncoding:
        del truncation, return_attention_mask
        question_tokens = question.split()
        answer_tokens = answer.split()

        input_ids: list[int] = []
        attention_mask: list[int] = []
        sequence_ids: list[int | None] = []
        offset_mapping: list[tuple[int, int]] = []

        if add_special_tokens:
            input_ids.append(self._vocab["<bos>"])
            attention_mask.append(1)
            sequence_ids.append(None)
            offset_mapping.append((0, 0))

        question_cursor = 0
        for token in question_tokens:
            start = question.find(token, question_cursor)
            end = start + len(token)
            input_ids.append(self._vocab[token])
            attention_mask.append(1)
            sequence_ids.append(0)
            offset_mapping.append((start, end))
            question_cursor = end

        if add_special_tokens:
            input_ids.append(self._vocab["<sep>"])
            attention_mask.append(1)
            sequence_ids.append(None)
            offset_mapping.append((0, 0))

        answer_cursor = 0
        for token in answer_tokens:
            start = answer.find(token, answer_cursor)
            end = start + len(token)
            input_ids.append(self._vocab[token])
            attention_mask.append(1)
            sequence_ids.append(1)
            offset_mapping.append((start, end))
            answer_cursor = end

        payload: dict[str, Any] = {
            "input_ids": input_ids[:max_length],
            "attention_mask": attention_mask[:max_length],
        }
        if return_offsets_mapping:
            payload["offset_mapping"] = offset_mapping[:max_length]
        return _FakeEncoding(payload, sequence_id_values=sequence_ids[:max_length])


@dataclass
class _ToyDecoderLayer:
    """A toy decoder layer that adds a per-position contribution."""

    contribution: np.ndarray

    def forward(self, hidden_states: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        """Add this layer's contribution to the running hidden state."""
        del args, kwargs
        return hidden_states + self.contribution

    def __call__(self, hidden_states: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        """Delegate calls through ``forward`` like a decoder block."""
        return self.forward(hidden_states, *args, **kwargs)


class _ToyLM:
    """A mock decoder-only LM whose logits depend on sequential layer outputs."""

    def __init__(self) -> None:
        self.transformer = SimpleNamespace(
            h=[
                _ToyDecoderLayer(np.array([[0.0, 0.0, 0.0, 0.5, 0.5, 0.0]], dtype=np.float64)),
                _ToyDecoderLayer(np.array([[0.0, 0.0, 0.0, 1.5, 1.5, 0.0]], dtype=np.float64)),
            ]
        )

    def __call__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> Any:
        """Run a toy forward pass and build logits for teacher forcing."""
        del attention_mask, output_attentions, output_hidden_states, use_cache
        batch_size, seq_len = input_ids.shape
        hidden_states = np.zeros((batch_size, seq_len), dtype=np.float64)
        for layer in self.transformer.h:
            hidden_states = layer(hidden_states)

        vocab_size = 8
        logits = np.zeros((batch_size, seq_len, vocab_size), dtype=np.float64)
        for position in range(seq_len - 1):
            gold_token_id = int(input_ids[0, position + 1])
            logits[0, position, gold_token_id] = hidden_states[0, position]
            logits[0, position, (gold_token_id + 1) % vocab_size] = 0.0
        return SimpleNamespace(logits=logits)


def test_compute_layer_causal_effects_sign_matches_definition() -> None:
    """Skipping supportive layers should increase factual NLL and reduce margin."""
    sample = QASample(
        id="sample-1",
        question="Who founded",
        answer="Microsoft 1995",
        label=0,
        reference_answers=[],
        dataset="debug",
        meta={},
    )
    config = ExperimentConfig(
        model_name="toy",
        max_length=16,
        selected_layers=[0, 1],
        feature_output_path="outputs/features/toy.jsonl",
        detector_config={},
        seed=42,
    )

    effects = compute_layer_causal_effects(
        model=_ToyLM(),
        tokenizer=_FakeTokenizer(),
        sample=sample,
        config=config,
    )

    assert effects["factual_token_count"] == 2
    assert np.all(effects["ce_nll"] > 0.0)
    assert np.all(effects["ce_margin"] > 0.0)
    assert effects["ce_nll"][1] > effects["ce_nll"][0]
    assert effects["ce_margin"][1] > effects["ce_margin"][0]
