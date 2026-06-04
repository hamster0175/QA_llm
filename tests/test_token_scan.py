"""Tests for question-token support intervention scans."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from qallmscan.config import ExperimentConfig
from qallmscan.data.schema import QASample
from qallmscan.interventions.token_replace import replace_token_ids
from qallmscan.scans.token_scan import compute_question_support_effects


class _FakeEncoding(dict):
    """Minimal pair encoding with HuggingFace-like sequence ownership."""

    def __init__(self, payload: dict[str, Any], sequence_id_values: list[int | None]) -> None:
        super().__init__(payload)
        self._sequence_id_values = sequence_id_values

    def sequence_ids(self) -> list[int | None]:
        """Return per-token sequence ownership."""
        return list(self._sequence_id_values)


class _FakeTokenizer:
    """A tokenizer stub with deterministic IDs and offset mappings."""

    pad_token_id = 0
    eos_token_id = 99
    unk_token_id = 98

    def __init__(self) -> None:
        self._vocab = {
            "-": 97,
            "<bos>": 1,
            "<sep>": 2,
            "Who": 10,
            "founded": 11,
            "Microsoft": 12,
            "in": 13,
            "1995": 14,
        }

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and isinstance(args[0], str) and kwargs.get("add_special_tokens") is False:
            return {"input_ids": [self._vocab[args[0]]]}
        return self._encode_pair(*args, **kwargs)

    def _encode_pair(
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

        q_cursor = 0
        for token in question_tokens:
            start = question.find(token, q_cursor)
            end = start + len(token)
            input_ids.append(self._vocab[token])
            attention_mask.append(1)
            sequence_ids.append(0)
            offset_mapping.append((start, end))
            q_cursor = end

        if add_special_tokens:
            input_ids.append(self._vocab["<sep>"])
            attention_mask.append(1)
            sequence_ids.append(None)
            offset_mapping.append((0, 0))

        a_cursor = 0
        for token in answer_tokens:
            start = answer.find(token, a_cursor)
            end = start + len(token)
            input_ids.append(self._vocab[token])
            attention_mask.append(1)
            sequence_ids.append(1)
            offset_mapping.append((start, end))
            a_cursor = end

        payload: dict[str, Any] = {
            "input_ids": input_ids[:max_length],
            "attention_mask": attention_mask[:max_length],
        }
        if return_offsets_mapping:
            payload["offset_mapping"] = offset_mapping[:max_length]
        return _FakeEncoding(payload, sequence_id_values=sequence_ids[:max_length])


@dataclass
class _MockModel:
    """A toy model whose factual NLL depends on question-token identity."""

    support_ids: set[int]

    def __call__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> Any:
        del attention_mask, output_attentions, output_hidden_states, use_cache
        batch_size, seq_len = input_ids.shape
        vocab_size = 128
        logits = np.zeros((batch_size, seq_len, vocab_size), dtype=np.float64)
        factual_positions = [4, 6]
        factual_targets = [12, 14]
        question_support_count = sum(int(token_id in self.support_ids) for token_id in input_ids[0, 1:3])
        strength = float(question_support_count)

        for predictor_position, target_id in zip(factual_positions, factual_targets):
            logits[0, predictor_position - 1, target_id] = strength
            logits[0, predictor_position - 1, (target_id + 1) % vocab_size] = 0.0

        return SimpleNamespace(logits=logits)


def test_replace_token_ids_does_not_modify_answer_positions() -> None:
    """Question-token replacement must leave answer token IDs unchanged."""
    input_ids = np.array([[1, 10, 11, 2, 12, 13, 14]], dtype=np.int64)
    replaced = replace_token_ids(input_ids, positions=1, replacement_id=97)

    assert replaced[0, 1] == 97
    assert np.array_equal(replaced[0, 4:], input_ids[0, 4:])


def test_replace_token_ids_supports_batch_positions() -> None:
    """Batch replacement should allow one target position per row."""
    input_ids = np.array(
        [
            [1, 10, 11, 2, 12],
            [1, 20, 21, 2, 22],
        ],
        dtype=np.int64,
    )
    replaced = replace_token_ids(input_ids, positions=[1, 2], replacement_id=97)

    assert replaced[0, 1] == 97
    assert replaced[1, 2] == 97
    assert replaced[0, 4] == 12
    assert replaced[1, 4] == 22


def test_compute_question_support_effects_returns_expected_statistics() -> None:
    """Support-effect statistics should reflect positive factual dependence."""
    sample = QASample(
        id="sample-1",
        question="Who founded",
        answer="Microsoft in 1995",
        label=0,
        reference_answers=[],
        dataset="debug",
        meta={},
    )
    config = ExperimentConfig(
        model_name="toy",
        max_length=16,
        selected_layers=[0],
        feature_output_path="outputs/features/toy.jsonl",
        detector_config={"question_replacement_strategy": "-", "question_support_top_k": 2},
        seed=42,
    )

    result = compute_question_support_effects(
        model=_MockModel(support_ids={10, 11}),
        tokenizer=_FakeTokenizer(),
        sample=sample,
        config=config,
    )

    effects = result["question_support_effects"]
    assert effects.shape == (2,)
    assert np.all(effects > 0.0)
    assert result["mean"] > 0.0
    assert result["std"] == 0.0
    assert result["max"] > 0.0
    assert result["topk_mean"] == result["mean"]
    assert result["sparsity"] == 0.0
    assert result["entropy"] > 0.0
    assert result["key_support_ratio"] == 1.0


def test_key_support_ratio_handles_zero_total_support() -> None:
    """If no question token has positive support, the key-support ratio should be zero."""
    sample = QASample(
        id="sample-2",
        question="Who founded",
        answer="Microsoft in 1995",
        label=0,
        reference_answers=[],
        dataset="debug",
        meta={},
    )
    config = ExperimentConfig(
        model_name="toy",
        max_length=16,
        selected_layers=[0],
        feature_output_path="outputs/features/toy.jsonl",
        detector_config={"question_replacement_strategy": "-", "question_support_top_k": 2},
        seed=42,
    )

    result = compute_question_support_effects(
        model=_MockModel(support_ids=set()),
        tokenizer=_FakeTokenizer(),
        sample=sample,
        config=config,
    )

    assert np.allclose(result["question_support_effects"], 0.0)
    assert result["key_support_ratio"] == 0.0
    assert result["entropy"] == 0.0
