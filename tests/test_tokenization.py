"""Tests for question-answer tokenization helpers."""

from __future__ import annotations

from qallmscan.tokenization import encode_qa


class _FakeEncoding(dict):
    """Minimal encoding object that mimics HuggingFace sequence ownership."""

    def __init__(self, payload: dict[str, list[int]], sequence_id_values: list[int | None]) -> None:
        super().__init__(payload)
        self._sequence_id_values = sequence_id_values

    def sequence_ids(self) -> list[int | None]:
        """Return sequence ownership for each token."""
        return list(self._sequence_id_values)


class _FakeTokenizer:
    """A tiny tokenizer stub for CPU-only unit tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._next_id = 1000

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
        sequence_ids: list[int | None] = []
        if add_special_tokens:
            input_ids.append(1)
            sequence_ids.append(None)

        for token in question_tokens:
            input_ids.append(self._token_to_id(token))
            sequence_ids.append(0)

        if add_special_tokens:
            input_ids.append(2)
            sequence_ids.append(None)

        for token in answer_tokens:
            input_ids.append(self._token_to_id(token))
            sequence_ids.append(1)

        input_ids = input_ids[:max_length]
        sequence_ids = sequence_ids[:max_length]
        attention_mask = [1] * len(input_ids)
        payload: dict[str, list[int] | list[tuple[int, int]]] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if return_offsets_mapping:
            offset_mapping: list[tuple[int, int]] = []
            question_cursor = 0
            answer_cursor = 0
            if add_special_tokens:
                offset_mapping.append((0, 0))
            for token in question_tokens:
                start = question.find(token, question_cursor)
                end = start + len(token)
                offset_mapping.append((start, end))
                question_cursor = end
            if add_special_tokens:
                offset_mapping.append((0, 0))
            for token in answer_tokens:
                start = answer.find(token, answer_cursor)
                end = start + len(token)
                offset_mapping.append((start, end))
                answer_cursor = end
            payload["offset_mapping"] = offset_mapping[:max_length]

        return _FakeEncoding(payload, sequence_id_values=sequence_ids)

    def _token_to_id(self, token: str) -> int:
        """Assign a deterministic fake vocabulary ID."""
        if token not in self._vocab:
            self._vocab[token] = self._next_id
            self._next_id += 1
        return self._vocab[token]


def test_encode_qa_separates_question_and_answer_masks() -> None:
    """Answer masks must not accidentally include question tokens."""
    tokenizer = _FakeTokenizer()
    encoded = encode_qa(
        tokenizer=tokenizer,
        question="Who wrote Hamlet",
        answer="William Shakespeare",
        max_length=32,
    )

    question_mask = encoded["question_token_mask"]
    answer_mask = encoded["answer_token_mask"]

    assert question_mask.sum() == 3
    assert answer_mask.sum() == 2
    assert not (question_mask & answer_mask).any()
    assert not answer_mask[:5].all()


def test_encode_qa_marks_only_answer_tokens_as_answer_mask() -> None:
    """Only the answer segment should be marked in ``answer_token_mask``."""
    tokenizer = _FakeTokenizer()
    encoded = encode_qa(
        tokenizer=tokenizer,
        question="capital of France",
        answer="Paris",
        max_length=32,
    )

    answer_positions = [index for index, flag in enumerate(encoded["answer_token_mask"]) if flag]
    assert answer_positions == [5]
