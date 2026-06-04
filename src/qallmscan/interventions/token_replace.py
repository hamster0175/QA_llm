"""Token replacement interventions for question-token scans."""

from __future__ import annotations

from typing import Any

import numpy as np


def replace_token_ids(
    input_ids: np.ndarray,
    positions: int | list[int] | list[list[int]] | np.ndarray,
    replacement_id: int,
) -> np.ndarray:
    """Return a copy of ``input_ids`` with selected positions replaced.

    Supported cases:
    - 1D ``input_ids`` with a single integer position or a list of positions
    - 2D ``input_ids`` with:
      - a single integer column applied to every row
      - a list of per-row integer positions
      - a list of per-row position lists
    """
    input_ids_array = np.asarray(input_ids, dtype=np.int64)
    replaced = input_ids_array.copy()

    if replaced.ndim == 1:
        for position in _normalize_1d_positions(positions):
            _validate_position(position, replaced.shape[0])
            replaced[position] = replacement_id
        return replaced

    if replaced.ndim != 2:
        raise ValueError("input_ids must have shape [seq_len] or [batch, seq_len]")

    normalized_positions = _normalize_2d_positions(positions, batch_size=replaced.shape[0])
    for row_index, row_positions in enumerate(normalized_positions):
        for position in row_positions:
            _validate_position(position, replaced.shape[1])
            replaced[row_index, position] = replacement_id
    return replaced


def resolve_replacement_token_id(tokenizer: Any, strategy: str = "-") -> int:
    """Resolve a replacement token ID from a tokenizer and strategy name."""
    if strategy == "-":
        token_ids = tokenizer("-", add_special_tokens=False)["input_ids"]
        if not token_ids:
            raise ValueError("Tokenizer could not encode '-' into a token id")
        return int(token_ids[0])

    attribute_name = {
        "unk_token": "unk_token_id",
        "pad_token": "pad_token_id",
        "eos_token": "eos_token_id",
    }.get(strategy)
    if attribute_name is None:
        raise ValueError(f"Unsupported replacement strategy: {strategy}")

    replacement_id = getattr(tokenizer, attribute_name, None)
    if replacement_id is None:
        raise ValueError(f"Tokenizer does not define {attribute_name}")
    return int(replacement_id)


def _normalize_1d_positions(
    positions: int | list[int] | list[list[int]] | np.ndarray,
) -> list[int]:
    """Normalize 1D replacement positions into a flat integer list."""
    if isinstance(positions, (int, np.integer)):
        return [int(positions)]
    if isinstance(positions, np.ndarray):
        if positions.ndim != 1:
            raise ValueError("1D input_ids expects a scalar or 1D positions array")
        return [int(value) for value in positions.tolist()]
    if isinstance(positions, list):
        if any(isinstance(value, list) for value in positions):
            raise ValueError("1D input_ids does not support nested position lists")
        return [int(value) for value in positions]
    raise ValueError("Unsupported positions type for 1D input_ids")


def _normalize_2d_positions(
    positions: int | list[int] | list[list[int]] | np.ndarray,
    batch_size: int,
) -> list[list[int]]:
    """Normalize 2D replacement positions into per-row position lists."""
    if isinstance(positions, (int, np.integer)):
        return [[int(positions)] for _ in range(batch_size)]

    if isinstance(positions, np.ndarray):
        if positions.ndim == 1:
            positions = positions.tolist()
        else:
            raise ValueError("2D input_ids expects scalar, 1D, or nested position lists")

    if isinstance(positions, list):
        if not positions:
            return [[] for _ in range(batch_size)]
        if all(not isinstance(value, list) for value in positions):
            if len(positions) == batch_size:
                return [[int(value)] for value in positions]
            return [[int(value) for value in positions] for _ in range(batch_size)]
        if len(positions) != batch_size:
            raise ValueError("Nested position lists must match the batch size")
        return [[int(value) for value in row] for row in positions]

    raise ValueError("Unsupported positions type for 2D input_ids")


def _validate_position(position: int, sequence_length: int) -> None:
    """Validate one replacement position against the sequence length."""
    if position < 0 or position >= sequence_length:
        raise IndexError(f"Replacement position {position} is out of bounds for length {sequence_length}")
