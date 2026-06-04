"""Base classes for raw dataset converters."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from qallmscan.data.io import save_jsonl
from qallmscan.data.schema import QASample


class BaseDatasetConverter(ABC):
    """Template converter for standardizing raw datasets into QA-LLMScan JSONL splits.

    Subclasses only need to implement raw-data loading and sample construction.
    The base class owns the shared workflow: path validation, deterministic
    splitting, overwrite/resume behavior, and JSONL persistence.
    """

    dataset_name: ClassVar[str]
    subtype: ClassVar[str] = "default"
    train_filename: ClassVar[str] = "train.jsonl"
    test_filename: ClassVar[str] = "test.jsonl"

    def __init__(
        self,
        raw_path: Path,
        processed_dir: Path,
        test_size: float,
        seed: int,
        overwrite: bool = False,
    ) -> None:
        """Create a converter instance for one raw dataset source."""
        self.raw_path = Path(raw_path)
        self.processed_dir = Path(processed_dir)
        self.test_size = test_size
        self.seed = seed
        self.overwrite = overwrite

    @classmethod
    def key(cls) -> tuple[str, str]:
        """Return the registry key for this converter class."""
        return cls.dataset_name.lower(), cls.subtype.lower()

    def convert(self) -> tuple[Path, Path]:
        """Convert raw data into stable train/test JSONL files."""
        self._validate_test_size()
        train_path = self.processed_dir / self.train_filename
        test_path = self.processed_dir / self.test_filename
        if train_path.exists() and test_path.exists() and not self.overwrite:
            return train_path, test_path
        if not self.raw_path.exists():
            raise FileNotFoundError(f"Raw dataset file not found: {self.raw_path}")

        raw_rows = self.load_raw_rows()
        if not raw_rows:
            raise ValueError(f"{self.dataset_name}/{self.subtype} raw data must contain at least one usable row")

        train_indices, test_indices = self.split_indices(len(raw_rows))
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        save_jsonl(self.build_samples(raw_rows, train_indices, split="train"), train_path)
        save_jsonl(self.build_samples(raw_rows, test_indices, split="test"), test_path)
        return train_path, test_path

    @abstractmethod
    def load_raw_rows(self) -> list[Any]:
        """Load and validate raw dataset rows."""

    @abstractmethod
    def build_samples(self, rows: list[Any], indices: list[int], split: str) -> list[QASample]:
        """Build standardized QA samples for selected raw row indices."""

    def split_indices(self, row_count: int) -> tuple[list[int], list[int]]:
        """Return deterministic train/test raw-row index splits."""
        if row_count <= 0:
            raise ValueError("row_count must be positive")
        indices = list(range(row_count))
        random.Random(self.seed).shuffle(indices)
        split_at = int(row_count * (1.0 - self.test_size))
        return indices[:split_at], indices[split_at:]

    def _validate_test_size(self) -> None:
        """Validate the configured test split ratio."""
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be between 0 and 1")
