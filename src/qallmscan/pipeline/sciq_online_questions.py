"""Build closed-book SciQ online-generation question rows."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from qallmscan.data.io import save_jsonl
from qallmscan.data.schema import QASample
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
SPLIT_MAP = {"train": "train", "dev": "validation", "test": "test"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.sciq_online_questions",
        description="Download SciQ from Hugging Face and build closed-book online-generation QASample rows.",
    )
    parser.add_argument("--dataset", default="allenai/sciq")
    parser.add_argument("--config-name", default="default")
    parser.add_argument("--raw-out-dir", default="data/sciq_raw")
    parser.add_argument("--out-dir", default="data/sciq_online")
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--dev-limit", type=int, default=1000)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--request-sleep-seconds", type=float, default=1.0)
    parser.add_argument("--max-download-retries", type=int, default=8)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_sciq_online_question_build(
        dataset=args.dataset,
        config_name=args.config_name,
        raw_out_dir=Path(args.raw_out_dir),
        out_dir=Path(args.out_dir),
        train_limit=args.train_limit,
        dev_limit=args.dev_limit,
        test_limit=args.test_limit,
        seed=args.seed,
        page_size=args.page_size,
        timeout_seconds=args.timeout_seconds,
        request_sleep_seconds=args.request_sleep_seconds,
        max_download_retries=args.max_download_retries,
        force_download=args.force_download,
    )
    LOGGER.info("Built SciQ online question files: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def run_sciq_online_question_build(
    *,
    dataset: str = "allenai/sciq",
    config_name: str = "default",
    raw_out_dir: Path = Path("data/sciq_raw"),
    out_dir: Path = Path("data/sciq_online"),
    train_limit: int | None = 2000,
    dev_limit: int | None = 1000,
    test_limit: int | None = 1000,
    seed: int = 42,
    page_size: int = 100,
    timeout_seconds: float = 60.0,
    request_sleep_seconds: float = 1.0,
    max_download_retries: int = 8,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download SciQ raw splits and write closed-book online-generation inputs."""
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    limits = {"train": train_limit, "dev": dev_limit, "test": test_limit}
    summary: dict[str, Any] = {
        "dataset": dataset,
        "config_name": config_name,
        "raw_out_dir": str(raw_out_dir),
        "out_dir": str(out_dir),
        "seed": int(seed),
        "splits": {},
    }
    for output_split, hf_split in SPLIT_MAP.items():
        raw_path = raw_out_dir / f"{hf_split}.jsonl"
        rows = _load_or_download_split(
            dataset=dataset,
            config_name=config_name,
            hf_split=hf_split,
            raw_path=raw_path,
            page_size=page_size,
            timeout_seconds=timeout_seconds,
            request_sleep_seconds=request_sleep_seconds,
            max_download_retries=max_download_retries,
            force_download=force_download,
        )
        samples = build_sciq_online_samples(
            rows=rows,
            output_split=output_split,
            hf_split=hf_split,
            dataset=dataset,
            config_name=config_name,
            limit=limits[output_split],
            seed=seed,
        )
        out_path = out_dir / f"{output_split}_questions.jsonl"
        save_jsonl(samples, out_path)
        summary["splits"][output_split] = {
            "hf_split": hf_split,
            "raw_rows": len(rows),
            "output_rows": len(samples),
            "path": str(out_path),
            "raw_path": str(raw_path),
        }
    return summary


def build_sciq_online_samples(
    *,
    rows: list[dict[str, Any]],
    output_split: str,
    hf_split: str,
    dataset: str,
    config_name: str,
    limit: int | None,
    seed: int,
) -> list[QASample]:
    """Convert SciQ rows into closed-book QASample rows."""
    valid_rows = _validate_sciq_rows(rows)
    selected_indices = _selected_indices(len(valid_rows), split=output_split, limit=limit, seed=seed)
    samples: list[QASample] = []
    for sample_rank, row_index in enumerate(selected_indices):
        row = valid_rows[row_index]
        question = str(row["question"]).strip()
        correct_answer = str(row["correct_answer"]).strip()
        source_question_id = f"sciq-{hf_split}-{row_index:05d}"
        samples.append(
            QASample(
                id=f"{source_question_id}-question",
                question=question,
                answer=correct_answer,
                label=0,
                reference_answers=[correct_answer],
                dataset="sciq_online",
                meta={
                    "source": dataset,
                    "hf_dataset": dataset,
                    "hf_config": config_name,
                    "hf_split": hf_split,
                    "split": output_split,
                    "source_question_id": source_question_id,
                    "source_row_index": row_index,
                    "sample_rank": sample_rank,
                    "online_protocol": "closed_book_question_only",
                    "closed_book": True,
                    "support": str(row.get("support", "")),
                    "distractors": [
                        str(row.get("distractor1", "")),
                        str(row.get("distractor2", "")),
                        str(row.get("distractor3", "")),
                    ],
                },
            )
        )
    if not samples:
        raise ValueError(f"No usable SciQ rows were produced for split '{output_split}'")
    return samples


def _load_or_download_split(
    *,
    dataset: str,
    config_name: str,
    hf_split: str,
    raw_path: Path,
    page_size: int,
    timeout_seconds: float,
    request_sleep_seconds: float,
    max_download_retries: int,
    force_download: bool,
) -> list[dict[str, Any]]:
    if raw_path.exists() and not force_download:
        LOGGER.info("Loading existing SciQ raw split from %s", raw_path)
        return _load_raw_jsonl(raw_path)
    LOGGER.info("Downloading SciQ split %s/%s/%s", dataset, config_name, hf_split)
    rows = _download_hf_rows(
        dataset=dataset,
        config_name=config_name,
        split=hf_split,
        page_size=page_size,
        timeout_seconds=timeout_seconds,
        request_sleep_seconds=request_sleep_seconds,
        max_retries=max_download_retries,
    )
    _write_raw_jsonl(rows, raw_path)
    return rows


def _download_hf_rows(
    *,
    dataset: str,
    config_name: str,
    split: str,
    page_size: int,
    timeout_seconds: float,
    request_sleep_seconds: float,
    max_retries: int,
) -> list[dict[str, Any]]:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    rows: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None
    while total is None or len(rows) < total:
        payload = _request_rows_page(
            dataset=dataset,
            config_name=config_name,
            split=split,
            offset=offset,
            page_size=page_size,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        page_rows = payload.get("rows", [])
        if total is None:
            total = int(payload.get("num_rows_total") or payload.get("num_rows") or 0)
        if not page_rows:
            break
        rows.extend(dict(item["row"]) for item in page_rows if isinstance(item, dict) and isinstance(item.get("row"), dict))
        offset += len(page_rows)
        LOGGER.info("Downloaded SciQ %s rows: %d/%s", split, len(rows), total if total is not None else "?")
        if request_sleep_seconds > 0:
            time.sleep(request_sleep_seconds)
    if not rows:
        raise ValueError(f"Hugging Face returned no rows for {dataset}/{config_name}/{split}")
    return rows



def _request_rows_page(
    *,
    dataset: str,
    config_name: str,
    split: str,
    offset: int,
    page_size: int,
    timeout_seconds: float,
    max_retries: int,
) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError(
            "Downloading SciQ from Hugging Face requires the optional 'requests' package. "
            "Install requests or run once in an environment that has it, then reuse data/sciq_raw."
        ) from exc

    params = {
        "dataset": dataset,
        "config": config_name,
        "split": split,
        "offset": offset,
        "length": page_size,
    }
    last_error: Exception | None = None
    for attempt in range(max(0, max_retries) + 1):
        try:
            response = requests.get(HF_ROWS_ENDPOINT, params=params, timeout=timeout_seconds)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                sleep_seconds = float(retry_after) if retry_after else min(60.0, 5.0 * (2**attempt))
                LOGGER.warning(
                    "Hugging Face rows API returned 429 for %s offset=%d; retrying in %.1fs",
                    split,
                    offset,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)
                continue
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Hugging Face rows API response must be a JSON object")
            return payload
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            sleep_seconds = min(60.0, 2.0 * (2**attempt))
            LOGGER.warning(
                "Failed to fetch SciQ %s offset=%d on attempt %d/%d: %s; retrying in %.1fs",
                split,
                offset,
                attempt + 1,
                max_retries + 1,
                exc,
                sleep_seconds,
            )
            time.sleep(sleep_seconds)
    raise RuntimeError(f"Failed to fetch SciQ split={split} offset={offset}: {last_error}")

def _validate_sciq_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_rows = []
    for row in rows:
        if str(row.get("question", "")).strip() and str(row.get("correct_answer", "")).strip():
            valid_rows.append(dict(row))
    if not valid_rows:
        raise ValueError("SciQ rows must include non-empty question and correct_answer fields")
    return valid_rows


def _selected_indices(row_count: int, *, split: str, limit: int | None, seed: int) -> list[int]:
    indices = list(range(row_count))
    if limit is None or limit <= 0 or limit >= row_count:
        return indices
    if split == "train":
        shuffled = list(indices)
        random.Random(seed).shuffle(shuffled)
        return sorted(shuffled[:limit])
    return indices[:limit]


def _load_raw_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise ValueError(f"SciQ raw row on line {line_number} in {path} must be a JSON object")
            rows.append(payload)
    return _validate_sciq_rows(rows)


def _write_raw_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
