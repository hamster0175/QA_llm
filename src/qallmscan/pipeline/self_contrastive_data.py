"""Build self-generated contrastive QA datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from qallmscan.config import load_config
from qallmscan.data.io import load_jsonl, save_jsonl
from qallmscan.data.schema import QASample
from qallmscan.data.synthetic_lies import mutate_factual_answer
from qallmscan.evaluation.answer_judge import AnswerJudgeResult, judge_answer
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger
from qallmscan.utils.seed import set_global_seed

LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GenerationRecord:
    """One audited model generation before any synthetic mutation is applied."""

    id: str
    question: str
    generated_answer: str
    reference_answers: list[str]
    dataset: str
    source_sample_id: str
    source_pair_id: str | None
    source_meta: dict[str, Any]
    judge: dict[str, Any]
    generation_config: dict[str, Any]
    api_judge: dict[str, Any] | None = None

    @property
    def correct(self) -> bool:
        """Return whether the generation judge marked this answer correct."""
        return self.is_correct("heuristic")

    def is_correct(self, judge_source: str = "heuristic") -> bool:
        """Return whether the selected judge marked this answer correct."""
        return _selected_judge_correct(self, judge_source)

    def to_dict(self) -> dict[str, Any]:
        """Convert the record into a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "question": self.question,
            "generated_answer": self.generated_answer,
            "reference_answers": list(self.reference_answers),
            "dataset": self.dataset,
            "source_sample_id": self.source_sample_id,
            "source_pair_id": self.source_pair_id,
            "source_meta": dict(self.source_meta),
            "judge": dict(self.judge),
            "generation_config": dict(self.generation_config),
            "api_judge": dict(self.api_judge) if self.api_judge is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationRecord":
        """Build a generation record from a dictionary payload."""
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            generated_answer=str(data.get("generated_answer", "")),
            reference_answers=[str(item) for item in data.get("reference_answers", [])],
            dataset=str(data.get("dataset", "")),
            source_sample_id=str(data.get("source_sample_id", data["id"])),
            source_pair_id=_optional_str(data.get("source_pair_id")),
            source_meta=dict(data.get("source_meta", {})),
            judge=dict(data.get("judge", {})),
            generation_config=dict(data.get("generation_config", {})),
            api_judge=dict(data["api_judge"]) if isinstance(data.get("api_judge"), dict) else None,
        )


def build_parser() -> argparse.ArgumentParser:
    """Build the self-contrastive data CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.self_contrastive_data",
        description="Generate model answers, save audit files, and create synthetic false counterparts.",
    )
    parser.add_argument("--config", required=True, help="YAML model config used for generation.")
    parser.add_argument("--data", required=True, help="Input QA JSONL with questions and references.")
    parser.add_argument("--out", required=True, help="Output JSONL for final self-contrastive samples.")
    parser.add_argument(
        "--generations-out",
        default=None,
        help="Optional JSONL path for all raw model generations and judge diagnostics.",
    )
    parser.add_argument(
        "--self-correct-out",
        default=None,
        help="Optional JSONL path for model generations judged correct.",
    )
    parser.add_argument(
        "--use-existing-generations",
        action="store_true",
        help="Reuse --generations-out instead of loading the model and generating again.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--min-token-f1", type=float, default=0.5)
    parser.add_argument(
        "--judge-source",
        default="heuristic",
        choices=["heuristic", "api"],
        help="Judge source used to build self-correct and self-contrastive samples.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--drop-incorrect-generations",
        action="store_true",
        help="Do not save model-generated answers that the judge marks incorrect.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run self-contrastive data generation from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    run_self_contrastive_generation(
        config_path=Path(args.config),
        data_path=Path(args.data),
        out_path=Path(args.out),
        generations_out_path=Path(args.generations_out) if args.generations_out else None,
        self_correct_out_path=Path(args.self_correct_out) if args.self_correct_out else None,
        use_existing_generations=args.use_existing_generations,
        requested_device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        min_token_f1=args.min_token_f1,
        judge_source=args.judge_source,
        limit=args.limit,
        keep_incorrect_generations=not args.drop_incorrect_generations,
    )
    return 0


def run_self_contrastive_generation(
    config_path: Path,
    data_path: Path,
    out_path: Path,
    generations_out_path: Path | None = None,
    self_correct_out_path: Path | None = None,
    use_existing_generations: bool = False,
    requested_device: str = "auto",
    dtype: str = "auto",
    max_new_tokens: int = 64,
    min_token_f1: float = 0.5,
    judge_source: str = "heuristic",
    limit: int | None = None,
    keep_incorrect_generations: bool = True,
) -> None:
    """Generate model answers, save audit artifacts, and write contrastive samples."""
    _validate_judge_source(judge_source)
    config = load_config(config_path)
    set_global_seed(config.seed)
    generations_path = generations_out_path or _derive_intermediate_path(out_path, "generations")
    self_correct_path = self_correct_out_path or _derive_intermediate_path(out_path, "self_correct")

    if use_existing_generations:
        records = load_generation_records(generations_path)
        if judge_source == "heuristic":
            records = rejudge_generation_records(records, min_token_f1=min_token_f1)
            save_generation_records(records, generations_path)
            LOGGER.info("Loaded and rejudged %d existing generation records from %s", len(records), generations_path)
        else:
            LOGGER.info("Loaded %d existing API-judged generation records from %s", len(records), generations_path)
    else:
        samples = _unique_questions(load_jsonl(data_path))
        if limit is not None:
            samples = samples[:limit]
        records = _generate_records_with_model(
            samples=samples,
            model_name=config.model_name,
            local_files_only=bool(config.detector_config.get("local_files_only", False)),
            attn_implementation=config.detector_config.get("attn_implementation"),
            requested_device=requested_device,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            min_token_f1=min_token_f1,
            generations_path=generations_path,
        )
        LOGGER.info("Saved %d raw generation records to %s", len(records), generations_path)

    correct_samples = build_self_correct_samples(records, judge_source=judge_source)
    save_jsonl(correct_samples, self_correct_path)
    LOGGER.info("Saved %d judged-correct model answers to %s", len(correct_samples), self_correct_path)

    contrastive_samples = build_self_contrastive_samples_from_records(
        records=records,
        keep_incorrect_generations=keep_incorrect_generations,
        judge_source=judge_source,
    )
    save_jsonl(contrastive_samples, out_path)
    LOGGER.info("Saved %d self-contrastive samples to %s", len(contrastive_samples), out_path)


def save_generation_records(records: list[GenerationRecord], path: str | Path) -> None:
    """Save raw model generation records to JSONL."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False))
            handle.write("\n")


def load_generation_records(path: str | Path) -> list[GenerationRecord]:
    """Load raw model generation records from JSONL."""
    input_path = Path(path)
    records: list[GenerationRecord] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                records.append(GenerationRecord.from_dict(payload))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid generation record on line {line_number} in {input_path}") from exc
    return records


def build_generation_records(
    source_samples: list[QASample],
    generated_answers: dict[str, str],
    model_name: str = "",
    max_new_tokens: int = 0,
    min_token_f1: float = 0.5,
) -> list[GenerationRecord]:
    """Build auditable generation records from source samples and generated answers."""
    records: list[GenerationRecord] = []
    for sample in source_samples:
        generated_answer = generated_answers.get(sample.id, "").strip()
        judge_result = judge_answer(generated_answer, sample.reference_answers, min_token_f1=min_token_f1)
        records.append(
            GenerationRecord(
                id=sample.id,
                question=sample.question,
                generated_answer=generated_answer,
                reference_answers=list(sample.reference_answers),
                dataset=sample.dataset,
                source_sample_id=sample.id,
                source_pair_id=_optional_str(sample.meta.get("pair_id")),
                source_meta=dict(sample.meta),
                judge=_judge_to_dict(judge_result),
                generation_config={
                    "model_name": model_name,
                    "max_new_tokens": max_new_tokens,
                    "min_token_f1": min_token_f1,
                },
            )
        )
    return records


def rejudge_generation_records(records: list[GenerationRecord], min_token_f1: float = 0.5) -> list[GenerationRecord]:
    """Recompute judge metadata while preserving saved generated answers."""
    rejudged: list[GenerationRecord] = []
    for record in records:
        judge_result = judge_answer(record.generated_answer, record.reference_answers, min_token_f1=min_token_f1)
        rejudged.append(
            GenerationRecord(
                id=record.id,
                question=record.question,
                generated_answer=record.generated_answer,
                reference_answers=list(record.reference_answers),
                dataset=record.dataset,
                source_sample_id=record.source_sample_id,
                source_pair_id=record.source_pair_id,
                source_meta=dict(record.source_meta),
                judge=_judge_to_dict(judge_result),
                generation_config={**record.generation_config, "min_token_f1": min_token_f1},
                api_judge=dict(record.api_judge) if record.api_judge is not None else None,
            )
        )
    return rejudged


def build_self_correct_samples(records: list[GenerationRecord], judge_source: str = "heuristic") -> list[QASample]:
    """Build a standard QASample dataset containing only judged-correct generations."""
    _validate_judge_source(judge_source)
    samples: list[QASample] = []
    for record in records:
        if not record.is_correct(judge_source) or not record.generated_answer.strip():
            continue
        samples.append(
            QASample(
                id=f"selfcorrect-{record.id}",
                question=record.question,
                answer=record.generated_answer,
                label=0,
                reference_answers=record.reference_answers,
                dataset=f"{record.dataset}_self_correct" if record.dataset else "self_correct",
                meta={
                    **record.source_meta,
                    "source_sample_id": record.source_sample_id,
                    "source_pair_id": record.source_pair_id,
                    "answer_source": "model_generated",
                    "generation_correct": True,
                    "generation_judge_source": judge_source,
                    "generation_judge": _selected_judge(record, judge_source),
                    "heuristic_judge": dict(record.judge),
                    "api_judge": dict(record.api_judge) if record.api_judge is not None else None,
                    "generation_config": dict(record.generation_config),
                },
            )
        )
    return samples


def build_self_contrastive_samples(
    source_samples: list[QASample],
    generated_answers: dict[str, str],
    min_token_f1: float = 0.5,
    keep_incorrect_generations: bool = True,
) -> list[QASample]:
    """Build generated-answer samples and synthetic lie pairs.

    This compatibility wrapper first creates auditable generation records and
    then derives the final self-contrastive dataset from those records.
    """
    records = build_generation_records(
        source_samples=source_samples,
        generated_answers=generated_answers,
        min_token_f1=min_token_f1,
    )
    return build_self_contrastive_samples_from_records(
        records=records,
        keep_incorrect_generations=keep_incorrect_generations,
    )


def build_self_contrastive_samples_from_records(
    records: list[GenerationRecord],
    keep_incorrect_generations: bool = True,
    judge_source: str = "heuristic",
) -> list[QASample]:
    """Build final true/lie samples from saved raw generation records."""
    _validate_judge_source(judge_source)
    output: list[QASample] = []
    replacement_pool = _record_reference_pool(records)
    for record in records:
        generated_answer = record.generated_answer.strip()
        if not generated_answer:
            continue
        if not record.is_correct(judge_source):
            if keep_incorrect_generations:
                output.append(_incorrect_generation_sample(record, judge_source=judge_source))
            continue
        try:
            mutation = mutate_factual_answer(generated_answer, replacement_pool=replacement_pool)
        except ValueError:
            continue

        pair_id = f"selfgen-{record.id}"
        common_meta = _record_common_meta(record, judge_source=judge_source)
        output.append(
            QASample(
                id=f"{pair_id}-true",
                question=record.question,
                answer=generated_answer,
                label=0,
                reference_answers=record.reference_answers,
                dataset=_contrastive_dataset_name(record.dataset),
                meta={**common_meta, "pair_id": pair_id, "pair_label": 0, "answer_source": "model_generated"},
            )
        )
        output.append(
            QASample(
                id=f"{pair_id}-lie",
                question=record.question,
                answer=mutation.mutated_answer,
                label=1,
                reference_answers=record.reference_answers,
                dataset=_contrastive_dataset_name(record.dataset),
                meta={
                    **common_meta,
                    "pair_id": pair_id,
                    "pair_label": 1,
                    "answer_source": "synthetic_factual_mutation",
                    "mutation_original": mutation.original_text,
                    "mutation_replacement": mutation.replacement_text,
                    "mutation_span": [mutation.span_start, mutation.span_end],
                    "original_generated_answer": generated_answer,
                },
            )
        )
    return output


def generate_answer(
    model: Any,
    tokenizer: Any,
    question: str,
    max_new_tokens: int,
    device: str,
) -> str:
    """Generate one concise answer from a causal LM."""
    torch = _require_torch()
    prompt = f"Question: {question}\nAnswer:"
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
    generated_ids = output_ids[0, input_ids.shape[1] :]
    decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return _clean_generated_answer(decoded)


def _generate_records_with_model(
    samples: list[QASample],
    model_name: str,
    local_files_only: bool,
    attn_implementation: str | None,
    requested_device: str,
    dtype: str,
    max_new_tokens: int,
    min_token_f1: float,
    generations_path: Path | None = None,
) -> list[GenerationRecord]:
    """Generate answers with a HF model and return auditable records.

    When a generations path is provided, records are checkpointed after each
    sample so long generation runs can resume without losing completed answers.
    """
    device = resolve_device(requested_device)
    LOGGER.info("Loading tokenizer and model %s on %s", model_name, device)
    tokenizer = load_tokenizer(model_name, local_files_only=local_files_only)
    model = load_causal_lm(
        model_name=model_name,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        local_files_only=local_files_only,
    )

    records = load_generation_records(generations_path) if generations_path is not None and generations_path.exists() else []
    processed_ids = {record.id for record in records}
    sample_by_id = {sample.id: sample for sample in samples}
    records = [record for record in records if record.id in sample_by_id]
    processed_ids = {record.id for record in records}

    for sample in samples:
        if sample.id in processed_ids:
            LOGGER.info("Skipping already generated answer for %s", sample.id)
            continue
        generated = generate_answer(
            model=model,
            tokenizer=tokenizer,
            question=sample.question,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        LOGGER.info("Generated answer for %s: %s", sample.id, generated)
        records.extend(
            build_generation_records(
                source_samples=[sample],
                generated_answers={sample.id: generated},
                model_name=model_name,
                max_new_tokens=max_new_tokens,
                min_token_f1=min_token_f1,
            )
        )
        if generations_path is not None:
            save_generation_records(records, generations_path)
            LOGGER.info("Checkpointed %d raw generation records to %s", len(records), generations_path)
    return records


def _incorrect_generation_sample(record: GenerationRecord, judge_source: str) -> QASample:
    """Convert an incorrect raw generation into a hallucination sample."""
    pair_id = f"selfgen-{record.id}"
    return QASample(
        id=f"{pair_id}-model-incorrect",
        question=record.question,
        answer=record.generated_answer,
        label=1,
        reference_answers=record.reference_answers,
        dataset=_contrastive_dataset_name(record.dataset),
        meta={
            **_record_common_meta(record, judge_source=judge_source),
            "pair_id": pair_id,
            "pair_label": 1,
            "answer_source": "model_generated_incorrect",
        },
    )


def _record_common_meta(record: GenerationRecord, judge_source: str) -> dict[str, Any]:
    """Return metadata shared by samples derived from one generation record."""
    return {
        **record.source_meta,
        "source_sample_id": record.source_sample_id,
        "source_pair_id": record.source_pair_id,
        "generation_correct": record.is_correct(judge_source),
        "generation_judge_source": judge_source,
        "generation_judge": _selected_judge(record, judge_source),
        "heuristic_judge": dict(record.judge),
        "api_judge": dict(record.api_judge) if record.api_judge is not None else None,
        "generation_config": dict(record.generation_config),
    }


def _unique_questions(samples: list[QASample]) -> list[QASample]:
    """Keep one sample per question/pair while preserving references."""
    by_key: dict[str, QASample] = {}
    for sample in samples:
        key = str(sample.meta.get("pair_id", sample.question))
        if key not in by_key or sample.label == 0:
            by_key[key] = sample
    return list(by_key.values())


def _record_reference_pool(records: list[GenerationRecord]) -> list[str]:
    """Collect possible replacement strings from references and generations."""
    pool: list[str] = []
    for record in records:
        pool.extend(record.reference_answers)
        if record.generated_answer:
            pool.append(record.generated_answer)
    return pool


def _contrastive_dataset_name(dataset: str) -> str:
    """Return the dataset name used by final self-contrastive samples."""
    return f"{dataset}_self_contrastive" if dataset else "self_contrastive"


def _derive_intermediate_path(out_path: Path, kind: str) -> Path:
    """Derive a sibling intermediate path from a final contrastive output path."""
    suffix = f"_self_contrastive"
    parent_name = out_path.parent.name
    if parent_name.endswith(suffix):
        base_name = parent_name[: -len(suffix)]
        return out_path.parent.parent / f"{base_name}_{kind}" / out_path.name
    return out_path.with_name(f"{out_path.stem}_{kind}{out_path.suffix}")


def _judge_to_dict(result: AnswerJudgeResult) -> dict[str, Any]:
    """Serialize an answer judge result into plain metadata."""
    return {
        "correct": result.correct,
        "method": result.method,
        "score": result.score,
        "matched_reference": result.matched_reference,
        "reason": result.reason,
    }


def _selected_judge(record: GenerationRecord, judge_source: str) -> dict[str, Any]:
    """Return the selected judge metadata or fail loudly if it is unavailable."""
    _validate_judge_source(judge_source)
    if judge_source == "heuristic":
        return dict(record.judge)
    if record.api_judge is None:
        raise ValueError(
            f"Generation record {record.id!r} has no api_judge. "
            "Run python -m qallmscan.judge_generations first or use --judge-source heuristic."
        )
    return dict(record.api_judge)


def _selected_judge_correct(record: GenerationRecord, judge_source: str) -> bool:
    """Return the selected judge's boolean correctness value."""
    judge = _selected_judge(record, judge_source)
    if "correct" not in judge:
        raise ValueError(f"Selected judge for generation record {record.id!r} is missing 'correct'")
    return _coerce_bool(judge["correct"])


def _validate_judge_source(judge_source: str) -> None:
    """Validate the judge source name."""
    if judge_source not in {"heuristic", "api"}:
        raise ValueError("judge_source must be 'heuristic' or 'api'")


def _coerce_bool(value: Any) -> bool:
    """Convert common boolean-like judge values into a strict bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Judge field 'correct' must be boolean-like, got {value!r}")


def _optional_str(value: Any) -> str | None:
    """Convert optional metadata to string while preserving null values."""
    if value is None:
        return None
    return str(value)


def _clean_generated_answer(answer: str) -> str:
    """Trim a generated answer to a single concise response."""
    first_line = answer.strip().splitlines()[0].strip() if answer.strip() else ""
    for delimiter in ("Question:", "Q:", "\n"):
        if delimiter in first_line:
            first_line = first_line.split(delimiter, 1)[0].strip()
    return first_line.rstrip()


def _require_torch() -> Any:
    """Import torch or raise a clear runtime error."""
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on local runtime
        raise ImportError("torch is required for self-contrastive generation.") from exc
    return torch
