"""Replay saved generations through a causal LM to build online scalar features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.config import load_config
from qallmscan.features.online_generation import online_scalar_keys
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.pipeline.feature_store import save_feature_records
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.replay_online_features",
        description="Build online scalar prefix features by scoring saved generated answers.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--generations", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    run_replay_online_feature_extraction(
        config_path=Path(args.config),
        generations_path=Path(args.generations),
        out_path=Path(args.out),
        requested_device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        dataset_name=args.dataset_name,
    )
    return 0


def run_replay_online_feature_extraction(
    *,
    config_path: Path,
    generations_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    dtype: str = "auto",
    batch_size: int = 8,
    max_new_tokens: int | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rows = _load_generation_rows(generations_path)
    if not rows:
        raise ValueError(f"No generation rows found in {generations_path}")
    config = load_config(config_path)
    device = resolve_device(requested_device)
    LOGGER.info("Loading tokenizer and model %s on %s", config.model_name, device)
    tokenizer = load_tokenizer(
        config.model_name,
        local_files_only=bool(config.detector_config.get("local_files_only", False)),
    )
    model = load_causal_lm(
        model_name=config.model_name,
        device=device,
        dtype=dtype,
        attn_implementation=config.detector_config.get("attn_implementation"),
        local_files_only=bool(config.detector_config.get("local_files_only", False)),
    )
    torch = _require_torch()
    _ensure_tokenizer_has_pad_token(tokenizer)

    records: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        LOGGER.info("Replay-scoring generation rows %d-%d/%d", start + 1, start + len(batch), len(rows))
        records.extend(
            _score_batch(
                batch=batch,
                model=model,
                tokenizer=tokenizer,
                torch=torch,
                device=device,
                max_new_tokens=max_new_tokens,
                dataset_name=dataset_name,
            )
        )
    save_feature_records(records, out_path)
    summary = {"generations": str(generations_path), "out": str(out_path), "answers": len(rows), "rows": len(records)}
    LOGGER.info("Replay online features complete: %s", summary)
    return summary


def _score_batch(*, batch: list[dict[str, Any]], model: Any, tokenizer: Any, torch: Any, device: str, max_new_tokens: int | None, dataset_name: str | None) -> list[dict[str, Any]]:
    prepared = [_prepare_row(row, tokenizer=tokenizer, max_new_tokens=max_new_tokens) for row in batch]
    max_len = max(len(item["full_ids"]) for item in prepared)
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0) or 0)
    input_rows = []
    attention_rows = []
    for item in prepared:
        ids = list(item["full_ids"])
        pad = max_len - len(ids)
        input_rows.append(ids + [pad_id] * pad)
        attention_rows.append([1] * len(ids) + [0] * pad)
    input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
    attention_mask = torch.tensor(attention_rows, dtype=torch.long, device=device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False, use_cache=False)
    logits = torch.nan_to_num(outputs.logits.float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)

    records: list[dict[str, Any]] = []
    for batch_index, item in enumerate(prepared):
        answer_ids = item["answer_ids"]
        prompt_len = int(item["prompt_len"])
        row = item["row"]
        if not answer_ids:
            continue
        positions = torch.tensor([prompt_len + offset - 1 for offset in range(len(answer_ids))], dtype=torch.long, device=device)
        token_ids = torch.tensor(answer_ids, dtype=torch.long, device=device)
        step_logits = logits[batch_index, positions, :]
        logprobs = torch.log_softmax(step_logits, dim=-1)
        probs = torch.exp(logprobs)
        token_logprobs = logprobs.gather(1, token_ids.reshape(-1, 1)).squeeze(1).detach().cpu().numpy().astype(float).tolist()
        token_probs = probs.gather(1, token_ids.reshape(-1, 1)).squeeze(1).detach().cpu().numpy().astype(float).tolist()
        entropies = (-(probs * logprobs).sum(dim=-1)).detach().cpu().numpy().astype(float).tolist()
        top2 = torch.topk(probs, k=2, dim=-1).values.detach().cpu().numpy().astype(float)
        top1_probs = top2[:, 0].tolist()
        margins = (top2[:, 0] - top2[:, 1]).tolist()
        records.extend(_records_for_row(row=row, tokenizer=tokenizer, answer_ids=answer_ids, token_logprobs=token_logprobs, token_probs=token_probs, entropies=entropies, top1_probs=top1_probs, margins=margins, max_new_tokens=int(item["max_new_tokens"]), dataset_name=dataset_name))
    return records


def _prepare_row(row: dict[str, Any], *, tokenizer: Any, max_new_tokens: int | None) -> dict[str, Any]:
    prompt = _format_prompt(str(row.get("question", "")))
    answer = str(row.get("generated_answer") or "")
    prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
    if answer.strip():
        answer_ids = tokenizer(" " + answer.strip(), add_special_tokens=False).input_ids
    else:
        eos = getattr(tokenizer, "eos_token_id", None)
        answer_ids = [int(eos)] if eos is not None else []
    configured_max = row.get("generation_config", {}).get("max_new_tokens") if isinstance(row.get("generation_config"), dict) else None
    resolved_max = int(max_new_tokens or configured_max or max(len(answer_ids), 1))
    if len(answer_ids) > resolved_max:
        answer_ids = answer_ids[:resolved_max]
    return {"row": row, "prompt_len": len(prompt_ids), "answer_ids": answer_ids, "full_ids": prompt_ids + answer_ids, "max_new_tokens": resolved_max}


def _records_for_row(*, row: dict[str, Any], tokenizer: Any, answer_ids: list[int], token_logprobs: list[float], token_probs: list[float], entropies: list[float], top1_probs: list[float], margins: list[float], max_new_tokens: int, dataset_name: str | None) -> list[dict[str, Any]]:
    api_judge = row.get("api_judge") if isinstance(row.get("api_judge"), dict) else {}
    label = 0 if bool(api_judge.get("correct", False)) else 1
    source_meta = row.get("source_meta") if isinstance(row.get("source_meta"), dict) else {}
    generation_id = str(row.get("id") or row.get("source_sample_id"))
    source_question_id = str(source_meta.get("source_question_id") or row.get("source_pair_id") or generation_id)
    dataset = str(dataset_name or row.get("dataset") or "online_replay")
    feature_names = [f"online.{key}" for key in online_scalar_keys()]
    records: list[dict[str, Any]] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for step in range(1, len(answer_ids) + 1):
        generated_eos = eos_id is not None and int(answer_ids[step - 1]) == int(eos_id)
        scalars = _scalar_values(
            step_index=step,
            max_new_tokens=max_new_tokens,
            token_logprobs=token_logprobs[:step],
            token_probs=token_probs[:step],
            entropies=entropies[:step],
            top1_probs=top1_probs[:step],
            margins=margins[:step],
            generated_eos=generated_eos,
        )
        prefix_text = tokenizer.decode(answer_ids[:step], skip_special_tokens=True).strip()
        records.append(
            {
                "id": f"online-{generation_id}-step-{step:03d}",
                "label": int(label),
                "dataset": dataset,
                "pair_id": row.get("source_pair_id") or source_meta.get("pair_id"),
                "pair_label": source_meta.get("pair_label"),
                "feature_vector": np.asarray([scalars[key] for key in online_scalar_keys()], dtype=np.float64),
                "feature_names": feature_names,
                "diagnostics": {
                    "online_generation": {
                        "scalars": scalars,
                        "source_sample_id": generation_id,
                        "source_question_id": source_question_id,
                        "source_pair_id": row.get("source_pair_id"),
                        "base_sample_id": source_meta.get("base_sample_id", generation_id),
                        "generation_index": int(source_meta.get("generation_index", 0) or 0),
                        "num_generations": int(source_meta.get("num_generations", 1) or 1),
                        "decoding_strategy": "replay_scoring",
                        "step_index": step,
                        "max_new_tokens": max_new_tokens,
                        "capture_every": 1,
                        "prefix_text": prefix_text,
                        "generated_token_ids": list(answer_ids[:step]),
                        "generated_eos": generated_eos,
                        "label_source": "api_replay",
                        "api_correct": label == 0,
                        "api_label": label,
                        "final_generated_answer": str(row.get("generated_answer") or ""),
                    }
                },
            }
        )
    return records


def _scalar_values(*, step_index: int, max_new_tokens: int, token_logprobs: list[float], token_probs: list[float], entropies: list[float], top1_probs: list[float], margins: list[float], generated_eos: bool) -> dict[str, float]:
    logprobs = np.asarray(token_logprobs, dtype=np.float64)
    probs = np.asarray(token_probs, dtype=np.float64)
    entropy = np.asarray(entropies, dtype=np.float64)
    top1 = np.asarray(top1_probs, dtype=np.float64)
    margin = np.asarray(margins, dtype=np.float64)
    nll = -logprobs
    return {
        "step_index": float(step_index),
        "generated_token_count": float(logprobs.size),
        "max_new_tokens": float(max_new_tokens),
        "prefix_fraction": float(min(1.0, step_index / max_new_tokens)),
        "last_token_logprob": float(logprobs[-1]),
        "last_token_nll": float(nll[-1]),
        "last_token_entropy": float(entropy[-1]),
        "last_token_prob": float(probs[-1]),
        "last_top1_prob": float(top1[-1]),
        "last_top1_top2_margin": float(margin[-1]),
        "mean_token_nll": float(nll.mean()),
        "max_token_nll": float(nll.max()),
        "mean_token_entropy": float(entropy.mean()),
        "max_token_entropy": float(entropy.max()),
        "min_token_prob": float(probs.min()),
        "mean_top1_top2_margin": float(margin.mean()),
        "min_top1_top2_margin": float(margin.min()),
        "generated_eos": 1.0 if generated_eos else 0.0,
    }


def _load_generation_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _format_prompt(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def _ensure_tokenizer_has_pad_token(tokenizer: Any) -> None:
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = getattr(tokenizer, "eos_token", None) or getattr(tokenizer, "unk_token", None)


def _require_torch() -> Any:
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torch is required for replay online feature extraction.") from exc
    return torch


if __name__ == "__main__":
    raise SystemExit(main())
