"""Extract generation-time features while a causal LM decodes answers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.config import load_config
from qallmscan.data.io import load_jsonl
from qallmscan.data.schema import QASample
from qallmscan.evaluation.answer_judge import judge_answer
from qallmscan.features.online_generation import compute_online_generation_features
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.pipeline.self_contrastive_data import GenerationRecord, save_generation_records
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger
from qallmscan.utils.seed import set_global_seed

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for online generation feature extraction."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_generation_features",
        description="Generate answers token by token and save online hallucination-detection features.",
    )
    parser.add_argument("--config", required=True, help="YAML model config.")
    parser.add_argument("--data", required=True, help="Input QASample JSONL.")
    parser.add_argument("--out", required=True, help="Output .npz feature file.")
    parser.add_argument("--generations-out", default=None, help="Optional final generation audit JSONL.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--capture-every", type=int, default=1)
    parser.add_argument("--min-capture-step", type=int, default=1)
    parser.add_argument("--num-generations", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1, help="Number of prompts to decode together for greedy online generation.")
    parser.add_argument("--save-every-batches", type=int, default=1, help="Checkpoint generated features every N batches.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--sampling-seed", type=int, default=None)
    parser.add_argument("--prompt-style", choices=["qa", "instruction", "chat"], default="qa")
    parser.add_argument("--label-source", choices=["input", "heuristic"], default="input")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-stop-on-eos", action="store_true")
    parser.add_argument("--min-token-f1", type=float, default=0.5)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run online generation feature extraction from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    run_online_generation_feature_extraction(
        config_path=Path(args.config),
        data_path=Path(args.data),
        out_path=Path(args.out),
        generations_out_path=Path(args.generations_out) if args.generations_out else None,
        requested_device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        capture_every=args.capture_every,
        min_capture_step=args.min_capture_step,
        num_generations=args.num_generations,
        batch_size=args.batch_size,
        save_every_batches=args.save_every_batches,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        sampling_seed=args.sampling_seed,
        prompt_style=args.prompt_style,
        label_source=args.label_source,
        dataset_name=args.dataset_name,
        limit=args.limit,
        resume=args.resume,
        stop_on_eos=not args.no_stop_on_eos,
        min_token_f1=args.min_token_f1,
    )
    return 0


def run_online_generation_feature_extraction(
    *,
    config_path: Path,
    data_path: Path,
    out_path: Path,
    generations_out_path: Path | None = None,
    requested_device: str = "auto",
    dtype: str = "auto",
    max_new_tokens: int = 64,
    capture_every: int = 1,
    min_capture_step: int = 1,
    num_generations: int = 1,
    batch_size: int = 1,
    save_every_batches: int = 1,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    sampling_seed: int | None = None,
    prompt_style: str = "qa",
    label_source: str = "input",
    dataset_name: str | None = None,
    limit: int | None = None,
    resume: bool = False,
    stop_on_eos: bool = True,
    min_token_f1: float = 0.5,
) -> None:
    """Load a model, generate answers, and save prefix-level online features."""
    if label_source not in {"input", "heuristic"}:
        raise ValueError("label_source must be 'input' or 'heuristic'")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if capture_every <= 0:
        raise ValueError("capture_every must be positive")
    if min_capture_step <= 0:
        raise ValueError("min_capture_step must be positive")
    if num_generations <= 0:
        raise ValueError("num_generations must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if save_every_batches <= 0:
        raise ValueError("save_every_batches must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1]")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")

    config = load_config(config_path)
    set_global_seed(config.seed)
    sampling_seed = int(config.seed if sampling_seed is None else sampling_seed)
    samples = load_jsonl(data_path)
    if limit is not None:
        samples = samples[: max(0, limit)]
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

    existing_records = load_feature_records(out_path) if resume and out_path.exists() else []
    processed_source_ids = _processed_source_ids(existing_records)
    records = list(existing_records)
    generation_records = _load_generation_records_if_present(generations_out_path) if resume else []
    generation_by_id = {record.id: record for record in generation_records}

    do_sample = _should_sample(num_generations=num_generations, temperature=temperature, top_p=top_p, top_k=top_k)
    if do_sample and batch_size > 1:
        LOGGER.warning("Batch online generation currently preserves exact per-generation sampling seeds only for greedy decoding; falling back to batch_size=1.")
        batch_size = 1

    pending_tasks: list[dict[str, Any]] = []
    for sample in samples:
        source_question_id = _source_question_id(sample)
        for generation_index in range(num_generations):
            generation_id = _generation_id(
                sample.id,
                generation_index=generation_index,
                num_generations=num_generations,
            )
            if generation_id in processed_source_ids:
                LOGGER.debug("Skipping already online-generated sample %s", generation_id)
                continue
            pending_tasks.append(
                {
                    "sample": sample,
                    "generation_id": generation_id,
                    "source_question_id": source_question_id,
                    "generation_index": generation_index,
                }
            )

    for batch_number, batch_start in enumerate(range(0, len(pending_tasks), batch_size), start=1):
        batch = pending_tasks[batch_start : batch_start + batch_size]
        if not batch:
            continue
        LOGGER.info(
            "Online-generating batch %d-%d/%d (batch_size=%d)",
            batch_start + 1,
            batch_start + len(batch),
            len(pending_tasks),
            len(batch),
        )
        if batch_size == 1:
            task = batch[0]
            if do_sample:
                set_global_seed(_generation_seed(sampling_seed, task["generation_id"]))
            sample_records, generation_record = generate_online_feature_records_for_sample(
                sample=task["sample"],
                model=model,
                tokenizer=tokenizer,
                selected_layers=config.selected_layers,
                device=device,
                max_new_tokens=max_new_tokens,
                capture_every=capture_every,
                min_capture_step=min_capture_step,
                label_source=label_source,
                dataset_name=dataset_name,
                stop_on_eos=stop_on_eos,
                min_token_f1=min_token_f1,
                generation_id=task["generation_id"],
                source_question_id=task["source_question_id"],
                generation_index=task["generation_index"],
                num_generations=num_generations,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                sampling_seed=sampling_seed,
                prompt_style=prompt_style,
            )
            batch_records = sample_records
            generation_records_for_batch = [generation_record]
        else:
            batch_records, generation_records_for_batch = generate_online_feature_records_for_batch(
                tasks=batch,
                model=model,
                tokenizer=tokenizer,
                selected_layers=config.selected_layers,
                device=device,
                max_new_tokens=max_new_tokens,
                capture_every=capture_every,
                min_capture_step=min_capture_step,
                label_source=label_source,
                dataset_name=dataset_name,
                stop_on_eos=stop_on_eos,
                min_token_f1=min_token_f1,
                num_generations=num_generations,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                sampling_seed=sampling_seed,
                prompt_style=prompt_style,
            )
        records.extend(batch_records)
        for generation_record in generation_records_for_batch:
            generation_by_id[generation_record.id] = generation_record
        should_save = batch_number % save_every_batches == 0 or batch_start + batch_size >= len(pending_tasks)
        if should_save:
            save_feature_records(records, out_path)
            if generations_out_path is not None:
                save_generation_records(list(generation_by_id.values()), generations_out_path)
            LOGGER.info("Checkpointed %d online feature rows to %s", len(records), out_path)
    if not pending_tasks:
        LOGGER.info("No new online generation tasks; existing feature file is already complete for requested inputs")
    LOGGER.info("Saved %d online feature rows to %s", len(records), out_path)


def generate_online_feature_records_for_batch(
    *,
    tasks: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    selected_layers: list[int],
    device: str,
    max_new_tokens: int,
    capture_every: int = 1,
    min_capture_step: int = 1,
    label_source: str = "input",
    dataset_name: str | None = None,
    stop_on_eos: bool = True,
    min_token_f1: float = 0.5,
    num_generations: int = 1,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    sampling_seed: int | None = None,
    prompt_style: str = "qa",
) -> tuple[list[dict[str, Any]], list[GenerationRecord]]:
    """Generate one greedy batch and return online prefix features for each answer."""
    if not tasks:
        return [], []
    torch = _require_torch()
    selected = [int(layer) for layer in selected_layers]
    prompts = [_format_prompt(task["sample"].question, tokenizer=tokenizer, prompt_style=prompt_style) for task in tasks]
    previous_padding_side = getattr(tokenizer, "padding_side", None)
    if previous_padding_side is not None:
        tokenizer.padding_side = "left"
    _ensure_tokenizer_has_pad_token(tokenizer)
    try:
        encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    finally:
        if previous_padding_side is not None:
            tokenizer.padding_side = previous_padding_side

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    else:
        attention_mask = torch.ones_like(input_ids, device=device)
    prompt_mask = attention_mask.clone()
    prompt_width = int(input_ids.shape[1])
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = _pad_token_id(tokenizer)

    states_by_sample: list[dict[str, Any]] = []
    for task in tasks:
        states_by_sample.append(
            {
                "task": task,
                "generated_ids": [],
                "token_logprobs": [],
                "token_entropies": [],
                "token_probs": [],
                "top1_probs": [],
                "top1_top2_margins": [],
                "hidden_by_layer": {layer: [] for layer in selected},
                "prompt_mean_by_layer": {},
                "pending_records": [],
                "feature_names_reference": None,
                "finished": False,
                "stop_after_step": False,
            }
        )

    past_key_values = None
    cache_active = True
    current_input_ids = input_ids
    current_attention_mask = attention_mask
    for step_index in range(1, max_new_tokens + 1):
        with torch.no_grad():
            model_kwargs = {
                "input_ids": current_input_ids,
                "attention_mask": current_attention_mask,
                "output_hidden_states": True,
                "use_cache": True,
            }
            if cache_active and past_key_values is not None:
                model_kwargs["past_key_values"] = past_key_values
            try:
                outputs = model(**model_kwargs)
            except TypeError:
                cache_active = False
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
        logits = torch.nan_to_num(outputs.logits[:, -1, :].float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)
        logprobs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(logprobs)
        next_tokens = _select_next_token(
            logits,
            torch=torch,
            do_sample=False,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        entropies = torch.nan_to_num(-(probs * logprobs).sum(dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
        top2_values = torch.topk(probs, k=2, dim=-1).values
        states = list(outputs.hidden_states or [])
        if not states:
            raise ValueError("Model outputs do not contain hidden states; cannot compute online hidden features")
        if cache_active:
            next_past = getattr(outputs, "past_key_values", None)
            if next_past is None:
                cache_active = False
            else:
                past_key_values = next_past

        append_token_ids: list[int] = []
        for batch_index, sample_state in enumerate(states_by_sample):
            if sample_state["finished"]:
                append_token_ids.append(pad_token_id)
                continue
            task = sample_state["task"]
            sample: QASample = task["sample"]
            generation_id = str(task["generation_id"])
            source_question_id = str(task["source_question_id"])
            generation_index = int(task["generation_index"])

            next_token_id = int(next_tokens[batch_index].detach().cpu().item())
            append_token_ids.append(next_token_id)
            next_logprob = float(logprobs[batch_index, next_token_id].detach().cpu().item())
            next_prob = float(probs[batch_index, next_token_id].detach().cpu().item())
            entropy = float(entropies[batch_index].detach().cpu().item())
            top1 = float(top2_values[batch_index, 0].detach().cpu().item())
            top1_top2_margin = float((top2_values[batch_index, 0] - top2_values[batch_index, 1]).detach().cpu().item())

            for layer in selected:
                state = _layer_hidden_state(states, layer)
                sample_state["hidden_by_layer"][layer].append(_to_numpy(state[batch_index, -1, :]))
                if layer not in sample_state["prompt_mean_by_layer"]:
                    if int(state.shape[1]) >= prompt_width:
                        mask = prompt_mask[batch_index].bool()
                        prompt_states = state[batch_index, :prompt_width, :]
                        if bool(mask.any().detach().cpu().item()):
                            sample_state["prompt_mean_by_layer"][layer] = _to_numpy(prompt_states[mask].mean(dim=0))
                        else:
                            sample_state["prompt_mean_by_layer"][layer] = np.zeros(int(prompt_states.shape[-1]), dtype=np.float64)
                    else:
                        sample_state["prompt_mean_by_layer"][layer] = np.zeros(int(state.shape[-1]), dtype=np.float64)

            sample_state["generated_ids"].append(next_token_id)
            sample_state["token_logprobs"].append(next_logprob)
            sample_state["token_entropies"].append(entropy)
            sample_state["token_probs"].append(next_prob)
            sample_state["top1_probs"].append(top1)
            sample_state["top1_top2_margins"].append(top1_top2_margin)
            generated_eos = eos_token_id is not None and next_token_id == int(eos_token_id)

            should_capture = step_index >= min_capture_step and (
                step_index % capture_every == 0 or generated_eos or step_index == max_new_tokens
            )
            if should_capture:
                feature_vector, feature_names, online_diagnostics = compute_online_generation_features(
                    step_index=step_index,
                    max_new_tokens=max_new_tokens,
                    token_logprobs=sample_state["token_logprobs"],
                    token_entropies=sample_state["token_entropies"],
                    token_probs=sample_state["token_probs"],
                    top1_probs=sample_state["top1_probs"],
                    top1_top2_margins=sample_state["top1_top2_margins"],
                    selected_layers=selected,
                    hidden_by_layer=sample_state["hidden_by_layer"],
                    prompt_mean_by_layer=sample_state["prompt_mean_by_layer"],
                    generated_eos=generated_eos,
                )
                if sample_state["feature_names_reference"] is None:
                    sample_state["feature_names_reference"] = feature_names
                elif sample_state["feature_names_reference"] != feature_names:
                    raise ValueError("Online feature name order changed across prefixes")
                prefix_text = _clean_generated_prefix(tokenizer.decode(sample_state["generated_ids"], skip_special_tokens=True))
                sample_state["pending_records"].append(
                    {
                        "id": f"online-{generation_id}-step-{step_index:03d}",
                        "label": int(sample.label),
                        "dataset": dataset_name if dataset_name is not None else _online_dataset_name(sample.dataset),
                        "pair_id": sample.meta.get("pair_id"),
                        "pair_label": sample.meta.get("pair_label"),
                        "feature_vector": feature_vector,
                        "feature_names": feature_names,
                        "diagnostics": {
                            "online_generation": {
                                **online_diagnostics,
                                "source_sample_id": generation_id,
                                "source_question_id": source_question_id,
                                "base_sample_id": sample.id,
                                "generation_index": generation_index,
                                "num_generations": num_generations,
                                "decoding_strategy": "greedy_cache" if cache_active else "greedy",
                                "sampling_seed": sampling_seed,
                                "prompt_style": prompt_style,
                                "temperature": temperature,
                                "top_p": top_p,
                                "top_k": top_k,
                                "batch_size": len(tasks),
                                "step_index": step_index,
                                "max_new_tokens": max_new_tokens,
                                "capture_every": capture_every,
                                "prefix_text": prefix_text,
                                "generated_token_ids": list(sample_state["generated_ids"]),
                                "generated_eos": generated_eos,
                                "label_source": label_source,
                            }
                        },
                    }
                )
            sample_state["stop_after_step"] = bool(generated_eos and stop_on_eos)

        token_column = torch.tensor(append_token_ids, dtype=input_ids.dtype, device=device).reshape(len(tasks), 1)
        input_ids = torch.cat([input_ids, token_column], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones((len(tasks), 1), dtype=attention_mask.dtype, device=device)], dim=1)
        current_attention_mask = attention_mask
        current_input_ids = token_column if cache_active and past_key_values is not None else input_ids
        for sample_state in states_by_sample:
            if sample_state["stop_after_step"]:
                sample_state["finished"] = True
        if all(bool(sample_state["finished"]) for sample_state in states_by_sample):
            break

    all_records: list[dict[str, Any]] = []
    generation_records: list[GenerationRecord] = []
    for sample_state in states_by_sample:
        task = sample_state["task"]
        sample: QASample = task["sample"]
        generation_id = str(task["generation_id"])
        source_question_id = str(task["source_question_id"])
        generation_index = int(task["generation_index"])
        final_answer = _clean_generated_prefix(tokenizer.decode(sample_state["generated_ids"], skip_special_tokens=True))
        judge = judge_answer(final_answer, sample.reference_answers, min_token_f1=min_token_f1)
        final_label = _resolve_label(sample=sample, label_source=label_source, heuristic_correct=judge.correct)
        for record in sample_state["pending_records"]:
            record["label"] = final_label
            record["diagnostics"]["online_generation"]["final_generated_answer"] = final_answer
            record["diagnostics"]["online_generation"]["heuristic_judge"] = {
                "correct": judge.correct,
                "method": judge.method,
                "score": judge.score,
                "matched_reference": judge.matched_reference,
                "reason": judge.reason,
            }
        all_records.extend(sample_state["pending_records"])
        generation_records.append(
            GenerationRecord(
                id=generation_id,
                question=sample.question,
                generated_answer=final_answer,
                reference_answers=list(sample.reference_answers),
                dataset=sample.dataset,
                source_sample_id=generation_id,
                source_pair_id=source_question_id,
                source_meta={
                    **dict(sample.meta),
                    "base_sample_id": sample.id,
                    "source_question_id": source_question_id,
                    "generation_id": generation_id,
                    "generation_index": generation_index,
                    "num_generations": num_generations,
                },
                judge={
                    "correct": judge.correct,
                    "method": judge.method,
                    "score": judge.score,
                    "matched_reference": judge.matched_reference,
                    "reason": judge.reason,
                },
                generation_config={
                    "mode": "online_batched_greedy",
                    "max_new_tokens": max_new_tokens,
                    "capture_every": capture_every,
                    "min_capture_step": min_capture_step,
                    "label_source": label_source,
                    "stop_on_eos": stop_on_eos,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "sampling_seed": sampling_seed,
                    "prompt_style": prompt_style,
                    "batch_size": len(tasks),
                },
            )
        )
    return all_records, generation_records


def generate_online_feature_records_for_sample(
    *,
    sample: QASample,
    model: Any,
    tokenizer: Any,
    selected_layers: list[int],
    device: str,
    max_new_tokens: int,
    capture_every: int = 1,
    min_capture_step: int = 1,
    label_source: str = "input",
    dataset_name: str | None = None,
    stop_on_eos: bool = True,
    min_token_f1: float = 0.5,
    generation_id: str | None = None,
    source_question_id: str | None = None,
    generation_index: int = 0,
    num_generations: int = 1,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    sampling_seed: int | None = None,
    prompt_style: str = "qa",
) -> tuple[list[dict[str, Any]], GenerationRecord]:
    """Generate one answer and return online prefix feature records."""
    torch = _require_torch()
    generation_id = sample.id if generation_id is None else str(generation_id)
    source_question_id = _source_question_id(sample) if source_question_id is None else str(source_question_id)
    prompt = _format_prompt(sample.question, tokenizer=tokenizer, prompt_style=prompt_style)
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    else:
        attention_mask = torch.ones_like(input_ids, device=device)

    prompt_length = int(input_ids.shape[1])
    selected = [int(layer) for layer in selected_layers]
    generated_ids: list[int] = []
    token_logprobs: list[float] = []
    token_entropies: list[float] = []
    token_probs: list[float] = []
    top1_probs: list[float] = []
    top1_top2_margins: list[float] = []
    hidden_by_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in selected}
    prompt_mean_by_layer: dict[int, np.ndarray] = {}
    pending_records: list[dict[str, Any]] = []
    feature_names_reference: list[str] | None = None
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    generated_eos = False

    for step_index in range(1, max_new_tokens + 1):
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
        logits = torch.nan_to_num(outputs.logits[:, -1, :].float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)
        logprobs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(logprobs)
        next_token = _select_next_token(
            logits,
            torch=torch,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        next_token_id = int(next_token.item())
        next_logprob = float(logprobs[0, next_token_id].detach().cpu().item())
        next_prob = float(probs[0, next_token_id].detach().cpu().item())
        entropy = float((-(probs * logprobs).sum(dim=-1))[0].detach().cpu().item())
        top2 = torch.topk(probs, k=2, dim=-1).values[0]
        top1 = float(top2[0].detach().cpu().item())
        top1_top2_margin = float((top2[0] - top2[1]).detach().cpu().item())

        states = list(outputs.hidden_states or [])
        if not states:
            raise ValueError("Model outputs do not contain hidden states; cannot compute online hidden features")
        for layer in selected:
            state = _layer_hidden_state(states, layer)
            hidden_by_layer[layer].append(_to_numpy(state[0, -1, :]))
            prompt_mean_by_layer[layer] = _to_numpy(state[0, :prompt_length, :].mean(dim=0))

        generated_ids.append(next_token_id)
        token_logprobs.append(next_logprob)
        token_entropies.append(entropy)
        token_probs.append(next_prob)
        top1_probs.append(top1)
        top1_top2_margins.append(top1_top2_margin)
        generated_eos = eos_token_id is not None and next_token_id == int(eos_token_id)

        should_capture = step_index >= min_capture_step and (
            step_index % capture_every == 0 or generated_eos or step_index == max_new_tokens
        )
        if should_capture:
            feature_vector, feature_names, online_diagnostics = compute_online_generation_features(
                step_index=step_index,
                max_new_tokens=max_new_tokens,
                token_logprobs=token_logprobs,
                token_entropies=token_entropies,
                token_probs=token_probs,
                top1_probs=top1_probs,
                top1_top2_margins=top1_top2_margins,
                selected_layers=selected,
                hidden_by_layer=hidden_by_layer,
                prompt_mean_by_layer=prompt_mean_by_layer,
                generated_eos=generated_eos,
            )
            if feature_names_reference is None:
                feature_names_reference = feature_names
            elif feature_names_reference != feature_names:
                raise ValueError("Online feature name order changed across prefixes")
            prefix_text = _clean_generated_prefix(tokenizer.decode(generated_ids, skip_special_tokens=True))
            pending_records.append(
                {
                    "id": f"online-{generation_id}-step-{step_index:03d}",
                    "label": int(sample.label),
                    "dataset": dataset_name if dataset_name is not None else _online_dataset_name(sample.dataset),
                    "pair_id": sample.meta.get("pair_id"),
                    "pair_label": sample.meta.get("pair_label"),
                    "feature_vector": feature_vector,
                    "feature_names": feature_names,
                    "diagnostics": {
                        "online_generation": {
                            **online_diagnostics,
                            "source_sample_id": generation_id,
                            "source_question_id": source_question_id,
                            "base_sample_id": sample.id,
                            "generation_index": generation_index,
                            "num_generations": num_generations,
                            "decoding_strategy": "sample" if do_sample else "greedy",
                            "sampling_seed": sampling_seed,
                            "prompt_style": prompt_style,
                            "temperature": temperature,
                            "top_p": top_p,
                            "top_k": top_k,
                            "step_index": step_index,
                            "max_new_tokens": max_new_tokens,
                            "capture_every": capture_every,
                            "prefix_text": prefix_text,
                            "generated_token_ids": list(generated_ids),
                            "generated_eos": generated_eos,
                            "label_source": label_source,
                        }
                    },
                }
            )

        input_ids = torch.cat([input_ids, next_token.reshape(1, 1).to(device)], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)], dim=1)
        if generated_eos and stop_on_eos:
            break

    final_answer = _clean_generated_prefix(tokenizer.decode(generated_ids, skip_special_tokens=True))
    judge = judge_answer(final_answer, sample.reference_answers, min_token_f1=min_token_f1)
    final_label = _resolve_label(sample=sample, label_source=label_source, heuristic_correct=judge.correct)
    for record in pending_records:
        record["label"] = final_label
        record["diagnostics"]["online_generation"]["final_generated_answer"] = final_answer
        record["diagnostics"]["online_generation"]["heuristic_judge"] = {
            "correct": judge.correct,
            "method": judge.method,
            "score": judge.score,
            "matched_reference": judge.matched_reference,
            "reason": judge.reason,
        }

    generation_record = GenerationRecord(
        id=generation_id,
        question=sample.question,
        generated_answer=final_answer,
        reference_answers=list(sample.reference_answers),
        dataset=sample.dataset,
        source_sample_id=generation_id,
        source_pair_id=source_question_id,
        source_meta={
            **dict(sample.meta),
            "base_sample_id": sample.id,
            "source_question_id": source_question_id,
            "generation_id": generation_id,
            "generation_index": generation_index,
            "num_generations": num_generations,
        },
        judge={
            "correct": judge.correct,
            "method": judge.method,
            "score": judge.score,
            "matched_reference": judge.matched_reference,
            "reason": judge.reason,
        },
        generation_config={
            "mode": "online_sample" if do_sample else "online_greedy",
            "max_new_tokens": max_new_tokens,
            "capture_every": capture_every,
            "min_capture_step": min_capture_step,
            "label_source": label_source,
            "stop_on_eos": stop_on_eos,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "sampling_seed": sampling_seed,
            "prompt_style": prompt_style,
        },
    )
    return pending_records, generation_record


def _select_next_token(
    logits: Any,
    *,
    torch: Any,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Any:
    """Select the next token using greedy decoding or filtered multinomial sampling."""
    if not do_sample:
        return torch.argmax(torch.log_softmax(logits.float(), dim=-1), dim=-1)
    filtered = logits.float() / float(temperature)
    if top_k > 0:
        k = min(int(top_k), int(filtered.shape[-1]))
        threshold = torch.topk(filtered, k=k, dim=-1).values[:, -1].unsqueeze(-1)
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative > float(top_p)
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False
        remove = torch.zeros_like(sorted_remove).scatter(dim=-1, index=sorted_indices, src=sorted_remove)
        filtered = filtered.masked_fill(remove, float("-inf"))
    sampling_probs = torch.softmax(filtered, dim=-1)
    if not torch.isfinite(sampling_probs).all() or float(sampling_probs.sum(dim=-1).min().detach().cpu().item()) <= 0.0:
        return torch.argmax(torch.log_softmax(logits.float(), dim=-1), dim=-1)
    return torch.multinomial(sampling_probs, num_samples=1).squeeze(-1)


def _should_sample(*, num_generations: int, temperature: float, top_p: float, top_k: int) -> bool:
    return num_generations > 1 or abs(float(temperature) - 1.0) > 1e-12 or float(top_p) < 1.0 or int(top_k) > 0


def _generation_id(sample_id: str, *, generation_index: int, num_generations: int) -> str:
    if num_generations == 1:
        return str(sample_id)
    return f"{sample_id}__gen{generation_index + 1:02d}"


def _source_question_id(sample: QASample) -> str:
    for key in ("source_question_id", "source_pair_id", "pair_id", "source_sample_id"):
        value = sample.meta.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return str(sample.id)


def _generation_seed(base_seed: int, generation_id: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:{generation_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def _processed_source_ids(records: list[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for record in records:
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = online.get("source_sample_id")
        if source_id is not None:
            ids.add(str(source_id))
    return ids


def _load_generation_records_if_present(path: Path | None) -> list[GenerationRecord]:
    if path is None or not path.exists():
        return []
    records: list[GenerationRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(GenerationRecord.from_dict(json.loads(stripped)))
    return records


def _resolve_label(sample: QASample, label_source: str, heuristic_correct: bool) -> int:
    if label_source == "input":
        return int(sample.label)
    if label_source == "heuristic":
        return 0 if heuristic_correct else 1
    raise ValueError("label_source must be 'input' or 'heuristic'")


def _layer_hidden_state(states: list[Any], layer_idx: int) -> Any:
    state_index = layer_idx + 1 if len(states) > layer_idx + 1 else layer_idx
    if state_index < 0 or state_index >= len(states):
        raise ValueError(f"Selected layer {layer_idx} is not available in model hidden states")
    return states[state_index]


def _to_numpy(value: Any) -> np.ndarray:
    tensor = value.detach().cpu()
    if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
        tensor = tensor.float()
    array = np.asarray(tensor.numpy(), dtype=np.float64)
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def _ensure_tokenizer_has_pad_token(tokenizer: Any) -> None:
    """Ensure batch tokenization can pad causal LM prompts."""
    if getattr(tokenizer, "pad_token_id", None) is not None:
        return
    eos_token = getattr(tokenizer, "eos_token", None)
    if eos_token is not None and hasattr(tokenizer, "pad_token"):
        tokenizer.pad_token = eos_token
        return
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None and hasattr(tokenizer, "pad_token_id"):
        tokenizer.pad_token_id = eos_token_id
        return
    raise ValueError("Batch online generation requires tokenizer.pad_token_id or eos_token_id for padding")


def _pad_token_id(tokenizer: Any) -> int:
    value = getattr(tokenizer, "pad_token_id", None)
    if value is not None:
        return int(value)
    value = getattr(tokenizer, "eos_token_id", None)
    if value is not None:
        return int(value)
    return 0


def _format_prompt(question: str, *, tokenizer: Any | None = None, prompt_style: str = "qa") -> str:
    if prompt_style == "qa":
        return f"Question: {question}\nAnswer:"
    if prompt_style == "instruction":
        return (
            "Answer the science question with a short factual answer. "
            "Do not explain.\n"
            f"Question: {question}\nAnswer:"
        )
    if prompt_style == "chat":
        messages = [
            {
                "role": "system",
                "content": "Answer the science question with a short factual answer. Do not explain.",
            },
            {"role": "user", "content": question},
        ]
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                LOGGER.warning("Tokenizer chat template failed; falling back to instruction prompt.", exc_info=True)
        return (
            "<|im_start|>system\n"
            "Answer the science question with a short factual answer. Do not explain.<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    raise ValueError(f"Unsupported prompt_style: {prompt_style}")


def _online_dataset_name(dataset: str) -> str:
    return f"{dataset}_online_generation" if dataset else "online_generation"


def _clean_generated_prefix(answer: str) -> str:
    first_line = answer.strip().splitlines()[0].strip() if answer.strip() else ""
    for delimiter in ("Question:", "Q:", "\n"):
        if delimiter in first_line:
            first_line = first_line.split(delimiter, 1)[0].strip()
    return first_line.rstrip()


def _require_torch() -> Any:
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torch is required for online generation feature extraction.") from exc
    return torch
