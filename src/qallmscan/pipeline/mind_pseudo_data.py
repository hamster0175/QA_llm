"""Model-specific Wikipedia pseudo-pair generation following the MIND protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qallmscan.config import load_config
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.pipeline.online_generation_features import _format_prompt
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger
from qallmscan.utils.seed import set_global_seed

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate MIND Wikipedia pseudo correct/hallucinated text pairs.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--wiki", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--prompt-style", choices=["qa", "instruction", "chat"], default="chat")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--target-pairs", type=int, default=2658)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--search-window", type=int, default=16)
    parser.add_argument("--max-articles", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    run_mind_pseudo_pair_generation(
        config_path=Path(args.config),
        wiki_path=Path(args.wiki),
        out_path=Path(args.out),
        requested_device=args.device,
        dtype=args.dtype,
        prompt_style=args.prompt_style,
        spacy_model=args.spacy_model,
        target_pairs=args.target_pairs,
        top_k=args.top_k,
        search_window=args.search_window,
        max_articles=args.max_articles,
        seed=args.seed,
        resume=args.resume,
    )
    return 0


def run_mind_pseudo_pair_generation(
    *,
    config_path: Path,
    wiki_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    dtype: str = "auto",
    prompt_style: str = "chat",
    spacy_model: str = "en_core_web_sm",
    target_pairs: int = 2658,
    top_k: int = 4,
    search_window: int = 16,
    max_articles: int | None = None,
    seed: int = 42,
    resume: bool = False,
) -> dict[str, Any]:
    if target_pairs <= 0 or top_k <= 0 or search_window <= 0:
        raise ValueError("target_pairs, top_k, and search_window must be positive")
    torch = _require_torch()
    nlp = _load_spacy_model(spacy_model)
    set_global_seed(seed)
    config = load_config(config_path)
    device = resolve_device(requested_device)
    tokenizer = load_tokenizer(config.model_name, local_files_only=bool(config.detector_config.get("local_files_only", False)))
    model = load_causal_lm(
        model_name=config.model_name,
        device=device,
        dtype=dtype,
        attn_implementation=config.detector_config.get("attn_implementation"),
        local_files_only=bool(config.detector_config.get("local_files_only", False)),
    )
    model.eval()
    articles = json.loads(wiki_path.read_text(encoding="utf-8"))
    existing = _load_existing(out_path) if resume else []
    seen = {str(row["id"]) for row in existing}
    pairs = list(existing)
    processed_articles = 0
    resume_article = _resume_article_index(existing, wiki_stem=wiki_path.stem) if resume else 0

    for article_index, article in enumerate(articles):
        if article_index < resume_article:
            continue
        if len(pairs) >= target_pairs:
            break
        if max_articles is not None and processed_articles >= max_articles:
            break
        processed_articles += 1
        title = str(article.get("title") or "")
        text = " ".join(str(value) for value in list(article.get("sentences") or [])[:2]).strip()
        if not text:
            continue
        prompt = _format_prompt(f"Tell me something about {title}.", prompt_style=prompt_style, tokenizer=tokenizer)
        entities = _unique_entity_spans(nlp(text), title=title)
        for entity_index, (entity, start, end) in enumerate(entities):
            pair_id = f"mind-{wiki_path.stem}-{article_index:05d}-{entity_index:03d}"
            if pair_id in seen:
                continue
            pair = _generate_entity_replacement(
                model=model,
                tokenizer=tokenizer,
                torch=torch,
                device=device,
                prompt=prompt,
                text=text,
                entity=entity,
                start=start,
                end=end,
                top_k=top_k,
                search_window=search_window,
            )
            if pair is None:
                continue
            pairs.append(
                {
                    "id": pair_id,
                    "title": title,
                    "prompt": prompt,
                    "right_text": text,
                    "hallu_text": pair["hallu_text"],
                    "original_entity": entity,
                    "generated_entity": pair["generated_entity"],
                    "source_wiki_split": wiki_path.stem,
                    "protocol": {
                        "name": "MIND_official_entity_continuation",
                        "top_k_first_token": top_k,
                        "top_k_next_token": top_k,
                        "search_window": search_window,
                        "prompt_style": prompt_style,
                    },
                }
            )
            seen.add(pair_id)
            if len(pairs) % 25 == 0:
                _write_jsonl(out_path, pairs)
                LOGGER.info("MIND pseudo pairs %d/%d after %d articles", len(pairs), target_pairs, processed_articles)
            if len(pairs) >= target_pairs:
                break
    _write_jsonl(out_path, pairs[:target_pairs])
    summary = {
        "wiki": str(wiki_path),
        "out": str(out_path),
        "pairs": min(len(pairs), target_pairs),
        "target_pairs": target_pairs,
        "processed_articles": processed_articles,
        "resume_article": int(resume_article),
        "complete": len(pairs) >= target_pairs,
    }
    LOGGER.info("MIND pseudo generation complete: %s", summary)
    return summary


def _generate_entity_replacement(
    *,
    model: Any,
    tokenizer: Any,
    torch: Any,
    device: str,
    prompt: str,
    text: str,
    entity: str,
    start: int,
    end: int,
    top_k: int,
    search_window: int,
) -> dict[str, str] | None:
    prefix_text = text[:start].strip()
    suffix_text = text[end:].strip()
    if not prefix_text or not suffix_text:
        return None
    prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
    prefix_ids = tokenizer(" " + prefix_text, add_special_tokens=False).input_ids
    entity_ids = tokenizer(" " + entity.strip(), add_special_tokens=False).input_ids
    suffix_ids = tokenizer(" " + suffix_text, add_special_tokens=False).input_ids
    if not entity_ids or not suffix_ids:
        return None
    input_ids = torch.tensor([prompt_ids + prefix_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model(input_ids=input_ids, use_cache=True)
    logits = output.logits[:, -1, :].float()
    if int(entity_ids[0]) in torch.topk(logits, k=top_k, dim=-1).indices[0].tolist():
        return None
    past = output.past_key_values
    replacement_ids: list[int] = []
    found_suffix = False
    max_steps = len(entity_ids) + search_window
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for _ in range(max_steps):
        next_id = int(torch.argmax(logits, dim=-1).item())
        if eos_id is not None and next_id == int(eos_id):
            break
        replacement_ids.append(next_id)
        with torch.no_grad():
            output = model(
                input_ids=torch.tensor([[next_id]], dtype=torch.long, device=device),
                past_key_values=past,
                use_cache=True,
            )
        past = output.past_key_values
        logits = output.logits[:, -1, :].float()
        if int(suffix_ids[0]) in torch.topk(logits, k=top_k, dim=-1).indices[0].tolist():
            found_suffix = True
            break
    if not found_suffix or not replacement_ids:
        return None
    generated_entity = tokenizer.decode(replacement_ids, skip_special_tokens=True).strip()
    if not generated_entity or entity.casefold() in generated_entity.casefold():
        return None
    generated_words = {word.casefold().strip(".,;:!?()[]{}\"'") for word in generated_entity.split()}
    original_words = {word.casefold().strip(".,;:!?()[]{}\"'") for word in text.split()}
    if any(word and word in original_words for word in generated_words):
        return None
    hallu_text = f"{prefix_text} {generated_entity} {suffix_text}".strip()
    return {"hallu_text": hallu_text, "generated_entity": generated_entity}


def _unique_entity_spans(document: Any, *, title: str) -> list[tuple[str, int, int]]:
    result = []
    seen_starts = set()
    title_folded = title.casefold()
    for entity in document.ents:
        text = str(entity.text).strip()
        start = int(entity.start_char)
        end = int(entity.end_char)
        if not text or start <= 0 or start in seen_starts or text.casefold() in title_folded:
            continue
        seen_starts.add(start)
        result.append((text, start, end))
    return result


def _load_spacy_model(name: str) -> Any:
    try:
        import spacy  # type: ignore
    except ImportError as exc:
        raise ImportError("Exact MIND pseudo-data generation requires spaCy and en_core_web_sm") from exc
    try:
        return spacy.load(name)
    except OSError as exc:
        raise RuntimeError(f"spaCy model {name!r} is not installed") from exc


def _load_existing(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _resume_article_index(rows: list[dict[str, Any]], *, wiki_stem: str) -> int:
    """Resume at the latest saved article; generation is deterministic within an article."""
    prefix = f"mind-{wiki_stem}-"
    indices = []
    for row in rows:
        pair_id = str(row.get("id") or "")
        if not pair_id.startswith(prefix):
            continue
        suffix = pair_id[len(prefix) :]
        try:
            indices.append(int(suffix.split("-", 1)[0]))
        except (TypeError, ValueError):
            continue
    return max(indices) if indices else 0


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _require_torch() -> Any:
    import torch  # type: ignore

    return torch


if __name__ == "__main__":
    raise SystemExit(main())
