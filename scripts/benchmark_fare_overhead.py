#!/usr/bin/env python3
"""Measure exact online decoding overhead for FARE-Current and FARE-Probe.

The benchmark intentionally uses the same autoregressive, ``use_cache=False``
forward path as :mod:`qallmscan.online_generation_features`.  This makes the
reported difference attributable to the information FARE needs at inference:
four logits-derived scalars for Current, versus full hidden-state summaries for
Probe.  It does not generate labels or modify experiment data.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.config import load_config
from qallmscan.data.io import load_jsonl
from qallmscan.detectors.logistic import LogisticRegressionDetector
from qallmscan.features.online_generation import compute_online_generation_features
from qallmscan.models.hf_loader import load_causal_lm, load_tokenizer
from qallmscan.pipeline.online_generation_features import _format_prompt, _layer_hidden_state
from qallmscan.pipeline.online_feature_transforms import _slope, _spike_count
from qallmscan.utils.device import resolve_device


MODES = ("base", "fare_current", "fare_probe")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark strict FARE online inference overhead.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--current-checkpoint", required=True, type=Path)
    parser.add_argument("--probe-checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--prompt-style", choices=("qa", "instruction", "chat"), default="qa")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--warmup-samples", type=int, default=2)
    return parser


def _load_detector(path: Path, device: str) -> tuple[Any, list[str], dict[str, Any]]:
    import torch

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    feature_names = [str(value) for value in checkpoint["feature_names"]]
    if checkpoint.get("detector_type") != "logistic_regression":
        raise ValueError(f"Only standardized logistic FARE checkpoints are supported: {path}")
    model = LogisticRegressionDetector(input_dim=len(feature_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, feature_names, dict(checkpoint.get("feature_scaler") or {})


def _score(detector: Any, vector: np.ndarray, scaler: dict[str, Any], device: str) -> None:
    import torch

    values = np.asarray(vector, dtype=np.float32)
    if scaler.get("standardize", False):
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        scale = np.asarray(scaler["scale"], dtype=np.float32)
        values = (values - mean) / scale
    with torch.no_grad():
        detector(torch.from_numpy(values).to(device).unsqueeze(0))


def _next_token(logits: Any) -> tuple[Any, list[float]]:
    import torch

    clean = torch.nan_to_num(logits[:, -1, :].float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    logprobs = torch.log_softmax(clean, dim=-1)
    probabilities = torch.exp(logprobs)
    token = torch.argmax(clean, dim=-1)
    top2 = torch.topk(probabilities, k=2, dim=-1).values[0]
    metrics = [
        -float(logprobs[0, token[0]].item()),
        float((-(probabilities * logprobs).sum(dim=-1))[0].item()),
        float(top2[0].item()),
        float((top2[0] - top2[1]).item()),
    ]
    return token, metrics


def _trajectory_feature_map(
    *,
    token_logprobs: list[float],
    token_entropies: list[float],
    top1_probs: list[float],
    top1_top2_margins: list[float],
    recent_window: int = 3,
) -> dict[str, float]:
    """Compute the matched online trajectory statistics required by FARE-Probe.

    The strict detector's trajectory transform uses the generated-token index
    as its time axis. Recompute the same prefix-only quantities here so the
    benchmark measures the actual detector inference path rather than only
    hidden-state extraction.
    """
    nll = -np.asarray(token_logprobs, dtype=np.float64)
    entropy = np.asarray(token_entropies, dtype=np.float64)
    top1 = np.asarray(top1_probs, dtype=np.float64)
    margin = np.asarray(top1_top2_margins, dtype=np.float64)
    steps = np.arange(1, nll.size + 1, dtype=np.float64)
    recent_nll = nll[-recent_window:]
    recent_entropy = entropy[-recent_window:]
    recent_margin = margin[-recent_window:]
    values = {
        "online.traj.nll_slope_per_token": _slope(steps, nll),
        "online.traj.entropy_slope_per_token": _slope(steps, entropy),
        "online.traj.margin_slope_per_token": _slope(steps, margin),
        "online.traj.nll_spike_count": _spike_count(nll),
        "online.traj.entropy_spike_count": _spike_count(entropy),
        "online.traj.top1_prob_drop": max(0.0, float(top1.max() - top1[-1])),
        "online.traj.margin_collapse": max(0.0, float(margin.max() - margin[-1])),
        "online.traj.cumulative_mean_nll": float(nll.mean() * nll.size),
    }
    for prefix, series in (("nll", recent_nll), ("entropy", recent_entropy), ("margin", recent_margin)):
        values[f"online.traj.recent{recent_window}_{prefix}_mean"] = float(series.mean())
        values[f"online.traj.recent{recent_window}_{prefix}_max"] = float(series.max())
        values[f"online.traj.recent{recent_window}_{prefix}_std"] = float(series.std())
    if not np.all(np.isfinite(list(values.values()))):
        raise ValueError("FARE trajectory benchmark produced non-finite values")
    return values


def _run_mode(
    *,
    mode: str,
    model: Any,
    tokenizer: Any,
    questions: list[str],
    selected_layers: list[int],
    max_new_tokens: int,
    prompt_style: str,
    detector: Any | None,
    detector_names: list[str] | None,
    scaler: dict[str, Any] | None,
    device: str,
) -> dict[str, Any]:
    import torch

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    decoded_tokens = 0
    for question in questions:
        prompt = _format_prompt(question, tokenizer=tokenizer, prompt_style=prompt_style)
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)
        prompt_length = int(input_ids.shape[1])
        logprobs: list[float] = []
        entropies: list[float] = []
        token_probs: list[float] = []
        top1_probs: list[float] = []
        margins: list[float] = []
        hidden_by_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in selected_layers}
        prompt_mean_by_layer: dict[int, np.ndarray] = {}
        for _step in range(1, max_new_tokens + 1):
            with torch.no_grad():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=(mode == "fare_probe"),
                    use_cache=False,
                )
            if mode == "base":
                # Native greedy decoding does not need a full softmax.
                token = torch.argmax(outputs.logits[:, -1, :], dim=-1)
                metrics: list[float] | None = None
            else:
                token, metrics = _next_token(outputs.logits)
            if mode != "base":
                assert metrics is not None
                nll, entropy, top1, margin = metrics
                logprobs.append(-nll)
                entropies.append(entropy)
                token_probs.append(float(torch.exp(torch.tensor(-nll)).item()))
                top1_probs.append(top1)
                margins.append(margin)
                if mode == "fare_current":
                    assert detector is not None and detector_names is not None and scaler is not None
                    feature_map = {
                        "online.last_token_nll": nll,
                        "online.last_token_entropy": entropy,
                        "online.last_top1_prob": top1,
                        "online.last_top1_top2_margin": margin,
                    }
                    _score(detector, np.asarray([feature_map[name] for name in detector_names], dtype=np.float32), scaler, device)
                else:
                    assert outputs.hidden_states is not None
                    for layer in selected_layers:
                        state = _layer_hidden_state(list(outputs.hidden_states), layer)
                        hidden_by_layer[layer].append(state[0, -1, :].detach().float().cpu().numpy())
                        prompt_mean_by_layer[layer] = state[0, :prompt_length, :].mean(dim=0).detach().float().cpu().numpy()
                    vector, names, _ = compute_online_generation_features(
                        step_index=len(logprobs),
                        max_new_tokens=max_new_tokens,
                        token_logprobs=logprobs,
                        token_entropies=entropies,
                        token_probs=token_probs,
                        top1_probs=top1_probs,
                        top1_top2_margins=margins,
                        selected_layers=selected_layers,
                        hidden_by_layer=hidden_by_layer,
                        prompt_mean_by_layer=prompt_mean_by_layer,
                        generated_eos=False,
                    )
                    assert detector is not None and detector_names is not None and scaler is not None
                    by_name = dict(zip(names, vector, strict=True))
                    by_name.update(
                        _trajectory_feature_map(
                            token_logprobs=logprobs,
                            token_entropies=entropies,
                            top1_probs=top1_probs,
                            top1_top2_margins=margins,
                        )
                    )
                    _score(detector, np.asarray([by_name[name] for name in detector_names], dtype=np.float32), scaler, device)
            input_ids = torch.cat([input_ids, token.reshape(1, 1)], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)], dim=1)
            decoded_tokens += 1
            if tokenizer.eos_token_id is not None and int(token.item()) == int(tokenizer.eos_token_id):
                break
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        peak_bytes = int(torch.cuda.max_memory_allocated(device))
    else:
        peak_bytes = 0
    elapsed = time.perf_counter() - start
    return {
        "mode": mode,
        "questions": len(questions),
        "decoded_tokens": decoded_tokens,
        "elapsed_seconds": elapsed,
        "milliseconds_per_token": 1000.0 * elapsed / max(decoded_tokens, 1),
        "tokens_per_second": decoded_tokens / max(elapsed, 1e-12),
        "peak_cuda_memory_bytes": peak_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_new_tokens <= 0 or args.samples <= 0:
        raise ValueError("--max-new-tokens and --samples must be positive")
    device = resolve_device(args.device)
    config = load_config(args.config)
    samples = load_jsonl(args.data)[: args.samples + args.warmup_samples]
    if len(samples) <= args.warmup_samples:
        raise ValueError("Not enough questions for the requested warm-up and measured samples")
    tokenizer = load_tokenizer(config.model_name, local_files_only=bool(config.detector_config.get("local_files_only", False)))
    detectors = {
        "fare_current": _load_detector(args.current_checkpoint, device),
        "fare_probe": _load_detector(args.probe_checkpoint, device),
    }
    rows: list[dict[str, Any]] = []
    for mode in MODES:
        model = load_causal_lm(
            model_name=config.model_name,
            device=device,
            dtype=args.dtype,
            attn_implementation=config.detector_config.get("attn_implementation"),
            local_files_only=bool(config.detector_config.get("local_files_only", False)),
        )
        detector, names, scaler = detectors.get(mode, (None, None, None))
        _run_mode(
            mode=mode, model=model, tokenizer=tokenizer,
            questions=[sample.question for sample in samples[: args.warmup_samples]],
            selected_layers=[int(layer) for layer in config.selected_layers],
            max_new_tokens=args.max_new_tokens, prompt_style=args.prompt_style,
            detector=detector, detector_names=names, scaler=scaler, device=device,
        )
        rows.append(_run_mode(
            mode=mode, model=model, tokenizer=tokenizer,
            questions=[sample.question for sample in samples[args.warmup_samples :]],
            selected_layers=[int(layer) for layer in config.selected_layers],
            max_new_tokens=args.max_new_tokens, prompt_style=args.prompt_style,
            detector=detector, detector_names=names, scaler=scaler, device=device,
        ))
        del model
        gc.collect()
        if device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
    by_mode = {row["mode"]: row for row in rows}
    for mode in ("fare_current", "fare_probe"):
        by_mode[mode]["overhead_vs_base_percent"] = 100.0 * (
            by_mode[mode]["milliseconds_per_token"] / by_mode["base"]["milliseconds_per_token"] - 1.0
        )
    payload = {
        "protocol": {
            "config": str(args.config), "data": str(args.data), "device": device, "dtype": args.dtype,
            "prompt_style": args.prompt_style, "max_new_tokens": args.max_new_tokens,
            "samples": args.samples, "warmup_samples": args.warmup_samples,
            "implementation": "same non-cached autoregressive loop as online_generation_features; greedy decoding",
        },
        "results": rows,
        "detectors": {
            "fare_current": {"checkpoint": str(args.current_checkpoint), "parameters": int(sum(parameter.numel() for parameter in detectors["fare_current"][0].parameters()))},
            "fare_probe": {"checkpoint": str(args.probe_checkpoint), "parameters": int(sum(parameter.numel() for parameter in detectors["fare_probe"][0].parameters()))},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
