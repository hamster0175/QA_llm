"""Command-line interface for QA-LLMScan."""

from __future__ import annotations

import argparse
from pathlib import Path

from qallmscan.experiments.runner import run_experiment
from qallmscan.analysis.audit_summary import summarize_audit_csv
from qallmscan.analysis.online_calibration_analysis import run_online_calibration_analysis
from qallmscan.analysis.truthfulqa_failure_diagnosis import run_truthfulqa_failure_diagnosis
from qallmscan.pipeline.halueval_online_questions import run_halueval_online_question_build
from qallmscan.pipeline.judge_generations import run_generation_api_judging, format_judge_comparison
from qallmscan.pipeline.judged_generation_data import run_judged_generation_dataset_build
from qallmscan.pipeline.online_generation_features import run_online_generation_feature_extraction
from qallmscan.pipeline.online_feature_transforms import (
    run_online_diagnostics_compaction,
    run_online_feature_merge,
    run_online_effective_time_alignment,
    run_online_generation_text_filter,
    run_online_group_label_shuffle,
    run_online_group_split,
    run_online_trajectory_feature_augmentation,
)
from qallmscan.pipeline.prefix_dataset import run_prefix_dataset_build
from qallmscan.pipeline.relabel_online_features import run_online_feature_relabeling
from qallmscan.pipeline.sciq_online_questions import run_sciq_online_question_build
from qallmscan.pipeline.triviaqa_online_questions import run_triviaqa_online_question_build
from qallmscan.pipeline.select_features import run_feature_selection
from qallmscan.pipeline.self_contrastive_data import run_self_contrastive_generation
from qallmscan.pipeline.train_horizon_detector import run_horizon_training


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="qallmscan",
        description="Research scaffold for non-leading QA hallucination detection.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("spec", help="Print the path to the project spec.")
    run_parser = subparsers.add_parser("run-experiment", help="Run a JSON-configured experiment.")
    run_parser.add_argument("--config", required=True, help="Path to an experiment JSON config.")
    select_parser = subparsers.add_parser("select-features", help="Select configured feature groups from a saved feature file.")
    select_parser.add_argument("--features", required=True, help="Input feature file.")
    select_parser.add_argument("--selection", required=True, help="Feature training JSON config.")
    select_parser.add_argument("--out", required=True, help="Output selected feature file.")

    self_parser = subparsers.add_parser("self-contrastive-data", help="Generate self-contrastive QA data.")
    self_parser.add_argument("--config", required=True, help="Path to a model YAML config.")
    self_parser.add_argument("--data", required=True, help="Input QA JSONL.")
    self_parser.add_argument("--out", required=True, help="Output self-contrastive JSONL.")
    self_parser.add_argument("--generations-out", default=None, help="Output JSONL for raw model generations.")
    self_parser.add_argument("--self-correct-out", default=None, help="Output JSONL for judged-correct generations.")
    self_parser.add_argument("--use-existing-generations", action="store_true")
    self_parser.add_argument("--device", default="auto")
    self_parser.add_argument("--dtype", default="auto")
    self_parser.add_argument("--max-new-tokens", type=int, default=64)
    self_parser.add_argument("--min-token-f1", type=float, default=0.5)
    self_parser.add_argument("--judge-source", default="heuristic", choices=["heuristic", "api"])
    self_parser.add_argument("--limit", type=int, default=None)
    self_parser.add_argument("--drop-incorrect-generations", action="store_true")
    judge_parser = subparsers.add_parser("judge-generations", help="API-judge saved model generations.")
    judge_parser.add_argument("--generations", required=True, help="Input generation JSONL.")
    judge_parser.add_argument("--out", required=True, help="Output API-judged generation JSONL.")
    judge_parser.add_argument("--provider", default="deepseek", choices=["deepseek"])
    judge_parser.add_argument("--model", default="deepseek-chat")
    judge_parser.add_argument("--base-url", default="https://api.deepseek.com")
    judge_parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    judge_parser.add_argument("--timeout-seconds", type=float, default=60.0)
    judge_parser.add_argument("--max-retries", type=int, default=2)
    judge_parser.add_argument("--limit", type=int, default=None)
    judge_parser.add_argument("--show-disagreements", type=int, default=5)
    judged_data_parser = subparsers.add_parser(
        "judged-generation-data",
        help="Build a labeled QA dataset from judged natural model generations.",
    )
    judged_data_parser.add_argument("--generations", required=True, help="Input generation JSONL with api_judge metadata.")
    judged_data_parser.add_argument("--out", required=True, help="Output QASample JSONL path.")
    judged_data_parser.add_argument("--judge-source", default="api", choices=["api", "heuristic"])
    judged_data_parser.add_argument("--dataset-name", default=None)
    judged_data_parser.add_argument("--skip-missing-judge", action="store_true")
    judged_data_parser.add_argument("--limit", type=int, default=None)
    halueval_online_parser = subparsers.add_parser(
        "halueval-online-questions",
        help="Deduplicate HaluEval QA pairs into closed-book online-generation question rows.",
    )
    halueval_online_parser.add_argument("--data", required=True, help="Input converted HaluEval QASample JSONL.")
    halueval_online_parser.add_argument("--out", required=True, help="Output question-only QASample JSONL.")
    halueval_online_parser.add_argument("--dataset-name", default="halueval_qa_online")
    halueval_online_parser.add_argument("--limit", type=int, default=None)

    sciq_online_parser = subparsers.add_parser(
        "sciq-online-questions",
        help="Download SciQ and build closed-book online-generation question rows.",
    )
    sciq_online_parser.add_argument("--dataset", default="allenai/sciq")
    sciq_online_parser.add_argument("--config-name", default="default")
    sciq_online_parser.add_argument("--raw-out-dir", default="data/sciq_raw")
    sciq_online_parser.add_argument("--out-dir", default="data/sciq_online")
    sciq_online_parser.add_argument("--train-limit", type=int, default=2000)
    sciq_online_parser.add_argument("--dev-limit", type=int, default=1000)
    sciq_online_parser.add_argument("--test-limit", type=int, default=1000)
    sciq_online_parser.add_argument("--seed", type=int, default=42)
    sciq_online_parser.add_argument("--page-size", type=int, default=100)
    sciq_online_parser.add_argument("--timeout-seconds", type=float, default=60.0)
    sciq_online_parser.add_argument("--request-sleep-seconds", type=float, default=1.0)
    sciq_online_parser.add_argument("--max-download-retries", type=int, default=8)
    sciq_online_parser.add_argument("--force-download", action="store_true")

    triviaqa_online_parser = subparsers.add_parser(
        "triviaqa-online-questions",
        help="Download TriviaQA no-context and build closed-book online-generation question rows.",
    )
    triviaqa_online_parser.add_argument("--dataset", default="trivia_qa")
    triviaqa_online_parser.add_argument("--fallback-dataset", default="mandarjoshi/trivia_qa")
    triviaqa_online_parser.add_argument("--config-name", default="rc.nocontext")
    triviaqa_online_parser.add_argument("--raw-out-dir", default="data/triviaqa_raw")
    triviaqa_online_parser.add_argument("--out-dir", default="data/triviaqa_online")
    triviaqa_online_parser.add_argument("--train-limit", type=int, default=2000)
    triviaqa_online_parser.add_argument("--dev-limit", type=int, default=1000)
    triviaqa_online_parser.add_argument("--test-limit", type=int, default=1000)
    triviaqa_online_parser.add_argument("--seed", type=int, default=42)
    triviaqa_online_parser.add_argument("--page-size", type=int, default=100)
    triviaqa_online_parser.add_argument("--timeout-seconds", type=float, default=60.0)
    triviaqa_online_parser.add_argument("--request-sleep-seconds", type=float, default=1.0)
    triviaqa_online_parser.add_argument("--max-download-retries", type=int, default=8)
    triviaqa_online_parser.add_argument("--force-download", action="store_true")

    prefix_parser = subparsers.add_parser(
        "prefix-dataset",
        help="Build prefix-level QA samples for online replay experiments.",
    )
    prefix_parser.add_argument("--data", required=True, help="Input QASample JSONL.")
    prefix_parser.add_argument("--out", required=True, help="Output prefix QASample JSONL.")
    prefix_parser.add_argument("--max-prefixes", type=int, default=5)
    prefix_parser.add_argument("--min-words", type=int, default=1)
    prefix_parser.add_argument("--dataset-name", default=None)
    prefix_parser.add_argument("--limit", type=int, default=None)
    prefix_parser.add_argument("--exclude-full-answer", action="store_true")

    online_parser = subparsers.add_parser(
        "online-generation-features",
        help="Generate answers token by token and save online feature rows.",
    )
    online_parser.add_argument("--config", required=True, help="YAML model config.")
    online_parser.add_argument("--data", required=True, help="Input QASample JSONL.")
    online_parser.add_argument("--out", required=True, help="Output .npz feature file.")
    online_parser.add_argument("--generations-out", default=None)
    online_parser.add_argument("--device", default="auto")
    online_parser.add_argument("--dtype", default="auto")
    online_parser.add_argument("--max-new-tokens", type=int, default=64)
    online_parser.add_argument("--capture-every", type=int, default=1)
    online_parser.add_argument("--min-capture-step", type=int, default=1)
    online_parser.add_argument("--num-generations", type=int, default=1)
    online_parser.add_argument("--batch-size", type=int, default=1)
    online_parser.add_argument("--save-every-batches", type=int, default=1)
    online_parser.add_argument("--temperature", type=float, default=1.0)
    online_parser.add_argument("--top-p", type=float, default=1.0)
    online_parser.add_argument("--top-k", type=int, default=0)
    online_parser.add_argument("--sampling-seed", type=int, default=None)
    online_parser.add_argument("--prompt-style", choices=["qa", "instruction", "chat"], default="qa")
    online_parser.add_argument("--label-source", choices=["input", "heuristic"], default="input")
    online_parser.add_argument("--dataset-name", default=None)
    online_parser.add_argument("--limit", type=int, default=None)
    online_parser.add_argument("--resume", action="store_true")
    online_parser.add_argument("--no-stop-on-eos", action="store_true")
    online_parser.add_argument("--min-token-f1", type=float, default=0.5)

    relabel_parser = subparsers.add_parser(
        "relabel-online-features",
        help="Apply API final-answer labels to online feature rows.",
    )
    relabel_parser.add_argument("--features", required=True)
    relabel_parser.add_argument("--judged-generations", required=True)
    relabel_parser.add_argument("--out", required=True)
    relabel_parser.add_argument("--require-all", action="store_true")

    transform_parser = subparsers.add_parser(
        "online-feature-transforms",
        help="Derive trajectory or confound online feature files from saved online features.",
    )
    transform_subparsers = transform_parser.add_subparsers(dest="transform_command", required=True)
    trajectory_parser = transform_subparsers.add_parser("trajectory", help="Append online trajectory features.")
    trajectory_parser.add_argument("--features", required=True)
    trajectory_parser.add_argument("--out", required=True)
    trajectory_parser.add_argument("--recent-window", type=int, default=3)
    trajectory_parser.add_argument("--shuffle-prefix-order", action="store_true")
    trajectory_parser.add_argument("--seed", type=int, default=42)
    trajectory_parser.add_argument("--time-axis", choices=["fraction", "step"], default="fraction")
    trajectory_parser.add_argument("--early-token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    shuffle_parser = transform_subparsers.add_parser("shuffle-labels", help="Shuffle online answer labels by group.")
    shuffle_parser.add_argument("--features", required=True)
    shuffle_parser.add_argument("--out", required=True)
    shuffle_parser.add_argument("--seed", type=int, default=42)

    split_parser = transform_subparsers.add_parser("split", help="Split online feature rows by answer or question group.")
    split_parser.add_argument("--features", required=True)
    split_parser.add_argument("--train-out", required=True)
    split_parser.add_argument("--dev-out", required=True)
    split_parser.add_argument("--dev-fraction", type=float, default=0.2)
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--group-by", choices=["answer", "question"], default="question")
    split_parser.add_argument("--no-stratify-label", action="store_true")

    compact_parser = transform_subparsers.add_parser("compact-diagnostics", help="Keep only grouping-critical online diagnostics.")
    compact_parser.add_argument("--features", required=True)
    compact_parser.add_argument("--out", required=True)

    merge_parser = transform_subparsers.add_parser("merge", help="Merge compatible online feature files with dataset-prefixed ids.")
    merge_parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Labeled input in the form DATASET=PATH. Repeat for each source.",
    )
    merge_parser.add_argument("--out", required=True)
    merge_parser.add_argument("--no-prefix-ids", action="store_true")

    generation_filter_parser = transform_subparsers.add_parser(
        "filter-generations",
        help="Filter complete online answer groups using saved generation text.",
    )
    generation_filter_parser.add_argument("--features", required=True)
    generation_filter_parser.add_argument("--generations", required=True)
    generation_filter_parser.add_argument("--out", required=True)
    generation_filter_parser.add_argument("--min-answer-words", type=int, default=1)
    generation_filter_parser.add_argument("--require-all", action="store_true")

    effective_time_parser = transform_subparsers.add_parser(
        "effective-time",
        help="Trim post-answer rows and use progress relative to the judged visible answer.",
    )
    effective_time_parser.add_argument("--features", required=True)
    effective_time_parser.add_argument("--generations", required=True)
    effective_time_parser.add_argument("--out", required=True)
    effective_time_parser.add_argument("--require-all", action="store_true")

    horizon_parser = subparsers.add_parser(
        "train-horizon-detector",
        help="Train an online detector with answer-level horizon losses.",
    )
    horizon_parser.add_argument("--config", required=True, help="Detector YAML config.")
    horizon_parser.add_argument("--features", required=True, help="Train online feature file.")
    horizon_parser.add_argument("--dev", required=True, help="Dev online feature file.")
    horizon_parser.add_argument("--out", required=True, help="Output detector checkpoint.")
    horizon_parser.add_argument("--device", default="auto")
    horizon_parser.add_argument("--horizons", nargs="*", type=float, default=None)
    horizon_parser.add_argument("--horizon-weights", nargs="*", type=float, default=None)
    horizon_parser.add_argument("--token-checkpoints", nargs="*", type=int, default=None)
    horizon_parser.add_argument("--checkpoint-weights", nargs="*", type=float, default=None)
    horizon_parser.add_argument("--aggregator", choices=["topk_mean", "max", "mean", "last"], default=None)
    horizon_parser.add_argument("--top-k", type=int, default=None)
    horizon_parser.add_argument("--monotonic-weight", type=float, default=None)
    horizon_parser.add_argument("--step-loss-weight", type=float, default=None)
    horizon_parser.add_argument("--alert-ranking-weight", type=float, default=None)
    horizon_parser.add_argument("--alert-ranking-margin", type=float, default=None)
    horizon_parser.add_argument("--alert-ranking-horizons", nargs="*", type=float, default=None)
    horizon_parser.add_argument("--alert-negative-fraction", type=float, default=None)
    horizon_parser.add_argument("--alert-aggregator", choices=["max", "topk_mean", "mean", "last"], default=None)

    audit_summary_parser = subparsers.add_parser("audit-summary", help="Summarize human audit agreement with API judge labels.")
    audit_summary_parser.add_argument("--audit-csv", required=True)
    audit_summary_parser.add_argument("--out-json", required=True)
    audit_summary_parser.add_argument("--out-csv", default=None)

    calibration_parser = subparsers.add_parser("online-calibration-analysis", help="Compare alert calibration methods on target dev features.")
    calibration_parser.add_argument("--checkpoint", required=True)
    calibration_parser.add_argument("--test-features", required=True)
    calibration_parser.add_argument("--out", required=True)
    calibration_parser.add_argument("--calibration-features", default=None)
    calibration_parser.add_argument("--calibration-source-features", default=None)
    calibration_parser.add_argument("--calibration-dev-fraction", type=float, default=0.2)
    calibration_parser.add_argument("--calibration-split-seed", type=int, default=42)
    calibration_parser.add_argument("--device", default="auto")
    calibration_parser.add_argument("--horizons", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    calibration_parser.add_argument("--fixed-fprs", nargs="*", type=float, default=[0.05, 0.1, 0.2])

    diagnosis_parser = subparsers.add_parser("truthfulqa-failure-diagnosis", help="Bucket TruthfulQA online results by confounds.")
    diagnosis_parser.add_argument("--result", required=True)
    diagnosis_parser.add_argument("--out-dir", required=True)
    diagnosis_parser.add_argument("--checkpoint", default=None)
    diagnosis_parser.add_argument("--features", default=None)
    diagnosis_parser.add_argument("--calibration-features", default=None)
    diagnosis_parser.add_argument("--generations", action="append", default=[])
    diagnosis_parser.add_argument("--device", default="auto")
    diagnosis_parser.add_argument("--target-fpr", type=float, default=0.1)
    diagnosis_parser.add_argument("--min-bucket-size", type=int, default=20)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the QA-LLMScan CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "spec":
        print(Path("PROJECT_SPEC.md").resolve())
        return 0
    if args.command == "run-experiment":
        run_experiment(Path(args.config))
        return 0
    if args.command == "select-features":
        run_feature_selection(
            features_path=Path(args.features),
            selection_path=Path(args.selection),
            out_path=Path(args.out),
        )
        return 0

    if args.command == "self-contrastive-data":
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
    if args.command == "judge-generations":
        summary = run_generation_api_judging(
            generations_path=Path(args.generations),
            out_path=Path(args.out),
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            timeout_seconds=args.timeout_seconds,
            max_retries=args.max_retries,
            limit=args.limit,
            show_disagreements=args.show_disagreements,
        )
        print(format_judge_comparison(summary))
        return 0
    if args.command == "judged-generation-data":
        run_judged_generation_dataset_build(
            generations_path=Path(args.generations),
            out_path=Path(args.out),
            judge_source=args.judge_source,
            dataset_name=args.dataset_name,
            skip_missing_judge=args.skip_missing_judge,
            limit=args.limit,
        )
        return 0
    if args.command == "halueval-online-questions":
        run_halueval_online_question_build(
            data_path=Path(args.data),
            out_path=Path(args.out),
            dataset_name=args.dataset_name,
            limit=args.limit,
        )
        return 0

    if args.command == "sciq-online-questions":
        run_sciq_online_question_build(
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
        return 0

    if args.command == "triviaqa-online-questions":
        run_triviaqa_online_question_build(
            dataset=args.dataset,
            fallback_dataset=args.fallback_dataset,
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
        return 0

    if args.command == "prefix-dataset":
        run_prefix_dataset_build(
            data_path=Path(args.data),
            out_path=Path(args.out),
            max_prefixes=args.max_prefixes,
            min_words=args.min_words,
            dataset_name=args.dataset_name,
            limit=args.limit,
            include_full_answer=not args.exclude_full_answer,
        )
        return 0

    if args.command == "online-generation-features":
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

    if args.command == "relabel-online-features":
        run_online_feature_relabeling(
            features_path=Path(args.features),
            judged_generations_path=Path(args.judged_generations),
            out_path=Path(args.out),
            require_all=args.require_all,
        )
        return 0

    if args.command == "online-feature-transforms":
        if args.transform_command == "trajectory":
            run_online_trajectory_feature_augmentation(
                features_path=Path(args.features),
                out_path=Path(args.out),
                recent_window=args.recent_window,
                shuffle_prefix_order=args.shuffle_prefix_order,
                seed=args.seed,
                time_axis=args.time_axis,
                early_token_checkpoints=args.early_token_checkpoints,
            )
        elif args.transform_command == "shuffle-labels":
            run_online_group_label_shuffle(
                features_path=Path(args.features),
                out_path=Path(args.out),
                seed=args.seed,
            )
        elif args.transform_command == "split":
            run_online_group_split(
                features_path=Path(args.features),
                train_out_path=Path(args.train_out),
                dev_out_path=Path(args.dev_out),
                dev_fraction=args.dev_fraction,
                seed=args.seed,
                group_by=args.group_by,
                stratify_label=not args.no_stratify_label,
            )
        elif args.transform_command == "compact-diagnostics":
            run_online_diagnostics_compaction(
                features_path=Path(args.features),
                out_path=Path(args.out),
            )
        elif args.transform_command == "filter-generations":
            run_online_generation_text_filter(
                features_path=Path(args.features),
                generations_path=Path(args.generations),
                out_path=Path(args.out),
                min_answer_words=args.min_answer_words,
                require_all=args.require_all,
            )
        elif args.transform_command == "effective-time":
            run_online_effective_time_alignment(
                features_path=Path(args.features),
                generations_path=Path(args.generations),
                out_path=Path(args.out),
                require_all=args.require_all,
            )
        else:
            labeled_inputs = []
            for value in args.input:
                if "=" not in value:
                    raise ValueError(f"Merge input must use DATASET=PATH format: {value}")
                label, path = value.split("=", 1)
                labeled_inputs.append((label, Path(path)))
            run_online_feature_merge(
                labeled_inputs=labeled_inputs,
                out_path=Path(args.out),
                prefix_ids=not args.no_prefix_ids,
            )
        return 0

    if args.command == "train-horizon-detector":
        run_horizon_training(
            config_path=Path(args.config),
            train_features_path=Path(args.features),
            dev_features_path=Path(args.dev),
            out_path=Path(args.out),
            requested_device=args.device,
            horizons=args.horizons,
            horizon_weights=args.horizon_weights,
            token_checkpoints=args.token_checkpoints,
            checkpoint_weights=args.checkpoint_weights,
            aggregator=args.aggregator,
            top_k=args.top_k,
            monotonic_weight=args.monotonic_weight,
            step_loss_weight=args.step_loss_weight,
            alert_ranking_weight=args.alert_ranking_weight,
            alert_ranking_margin=args.alert_ranking_margin,
            alert_ranking_horizons=args.alert_ranking_horizons,
            alert_negative_fraction=args.alert_negative_fraction,
            alert_aggregator=args.alert_aggregator,
        )
        return 0

    if args.command == "audit-summary":
        summarize_audit_csv(
            audit_csv_path=Path(args.audit_csv),
            out_json_path=Path(args.out_json),
            out_csv_path=Path(args.out_csv) if args.out_csv else None,
        )
        return 0

    if args.command == "online-calibration-analysis":
        run_online_calibration_analysis(
            checkpoint_path=Path(args.checkpoint),
            test_features_path=Path(args.test_features),
            out_path=Path(args.out),
            calibration_features_path=Path(args.calibration_features) if args.calibration_features else None,
            calibration_source_features_path=Path(args.calibration_source_features) if args.calibration_source_features else None,
            calibration_dev_fraction=args.calibration_dev_fraction,
            calibration_split_seed=args.calibration_split_seed,
            requested_device=args.device,
            horizons=args.horizons,
            fixed_fprs=args.fixed_fprs,
        )
        return 0

    if args.command == "truthfulqa-failure-diagnosis":
        run_truthfulqa_failure_diagnosis(
            result_path=Path(args.result),
            out_dir=Path(args.out_dir),
            checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
            features_path=Path(args.features) if args.features else None,
            calibration_features_path=Path(args.calibration_features) if args.calibration_features else None,
            generation_paths=[Path(path) for path in args.generations],
            requested_device=args.device,
            target_fpr=args.target_fpr,
            min_bucket_size=args.min_bucket_size,
        )
        return 0

    parser.print_help()
    return 0
