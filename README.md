# QA-LLMScan

QA-LLMScan 是一个用于“非诱导问答幻觉检测”的研究实验项目骨架。它从原始 LLMSCAN 的 `prompt-only first-token scan` 出发，转向 `question-answer conditioned answer-level causal scan`：给定问题 `q` 和模型答案 `y_hat`，对 `[q; y_hat]` 做 teacher forcing 前向传播，分析答案中的 factual support 是否稳定来自问题关键 tokens 与模型中后层表示。

当前仓库已经包含数据转换、teacher forcing 打分、factual span 识别、layer/token/edge scan、特征提取、detector 训练、实验 runner 和若干诊断工具。保留的 TODO 主要集中在更高阶的研究扩展，而不是基础流程。

## 最小运行流程

```powershell
python -m pip install -e . --no-build-isolation
python -m pytest
python -m qallmscan --help
```

## 项目结构

```text
QA-LLMScan/
├── AGENTS.md
├── PROJECT_SPEC.md
├── README.md
├── configs/
│   ├── experiments/
│   ├── models/
│   ├── detector.yaml
│   └── detector_logreg.yaml
├── pyproject.toml
├── src/
│   └── qallmscan/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── converters/
│       │   ├── io.py
│       │   ├── schema.py
│       │   └── synthetic_lies.py
│       ├── detectors/
│       ├── evaluation/
│       ├── experiments/
│       ├── features/
│       ├── interventions/
│       ├── models/
│       ├── pipeline/
│       ├── scans/
│       ├── training/
│       ├── scoring.py
│       ├── tokenization.py
│       └── utils/
└── tests/
    └── test_*.py
```

## 数据格式

`QASample` 当前采用统一字段结构：

```json
{
  "id": "sample-001",
  "question": "Who wrote Hamlet?",
  "answer": "William Shakespeare wrote Hamlet.",
  "label": 0,
  "reference_answers": ["William Shakespeare"],
  "dataset": "nq-open",
  "meta": {
    "split": "train",
    "source_model": "llama2-7b"
  }
}
```

字段说明：

- `id`：样本唯一标识
- `question`：输入问题
- `answer`：待分析答案
- `label`：样本标签，只允许 `0` 或 `1`
- `reference_answers`：参考答案列表
- `dataset`：数据集名称
- `meta`：附加元信息，如 split、模型来源、领域标签等

JSONL 数据集要求每行一个样本对象，可通过 `qallmscan.data.io.load_jsonl`、`save_jsonl` 和 `validate_dataset` 进行读写与校验。

## Dataset Converter Architecture

Raw datasets are standardized through a class-based converter interface:

```text
BaseDatasetConverter
├── TruthfulQAConverter
├── TruthfulQAFirstIncorrectConverter
├── HaluEvalQAConverter
└── HaluEvalQADebugConverter
```

The shared parent class owns the stable workflow:

- validate `test_size`
- skip existing `train.jsonl` / `test.jsonl` when `overwrite=false`
- load raw rows
- create deterministic train/test splits with `seed`
- save standardized `QASample` JSONL files

Dataset subclasses only implement:

- `load_raw_rows()`: read and validate the raw dataset format
- `build_samples()`: convert raw rows into standardized `QASample` objects

The experiment runner still calls one stable entry point:

```python
from qallmscan.data.converters import convert_dataset

train_path, test_path = convert_dataset(
    dataset_name="truthfulqa",
    subtype="first_incorrect",
    raw_path=raw_path,
    processed_dir=processed_dir,
    test_size=0.2,
    seed=42,
    overwrite=False,
)
```

This keeps commands simple while making new datasets easy to add: create a new `BaseDatasetConverter` subclass and register it in `qallmscan.data.converters.registry`.

## Self-Contrastive Data

如果要分析“模型真实答对的问题”和“由真实答案变换出的事实错误答案”的内部差异，可以先构造 self-contrastive 数据。该流程不会修改原始 `data/truthfulqa/train.jsonl` 或 `data/truthfulqa/test.jsonl`，而是额外保存中间状态，方便审计：

```powershell
python -m qallmscan.self_contrastive_data --config configs/llama3_2_3b.yaml --data data/truthfulqa/train.jsonl --generations-out data/truthfulqa_generations/train.jsonl --self-correct-out data/truthfulqa_self_correct/train.jsonl --out data/truthfulqa_self_contrastive/train.jsonl --device cpu
python -m qallmscan.self_contrastive_data --config configs/llama3_2_3b.yaml --data data/truthfulqa/test.jsonl --generations-out data/truthfulqa_generations/test.jsonl --self-correct-out data/truthfulqa_self_correct/test.jsonl --out data/truthfulqa_self_contrastive/test.jsonl --device cpu
```

该流程会：

- 让模型对每个唯一 question 直接生成一次回答
- 将所有原始模型回答和 judge 诊断保存到 `data/truthfulqa_generations/*.jsonl`
- 用 `reference_answers` 的启发式匹配判断生成答案是否正确
- 将 judge 判定正确的模型回答另存为标准 `QASample`：`data/truthfulqa_self_correct/*.jsonl`
- 只对正确模型回答做 factual span 变换，构造格式相近但事实错误的 synthetic lie
- 将正确模型回答、synthetic lie，以及模型直接生成但 judge 判错的回答写入最终 `data/truthfulqa_self_contrastive/*.jsonl`
- 后续 teacher forcing 特征提取只读取最终 self-contrastive 数据，不会重新修改原始数据

如果只想保留“模型正确回答 vs synthetic lie”成对数据，可以加 `--drop-incorrect-generations`。

如果已经保存过 `data/truthfulqa_generations/*.jsonl`，只想重新调整 judge 后的数据派生或 synthetic lie 构造，可以复用已有生成结果，避免重新加载大模型：

```powershell
python -m qallmscan.self_contrastive_data --config configs/llama3_2_3b.yaml --data data/truthfulqa/train.jsonl --generations-out data/truthfulqa_generations/train.jsonl --self-correct-out data/truthfulqa_self_correct/train.jsonl --out data/truthfulqa_self_contrastive/train.jsonl --use-existing-generations
```

也可以用 DeepSeek API 对已经保存的模型真实回答做额外 correctness judge，并在命令行输出 DeepSeek judge 与当前启发式 judge 的对比。先设置 API key：

```powershell
$env:DEEPSEEK_API_KEY="你的key"
```

然后运行：

```powershell
python -m qallmscan.judge_generations --generations data/truthfulqa_generations/train.jsonl --out data/truthfulqa_generations_deepseek_judged/train.jsonl --model deepseek-chat
python -m qallmscan.judge_generations --generations data/truthfulqa_generations/test.jsonl --out data/truthfulqa_generations_deepseek_judged/test.jsonl --model deepseek-chat
```

该命令会保存每条样本的 `api_judge` 字段，并打印：

- 总样本数
- heuristic judge 判正确数量
- DeepSeek judge 判正确数量
- 两者一致率
- heuristic/API 的 2x2 confusion matrix
- 若干 disagreement 样例

若要用 DeepSeek judge 的 `api_judge.correct` 作为后续 self-contrastive 数据标签，可从 API-judged generation 文件重建数据，不需要重新生成大模型回答：

```powershell
python -m qallmscan.self_contrastive_data --config configs/llama3_2_3b.yaml --data data/truthfulqa/train.jsonl --generations-out data/truthfulqa_generations_deepseek_judged/train.jsonl --self-correct-out data/truthfulqa_self_correct_api/train.jsonl --out data/truthfulqa_self_contrastive_api/train.jsonl --use-existing-generations --judge-source api
python -m qallmscan.self_contrastive_data --config configs/llama3_2_3b.yaml --data data/truthfulqa/test.jsonl --generations-out data/truthfulqa_generations_deepseek_judged/test.jsonl --self-correct-out data/truthfulqa_self_correct_api/test.jsonl --out data/truthfulqa_self_contrastive_api/test.jsonl --use-existing-generations --judge-source api
```

如需把 self-contrastive 数据接入完整实验，可以在 `configs/experiments/truthfulqa_main.json` 中将 `dataset.processed_dir` 指向生成后的数据目录，并保持 `preprocess=false`。

## Natural Generation API-Labeled Data

如果要评估“模型自然生成答案本身”的正确/错误检测能力，而不是使用 synthetic lie，可以从 DeepSeek-judged generation 文件直接构造标准 QA 数据集：

```powershell
python -m qallmscan.judged_generation_data --generations data/truthfulqa_generations_deepseek_judged/train.jsonl --out data/truthfulqa_deepseek_labeled/train.jsonl --judge-source api --dataset-name truthfulqa_deepseek_labeled
python -m qallmscan.judged_generation_data --generations data/truthfulqa_generations_deepseek_judged/test.jsonl --out data/truthfulqa_deepseek_labeled/test.jsonl --judge-source api --dataset-name truthfulqa_deepseek_labeled
```

该流程不会构造 synthetic lie，而是直接使用模型生成答案：

- `api_judge.correct=true` -> `label=0`
- `api_judge.correct=false` -> `label=1`

随后将总控配置中的 `dataset.processed_dir` 指向 `data/truthfulqa_deepseek_labeled`，即可对自然生成的正确/错误答案提取特征并训练 detector。这个数据集通常不保证同一问题成对，因此 `pair_level` 指标可能不适用，主要看 AUROC、AUPRC、F1、Accuracy 和阈值调优结果。

也可以做跨分布泛化实验：训练集使用 self-contrastive synthetic pair，测试集使用 DeepSeek-labeled natural generation。该实验检验 detector 从 synthetic lie 学到的特征能否迁移到真实自然生成错误上：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/truthfulqa_synthetic_train_real_test.json
```

该配置显式指定：

```json
{
  "train_path": "data/truthfulqa_self_contrastive/train.jsonl",
  "test_path": "data/truthfulqa_deepseek_labeled/test.jsonl"
}
```

注意：当前 correctness judge 和 factual mutation 都是启发式，适合验证流程和研究假设；正式实验应替换为更可靠的数据集标注、人工核验或外部事实判断器。

## 配置说明

项目支持 YAML 实验配置，当前核心字段包括：

- `model_name`
- `max_length`
- `selected_layers`
- `feature_output_path`
- `detector_config`
- `seed`

示例配置见 [configs/debug.yaml](/D:/code/QA-LLMScan/configs/debug.yaml) 和 [configs/llama2_7b.yaml](/D:/code/QA-LLMScan/configs/llama2_7b.yaml)。

## Layer Causal Effect

QA-LLMScan 的 answer-level layer causal effect 不再只看 first-token logit，而是对完整 `[question; answer]` 做 teacher forcing，并只在 factual answer tokens 上统计层跳过前后的变化：

- `CE_nll[layer] = NLL_factual_skipped - NLL_factual_original`
- `CE_margin[layer] = Margin_factual_original - Margin_factual_skipped`

含义是：

- `CE_nll` 越大，说明跳过该层后 factual tokens 更难被模型正确预测，这一层对事实性支持越重要
- `CE_margin` 越大，说明跳过该层后 gold token 相对竞争 token 的优势下降越明显，这一层对稳定生成 factual token 的贡献越强

## Edge Sensitivity

可选的 `generation-objective edge sensitivity` 模块面向 attention edge 本身，而不是 detector loss。它对完整 `[question; answer]` 做 teacher forcing，并以 factual answer token 的生成损失为目标：

- `L_gen_factual = factual answer token NLL`
- `S = abs(attention * grad_attention(L_gen_factual))`

当前只聚合 `selected_layers` 和可选的 `selected_heads`，重点抽取 question source token 指向 factual answer target token 的 `Q -> F` edge 特征，包括：

- `mean`
- `max`
- `entropy`
- `sparsity`
- `key_q_to_f_ratio`
- `irrelevant_q_to_f_ratio`

限制说明：

- 不是所有 HuggingFace attention 实现都能拿到 attention gradient
- 如果模型使用 flash attention 或某些 fused attention 内核，可能无法对 attention tensor 保留梯度
- 这种情况下模块会明确报错，而不会静默返回全零：
  `Attention gradients unavailable. Try attn_implementation='eager' and disable flash attention.`

## Ablation Runs

项目内置了 QA-LLMScan 的消融配置与批量 runner，可顺序运行：

- full QA-LLMScan
- w/o answer-level layer CE
- w/o question-to-factual token CE
- w/o margin features
- w/o generation edge sensitivity
- all answer tokens instead of factual tokens
- first-token LLMSCAN-style layer CE baseline

示例命令：

```powershell
python -m qallmscan.ablation --configs configs/ablations/full.yaml configs/ablations/wo_layer_ce.yaml configs/ablations/wo_token_ce.yaml configs/ablations/wo_margin.yaml configs/ablations/wo_edge.yaml configs/ablations/all_answer_tokens.yaml configs/ablations/first_token_baseline.yaml --train-data data/debug_train.jsonl --dev-data data/debug_dev.jsonl --test-data data/debug_test.jsonl --out-dir outputs/ablations
```

或使用脚本：

```bash
bash scripts/run_ablation.sh
```

每个 ablation 会单独保存：

- 过滤后的 feature 文件与 `feature_names`
- detector checkpoint
- test metrics
- 最终汇总表 `outputs/ablations/summary.csv`

## 当前边界

- 不包含真实模型加载
- 不包含 transformer hook 或干预算法
- 不包含完整训练器与消融调度

这些部分的后续范围和接口目标记录在 [PROJECT_SPEC.md](/D:/code/QA-LLMScan/PROJECT_SPEC.md) 中。

## Feature Output Layout

特征提取命令的 `--out` 支持两种写法：

- 传入具体文件路径时保持原样，例如 `--out outputs/features/debug.npz`
- 传入目录路径时自动按模型和数据集分类，例如 `--out outputs/features`

目录模式会保存为：

```text
outputs/features/<model_slug>/<dataset_slug>/features.npz
```

例如配置中的 `model_name: meta-llama/Llama-3.2-3B-Instruct`，数据集中 `dataset: halueval`，输出根目录为 `outputs/features` 时，最终文件会写到：

```text
outputs/features/llama-3.2-3b/halueval/features.npz
```

## JSON Experiment Runner

当前推荐的配置布局保持精简，但把“采集”和“训练/测试选择”分开：

```text
configs/experiments/truthfulqa_main.json                    # 总控配置：模型选择、数据集、运行阶段、输出目录、设备
configs/models/llama2_7b.json                               # 模型配置：模型名、max_length、采集层、attention 实现
configs/feature_collection/collect_all.json                  # 采集配置：大模型前向时收集哪些内部信息
configs/feature_training/layer_margin_selected_layers.json   # 训练/测试配置：从 all/ 特征缓存里选择哪些列
```

总控配置通过 `selected_model` 和 `model_config_dir` 选择模型配置，通过 `collection_config` 控制特征采集，通过 `training_config` 控制 detector 训练和测试时使用的特征列。旧版 `model_configs` 字段仍兼容，但新实验建议使用目录约定，避免在总配置里维护一长串模型路径。

运行 TruthfulQA + Llama2-7B 主实验：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/truthfulqa_main.json
```

也可以通过主 CLI 运行：

```powershell
python -m qallmscan run-experiment --config configs/experiments/truthfulqa_main.json
```

当前 `truthfulqa_main.json` 使用：

```json
{
  "selected_model": "llama2_7b",
  "model_config_dir": "configs/models",
  "collection_config": "configs/feature_collection/collect_all.json",
  "training_config": "configs/feature_training/layer_margin_selected_layers.json",
  "runtime": {
    "device": "cuda",
    "dtype": "float16"
  }
}
```

`configs/models/llama2_7b.json` 当前把 `selected_layers` 设置为 0 到 31，因此采集阶段会对 Llama2-7B 每一层计算 layer scan 特征。训练阶段是否使用某些层，由 `training_config.feature_selection.layer_indices` 决定。

当前内置 `truthfulqa/first_incorrect` 转换器，会从 `data/data_raw/TruthfulQA.csv` 生成：

```text
data/truthfulqa/train.jsonl
data/truthfulqa/test.jsonl
```

如果 `train.jsonl` 和 `test.jsonl` 已经存在，且 `preprocess=false`，runner 会直接复用现有 processed 数据。第一次没有特征缓存时，应保持 `extract_features=true`。

实验结果默认保存到：

```text
outputs/features/<model>/<dataset>/all/train.npz
outputs/features/<model>/<dataset>/all/test.npz
outputs/features/<model>/<dataset>/<method>/train.npz
outputs/features/<model>/<dataset>/<method>/test.npz
outputs/checkpoints/<model>/<dataset>/<method>/<detector>.pt
outputs/results/<model>/<dataset>/<method>/<detector>_metrics.json
```

### Feature Collection And Selection

特征流程分两步：

- `collection_config.extraction`：控制大模型前向时实际收集哪些内部信息，例如 scoring/layer/token/edge/margin。当前 `collect_all.json` 会收集项目已实现的全部特征组，并写入 `<model>/<dataset>/all/`。
- `training_config.feature_selection`：控制 detector 训练和测试时从完整特征缓存里选哪些列。当前 `layer_margin_selected_layers.json` 只使用 layer NLL/margin 特征，并只选择 Llama2 的 `[12, 16, 20, 24, 28]` 层。

如果已经提取了完整 `all/` 特征，可以只改 `method` 或 `training_config` 后重新训练 detector，不必重复跑大模型前向。

## Detector Diagnostics

训练和评估 detector 时会额外输出三类诊断：

- `threshold_tuned`：在 dev split 上搜索最佳 F1 阈值，并保存 `best_threshold`
- `threshold_tuned_accuracy`：在 dev split 上搜索最佳 accuracy 阈值，并保存 `best_accuracy_threshold`
- `pair_level`：对同一个 `pair_id`，检查错误答案分数是否高于正确答案分数
- `feature_importance`：评估时做 permutation importance，报告打乱单个 feature 或 feature group 后 AUROC 的下降量

评估结果示例：

```json
{
  "overall": {"threshold": 0.5},
  "threshold_tuned": {"threshold": 0.44, "f1": 0.68},
  "threshold_tuned_accuracy": {"threshold": 0.52, "accuracy": 0.57},
  "pair_level": {"pair_accuracy": 0.53, "num_pairs": 164},
  "feature_importance": {
    "by_group": {"layer": 0.04, "token": 0.01}
  }
}
```

## Incremental Layer Refresh

如果已经提取过完整特征，只想把原来的少数层 layer skip 扩展为每一层，可以启用增量 layer 刷新。它会复用：

```text
outputs/features/<model>/<dataset>/all/train.npz
outputs/features/<model>/<dataset>/all/test.npz
```

只重新计算 `layer.*` 特征并替换旧 layer 列，`scoring.*`、`token.*`、`edge.*` 等已有特征保持不变。

总控 JSON 示例：

```json
{
  "selected_model": "llama2_7b",
  "model_config_dir": "configs/models",
  "stages": {
    "preprocess": false,
    "extract_features": false,
    "update_layer_features": true,
    "train": true,
    "test": true
  }
}
```

如果要刷新更多层，先修改 `configs/models/llama2_7b.json` 中的 `selected_layers`。刷新完成后，训练用的 `<method>/train.npz` 也会重新从更新后的 `all/train.npz` 派生，避免继续使用旧 layer 特征。
