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

随后运行 API-label 版本实验：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/truthfulqa_self_contrastive_api.json
```

随后可以运行：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/truthfulqa_self_contrastive.json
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

可以用一个 JSON 文件控制完整实验流程，包括模型、原始数据集、是否预处理、是否提取特征、是否训练和是否测试。示例配置见 [truthfulqa_main.json](/D:/code/QA-LLMScan/configs/experiments/truthfulqa_main.json) 和 [halueval_tiny_gpt2_debug.json](/D:/code/QA-LLMScan/configs/experiments/halueval_tiny_gpt2_debug.json)。

运行命令：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/truthfulqa_main.json
```

也可以通过主 CLI 运行：

```powershell
python -m qallmscan run-experiment --config configs/experiments/truthfulqa_main.json
```

当前内置 `truthfulqa/first_incorrect` 转换器，会从 `data/data_raw/TruthfulQA.csv` 生成：

```text
data/truthfulqa/train.jsonl
data/truthfulqa/test.jsonl
```

划分使用配置中的 `split_seed`，因此每次划分相同。如果 `train.jsonl` 和 `test.jsonl` 已经存在，且 `overwrite_splits` 为 `false`，会自动跳过划分步骤。实验结果默认保存到：

```text
outputs/features/<model>/<dataset>/train.npz
outputs/features/<model>/<dataset>/test.npz
outputs/checkpoints/<model>/<dataset>/mlp.pt
outputs/results/<model>/<dataset>/metrics.json
```

### Feature Ablations

JSON 实验 runner 的消融流程分两步：

- 先提取/复用完整大模型特征，保存到 `<model>/<dataset>/all/`
- 再按 `feature_selection` 筛选训练分类器实际使用的特征，保存到 `<model>/<dataset>/<method>/`

这样 layer-only、token-only、layer+token 可以复用同一份 LLM 前向结果，不需要每个消融重复提取大模型特征。

为了避免不同消融互相覆盖，实验 JSON 使用 `method` 字段：

```json
{
  "method": "layer_only"
}
```

训练时使用哪些特征由 `feature_selection` 控制：

```json
{
  "feature_selection": {
    "use_scoring": false,
    "use_layer": true,
    "use_token": false,
    "use_edge": false,
    "use_margin": true
  }
}
```

如果已经提取了每层 layer 特征，也可以在训练分类器时做更细粒度的 layer 选择，不需要重新跑大模型：

```json
{
  "method": "layer_1_15_26_margin_only",
  "feature_selection": {
    "use_scoring": false,
    "use_layer": true,
    "use_token": false,
    "use_edge": false,
    "use_margin": true,
    "layer_indices": [1, 15, 26],
    "layer_feature_types": ["ce_margin"],
    "include_layer_aggregates": false
  }
}
```

其中 `layer_indices` 选择具体 transformer 层，`layer_feature_types` 可选 `ce_nll` 或 `ce_margin`，`include_layer_aggregates` 控制是否保留 `layer.ce_nll_mean`、`layer.ce_margin_max` 等跨层聚合特征。

输出会自动增加 method 目录：

```text
outputs/features/<model>/<dataset>/all/train.npz
outputs/features/<model>/<dataset>/<method>/train.npz
outputs/checkpoints/<model>/<dataset>/<method>/mlp.pt
outputs/results/<model>/<dataset>/<method>/metrics.json
```

推荐使用总控 JSON + 模型 JSON 的方式，训练分类器设置和模型设置分开：

```json
{
  "selected_model": "llama3_2_3b",
  "model_configs": {
    "tiny_gpt2": "configs/models/tiny_gpt2.json",
    "llama3_2_3b": "configs/models/llama3_2_3b.json"
  },
  "detector": {
    "config": "configs/detector.yaml"
  }
}
```

这样运行命令保持不变，只改 `selected_model` 就能切换模型：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/truthfulqa_main.json
```

模型配置文件只保存大模型相关参数，例如：

```json
{
  "name": "meta-llama/Llama-3.2-3B-Instruct",
  "max_length": 256,
  "selected_layers": [4, 8, 12],
  "attn_implementation": "eager",
  "extraction": {
    "enable_edge_sensitivity": false
  }
}
```

分类器训练参数仍由 detector YAML 控制。默认 `configs/detector.yaml` 使用 MLP；如果想用线性 logistic regression 对照实验，可以在总 JSON 中设置：

```json
{
  "detector": {
    "config": "configs/detector_logreg.yaml"
  }
}
```

如果想在同一个 `method` 文件夹下同时训练 MLP 和 logistic regression，可以写成：

```json
{
  "method": "layers_0_1_26_27",
  "detector": {
    "configs": {
      "mlp": "configs/detector.yaml",
      "logistic_regression": "configs/detector_logreg.yaml"
    }
  }
}
```

此时结果会分别保存为 `outputs/results/<model>/<dataset>/layers_0_1_26_27/mlp_metrics.json` 和 `outputs/results/<model>/<dataset>/layers_0_1_26_27/logistic_regression_metrics.json`，checkpoint 也会分别保存为 `mlp.pt` 与 `logistic_regression.pt`，不会互相覆盖。

runner 会从总 JSON 选择模型配置，并自动生成提取特征用的临时 YAML。

TruthfulQA 总控运行示例：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/truthfulqa_main.json
```

通过修改 `truthfulqa_main.json` 里的 `selected_model`、`method` 和 `feature_selection`，可以在同一条命令下切换模型和消融设置。

### HaluEval QA

项目支持 HaluEval QA 子集。原始数据保存为：

```text
data/data_raw/halueval/qa_data.json
```

该文件来自 HaluEval QA，字段为：

```json
{
  "knowledge": "...",
  "question": "...",
  "right_answer": "...",
  "hallucinated_answer": "..."
}
```

转换后每条 raw QA 会变成一对 QA-LLMScan 样本：

- `right_answer` -> `label=0`
- `hallucinated_answer` -> `label=1`

快速跑通完整流程可以使用 tiny-gpt2 debug 配置，只取前 20 条 raw QA，生成 40 条 paired 样本：

```powershell
python -m qallmscan.run_experiment --config configs/experiments/halueval_tiny_gpt2_debug.json
```

输出示例：

```text
data/halueval_qa_debug/train.jsonl
data/halueval_qa_debug/test.jsonl
outputs/features/tiny-gpt2/halueval/debug_no_edge_no_margin/train.npz
outputs/results/tiny-gpt2/halueval/debug_no_edge_no_margin/logistic_regression_metrics.json
outputs/results/tiny-gpt2/halueval/debug_no_edge_no_margin/mlp_metrics.json
```

全量 HaluEval QA + Llama-3.2-3B 配置见：

```text
configs/experiments/halueval_llama3_2_3b.json
```

注意：全量 HaluEval QA 会生成约 20,000 条 paired 样本；如果在 CPU 上对 Llama 执行所有 layer/token scan，会非常慢，建议先降低样本量或使用 GPU。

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
  "selected_model": "llama3_2_3b_all_layers",
  "stages": {
    "preprocess": false,
    "extract_features": false,
    "update_layer_features": true,
    "train": true,
    "test": true
  }
}
```

`configs/models/llama3_2_3b_all_layers.json` 已经设置为扫描 0 到 27 层。刷新完成后，训练用的 `<method>/train.npz` 也会重新从更新后的 `all/train.npz` 派生，避免继续使用旧的三层 layer 特征。
