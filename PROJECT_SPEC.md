# PROJECT_SPEC

## 1. 方法目标

### 1.1 研究问题

QA-LLMScan 用于检测非诱导问答场景中的幻觉答案。与传统只观察 prompt-first-token 的扫描方式不同，本项目关注：

- 给定自然问题 `q`
- 给定模型生成答案 `y_hat`
- 在 teacher forcing 条件下重新前向传播 `[q; y_hat]`
- 分析答案中的 factual tokens 是否得到问题关键 tokens 和模型中后层的稳定因果支持

### 1.2 核心假设

如果一个答案 token 是事实性可靠的，那么它更可能同时满足：

- 对应的 question key tokens 提供稳定支持
- 中后层 transformer 表征对该 token 的生成具有较强因果贡献
- 在 token-level 和 layer-level 的扫描视角下都表现出较一致的支持信号

如果一个答案 token 缺少上述支持，则该 token 或其所属答案片段更可能是幻觉。

### 1.3 与原始 LLMSCAN 的差异

- 原始 LLMSCAN：`prompt-only first-token scan`
- QA-LLMScan：`question-answer conditioned answer-level causal scan`
- 原始关注：输入 token 替换与层跳过对首 token logit 的影响
- 新方法关注：答案 factual tokens 在 `[q; y_hat]` 条件下的因果支持结构

## 2. 数据格式

### 2.1 基础样本结构

每条样本至少包含以下字段：

```json
{
  "sample_id": "string",
  "question": "string",
  "answer": "string",
  "answer_tokens": ["string"],
  "factual_token_mask": [true, false, true],
  "question_key_token_mask": [false, true, true],
  "label": 0,
  "metadata": {
    "source": "dataset_name",
    "split": "train"
  }
}
```

### 2.2 字段说明

- `sample_id`：样本唯一标识
- `question`：原始问题文本
- `answer`：模型生成答案文本
- `answer_tokens`：答案分词结果，可与具体 tokenizer 对齐
- `factual_token_mask`：标记答案中需要重点扫描的 factual tokens
- `question_key_token_mask`：标记问题中的 key tokens，可来自规则、标注或后续抽取模块
- `label`：样本级标签，建议 `1=hallucinated`，`0=non-hallucinated`
- `metadata`：数据来源、切分、生成模型、领域等附加信息

### 2.3 中间结果格式

扫描后建议输出以下结构：

```json
{
  "sample_id": "string",
  "token_scores": [
    {
      "token_index": 0,
      "token_text": "Paris",
      "question_support_score": 0.12,
      "layer_support_score": 0.43,
      "joint_support_score": 0.31
    }
  ],
  "sample_score": 0.78,
  "prediction": 1
}
```

## 3. 模块划分

### 3.1 `qallmscan.data`

职责：

- 定义数据 schema
- 校验样本字段
- 加载 JSON/JSONL 数据
- 为训练与评估流程提供统一迭代接口

### 3.2 `qallmscan.data.converters`

职责：
- 通过 `BaseDatasetConverter` 统一原始数据集标准化流程
- 将 TruthfulQA、HaluEval 等原始格式转换为统一 `QASample`
- 统一处理 `test_size` 校验、稳定 train/test 划分、overwrite/skip 逻辑和 JSONL 保存
- 每个数据集子类只实现 `load_raw_rows()` 与 `build_samples()`，避免主实验流程依赖数据集私有字段
- 通过 registry 暴露 `convert_dataset(dataset_name, subtype, ...)`，保证 experiments runner 调用方式稳定

### 3.3 `qallmscan.models`

职责：

- 加载 HuggingFace tokenizer
- 加载 decoder-only causal LM
- 管理 device、dtype、attention implementation 等模型运行选项

### 3.4 `qallmscan.scoring` / `qallmscan.tokenization` / `qallmscan.factual_spans`

职责：

- 构造 `[question; answer]` teacher-forcing 输入
- 标记 `question_token_mask`、`answer_token_mask` 和 factual answer tokens
- 计算 answer token NLL、entropy、margin、logprob

### 3.5 `qallmscan.interventions` / `qallmscan.scans`

职责：

- 实现 layer skip、question token replacement 等干预
- 计算 answer-level layer causal effect
- 计算 question-to-factual-answer token support
- 可选计算 generation-objective attention edge sensitivity

### 3.6 `qallmscan.features` / `qallmscan.pipeline`

职责：

- 组织特征提取、缓存、resume 与 feature selection
- 连接数据、模型、scan、detector 和指标模块
- 提供 `extract_features`、`train_detector`、`evaluate_detector` 等可复用流水线

### 3.7 `qallmscan.detectors` / `qallmscan.training`

职责：

- 训练轻量 hallucination detector
- 支持 MLP 和 logistic regression
- 支持 BCE loss 和可选 pairwise ranking loss

### 3.8 `qallmscan.evaluation`

职责：

- 定义样本级、token 级评估指标
- 输出 AUROC、F1、Precision、Recall、PR-AUC 等结果
- 管理消融实验结果的统一记录结构

### 3.9 `qallmscan.experiments`

职责：

- 读取 JSON 总控配置
- 组织数据预处理、特征提取、训练、测试
- 支持消融实验和多 detector 输出

### 3.10 `qallmscan.utils`

职责：

- 日志
- 通用辅助工具
- 后续配置解析与实验目录管理

## 4. 训练流程

### 4.1 目标

训练阶段的目标不是微调整个大模型，而是学习或校准从 causal scan 特征到 hallucination 判别的映射。当前实现以轻量 detector 为主：

- MLP binary classifier
- Logistic regression baseline
- BCE loss
- 可选 pairwise ranking loss

### 4.2 建议流程

1. 加载 QA 数据与答案标签
2. 对每条 `(q, y_hat)` 执行 teacher forcing 前向传播
3. 获取答案 token 的 question-conditioned 支持特征
4. 获取答案 token 的 layer-level 支持特征
5. 聚合为 token 级与样本级表示
6. 训练样本级幻觉检测器
7. 保存配置、指标与中间结果

### 4.3 当前实现边界

当前仓库已经实现：

- JSONL 数据读写与 TruthfulQA/HaluEval 转换
- HuggingFace causal LM teacher-forcing 打分
- factual answer token 识别
- layer skip、question token replacement、attention edge sensitivity
- feature extraction cache 与 feature selection
- MLP / logistic regression detector 训练与评估
- JSON experiment runner、self-contrastive 数据构造、API judge 审计

当前仍作为后续研究扩展：

- 更细粒度的 attention-only / FFN-only intervention
- 更强的 factual span/NER 后端
- 大规模自动化超参搜索
- 多数据集统一 benchmark 报告生成

## 5. 评估流程

### 5.1 样本级评估

面向整体答案是否幻觉：

- Accuracy
- Precision
- Recall
- F1
- AUROC
- Average Precision / PR-AUC

### 5.2 Token 级评估

面向 factual answer tokens 是否得到充分因果支持：

- token-level precision / recall / F1
- token-level AUROC
- 支持分数与人工 factuality 标注的一致性分析

### 5.3 诊断分析

- 按答案长度分桶
- 按问题类型分桶
- 按事实型 token 类型分桶
- 按模型层区间分桶

### 5.4 外部 API Judge 审计

对于已经保存的模型真实生成回答，可选调用外部 LLM API 做 correctness judge，并与项目内置启发式 judge 对比。当前实现目标是辅助审计自动标注质量，而不是替代正式数据集标签或人工标注。

- 输入：`data/*_generations/*.jsonl` 中保存的 `question`、`generated_answer`、`reference_answers`
- 默认 provider：DeepSeek OpenAI-compatible API
- 默认模型：`deepseek-chat`
- 输出：带 `api_judge` 字段的 generation JSONL
- 命令行诊断：总样本数、两类 judge 的正确数、一致率、2x2 confusion matrix、disagreement 样例

## 6. 消融实验

建议至少覆盖以下方向：

### 6.1 条件信息消融

- 仅 question-conditioned token scan
- 仅 layer-level scan
- question + layer joint scan

### 6.2 答案定位消融

- 仅扫描全部 answer tokens
- 仅扫描 factual tokens
- factual tokens + 邻域窗口

### 6.3 层区间消融

- 前层
- 中层
- 后层
- 中后层联合

### 6.4 聚合策略消融

- max pooling
- mean pooling
- top-k pooling
- learned aggregation

### 6.5 问题关键 token 来源消融

- 人工标注 key tokens
- 规则抽取 key tokens
- 自动注意力/梯度候选 key tokens

## 7. 实现优先级

### P0

- 数据 schema 与校验
- CLI 入口
- 配置对象
- 扫描接口定义
- 训练/评估空流程
- 基础测试

### P1

- JSONL 数据加载器
- 扫描结果数据结构
- 简单指标实现
- 结果导出

### P2

- 模型适配器
- teacher forcing 缓存
- token-level causal scan 实现
- layer-level causal scan 实现

### P3

- 联合得分聚合
- 轻量判别器训练
- 消融实验脚本
- 结果可视化

## 8. 非目标

当前阶段不追求：

- SOTA 效果
- 通用多模型统一兼容
- 分布式训练
- 大规模实验调度系统

当前阶段的成功标准是：接口清晰、流程可跑、文档完整、方便后续快速迭代。
