# PROJECT_SPEC

## 1. 当前主线

项目主线已经从早期的 teacher-forcing causal scan 收敛为：

> **ODD-HEW: Online Decoding Dynamics for Hallucination Early Warning**

核心问题不是在完整答案生成后做离线分类，而是在大模型自然生成答案的过程中，利用 prefix-level 解码动态提前预测最终答案是否会出错或产生幻觉。

当前论文切入点：

- 生成早期的 online decoding dynamics 是否已经暴露最终幻觉风险。
- trajectory features 是否比单点 uncertainty 更稳健。
- detector 能否在固定 FPR 下给出有意义的提前报警。
- 跨数据集/跨域时 ranking 能力与 alert threshold calibration 是否分离。

旧的 teacher-forcing layer/token causal scan 仍保留为背景与辅助方向，但不再作为当前主贡献核心。

## 2. 任务定义

给定问题 `q`，模型自回归生成答案前缀：

```text
q -> y_1, y_2, ..., y_t, ..., y_T
```

在每个生成步 `t` 采集在线特征，并学习一个 prefix risk scorer：

```text
s_t = f(features(q, y_1..y_t))
```

目标是在 `T` 之前判断最终答案是否会被标为 hallucinated/incorrect。

标签语义：

- `label=1`：最终答案错误/幻觉风险样本。
- `label=0`：最终答案正确/非幻觉样本。
- 当前自动标签来自 DeepSeek/API judge；论文阶段必须补人工抽样核查。

## 3. 主方法模块

### 3.1 Online Scalar Uncertainty

逐步采集解码不确定性：

- last token NLL / logprob / probability
- token entropy
- top1 probability
- top1-top2 margin
- prefix fraction、generated token count 等长度位置变量

### 3.2 Trajectory Dynamics

在 scalar 基础上构造轨迹特征：

- NLL / entropy / margin slope
- recent-window mean / max / std
- NLL / entropy spike count
- top1 probability drop
- margin collapse
- cumulative mean NLL
- early 25/50/75 aggregate statistics

核心假设：幻觉预警更可能体现在动态变化，而不是单个 prefix 的静态值。

### 3.3 Horizon-Aware Detector

当前 detector 是轻量 logistic/MLP，不微调大模型。训练时按 answer group 聚合多个 prefix：

- horizons：25%、50%、75%、100%
- aggregators：last、mean、max、top-k mean
- optional early alert ranking loss
- class weight + train-set standardization

主指标固定为 answer-level 与 early-warning，而不是 step-level。

### 3.4 Alert Decision

报警阈值应由 dev set 校准，而不能在 test 上选阈值：

- source-dev calibrated：训练域 dev 选阈值。
- target-dev calibrated：目标域 dev 只用于校准阈值，不参与 detector 训练。
- 报告 5%、10%、20% FPR 下的 recall、precision、empirical FPR、平均报警位置。

### 3.5 Auxiliary Synthetic Direction

Synthetic contrastive direction 暂时降级为辅助分析。除非它稳定带来 `> +0.03` AUROC 增益，否则不进入主贡献核心。

## 4. 数据与实验流程

### 4.1 TruthfulQA 5x Online

- 对 TruthfulQA 问题采样多个自然答案。
- DeepSeek/API judge 标注最终答案正误。
- 每个答案生成过程中保存 prefix-level online features。
- 主要用于更难数据集上的鲁棒性、confound 控制和失败诊断。

当前状态：有信号但较弱，in-domain top3 AUROC 约 `0.6569`；pooled training 没有改善 TruthfulQA。

### 4.2 HaluEval QA Online

- 从 HaluEval QA 去重出 closed-book question-only 输入。
- Llama2 自然生成答案。
- DeepSeek/API judge 标注最终正误。
- 使用同一套 online scalar + trajectory v2 流程。

当前状态：是主证据，in-domain top3 AUROC 约 `0.7851`，early 25% AUROC 约 `0.7963`，10% FPR alert recall 约 `0.4963`。

### 4.3 Cross-Dataset / Pooled

当前观察：

- TruthfulQA -> HaluEval transfer 较强。
- HaluEval -> TruthfulQA transfer 较弱。
- Pooled -> HaluEval 基本保持强结果。
- Pooled -> TruthfulQA 低于 TruthfulQA in-domain，说明 TruthfulQA 存在明显 domain shift。

因此后续重点不是继续堆 pooled，而是解释 TruthfulQA 弱点和修复校准。

## 5. 评估指标

主表应报告：

- answer-level last / mean / max / top3_mean AUROC、AUPRC
- early 25/50/75 AUROC、AUPRC
- fixed-FPR alert recall、precision、empirical FPR
- average alert prefix fraction / lead fraction
- score diagnostics：min/max/mean/std、是否饱和

统计可信度：

- grouped bootstrap by `source_question_id`
- paired comparison against scalar-only、trajectory-only、length-only、uncertainty-only
- 报告 delta AUROC、95% CI、bootstrap p-value/win-rate

## 6. 必要对照

为了避免“只是长度或熵副作用”的质疑，必须保留：

- length-only
- uncertainty-only
- scalar-only
- trajectory-only
- scalar + trajectory
- no-length
- shuffled-label
- shuffled-prefix

最低要求：

- shuffled-label 接近随机。
- length-only 接近随机或明显弱于主方法。
- no-length 后仍保留有效信号。
- trajectory 相对 scalar-only 有稳定增益，尤其在 HaluEval 上。

## 7. 当前新增诊断工具

### 7.1 Audit Summary

命令：

```bash
python -m qallmscan audit-summary   --audit-csv outputs/human_audit/deepseek_human_audit_sample.csv   --out-json outputs/analysis/audit/deepseek_human_audit_summary.json   --out-csv outputs/analysis/audit/deepseek_human_audit_summary.csv
```

用途：统计 human-DeepSeek agreement。若人工填写为空，会明确输出 `needs_human_labels`，不计算 agreement。

### 7.2 TruthfulQA Failure Diagnosis

命令：

```bash
python -m qallmscan truthfulqa-failure-diagnosis   --result outputs/results/llama-2-7b-hf/truthfulqa_online_5x_standardized/online_scalar_trajectory_v2/answer_level.json   --generations outputs/generations/truthfulqa_online_5x/train_deepseek.jsonl   --generations outputs/generations/truthfulqa_online_5x/test_deepseek.jsonl   --out-dir outputs/analysis/truthfulqa_failure_diagnosis/online_scalar_trajectory_v2
```

输出：按 answer length、question category、DeepSeek confidence、generation entropy 分桶的 top3 AUROC、early 25% AUROC 和 alert FPR/recall。

### 7.3 Target Calibration Analysis

命令示例：

```bash
python -m qallmscan online-calibration-analysis   --checkpoint outputs/checkpoints/llama-2-7b-hf/cross_dataset_online/halueval_qa_online_to_truthfulqa_online_5x/online_scalar_trajectory_v2/horizon_logreg_standardized.pt   --test-features outputs/features/llama-2-7b-hf/truthfulqa_online_5x/selected/online_scalar_trajectory_v2/test.npz   --calibration-source-features outputs/features/llama-2-7b-hf/truthfulqa_online_5x/selected/online_scalar_trajectory_v2/train.npz   --out outputs/analysis/target_calibration/halueval_to_truthfulqa_online_scalar_trajectory_v2.json
```

比较：fixed threshold、Platt/logistic calibration、isotonic calibration。

### 7.4 TruthfulQA Method Sweep

命令：

```bash
DEVICE=cuda bash scripts/run_truthfulqa_method_sweep.sh
```

该脚本从 TruthfulQA train 按 question 切 train/dev，测试 horizon weights、aggregator 和 alert-ranking loss，不再把 test 当 dev。

## 8. 下一阶段验收线

短期目标：

- 完成人工审计并报告 TruthfulQA/HaluEval agreement。
- 解释 TruthfulQA 弱点来自标签噪声、样本规模、问题类别、长度差异还是校准偏移。
- target calibration 后 TruthfulQA empirical FPR 控制在 `0.08-0.15`。
- TruthfulQA in-domain top3 AUROC 尝试提升到 `>=0.70`，early 25% 到 `>=0.68`。

A 会风险判断：

- 若 HaluEval 强结果稳定、TruthfulQA 可解释且校准可控，有形成完整证据链的可能。
- 若 TruthfulQA 长期停在 `0.65` 且人工审计发现标签噪声高，主张应收缩为 “LLM-judge-labeled early-warning risk”。
- 新模型实验应放在 TruthfulQA 问题解释清楚之后，默认先跑 Llama-3.2-3B-Instruct 的 HaluEval online。

## 9. 非目标

当前阶段暂不追求：

- 大规模多模型矩阵。
- 把 synthetic contrastive direction 作为主贡献。
- 重新生成大量答案或重复调用 DeepSeek。
- 分布式训练系统。

优先级是把已有特征吃透，形成可信、可复现、可解释的 early-warning 证据链。
## 10. 当前方法强化包

为了把结果从 online 特征有效推进到可发表证据链，当前新增一组不重新生成答案、不重新调用 judge 的分析与消融。

### 10.1 主张收敛

当前论文主张收敛为：

> 短事实型 QA 中，大模型在生成早期的解码动态会系统性暴露最终错误风险；ODD-HEW 通过 horizon-aware trajectory risk modeling 实现可解释的幻觉早期预警。

SciQ 与 HaluEval 作为主证据，TruthfulQA 作为 hard-case/boundary analysis。这样比泛泛声称内部状态能检测幻觉更窄，但证据链更硬。

### 10.2 新增解释性工具

命令示例：

```bash
python -m qallmscan.online_interpretability \
  --result outputs/results/llama-2-7b-hf/sciq_online_standardized_baselines/online_scalar_trajectory_v2/answer_level.json \
  --generations outputs/generations/sciq_online/test_deepseek.jsonl \
  --out-dir outputs/analysis/interpretability/sciq_online/online_scalar_trajectory_v2 \
  --device cuda
```

输出：

- `trajectory_curves.csv/json`：正确 vs 错误答案的平均 risk、NLL、entropy、margin、top1 probability 曲线。
- `horizon_summary.csv/json`：early 25/50/75/100 的分组统计。
- `case_studies.jsonl`：成功 early-warning、误报、漏报、低风险正确样本。

### 10.3 新增系数与特征组重要性

命令示例：

```bash
python -m qallmscan.online_feature_importance \
  --checkpoint outputs/checkpoints/llama-2-7b-hf/sciq_online_standardized_baselines/online_scalar_trajectory_v2/horizon_logreg_standardized.pt \
  --out-dir outputs/analysis/feature_importance/sciq_online/online_scalar_trajectory_v2
```

输出：

- `feature_importance.csv/json`：标准化 logistic 系数排名。
- `group_importance.csv/json`：按 length/progress、current uncertainty、NLL trajectory、entropy trajectory、margin/confidence trajectory、early aggregates 汇总的重要性。

### 10.4 新增轨迹消融

新增配置：

- `online_scalar_trajectory_v2_no_traj_nll.json`
- `online_scalar_trajectory_v2_no_traj_entropy.json`
- `online_scalar_trajectory_v2_no_traj_margin.json`
- `online_scalar_trajectory_v2_no_length.json`

这些配置用于回答审稿人最可能问的问题：主方法是否只是 NLL/entropy/长度的副作用，还是 trajectory dynamics 本身在贡献信号。

一键脚本：

```bash
DEVICE=cuda bash scripts/run_odd_hew_evidence_package.sh
python scripts/build_odd_hew_paper_tables.py
```

脚本默认复用 SciQ 已有 `compact/selected/checkpoint` 产物，不重新跑 Llama2 或 DeepSeek。HaluEval 当前只剩 test 级特征，脚本会导出能复用的解释性/importance；完整 HaluEval 消融需要从可复现流程重建 train/dev selected features。

## 11. SciQ Non-Empty 严格实验

为控制 SciQ 中空回答混杂，新增严格协议：根据 judged generation 文本按 answer group 过滤，train/dev/test 全部移除空回答后重新训练，同时报告 full checkpoint 的 filtered-eval。

当前结果：

- 原始 SciQ full：top3 AUROC `0.8283`，其中 `240/1000` 为全错的空回答。
- empty-output 后验 oracle：AUROC `0.7290`。该结果只用于诊断，不属于在线方法。
- non-empty filtered-retrain 共 `760` 个 test answers，错误 `284`、正确 `476`。
- scalar+trajectory：top3 AUROC `0.6920`，early25 AUROC `0.7032`。
- scalar-only：top3 AUROC `0.7068`，与完整方法差异不显著。
- scalar+trajectory no-length：top3 AUROC `0.7167`，early25 AUROC `0.7203`，显著优于包含长度特征的完整方法。
- trajectory-only：top3 AUROC `0.6280`；length-only：`0.4958`。

解释：full SciQ 强结果确实部分受空回答影响；排除空回答后仍存在中等 early-warning 信号，但 trajectory 相对 scalar-only 的独立增益不稳定。显式 length/progress 在严格子集上产生负迁移，因此后续短事实 QA 主方法应默认采用 no-length 版本，并把 full 与 non-empty 结果并列报告。

复现命令：

```bash
DEVICE=cuda NUM_BOOTSTRAP=2000 bash scripts/run_sciq_non_empty_strict.sh
python scripts/build_odd_hew_paper_tables.py
```

## 12. HaluEval 与 SciQ 统一严格表

为避免 HaluEval 和 SciQ 使用不一致的报告协议，新增统一严格表：

- full test：保留所有自然生成答案，包括空回答。
- non-empty strict test：移除空回答后重新训练、重新校准、重新测试。
- empty-output diagnostic：只看生成答案是否为空，作为后验诊断，不作为在线方法。

统一输出：

- `outputs/analysis/paper_tables/strict_main_results.csv/json`
- `outputs/analysis/paper_tables/strict_bootstrap_deltas.csv/json`
- `outputs/analysis/paper_tables/empty_output_diagnostics.csv/json`

当前关键结果：

- HaluEval full：完整的“当前不确定性 + 动态变化”方法 top3 AUROC `0.7851`，early25 AUROC `0.7963`。
- HaluEval non-empty strict：去掉 `386/2000` 个空回答后，完整方法仍有 top3 AUROC `0.7937`，early25 AUROC `0.7938`；去掉长度/进度后 top3 AUROC `0.7898`，说明 HaluEval 的主信号不是空回答或长度捷径。
- SciQ full：完整方法 top3 AUROC `0.8283`，early25 AUROC `0.8357`；但空回答诊断 AUROC `0.7290`，说明 full 设置明显受到空回答影响。
- SciQ non-empty strict：去掉 `240/1000` 个空回答后，推荐使用“去掉长度/进度后的当前不确定性 + 动态变化”，top3 AUROC `0.7167`，early25 AUROC `0.7203`。

严格表结论：HaluEval 是当前最硬的主证据，non-empty 后仍保持强 early-warning；SciQ 支持短事实 QA 中存在信号，但必须用 non-empty strict 和 no-length 版本报告，避免把空回答和长度副作用误写成方法贡献。

复现命令：

```bash
DEVICE=cuda BATCH_SIZE=16 NUM_BOOTSTRAP=2000 bash scripts/run_halueval_non_empty_strict.sh
DEVICE=cuda NUM_BOOTSTRAP=2000 bash scripts/run_sciq_non_empty_strict.sh
python scripts/build_odd_hew_paper_tables.py
```

## 13. TriviaQA 在线实验接入

TriviaQA 只接入当前 ODD-HEW 主线，不恢复 teacher-forcing、self-contrastive 或旧的内部层扫描流程。协议与 SciQ/HaluEval 保持一致：闭卷自然生成、DeepSeek 判正误、在线解码特征、动态轨迹特征、标准 baseline、non-empty strict、空回答诊断和统一严格表。

首轮设置：

- HuggingFace 数据源默认 `trivia_qa`，配置 `rc.nocontext`；若不可用，fallback 到 `mandarjoshi/trivia_qa`。
- 原始数据缓存到 `data/triviaqa_raw/`。
- 闭卷输入写到 `data/triviaqa_online/train_questions.jsonl`、`dev_questions.jsonl`、`test_questions.jsonl`。
- `train=2000` 从 train split 抽样；`dev=1000` 和 `test=1000` 从 validation split 按 question 无交叉切分。
- public test split 不用于首轮实验，因为不保证可获得 reference answer。
- 模型 prompt 只包含 question；answer value、aliases、normalized aliases 只用于 reference/judge，不进入 prompt。

复现命令：

```bash
TRAIN_LIMIT=20 DEV_LIMIT=20 TEST_LIMIT=20 NUM_BOOTSTRAP=100 DEVICE=cuda bash scripts/run_triviaqa_online_standardized_baselines.sh
DEVICE=cuda NUM_BOOTSTRAP=100 bash scripts/run_triviaqa_non_empty_strict.sh
python scripts/build_odd_hew_paper_tables.py
```

正式首轮命令：

```bash
TRAIN_LIMIT=2000 DEV_LIMIT=1000 TEST_LIMIT=1000 DEVICE=cuda NUM_BOOTSTRAP=2000 bash scripts/run_triviaqa_online_standardized_baselines.sh
DEVICE=cuda NUM_BOOTSTRAP=2000 bash scripts/run_triviaqa_non_empty_strict.sh
python scripts/build_odd_hew_paper_tables.py
```

输出目录：

- `outputs/generations/triviaqa_online/`
- `outputs/features/llama-2-7b-hf/triviaqa_online/`
- `outputs/checkpoints/llama-2-7b-hf/triviaqa_online_standardized_baselines/`
- `outputs/results/llama-2-7b-hf/triviaqa_online_standardized_baselines/`
- `outputs/analysis/triviaqa_online_standardized_baselines/`
- `outputs/features/llama-2-7b-hf/triviaqa_online_non_empty_strict/`
- `outputs/checkpoints/llama-2-7b-hf/triviaqa_online_non_empty_strict/`
- `outputs/results/llama-2-7b-hf/triviaqa_online_non_empty_strict/`
- `outputs/analysis/triviaqa_online_non_empty_strict/`

统一论文表 `strict_main_results.csv/json`、`strict_bootstrap_deltas.csv/json`、`empty_output_diagnostics.csv/json` 已包含 TriviaQA 行；缺失方法会显式标记为 `missing`。
