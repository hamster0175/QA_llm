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

### 4.1 TruthfulQA Basic Online

- 使用基础 TruthfulQA online split，不再把 TruthfulQA 多答案扩容分支作为默认证据。
- 每个问题/样本只使用已有自然生成答案，不进行多答案扩容。
- DeepSeek/API judge 标注最终答案正误。
- 每个答案生成过程中保存 prefix-level online features。
- 主要用于 hard-case / boundary analysis，而不是主性能支柱。

当前基础 TruthfulQA 标准化结果：

- 测试 answer-level 样本数：`164`，正类 `129`，负类 `35`。
- ODD-HEW-Lite（当前解码状态 + 动态轨迹，去掉长度/进度）：top3 AUROC `0.6850`，early 25% top3 AUROC `0.6804`。
- ODD-HEW-Probe（hidden summary + 当前解码状态 + 动态轨迹）：top3 AUROC `0.7437`，early 25% top3 AUROC `0.7225`。
- length-only 接近随机：top3 AUROC `0.4922`。
- shuffled-label 接近随机：top3 AUROC `0.5681`。
- 完整答案最大 entropy 是强 post-hoc baseline：AUROC `0.7480`，因此 TruthfulQA 应写成压力场景/边界分析。

旧的 TruthfulQA 多答案扩容分支结果保留在磁盘中作为历史产物，但不再进入默认论文表和 horizon 曲线。

### 4.2 HaluEval QA Online

- 从 HaluEval QA 去重出 closed-book question-only 输入。
- Llama2 自然生成答案。
- DeepSeek/API judge 标注最终正误。
- 使用同一套 online scalar + trajectory v2 流程。

当前状态：是主证据，in-domain top3 AUROC 约 `0.7851`，early 25% AUROC 约 `0.7963`，10% FPR alert recall 约 `0.4963`。

### 4.3 Cross-Dataset / Pooled

当前观察：

- 旧 TruthfulQA 多答案扩容分支 -> HaluEval transfer 较强，但该分支现在不作为默认主线。
- HaluEval -> TruthfulQA transfer 较弱。
- Pooled -> HaluEval 基本保持强结果。
- Pooled -> TruthfulQA 低于 TruthfulQA in-domain，说明 TruthfulQA 存在明显 domain shift。

因此后续重点不是继续堆 pooled，也不是继续做多答案扩容，而是解释基础 TruthfulQA 的弱点和校准边界。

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
python -m qallmscan truthfulqa-failure-diagnosis   --result outputs/results/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_scalar_trajectory_v2_no_length/answer_level.json   --generations outputs/generations/truthfulqa_online_generation_train_full_deepseek.jsonl   --generations outputs/generations/truthfulqa_online_generation_test_full164_deepseek.jsonl   --out-dir outputs/analysis/truthfulqa_failure_diagnosis/basic_online_no_length
```

输出：按 answer length、question category、DeepSeek confidence、generation entropy 分桶的 top3 AUROC、early 25% AUROC 和 alert FPR/recall。

当前默认 TruthfulQA 结果路径：

```bash
outputs/results/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/
outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/
```

复现基础 TruthfulQA 对齐实验：

```bash
DEVICE=cpu NUM_BOOTSTRAP=2000 bash scripts/run_truthfulqa_basic_online_standardized_baselines.sh
```

该脚本使用已有基础 TruthfulQA judged online features：

- train：`outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_trajectory_v2/all/train.npz`
- test：`outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_natural_test_trajectory_v2/all/test.npz`

它不会重新生成答案，也不会重新调用 DeepSeek。

### 7.3 Target Calibration Analysis

命令示例：

```bash
python -m qallmscan online-calibration-analysis   --checkpoint outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt   --test-features outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz   --calibration-source-features outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz   --out outputs/analysis/target_calibration/truthfulqa_basic_online_scalar_trajectory_v2_no_length.json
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

### Llama2 HaluEval Horizon Sweep

The targeted horizon-training sweep has also been completed for Llama2-HaluEval.
It retrains only the detector on existing selected features; it does not generate
new answers and does not call DeepSeek.

Summary path:

- `outputs/analysis/llama-2-7b-hf/halueval_qa_online_horizon_sweep/combined_summary.csv`

Key results:

| Family | Best answer Top3 AUROC | Best early25 Top3 AUROC | 10% FPR alert recall | Decision |
|---|---:|---:|---:|---|
| ODD-HEW-Lite | 0.7870 | 0.7955 | 0.5380 with empirical FPR 0.0893 | Keep default/early-heavy-mean as the Lite setting. |
| ODD-HEW-Lite max-risk variant | 0.7677 | 0.7811 | 0.5832 with empirical FPR 0.1806 | Do not use as main method; recall gain comes with FPR drift. |
| ODD-HEW-Probe | 0.8587 | 0.8583 | 0.6189 with empirical FPR 0.0854 | Use Probe as the performance-oriented HaluEval setting. |

Interpretation:

- ODD-HEW-Probe gives a large gain over ODD-HEW-Lite on HaluEval: answer Top3
  AUROC rises from about `0.787` to about `0.859`, and early25 Top3 AUROC rises
  from about `0.796` to about `0.858`.
- ODD-HEW-Lite is well calibrated, but the max-risk variant trades calibration
  for recall and should remain an analysis row rather than the main method.
- Probe benefits mildly from early-heavy max or light alert-ranking training.
  The gain over default Probe is small, so this should be reported as a tuning
  robustness result rather than a new algorithmic contribution.

## 2026-07-04 Probe-vs-Low-Confidence Case Study Update

To support the claim that ODD-HEW is not merely a low-confidence trigger, a new
case-study exporter was added:

- `scripts/export_probe_vs_low_confidence_cases.py`

The script is analysis-only. It reads existing detector results, selected online
features, and judged generations. It does not generate new answers and does not
call DeepSeek.

### Outputs

The exported case-study files are:

- `outputs/analysis/case_studies/llama-2-7b-hf/halueval_qa_online/probe_vs_low_confidence_cases.jsonl`
- `outputs/analysis/case_studies/llama-2-7b-hf/triviaqa_online/probe_vs_low_confidence_cases.jsonl`
- `outputs/analysis/case_studies/qwen2-7b-instruct/halueval_qa_online/probe_vs_low_confidence_cases.jsonl`
- `outputs/analysis/case_studies/qwen2-7b-instruct/triviaqa_online/probe_vs_low_confidence_cases.jsonl`

Each directory also contains a CSV version and a `summary.json`. A cross-setting
summary is available at:

- `outputs/analysis/case_studies/probe_vs_low_confidence_summary.csv`
- `outputs/analysis/case_studies/probe_vs_low_confidence_summary.json`

The comparison is fixed to the paper-facing early-warning setting:

- horizon: first `25%` of the generated answer.
- target FPR: `10%`.
- Probe method: ODD-HEW-Probe.
- Low-confidence trigger: automatically selected as the trigger with highest
  dev-calibrated alert recall in the setting.

### Case-count summary

Counts are over all answer groups, not just exported examples. The exporter then
writes up to five readable examples per case type.

| Model | Dataset | Selected low-confidence trigger | Probe catches error, low-confidence misses | Low-confidence catches error, Probe misses | Both catch error | Low-confidence false alarm, Probe correct | Probe false alarm, low-confidence correct | Both false alarm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Llama2-7B | HaluEval | high entropy | 85 | 238 | 821 | 207 | 6 | 40 |
| Llama2-7B | TriviaQA | margin collapse | 91 | 11 | 276 | 42 | 36 | 4 |
| Qwen2-7B | HaluEval | low token probability | 132 | 88 | 555 | 28 | 28 | 45 |
| Qwen2-7B | TriviaQA | high entropy | 23 | 36 | 198 | 24 | 16 | 38 |

### Interpretation

- Llama2-HaluEval is the clearest anti-baseline example: the low-confidence
  trigger catches many additional errors, but it also produces many more false
  alarms. This matches the aggregate calibration table where the best-recall
  low-confidence trigger reaches empirical FPR `0.4796` at nominal 10% FPR.
- Llama2-TriviaQA strongly favors Probe: Probe uniquely catches substantially
  more errors than the selected low-confidence trigger, while the trigger adds
  very few unique successes.
- Qwen2-HaluEval supports complementarity: both methods catch many shared
  errors, but Probe has more unique true alerts than the selected trigger.
- Qwen2-TriviaQA remains the strongest pressure point: the entropy trigger has
  more unique true alerts than Probe. The paper should discuss this honestly as
  a setting where simple low-confidence signals remain highly competitive.

Paper-facing use:

- Use these cases to explain why AUROC alone is insufficient for online
  hallucination early warning.
- Show examples where low-confidence triggers fire on correct but uncertain
  answers, while Probe stays quiet.
- Show examples where Probe catches incorrect answers before the low-confidence
  trigger.
- Keep Qwen2-TriviaQA as a boundary case for the baseline discussion.

## 2026-07-04 Horizon Training Sweep Update

A targeted horizon-training sweep was added:

- `scripts/run_odd_hew_horizon_sweep.sh`

The script retrains detectors on existing selected features only. It does not
generate answers and does not call DeepSeek. It supports both:

- **ODD-HEW-Lite**: selected decoding-state + trajectory features with
  length/progress removed.
- **ODD-HEW-Probe**: hidden summaries + current decoding state + trajectory
  dynamics.

The first completed sweep is Llama2-TriviaQA for Lite and Probe.

Outputs:

- `outputs/analysis/llama-2-7b-hf/triviaqa_online_horizon_sweep/lite_no_length/horizon_sweep_summary.csv`
- `outputs/analysis/llama-2-7b-hf/triviaqa_online_horizon_sweep/probe/horizon_sweep_summary.csv`
- `outputs/analysis/llama-2-7b-hf/triviaqa_online_horizon_sweep/combined_summary.csv`

### Llama2-TriviaQA sweep summary

Main metrics are answer-level Top3 AUROC, early 25% Top3 AUROC, and alert recall
at dev-calibrated 10% FPR.

| Family | Best answer Top3 AUROC | Best early25 Top3 AUROC | Best 10% FPR alert recall | Interpretation |
|---|---:|---:|---:|---|
| ODD-HEW-Lite | `0.9160` with default mean training | `0.9160` with early-heavy mean training | `0.7880` with top3/ranking-style training | Default mean remains the best balanced Lite setting; aggressive top3/ranking training trades AUROC for a small recall gain. |
| ODD-HEW-Probe | `0.9380` with early-heavy max training | `0.9381` with early-heavy max training | `0.7944` with alert-ranking or early-heavy max training | Probe benefits modestly from early/max-oriented training; this is a useful performance tweak but not the main source of improvement. |

Detailed rows:

| Family | Variant | Answer Top3 AUROC | Early25 Top3 AUROC | 10% FPR recall | Empirical FPR |
|---|---|---:|---:|---:|---:|
| Lite | default mean | `0.9160` | `0.9155` | `0.7773` | `0.0769` |
| Lite | early-heavy mean | `0.9159` | `0.9160` | `0.7773` | `0.0769` |
| Lite | top3 / alert-ranking variants | `0.8944-0.8949` | `0.8943-0.8947` | `0.7880` | `0.0694-0.0713` |
| Probe | default mean | `0.9349` | `0.9347` | `0.7859` | `0.0750` |
| Probe | early-heavy max | `0.9380` | `0.9381` | `0.7944` | `0.0863` |
| Probe | alert-ranking variants | `0.9370-0.9375` | `0.9368-0.9373` | `0.7944` | `0.0788-0.0844` |

Current interpretation:

- Lite should keep the default mean-style horizon training as the main
  deployable configuration. The more aggressive top3/ranking variants slightly
  improve alert recall but substantially reduce answer-level AUROC.
- Probe can use early-heavy max as a tuned performance configuration on
  Llama2-TriviaQA. The gain is modest but consistent with the goal of improving
  early-warning behavior.
- This supports a cautious paper statement: horizon-aware training matters, but
  the main contribution is the online feature formulation and Probe/Lite
  structure, not an exotic loss trick.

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

## 14. Qwen2-HaluEval 跨模型补强结果

Qwen2-HaluEval online 实验已补齐标准证据链：不重新生成答案、不重新调用 DeepSeek，只复用已有 generation、judge label 和 online features，补跑完整 no-length 方法、grouped bootstrap、完整答案外部 baseline，并更新 Qwen2 模型泛化表。

数据完整性：

- `outputs/generations/qwen2-7b-instruct/halueval_qa_online/train.jsonl`：8000 条。
- `outputs/generations/qwen2-7b-instruct/halueval_qa_online/train_deepseek.jsonl`：8000 条。
- `outputs/generations/qwen2-7b-instruct/halueval_qa_online/test.jsonl`：2000 条。
- `outputs/generations/qwen2-7b-instruct/halueval_qa_online/test_deepseek.jsonl`：2000 条。

关键结果：

- 当前解码状态 + 动态轨迹：answer top3 AUROC `0.7989`，AUPRC `0.8833`，early25 AUROC `0.7888`。
- 去掉长度/进度后的当前解码状态 + 动态轨迹：answer top3 AUROC `0.8072`，AUPRC `0.8891`，early25 AUROC `0.7965`。
- 只看当前解码状态标量特征：answer top3 AUROC `0.7890`，early25 AUROC `0.7899`。
- 只看动态轨迹变化：answer top3 AUROC `0.7944`，early25 AUROC `0.7816`。
- 只看长度/进度：answer top3 AUROC `0.5861`。
- 只看当前 token 不确定性：answer top3 AUROC `0.6097`。
- 打乱训练标签：answer top3 AUROC `0.5536`，early25 AUROC `0.5210`，低于主方法且未出现 Qwen2-SciQ 那种明显异常。

10% FPR early alert：

- 完整方法在 25% horizon 下 recall `0.4503`，empirical FPR `0.1057`，平均报警位置 `0.0295`。
- no-length 完整方法在 25% horizon 下 recall `0.4330`，empirical FPR `0.0967`，平均报警位置 `0.0247`。

Grouped bootstrap by question：

- 完整方法 vs 只看当前 token 不确定性：delta AUROC `+0.1892`，95% CI `[0.1568, 0.2213]`。
- 完整方法 vs 只看长度/进度：delta AUROC `+0.2129`，95% CI `[0.1867, 0.2403]`。
- 完整方法 vs 当前解码状态标量特征：delta AUROC `+0.0100`，95% CI `[0.0047, 0.0159]`。
- 完整方法 vs 只看动态轨迹变化：delta AUROC `+0.0045`，95% CI `[-0.0027, 0.0114]`，增益不显著。
- 完整方法 vs no-length 完整方法：delta AUROC `-0.0082`，95% CI `[-0.0130, -0.0037]`，说明 no-length 版本更适合作为 Qwen2-HaluEval 主结果。

外部完整答案 baseline：

- 最强外部 baseline 是完整答案最大 entropy，AUROC `0.8042`，AUPRC `0.8744`。
- no-length 完整方法 AUROC `0.8072`，略高于最强外部 baseline；完整方法 AUROC `0.7989`，略低于最强外部 baseline。
- 因此论文中应优先报告 no-length ODD-HEW，同时诚实说明强 entropy baseline 在 Qwen2-HaluEval 上非常有竞争力。

当前解释：

Qwen2-HaluEval 支持跨模型 early-warning 主张：风险排序在 Qwen2 上仍然有效，且去掉长度/进度后效果更好。动态轨迹相对当前解码状态的增益存在但幅度较小；因此论文主张应写成“当前解码状态与轨迹动态共同提供早期预警，其中轨迹带来小幅稳定增益和解释性”，不要夸大成“轨迹单独压倒所有 baseline”。

新增输出：

- `outputs/results/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/answer_level.json`
- `outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/external_baselines.json`
- `outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/external_baselines.csv`

## 14.1 Qwen2-SciQ no-length ODD-HEW completion

The Qwen2-SciQ standardized baseline matrix originally had `online_scalar_no_length`
but was missing the true no-length full method, `online_scalar_trajectory_v2_no_length`.
That gap has now been filled without regenerating answers or recalling DeepSeek:
the method was selected from existing `compact` online features, trained with the
same standardized horizon logistic detector, evaluated on the existing test set,
and added back into the Qwen2 paper tables.

Outputs:

- result: `outputs/results/qwen2-7b-instruct/sciq_online_standardized_baselines/online_scalar_trajectory_v2_no_length/answer_level.json`
- checkpoint: `outputs/checkpoints/qwen2-7b-instruct/sciq_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt`
- selected features: `outputs/features/qwen2-7b-instruct/sciq_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/{train,dev,test}.npz`
- summary: `outputs/analysis/qwen2-7b-instruct/sciq_online_standardized_baselines/summary.csv`
- paper-table rows: `outputs/analysis/paper_tables/qwen2_model_generalization_results.csv`

Key Qwen2-SciQ results after the fix:

- Full ODD-HEW: answer top3 AUROC `0.7198`, early25 top3 AUROC `0.7123`.
- No-length ODD-HEW: answer top3 AUROC `0.7229`, early25 top3 AUROC `0.7139`.
- Current-decoding-state baseline: answer top3 AUROC `0.7053`.
- No-length ODD-HEW vs full ODD-HEW: delta top3 AUROC `-0.0031` when treating full ODD-HEW as candidate over no-length baseline, 95% CI `[-0.0097, 0.0036]`; the two are statistically tied.
- No-length ODD-HEW vs current-decoding-state baseline: delta top3 AUROC `+0.0176`, 95% CI `[0.0043, 0.0313]`; the trajectory component still adds a small but statistically supported gain after length/progress variables are removed.

Interpretation: Qwen2-SciQ no-length full ODD-HEW is no longer missing. It is
slightly stronger than the full version and significantly above current decoding
state alone, so Qwen2-SciQ can now be reported consistently with the paper's
recommended no-length Lite protocol. The earlier Qwen2-SciQ shuffled-label
instability remains a cautionary appendix point rather than a main-claim result.
- `outputs/analysis/paper_tables/qwen2_model_generalization_results.csv/json`
- `outputs/analysis/paper_tables/qwen2_model_generalization_bootstrap_deltas.csv/json`
- `outputs/analysis/paper_tables/qwen2_external_baselines.csv/json`

复现命令：

```bash
DEVICE=cuda NUM_BOOTSTRAP=2000 MODEL_SLUG=qwen2-7b-instruct \
FEATURE_ROOT=outputs/features/qwen2-7b-instruct/halueval_qa_online \
CHECKPOINT_ROOT=outputs/checkpoints/qwen2-7b-instruct/halueval_qa_online_standardized_baselines \
RESULT_ROOT=outputs/results/qwen2-7b-instruct/halueval_qa_online_standardized_baselines \
ANALYSIS_ROOT=outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines \
PRIMARY_METHOD=online_scalar_trajectory_v2 RUN_SHUFFLED_PREFIX=0 \
bash scripts/run_halueval_online_standardized_baselines.sh

python -m qallmscan.online_external_baselines \
  --features outputs/features/qwen2-7b-instruct/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2/test.npz \
  --generations outputs/generations/qwen2-7b-instruct/halueval_qa_online/test_deepseek.jsonl \
  --out outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/external_baselines.json \
  --out-csv outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/external_baselines.csv

python scripts/build_odd_hew_paper_tables.py
```



## Added Baselines: Low-Confidence Trigger and MIND-Style Hidden Probe

This project now includes two paper-facing baselines for the ODD-HEW early-warning protocol.

### A Stitch-Style Low-Confidence Trigger

This is a training-free online trigger baseline. It reuses existing online feature files and does not regenerate answers or call the DeepSeek judge. For each prefix horizon, it reports risk from:

- maximum token entropy seen so far;
- maximum token negative log-likelihood seen so far;
- minimum generated-token probability seen so far;
- minimum top1-top2 probability margin seen so far.

It also calibrates fixed-FPR alert thresholds on dev/calibration features and evaluates alert recall, precision, empirical FPR, and average alert prefix on test features.

Run:

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv
bash scripts/run_low_confidence_trigger_baselines.sh
python scripts/build_odd_hew_paper_tables.py
```

Outputs:

- per-experiment `low_confidence_triggers.json/csv` under `outputs/analysis/...`;
- unified paper table `outputs/analysis/paper_tables/low_confidence_trigger_baselines.csv/json`.

### MIND-Style Hidden-Summary Probe

This baseline uses online hidden-state summary features as a real-time internal-state probe. It is intentionally lighter than storing full hidden vectors, but it matches the MIND-style question: can internal states alone detect final hallucination risk during generation?

Feature families:

- hidden last norm per selected layer;
- hidden mean norm per selected layer;
- hidden token standard deviation per selected layer;
- hidden mean drift per selected layer;
- hidden prompt cosine per selected layer.

Methods:

- `online_hidden_only`: hidden summaries only;
- `online_hidden_plus_scalar`: hidden summaries plus current decoding-state scalar features;
- `online_hidden_plus_odd_hew`: hidden summaries plus current decoding state and dynamic trajectory features.

Run one dataset/model at a time, for example:

```bash
MODEL_SLUG=llama-2-7b-hf DATASET_SLUG=halueval_qa_online DEVICE=cuda   bash scripts/run_mind_style_hidden_baselines.sh
MODEL_SLUG=llama-2-7b-hf DATASET_SLUG=triviaqa_online DEVICE=cuda   bash scripts/run_mind_style_hidden_baselines.sh
MODEL_SLUG=qwen2-7b-instruct DATASET_SLUG=halueval_qa_online DEVICE=cuda   bash scripts/run_mind_style_hidden_baselines.sh
MODEL_SLUG=qwen2-7b-instruct DATASET_SLUG=triviaqa_online DEVICE=cuda   bash scripts/run_mind_style_hidden_baselines.sh
python scripts/build_odd_hew_paper_tables.py
```

Outputs:

- `outputs/results/{model}/{dataset}_mind_hidden_baselines/`;
- `outputs/analysis/{model}/{dataset}_mind_hidden_baselines/`;
- unified tables `outputs/analysis/paper_tables/mind_style_hidden_baselines.csv/json` and `mind_style_hidden_bootstrap_deltas.csv/json`.

If a source feature file does not contain `online.hidden_*`, the script stops with an explicit message. In that case, rerun online feature extraction for that dataset/model and then relabel with the existing judged generation JSONL; do not call the judge again.


## 2026-07-03 Baseline Hardening Update

This update keeps all previous experiment artifacts reproducible: no existing generation files were overwritten, no DeepSeek/API judging was rerun, and new hidden replay outputs are written to separate `*_hidden_replay` feature roots.

### Implementation changes

- `python -m qallmscan.replay_online_features` now supports optional hidden-summary extraction with `--include-hidden` and `--prompt-style {qa,instruction,chat}`.
- Default replay behavior remains scalar-only, preserving old reproduction commands.
- Added `scripts/replay_llama2_hidden_online_features.sh` to rebuild Llama2 hidden-summary online features from existing judged generations only.
- `scripts/run_mind_style_hidden_baselines.sh` now:
  - skips already existing bootstrap files unless `FORCE_BOOTSTRAP=1`;
  - adds the direct comparison `online_hidden_plus_scalar` vs `online_hidden_plus_odd_hew`, which tests whether trajectory dynamics add value beyond hidden summaries plus current decoding state.
- `scripts/run_low_confidence_trigger_baselines.sh` now falls back across strict feature layouts (`selected_standardized_baselines`, `selected`, `compact`, `dev_split`) so non-empty strict trigger baselines can be computed without regenerating model outputs.

### Newly completed results

Low-confidence trigger baselines were completed for the Llama2 non-empty strict settings where features exist:

- HaluEval non-empty strict: output at `outputs/analysis/llama-2-7b-hf/halueval_qa_online_non_empty_strict/low_confidence_triggers.json`.
- SciQ non-empty strict: output at `outputs/analysis/llama-2-7b-hf/sciq_online_non_empty_strict/low_confidence_triggers.json`.
- TriviaQA non-empty strict: output at `outputs/analysis/llama-2-7b-hf/triviaqa_online_non_empty_strict/low_confidence_triggers.json`.

Basic TruthfulQA trigger and full-answer uncertainty baselines are now completed
under `outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/`.
The old multi-answer TruthfulQA trigger note is no longer part of the default evidence chain.

Qwen2 hidden-summary probe direct bootstrap was completed:

- Qwen2-HaluEval: `online_hidden_plus_odd_hew` vs `online_hidden_plus_scalar` answer top3 AUROC delta `+0.0028`, 95% CI `[-0.0034, 0.0094]`.
- Qwen2-TriviaQA: `online_hidden_plus_odd_hew` vs `online_hidden_plus_scalar` answer top3 AUROC delta `+0.0060`, 95% CI `[-0.0015, 0.0141]`.

Interpretation: on Qwen2, hidden summaries plus current decoding-state scalar features are already very strong. Adding ODD-HEW trajectory dynamics gives a small positive delta, but the confidence intervals overlap zero. This supports the more careful paper claim: trajectory dynamics are complementary and interpretable, but current evidence does not prove a large gain over hidden+scalar probes on Qwen2.

Updated unified tables:

- `outputs/analysis/paper_tables/low_confidence_trigger_baselines.csv/json`
- `outputs/analysis/paper_tables/mind_style_hidden_baselines.csv/json`
- `outputs/analysis/paper_tables/mind_style_hidden_bootstrap_deltas.csv/json`

### Reproduction commands for this update

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv

# Low-confidence trigger baselines from existing features.
bash scripts/run_low_confidence_trigger_baselines.sh

# Qwen2 hidden probe summaries and bootstrap comparisons from existing hidden features.
MODEL_SLUG=qwen2-7b-instruct DATASET_SLUG=halueval_qa_online DEVICE=cuda NUM_BOOTSTRAP=2000 \
  bash scripts/run_mind_style_hidden_baselines.sh
MODEL_SLUG=qwen2-7b-instruct DATASET_SLUG=triviaqa_online DEVICE=cuda NUM_BOOTSTRAP=2000 \
  bash scripts/run_mind_style_hidden_baselines.sh

# Rebuild paper tables.
python scripts/build_odd_hew_paper_tables.py
```

### Next expensive step

To complete Llama2 MIND-style hidden baselines, run:

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv
DEVICE=cuda DTYPE=float16 BATCH_SIZE=1 NUM_BOOTSTRAP=2000 \
  bash scripts/replay_llama2_hidden_online_features.sh
```

This performs model forward passes over existing judged Llama2 HaluEval and TriviaQA generations, so it is GPU-expensive but does not call DeepSeek and does not generate new answers. Outputs are written under:

- `outputs/features/llama-2-7b-hf/halueval_qa_online_hidden_replay/`
- `outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/`
- `outputs/results/llama-2-7b-hf/*_mind_hidden_baselines/`
- `outputs/analysis/llama-2-7b-hf/*_mind_hidden_baselines/`


## 2026-07-04 Llama2 Hidden-Probe Completion Update

The expensive Llama2 MIND-style hidden-summary baseline run has now been completed for the two main datasets, HaluEval and TriviaQA. This run did not generate new answers and did not call DeepSeek. It replayed existing judged generations through the local Llama2 snapshot and wrote hidden-summary features to separate `*_hidden_replay` roots.

### Implementation changes

- `scripts/run_mind_style_hidden_baselines.sh` now rebuilds the primary method's selected `test.npz` from existing compact/trajectory features when it is missing.
- Hidden-bootstrap comparisons no longer require the primary method's selected `dev.npz`, because paired bootstrap only uses test answer groups.
- This fixes the previous TriviaQA skip where `online_scalar_trajectory_v2_no_length` had checkpoints/results but its selected test feature had been conservatively cleaned.

### Llama2-HaluEval hidden results

Answer-level Top3 AUROC:

- hidden summaries only: `0.7393`.
- hidden summaries + current decoding-state scalar features: `0.8352`.
- hidden summaries + current decoding state + dynamic trajectory features: `0.8577`.
- ODD-HEW-Lite, current decoding state + dynamic trajectory with length/progress removed: `0.7867`.

Early 25% Top3 AUROC:

- hidden summaries only: `0.7395`.
- hidden summaries + current decoding-state scalar features: `0.8386`.
- hidden summaries + current decoding state + dynamic trajectory features: `0.8567`.
- ODD-HEW-Lite: `0.7952`.

Grouped bootstrap by question, answer Top3 AUROC:

- ODD-HEW-Lite vs hidden-only: delta `+0.0474`, 95% CI `[0.0208, 0.0753]`.
- ODD-HEW-Lite vs hidden+current-decoding-state: delta `-0.0485`, 95% CI `[-0.0692, -0.0280]`.
- ODD-HEW-Probe vs ODD-HEW-Lite: delta `+0.0710`, 95% CI `[0.0536, 0.0892]`.
- ODD-HEW-Probe vs hidden+current-decoding-state: delta `+0.0225`, 95% CI `[0.0143, 0.0309]`.

Interpretation: on Llama2-HaluEval, hidden summaries plus scalar decoding state are a strong baseline, but adding trajectory dynamics still gives a statistically significant gain. This supports the Probe version as a real improvement over a MIND-style hidden+scalar probe.

### Llama2-TriviaQA hidden results

Answer-level Top3 AUROC:

- hidden summaries only: `0.8235`.
- hidden summaries + current decoding-state scalar features: `0.9150`.
- hidden summaries + current decoding state + dynamic trajectory features: `0.9349`.
- ODD-HEW-Lite, current decoding state + dynamic trajectory with length/progress removed: `0.9160`.

Early 25% Top3 AUROC:

- hidden summaries only: `0.8239`.
- hidden summaries + current decoding-state scalar features: `0.9161`.
- hidden summaries + current decoding state + dynamic trajectory features: `0.9347`.
- ODD-HEW-Lite: `0.9155`.

Grouped bootstrap by question, answer Top3 AUROC:

- ODD-HEW-Lite vs hidden-only: delta `+0.0925`, 95% CI `[0.0663, 0.1174]`.
- ODD-HEW-Lite vs hidden+current-decoding-state: delta `+0.0010`, 95% CI `[-0.0129, 0.0149]`.
- ODD-HEW-Probe vs ODD-HEW-Lite: delta `+0.0189`, 95% CI `[0.0092, 0.0292]`.
- ODD-HEW-Probe vs hidden+current-decoding-state: delta `+0.0198`, 95% CI `[0.0117, 0.0279]`.

Interpretation: on Llama2-TriviaQA, ODD-HEW-Lite already matches the hidden+scalar baseline while staying lighter and more interpretable. Adding hidden summaries to form ODD-HEW-Probe gives a statistically significant additional gain.

### Updated paper-facing conclusion

The method should be presented as two versions:

- **ODD-HEW-Lite**: uses only current decoding state and dynamic trajectory features, with length/progress removed in the main confound-controlled setting. It is lightweight, online, interpretable, and stronger than hidden-only on both Llama2 main datasets.
- **ODD-HEW-Probe**: adds hidden-summary probes to Lite. It is the performance-oriented version and significantly improves over hidden+current-decoding-state on both Llama2-HaluEval and Llama2-TriviaQA.

The Qwen2 results remain more cautious: Probe is consistently above Lite, but the direct Probe-vs-hidden+scalar bootstrap is not significant on Qwen2-HaluEval or Qwen2-TriviaQA. The paper should therefore claim strong Llama2 evidence and promising but model-dependent Qwen2 evidence, not universal dominance.

Updated unified tables:

- `outputs/analysis/paper_tables/mind_style_hidden_baselines.csv/json`
- `outputs/analysis/paper_tables/mind_style_hidden_bootstrap_deltas.csv/json`
- `outputs/analysis/paper_tables/low_confidence_trigger_baselines.csv/json`
- `outputs/analysis/paper_tables/method_decision_matrix.csv/json`
- `outputs/analysis/paper_tables/alert_calibration_comparison.csv/json`
- `outputs/analysis/paper_tables/horizon_training_sweep.csv/json`
- `outputs/analysis/paper_tables/full_answer_uncertainty_baselines.csv/json`
- `outputs/analysis/paper_tables/full_answer_uncertainty_comparison.csv/json`

Paper-facing method decision report:

- `reports/odd_hew_method_decision.md`
- `reports/odd_hew_case_studies.md`
- `reports/odd_hew_submission_readiness.md`

Human audit packet:

- builder: `scripts/build_odd_hew_human_audit_pack.py`
- combined CSV: `outputs/human_audit/odd_hew/odd_hew_human_audit_sample.csv`
- combined JSONL: `outputs/human_audit/odd_hew/odd_hew_human_audit_sample.jsonl`
- sample summary: `outputs/human_audit/odd_hew/audit_sample_summary.csv`
- current audit summary: `outputs/analysis/audit/odd_hew_human_audit_summary.json`

The current packet has 300 rows: 50 each for Llama2-HaluEval,
Llama2-TriviaQA, Llama2-SciQ, Qwen2-HaluEval, Qwen2-TriviaQA, and Qwen2-SciQ.
Each group is balanced to 25 DeepSeek-correct and 25 DeepSeek-incorrect
examples. Human labels are not filled yet.

Full-answer uncertainty baselines:

- runner: `scripts/run_full_answer_uncertainty_baselines.sh`
- table: `outputs/analysis/paper_tables/full_answer_uncertainty_baselines.csv`
- direct comparison table: `outputs/analysis/paper_tables/full_answer_uncertainty_comparison.csv`
- paired grouped bootstrap runner: `scripts/bootstrap_full_answer_uncertainty_comparisons.py`
- paired grouped bootstrap table: `outputs/analysis/paper_tables/full_answer_uncertainty_bootstrap_deltas.csv`

These are post-hoc complete-answer baselines such as mean token NLL, cumulative
NLL, max token NLL, mean/max entropy, minimum generated-token probability, and
minimum/mean top1-top2 margin. They are not early-warning methods, but they are
important pressure baselines. Current strongest results include:

- Llama2-HaluEval: best complete-answer uncertainty AUROC `0.7073`, below
  ODD-HEW-Lite and Probe.
- Llama2-TriviaQA: best complete-answer uncertainty AUROC `0.9384`, essentially
  competitive with tuned Probe.
- Qwen2-HaluEval: best complete-answer uncertainty AUROC `0.8042`, close to
  Lite and below Probe/hidden-scalar depending on metric.
- Qwen2-TriviaQA: best complete-answer uncertainty AUROC `0.8429`, competitive
  with Probe.

Paired grouped bootstrap against the strongest complete-answer baseline:

- Llama2-HaluEval: Lite beats complete-answer max NLL by `+0.0794`
  AUROC, 95% CI `[0.0626, 0.0960]`; Probe beats it by `+0.1504`,
  CI `[0.1262, 0.1759]`.
- Llama2-SciQ: Lite beats complete-answer mean NLL by `+0.0678`,
  CI `[0.0407, 0.0962]`.
- Llama2-TriviaQA: Lite loses to complete-answer max NLL by `-0.0224`,
  CI `[-0.0344, -0.0108]`; Probe is statistically tied/slightly below
  at `-0.0036`, CI `[-0.0110, 0.0036]`.
- Qwen2-HaluEval: Lite is statistically tied with complete-answer max entropy
  at `+0.0030`, CI `[-0.0073, 0.0134]`; Probe significantly beats it by
  `+0.0249`, CI `[0.0150, 0.0348]`.
- Qwen2-TriviaQA: Lite loses to complete-answer max entropy by `-0.0118`,
  CI `[-0.0217, -0.0019]`; Probe is a statistical tie at `+0.0000`,
  CI `[-0.0105, 0.0104]`.

Low-confidence trigger paired bootstrap:

- runner: `scripts/bootstrap_low_confidence_trigger_comparisons.py`
- table: `outputs/analysis/paper_tables/low_confidence_trigger_bootstrap_deltas.csv`
- comparison: ODD-HEW detector risk vs the strongest early-25% low-confidence
  trigger on the same answer groups.

Main results:

- Llama2-HaluEval: Lite beats high-NLL trigger by `+0.0680` early25 AUROC,
  CI `[0.0539, 0.0822]`; Probe beats it by `+0.1294`, CI `[0.1064, 0.1532]`.
- Llama2-TriviaQA: Lite beats high-NLL trigger by `+0.1063`,
  CI `[0.0836, 0.1323]`; Probe beats it by `+0.1254`, CI `[0.1023, 0.1506]`.
- Llama2-SciQ: Lite beats high-NLL trigger by `+0.0886`,
  CI `[0.0607, 0.1179]`.
- Qwen2-HaluEval: Lite is tied with high-entropy trigger at `-0.0023`,
  CI `[-0.0115, 0.0069]`; Probe beats it by `+0.0227`,
  CI `[0.0121, 0.0333]`.
- Qwen2-TriviaQA: Lite loses to high-entropy trigger by `-0.0094`,
  CI `[-0.0189, -0.0001]`; Probe is statistically tied at `+0.0034`,
  CI `[-0.0074, 0.0144]`.

Current recommendation:

- Use **ODD-HEW-Lite** as the default deployable method: current decoding state plus dynamic trajectory features, with length/progress removed.
- Use **ODD-HEW-Probe** as the performance-oriented method: Lite plus hidden-summary probe.
- Do not claim that trajectory dynamics universally dominate hidden+scalar probes. The current evidence supports complementarity: Probe significantly improves over hidden+scalar on Llama2-HaluEval and Llama2-TriviaQA, while Qwen2 gains are positive but not statistically significant.
- Do not claim that ODD-HEW universally beats complete-answer uncertainty.
  The paired bootstrap split is clear: HaluEval and Llama2-SciQ support ODD-HEW,
  while TriviaQA is a pressure-test setting where post-hoc max NLL/entropy is
  highly competitive.
- Do not claim that ODD-HEW universally beats low-confidence triggers either.
  The defensible result is stronger and narrower: it significantly beats
  low-confidence triggers on Llama2-HaluEval, Llama2-TriviaQA, Llama2-SciQ,
  and Qwen2-HaluEval Probe; Qwen2-TriviaQA remains a trigger-favorable pressure
  point.
- Use the alert calibration table to compare against low-confidence triggers at 5%, 10%, and 20% target FPR. The strongest caution is Qwen2-TriviaQA, where the calibrated entropy trigger remains highly competitive. The strongest calibration win is Llama2-HaluEval, where the highest-recall low-confidence trigger has empirical FPR `0.4796` at nominal 10% FPR, while ODD-HEW-Probe reaches recall `0.6101` with empirical FPR `0.0893`.

A-conference paper table outputs:

- builder: `scripts/build_odd_hew_paper_tables.py`
- readiness report: `scripts/build_odd_hew_readiness_report.py`
- Table 1 main results: `outputs/analysis/paper_tables/paper_table_1_main_results.csv`
- Table 2 method ablation: `outputs/analysis/paper_tables/paper_table_2_method_ablation.csv`
- Table 3 paired grouped bootstrap evidence: `outputs/analysis/paper_tables/paper_table_3_bootstrap_evidence.csv`
- Table 4 fixed-FPR alert calibration: `outputs/analysis/paper_tables/paper_table_4_alert_calibration.csv`
- Appendix boundary/risk table: `outputs/analysis/paper_tables/appendix_boundary_and_risks.csv`
- Human audit gate table: `outputs/analysis/paper_tables/human_audit_gate.csv`

Paper claim policy:

- Main claim: short factual QA exposes final-answer error risk in early online decoding dynamics.
- Lite claim: current token decoding state plus dynamic trajectory features, with length/progress variables removed, is the recommended deployable method.
- Probe claim: Lite plus hidden-state summaries is the performance-oriented method; it significantly improves over hidden+current on Llama2-HaluEval and Llama2-TriviaQA, but Qwen2 gains should be reported as positive but not statistically significant unless new evidence changes this.
- Low-confidence trigger claim: ODD-HEW significantly beats the strongest early low-confidence trigger on the main Llama2 evidence and Qwen2-HaluEval Probe, while Qwen2-TriviaQA remains a pressure case.
- Full-answer uncertainty claim: complete-answer NLL/entropy baselines are post-hoc baselines, not early-warning methods; they are strong on TriviaQA and must be reported as pressure baselines.
- TruthfulQA claim: TruthfulQA is hard-case/boundary analysis, not the main performance pillar.
- Human audit claim: until `human_audit_gate.csv` reports agreement `>=0.85`, write “LLM-judge-labeled hallucination risk” and do not claim human-verified labels.

Mistral-7B cross-model extension:

- model config: `configs/mistral_7b_instruct_v0_3.yaml`
- model id: `mistralai/Mistral-7B-Instruct-v0.3`
- slug: `mistral-7b-instruct-v0.3`
- download helper: `scripts/download_mistral_7b_instruct_v0_3.sh`
- HaluEval run: `scripts/run_mistral_halueval_online_standardized_baselines.sh`
- TriviaQA run: `scripts/run_mistral_triviaqa_online_standardized_baselines.sh`
- hidden/Probe run: `scripts/run_mistral_mind_style_hidden_baselines.sh`
- Mistral outputs follow the existing model layout:
  - generations: `outputs/generations/mistral-7b-instruct-v0.3/{halueval_qa_online,triviaqa_online}/`
  - features: `outputs/features/mistral-7b-instruct-v0.3/{halueval_qa_online,triviaqa_online}/`
  - checkpoints: `outputs/checkpoints/mistral-7b-instruct-v0.3/...`
  - results: `outputs/results/mistral-7b-instruct-v0.3/...`
  - analysis: `outputs/analysis/mistral-7b-instruct-v0.3/...`
- Mistral is included in the paper table builder as an explicit model row. Missing Mistral rows remain visible in the relevant paper tables instead of being silently dropped.
- Mistral should be used as additional cross-model support, not as a replacement for the Llama2/Qwen2 evidence. The required comparisons are Lite, Probe, low-confidence trigger, full-answer uncertainty, and fixed-FPR alert calibration on HaluEval and TriviaQA.
- Current local-cache status:
  - HF cache path: `/root/autodl-tmp/cache/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71`
  - Offline config/tokenizer loading is verified with `local_files_only=True`.
  - All three `model-0000*-of-00003.safetensors` shards are present and readable by `safetensors`.
  - A two-question TriviaQA online-generation smoke run succeeded, confirming model load, chat prompt formatting, greedy generation, and online feature extraction.
  - A 20-train/20-test HaluEval end-to-end smoke run succeeded in a temporary output directory, confirming generation, DeepSeek judging, relabeling, trajectory construction, compact feature construction, standardized baseline training, shuffled-label baseline, bootstrap, and summary table generation. The temporary smoke outputs were deleted and are not part of the formal results.
  - Full Mistral-TriviaQA standardized baseline experiment is complete.
    - Generation and DeepSeek labels: `train=2000`, `dev=1000`, `test=1000`.
    - Test DeepSeek agreement with heuristic matching: `94.10%`; DeepSeek labels contain `702` correct and `298` incorrect answers.
    - Result directory: `outputs/results/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/`.
    - Summary table: `outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/summary.csv`.
    - Paper table rows: `outputs/analysis/paper_tables/mistral_model_generalization_results.csv`.
    - Best full ODD-HEW result, using current decoding state plus trajectory dynamics: answer top3 AUROC `0.7909`, last-score AUROC `0.7755`, early 25% top3 AUROC `0.7756`, early 50% top3 AUROC `0.7889`, early 75% top3 AUROC `0.7900`.
    - No-length ODD-HEW result: answer top3 AUROC `0.7811`, early 25% top3 AUROC `0.7634`.
    - Current-decoding-state baseline: answer top3 AUROC `0.7782`, early 25% top3 AUROC `0.7506`.
    - Trajectory-only baseline: answer top3 AUROC `0.7601`, early 25% top3 AUROC `0.7267`.
    - Shuffled-label baseline remains high enough to flag some residual instability: answer top3 AUROC `0.6724`, early 25% top3 AUROC `0.6124`.
    - Grouped bootstrap by question shows full ODD-HEW significantly improves over length-only and uncertainty-only baselines by about `+0.086` answer top3 AUROC, but only marginally improves over current-decoding-state and no-length ODD-HEW.
  - Full Mistral-HaluEval standardized baseline experiment is complete.
    - Generation and DeepSeek labels: `train=8000`, `test=2000`.
    - Test DeepSeek agreement with heuristic matching: `87.40%`; DeepSeek labels contain `770` correct and `1230` incorrect answers.
    - Result directory: `outputs/results/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/`.
    - Summary table: `outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/summary.csv`.
    - Paper table rows: `outputs/analysis/paper_tables/mistral_model_generalization_results.csv`.
    - Best full ODD-HEW result, using current decoding state plus trajectory dynamics: answer top3 AUROC `0.7460`, last-score AUROC `0.7371`, early 25% top3 AUROC `0.7281`, early 50% top3 AUROC `0.7440`, early 75% top3 AUROC `0.7461`.
    - No-length ODD-HEW result: answer top3 AUROC `0.7408`, early 25% top3 AUROC `0.7242`; performance is close to the full version, supporting the no-length Lite method as a conservative reportable result.
    - Current-decoding-state baseline: answer top3 AUROC `0.7171`, early 25% top3 AUROC `0.7082`.
    - Trajectory-only baseline: answer top3 AUROC `0.7262`, early 25% top3 AUROC `0.7017`.
    - Uncertainty-only baseline: answer top3 AUROC `0.6524`, early 25% top3 AUROC `0.6485`.
    - Length/progress-only baseline: answer top3 AUROC `0.6037`, early 25% top3 AUROC `0.5605`.
    - Shuffled-label baseline is close enough to random to serve as a useful negative control: answer top3 AUROC `0.5850`, early 25% top3 AUROC `0.5442`.
    - At nominal 10% FPR, full ODD-HEW reaches early-25 alert recall `0.3472` with empirical FPR `0.1078`; no-length ODD-HEW reaches recall `0.3146` with empirical FPR `0.1091`.
    - Grouped bootstrap by question shows full ODD-HEW significantly improves over length-only by `+0.1423` answer top3 AUROC, over uncertainty-only by `+0.0937`, over current-decoding-state by `+0.0289`, and over trajectory-only by `+0.0198`; all corresponding 95% CIs exclude zero.
    - Full ODD-HEW only slightly improves over no-length ODD-HEW: answer top3 delta `+0.0052`, 95% CI `[-0.0004, 0.0111]`; early-25 delta `+0.0039`, 95% CI `[0.0008, 0.0072]`. This means the no-length version is nearly as strong while being easier to defend against length/progress confounds.
  - Current Mistral scope:
    - Completed: standardized ODD-HEW Lite/baseline matrix on TriviaQA and HaluEval, with grouped bootstrap.
    - Not yet completed: Mistral Probe hidden-summary baselines, Mistral low-confidence trigger baselines, and Mistral full-answer uncertainty baselines. These remain optional follow-up if the paper needs fully symmetric baseline coverage for every model.
  - If the HF CLI reports `Downloaded` but the snapshot is incomplete, verify the snapshot files directly; `wget` against `https://hf-mirror.com/.../resolve/main/<filename>` was more reliable than `hf download` for finishing small missing files in this environment.

Recommended Mistral command order:

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv
export HF_HOME=/root/autodl-tmp/cache
export HF_HUB_CACHE=$HF_HOME/hub

# Optional mirror, if direct HuggingFace download is slow:
# export HF_ENDPOINT=https://hf-mirror.com

bash scripts/download_mistral_7b_instruct_v0_3.sh

DEVICE=cuda DTYPE=float16 BATCH_SIZE=4 NUM_BOOTSTRAP=2000 \
  bash scripts/run_mistral_halueval_online_standardized_baselines.sh

DEVICE=cuda DTYPE=float16 BATCH_SIZE=4 NUM_BOOTSTRAP=2000 \
  bash scripts/run_mistral_triviaqa_online_standardized_baselines.sh

DEVICE=cuda NUM_BOOTSTRAP=2000 \
  bash scripts/run_mistral_mind_style_hidden_baselines.sh

bash scripts/run_low_confidence_trigger_baselines.sh
bash scripts/run_full_answer_uncertainty_baselines.sh
python scripts/bootstrap_low_confidence_trigger_comparisons.py \
  --models mistral-7b-instruct-v0.3 --datasets halueval triviaqa --device cuda
python scripts/bootstrap_full_answer_uncertainty_comparisons.py \
  --models mistral-7b-instruct-v0.3 --datasets halueval triviaqa --device cuda
python scripts/build_odd_hew_paper_tables.py
python scripts/build_odd_hew_readiness_report.py
```

Reproduction commands:

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv

# Rebuild selected primary test features if needed and rerun hidden summaries/bootstrap.
MODEL_SLUG=llama-2-7b-hf DATASET_SLUG=halueval_qa_online \
FEATURE_ROOT=outputs/features/llama-2-7b-hf/halueval_qa_online_hidden_replay \
PRIMARY_SELECTED_ROOT=outputs/features/llama-2-7b-hf/halueval_qa_online/selected_standardized_baselines \
PRIMARY_CHECKPOINT_ROOT=outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_standardized_baselines \
CHECKPOINT_ROOT=outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_mind_hidden_baselines \
RESULT_ROOT=outputs/results/llama-2-7b-hf/halueval_qa_online_mind_hidden_baselines \
ANALYSIS_ROOT=outputs/analysis/llama-2-7b-hf/halueval_qa_online_mind_hidden_baselines \
WORK_ROOT=outputs/features/llama-2-7b-hf/halueval_qa_online_hidden_replay/mind_hidden_work \
DEVICE=cuda NUM_BOOTSTRAP=2000 bash scripts/run_mind_style_hidden_baselines.sh

MODEL_SLUG=llama-2-7b-hf DATASET_SLUG=triviaqa_online \
FEATURE_ROOT=outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay \
PRIMARY_SELECTED_ROOT=outputs/features/llama-2-7b-hf/triviaqa_online/selected_standardized_baselines \
PRIMARY_CHECKPOINT_ROOT=outputs/checkpoints/llama-2-7b-hf/triviaqa_online_standardized_baselines \
CHECKPOINT_ROOT=outputs/checkpoints/llama-2-7b-hf/triviaqa_online_mind_hidden_baselines \
RESULT_ROOT=outputs/results/llama-2-7b-hf/triviaqa_online_mind_hidden_baselines \
ANALYSIS_ROOT=outputs/analysis/llama-2-7b-hf/triviaqa_online_mind_hidden_baselines \
WORK_ROOT=outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/mind_hidden_work \
DEVICE=cuda NUM_BOOTSTRAP=2000 bash scripts/run_mind_style_hidden_baselines.sh

python scripts/build_odd_hew_paper_tables.py
```

## 15. Qwen2-TriviaQA Late/Gated Fusion Pressure Experiment

Purpose: Qwen2-TriviaQA is a pressure setting where the strongest post-hoc full-answer uncertainty baseline is very strong. The best complete-answer baseline is `complete_answer_max_entropy` with answer-level AUROC `0.8429`. This experiment tests whether a late/gated combination of existing online experts can exceed that baseline without regenerating answers or calling DeepSeek again.

Implementation:

- Script: `scripts/run_qwen2_triviaqa_late_fusion.py`.
- Inputs are existing Qwen2-TriviaQA checkpoints and compact online features.
- Base online experts:
  - current decoding state only;
  - trajectory dynamics only;
  - ODD-HEW Lite without length/progress;
  - hidden-summary only;
  - hidden-summary plus current decoding state.
- Fusion variants:
  - `late_fusion_logistic`: logistic meta-detector over base expert probabilities and logits.
  - `gated_fusion`: input-dependent softmax gate over base expert logits.
- Outputs:
  - `outputs/results/qwen2-7b-instruct/triviaqa_online_late_fusion/late_fusion_logistic/answer_level.json`
  - `outputs/results/qwen2-7b-instruct/triviaqa_online_late_fusion/gated_fusion/answer_level.json`
  - `outputs/analysis/qwen2-7b-instruct/triviaqa_online_late_fusion/summary.csv`
  - grouped bootstrap files against the complete-answer uncertainty baseline under `outputs/analysis/qwen2-7b-instruct/triviaqa_online_late_fusion/`.

Results:

| Method | Answer Top3 AUROC | Early 25% Top3 AUROC | 10% FPR alert recall | Empirical FPR | Delta vs complete-answer max entropy | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| ODD-HEW Lite, no length/progress | 0.8311 | 0.8259 | 0.4862 | 0.1095 | -0.0118 | [-0.0217, -0.0019] |
| ODD-HEW Probe | 0.8429 | 0.8387 | 0.5092 | 0.0954 | +0.0000 | [-0.0105, +0.0104] |
| Late fusion logistic | 0.8484 | 0.8450 | 0.4793 | 0.0989 | +0.0055 | [-0.0052, +0.0160] |
| Gated fusion | 0.8481 | 0.8447 | 0.5000 | 0.0954 | +0.0052 | [-0.0051, +0.0156] |

Interpretation:

- Late/gated fusion does improve Qwen2-TriviaQA point estimates over both ODD-HEW Probe and the strongest complete-answer entropy baseline.
- The improvement over the complete-answer baseline is small and the grouped bootstrap CI still crosses zero, so this cannot be written as a statistically significant win.
- This is still useful: it shows that score-level fusion is a plausible performance upgrade for the hardest Qwen2-TriviaQA setting, but the paper should phrase it as a promising pressure-setting improvement rather than a decisive result.
- The 10% FPR alert calibration remains controlled: empirical FPR is about `0.095-0.099`; gated fusion has slightly better recall (`0.5000`) than logistic late fusion (`0.4793`), while logistic late fusion has slightly higher AUROC.

Reproduction:

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv
PYTHONPATH=src python scripts/run_qwen2_triviaqa_late_fusion.py
```

## 16. Late/Gated Fusion Extension Across Existing Main Results

Purpose: after Qwen2-TriviaQA showed that late/gated fusion can slightly improve the hardest pressure setting, the same score-level fusion protocol was applied to other completed experiments using existing features and checkpoints. This does not regenerate answers and does not call DeepSeek.

General script:

- `scripts/run_qwen2_triviaqa_late_fusion.py`
- Despite the historical filename, the script is now parameterized by model, dataset, feature paths, checkpoint roots, and output paths.

Unified result table:

- `outputs/analysis/paper_tables/late_fusion_results.csv`
- `outputs/analysis/paper_tables/late_fusion_results.json`

Summary:

| Setting | ODD-HEW Lite Top3 | ODD-HEW Probe Top3 | Best fusion | Fusion Top3 | Delta vs Probe | External baseline | Delta vs external baseline | 95% CI |
|---|---:|---:|---|---:|---:|---|---:|---|
| Qwen2-TriviaQA | 0.8311 | 0.8429 | late fusion logistic | 0.8483 | +0.0054 | complete-answer max entropy | +0.0055 | [-0.0053, +0.0160] |
| Qwen2-HaluEval | 0.8072 | 0.8291 | late fusion logistic | 0.8329 | +0.0039 | complete-answer max entropy | +0.0288 | [+0.0193, +0.0381] |
| Llama2-TriviaQA | 0.9160 | 0.9349 | late fusion logistic | 0.9304 | -0.0045 | complete-answer max NLL | -0.0080 | [-0.0174, +0.0004] |
| Llama2-HaluEval | 0.7867 | 0.8577 | late fusion logistic | 0.8565 | -0.0012 | complete-answer max NLL | +0.0116 | [+0.0032, +0.0200] |

Interpretation:

- Fusion is most useful for Qwen2 settings:
  - Qwen2-TriviaQA: improves over Probe by `+0.0054` Top3 AUROC and slightly exceeds the very strong complete-answer entropy baseline, but the CI crosses zero.
  - Qwen2-HaluEval: improves over Probe by `+0.0039` and significantly beats the complete-answer entropy baseline.
- Fusion does not improve the already strong Llama2 Probe:
  - Llama2-TriviaQA: Probe remains better than fusion.
  - Llama2-HaluEval: Probe remains slightly better than fusion, though fusion still significantly beats the complete-answer baseline.
- Paper positioning:
  - Keep ODD-HEW Lite and ODD-HEW Probe as the main method variants.
  - Treat late/gated fusion as an optional enhancement, especially useful in Qwen2 pressure settings where a single Probe is close to strong uncertainty baselines.
  - Do not claim fusion universally improves all settings.

Reproduction examples:

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv

# Qwen2-TriviaQA default
PYTHONPATH=src python scripts/run_qwen2_triviaqa_late_fusion.py

# Qwen2-HaluEval
PYTHONPATH=src python scripts/run_qwen2_triviaqa_late_fusion.py \
  --model-slug qwen2-7b-instruct \
  --dataset-slug halueval_qa_online \
  --feature-root outputs/features/qwen2-7b-instruct/halueval_qa_online \
  --train-features outputs/features/qwen2-7b-instruct/halueval_qa_online/mind_hidden_work/train.npz \
  --dev-features outputs/features/qwen2-7b-instruct/halueval_qa_online/mind_hidden_work/dev.npz \
  --test-features outputs/features/qwen2-7b-instruct/halueval_qa_online/trajectory_v2/test.npz \
  --standard-checkpoint-root outputs/checkpoints/qwen2-7b-instruct/halueval_qa_online_standardized_baselines \
  --hidden-checkpoint-root outputs/checkpoints/qwen2-7b-instruct/halueval_qa_online_mind_hidden_baselines \
  --out-root outputs/results/qwen2-7b-instruct/halueval_qa_online_late_fusion \
  --analysis-root outputs/analysis/qwen2-7b-instruct/halueval_qa_online_late_fusion \
  --full-answer-baselines outputs/analysis/qwen2-7b-instruct/halueval_standardized_baselines/full_answer_uncertainty_baselines.json \
  --full-answer-features outputs/features/qwen2-7b-instruct/halueval_qa_online/trajectory_v2/test.npz
```

## 17. Mistral Strong Baseline Alignment

Purpose: Mistral-7B-Instruct-v0.3 was added as a third model to test whether the ODD-HEW conclusions hold beyond Llama2 and Qwen2. This section records the completed strong-baseline alignment for Mistral: low-confidence trigger baselines, full-answer uncertainty baselines, and MIND-style hidden-summary probe baselines. These runs reuse existing generated answers and DeepSeek labels; they do not regenerate answers and do not call DeepSeek again.

Completed artifacts:

- Standard online baseline matrix:
  - `outputs/results/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/`
  - `outputs/results/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/`
- Low-confidence trigger baselines:
  - `outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/low_confidence_triggers.json`
  - `outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/low_confidence_triggers.json`
- Full-answer uncertainty baselines:
  - `outputs/analysis/mistral-7b-instruct-v0.3/halueval_standardized_baselines/full_answer_uncertainty_baselines.json`
  - `outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json`
- MIND-style hidden-summary probe baselines:
  - `outputs/results/mistral-7b-instruct-v0.3/halueval_qa_online_mind_hidden_baselines/`
  - `outputs/results/mistral-7b-instruct-v0.3/triviaqa_online_mind_hidden_baselines/`
  - `outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_mind_hidden_baselines/`
  - `outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_mind_hidden_baselines/`
- Unified paper tables:
  - `outputs/analysis/paper_tables/mistral_model_generalization_results.csv`
  - `outputs/analysis/paper_tables/mind_style_hidden_baselines.csv`
  - `outputs/analysis/paper_tables/mind_style_hidden_bootstrap_deltas.csv`
  - `outputs/analysis/paper_tables/low_confidence_trigger_bootstrap_deltas.csv`
  - `outputs/analysis/paper_tables/full_answer_uncertainty_bootstrap_deltas.csv`
  - `outputs/analysis/paper_tables/method_decision_matrix.csv`

Main Mistral results:

| Setting | Method | Answer Top3 AUROC | Early 25% Top3 AUROC |
|---|---:|---:|---:|
| Mistral-HaluEval | ODD-HEW Lite, no length/progress | 0.7408 | 0.7242 |
| Mistral-HaluEval | ODD-HEW Lite, with length/progress | 0.7460 | 0.7281 |
| Mistral-HaluEval | Hidden summaries only | 0.7081 | 0.6935 |
| Mistral-HaluEval | Hidden summaries + current decoding state | 0.7679 | 0.7500 |
| Mistral-HaluEval | ODD-HEW Probe: hidden summaries + current decoding state + trajectory dynamics | 0.7786 | 0.7565 |
| Mistral-TriviaQA | ODD-HEW Lite, no length/progress | 0.7811 | 0.7634 |
| Mistral-TriviaQA | ODD-HEW Lite, with length/progress | 0.7909 | 0.7756 |
| Mistral-TriviaQA | Hidden summaries only | 0.7327 | 0.7046 |
| Mistral-TriviaQA | Hidden summaries + current decoding state | 0.7973 | 0.7881 |
| Mistral-TriviaQA | ODD-HEW Probe: hidden summaries + current decoding state + trajectory dynamics | 0.8110 | 0.8000 |

Strong baseline comparisons:

| Setting | Comparison | Delta | 95% CI |
|---|---|---:|---|
| Mistral-HaluEval | Probe vs hidden summaries + current decoding state, answer Top3 AUROC | +0.0107 | [+0.0025, +0.0190] |
| Mistral-TriviaQA | Probe vs hidden summaries + current decoding state, answer Top3 AUROC | +0.0138 | [+0.0053, +0.0220] |
| Mistral-HaluEval | Probe vs strongest low-confidence trigger, early 25% AUROC | +0.0301 | [+0.0168, +0.0439] |
| Mistral-TriviaQA | Probe vs strongest low-confidence trigger, early 25% AUROC | +0.0343 | [+0.0154, +0.0533] |
| Mistral-HaluEval | Probe vs complete-answer max entropy, answer Top3 AUROC | +0.0354 | [+0.0220, +0.0489] |
| Mistral-TriviaQA | Probe vs complete-answer max entropy, answer Top3 AUROC | +0.0251 | [+0.0107, +0.0401] |
| Mistral-HaluEval | Lite vs strongest low-confidence trigger, early 25% AUROC | -0.0023 | [-0.0168, +0.0125] |
| Mistral-TriviaQA | Lite vs strongest low-confidence trigger, early 25% AUROC | -0.0023 | [-0.0202, +0.0150] |
| Mistral-HaluEval | Lite vs complete-answer max entropy, answer Top3 AUROC | -0.0023 | [-0.0209, +0.0150] |
| Mistral-TriviaQA | Lite vs complete-answer max entropy, answer Top3 AUROC | -0.0049 | [-0.0225, +0.0124] |

Interpretation:

- Mistral supports the main two-version method framing.
- ODD-HEW Lite is a lightweight, no-hidden method that is close to strong low-confidence and full-answer uncertainty baselines, but it does not clearly beat them on Mistral.
- ODD-HEW Probe is consistently stronger on Mistral. It significantly improves over hidden summaries plus current decoding state on both HaluEval and TriviaQA, which is the key evidence that trajectory dynamics add value beyond a MIND-style hidden-state probe.
- Probe also significantly beats the strongest A Stitch-style low-confidence trigger in early-warning AUROC and the strongest complete-answer entropy baseline in answer-level Top3 AUROC.
- This strengthens the paper claim: ODD-HEW Lite is the deployable lightweight variant, while ODD-HEW Probe is the performance-oriented variant that combines hidden summaries with online decoding dynamics.

Reproduction:

```bash
cd /root/autodl-tmp/QA_llm
source /root/miniconda3/etc/profile.d/conda.sh
conda activate scanenv

# Full-answer uncertainty baselines.
PYTHONPATH=src bash scripts/run_full_answer_uncertainty_baselines.sh

# Low-confidence trigger baselines.
PYTHONPATH=src bash scripts/run_low_confidence_trigger_baselines.sh

# Hidden-summary probe baselines.
PYTHONPATH=src DEVICE=cuda NUM_BOOTSTRAP=2000 CLEAN_SELECTED_TRAIN_DEV=1 CLEAN_WORK_SPLIT=1 \
  bash scripts/run_mistral_mind_style_hidden_baselines.sh

# Paired bootstrap against low-confidence triggers.
PYTHONPATH=src python scripts/bootstrap_low_confidence_trigger_comparisons.py \
  --models mistral-7b-instruct-v0.3 \
  --datasets halueval triviaqa \
  --device cuda \
  --num-resamples 2000 \
  --force

# Paired bootstrap against complete-answer uncertainty baselines.
PYTHONPATH=src python scripts/bootstrap_full_answer_uncertainty_comparisons.py \
  --models mistral-7b-instruct-v0.3 \
  --datasets halueval triviaqa \
  --device cuda \
  --num-resamples 2000 \
  --force

# Rebuild unified paper tables.
python scripts/build_odd_hew_paper_tables.py
```

## 18. Strict Effective-Time Early-Warning Protocol (v3)

The earlier online experiments used `generated_step / max_new_tokens` as the
prefix fraction. That quantity measures progress through the decoding budget,
not progress through the final visible answer. Some raw feature groups also
contained tokens generated after the first visible answer line used by the API
judge. Consequently, legacy `early 25%/50%/75%` results remain useful as
development evidence but must not be presented as the final causal
early-warning protocol.

The v3 protocol fixes this in four ways:

1. Align every prefix group to the exact `generated_answer` judged by DeepSeek.
2. Remove all feature rows after the earliest exact visible-answer boundary.
3. Build trajectory features using generated token index, with no final-answer
   length in the model input.
4. Train and evaluate at fixed token checkpoints `1/2/4/8/16`. An answer is
   eligible at checkpoint `k` only when its final effective length is greater
   than `k`; already-completed answers are excluded.

The detector is a single anytime scorer shared across all checkpoints. The
checkpoint losses are multi-horizon supervision for that one model, not five
separate classifiers. Alert thresholds are calibrated on dev negatives and
then frozen for test.

Implementations and artifacts:

- Effective alignment and causal trajectory transform:
  `qallmscan online-feature-transforms effective-time/trajectory`.
- Fixed-token training: `qallmscan train-horizon-detector --token-checkpoints`.
- Fixed-token evaluation and actual lead tokens:
  `qallmscan.online_generation_analysis`.
- Main runner: `scripts/run_effective_time_v3_main_experiments.sh`.
- Fixed-token figures: `scripts/plot_fixed_token_early_warning.py`.
- Exact existing-research baseline: `scripts/run_exact_mind_baselines.sh`.

Completed Qwen2 results under the corrected protocol:

| Dataset | Method | Final Top3 AUROC | Token 1 AUROC | Token 2 AUROC | Token 4 AUROC | Token 1 coverage | Token 2 coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| HaluEval | ODD-HEW-Lite, no length/progress | 0.7930 | 0.7396 | 0.7566 | 0.7662 | 0.948 | 0.856 |
| HaluEval | ODD-HEW-Probe, no length/progress | 0.8269 | 0.7778 | 0.8018 | 0.8053 | 0.948 | 0.856 |
| TriviaQA | ODD-HEW-Lite, no length/progress | 0.8318 | 0.7474 | 0.7712 | 0.7520 | 0.903 | 0.729 |
| TriviaQA | ODD-HEW-Probe, no length/progress | 0.8386 | 0.7629 | 0.7850 | 0.7810 | 0.903 | 0.729 |

At dev-calibrated 10% FPR, Qwen2-HaluEval Probe alerts at token 1 with
recall `0.4312`, empirical FPR `0.1130`, and an average of `15.15` effective
tokens remaining. Qwen2-TriviaQA Probe reaches recall `0.4150`, empirical FPR
`0.0978`, and `7.49` tokens remaining. These fixed-token results are the
preferred paper evidence; fraction curves are post-hoc descriptive plots.

The exact MIND comparison is kept separate from the historical
`MIND-style hidden-summary` probe. It pins the official repository commit,
constructs model-specific Wikipedia entity-replacement pseudo pairs, uses the
released MLP architecture, and replays the exact token IDs produced by the QA
model. This is the defensible prior-work baseline for generation-time hidden
state prediction.

### 18.1 Primary metric policy

Variable-length final-answer `top3_mean` is retained only as a diagnostic. A
long answer supplies more opportunities for an extreme risk score than a short
answer, which can create a length-dependent ranking even after length features
are removed from the detector. The strict paper protocol therefore uses:

- fixed-token `top3_mean` at token checkpoints `1/2/4/8/16`, where every
  eligible answer contributes the same number of prefixes;
- final-answer `last` and length-normalized `mean` as the primary completed
  answer metrics;
- final-answer `top3_mean` only in the appendix or as a sensitivity analysis.

The shuffled-label controls make this distinction observable. Under the
correct protocol, train labels and model-selection dev labels are shuffled
independently; the real dev labels are used only to calibrate alert thresholds.
For Mistral-TriviaQA, five shuffle seeds have mean AUROC `0.4024` for `last`,
`0.4500` for `mean`, and `0.5257` at token 1, while variable-length final
`top3_mean` is spuriously higher at `0.6040`. There are no shared final-feature
hashes between train and test, so this is an aggregation confound rather than
question or feature leakage.

### 18.2 Completed strict main results

`ODD-HEW-Lite` uses current decoding uncertainty plus causal trajectory
dynamics and excludes all length/progress variables. `ODD-HEW-Probe` adds
per-layer hidden-state summaries. `Hidden + trajectory` removes the static
current-token uncertainty variables as an additional confound control.

| Model and dataset | Method | Final last AUROC | Final mean AUROC | Token 1 AUROC | Token 2 AUROC | Token 4 AUROC |
|---|---|---:|---:|---:|---:|---:|
| Qwen2-HaluEval | Lite | 0.7888 | 0.7790 | 0.7396 | 0.7566 | 0.7662 |
| Qwen2-HaluEval | Probe | 0.8031 | 0.8134 | 0.7778 | 0.8018 | 0.8053 |
| Qwen2-HaluEval | Hidden + trajectory | 0.8003 | 0.8137 | 0.7783 | 0.7950 | 0.7988 |
| Qwen2-TriviaQA | Lite | 0.8249 | 0.8187 | 0.7474 | 0.7712 | 0.7520 |
| Qwen2-TriviaQA | Probe | 0.8218 | 0.8303 | 0.7629 | 0.7850 | 0.7810 |
| Qwen2-TriviaQA | Hidden + trajectory | 0.8196 | 0.8334 | 0.7649 | 0.7821 | 0.7686 |
| Mistral-HaluEval | Lite | 0.6901 | 0.7218 | 0.6768 | 0.7071 | 0.6986 |
| Mistral-HaluEval | Probe | 0.7433 | 0.7602 | 0.7039 | 0.7311 | 0.7333 |
| Mistral-HaluEval | Hidden + trajectory | 0.7611 | 0.7660 | 0.7067 | 0.7234 | 0.7260 |
| Mistral-TriviaQA | Lite | 0.7667 | 0.7868 | 0.6975 | 0.7341 | 0.7151 |
| Mistral-TriviaQA | Probe | 0.7932 | 0.8022 | 0.7415 | 0.7622 | 0.7524 |
| Mistral-TriviaQA | Hidden + trajectory | 0.7888 | 0.8042 | 0.7360 | 0.7578 | 0.7445 |

The hidden-plus-trajectory control is statistically equivalent to Probe on
three settings and improves final Top3 AUROC on Mistral-HaluEval by `+0.0076`
with 95% CI `[+0.0010,+0.0141]`. It also significantly exceeds trajectory-only
on Qwen2-HaluEval, Mistral-HaluEval, and Mistral-TriviaQA. This supports the
claim that hidden summaries and trajectory dynamics are complementary without
requiring the detector to reuse static token uncertainty.

### 18.3 Exact prior-work baseline

The exact MIND adaptation uses the official repository at commit
`3573342d20db0feb6658a26347337ea8a4217526`, its entity-replacement pseudo-data
construction, and its released `256/128/64/2` MLP architecture. Five probe
seeds are averaged. The only adaptation is to score the same fixed-token QA
prefixes as ODD-HEW. See [MIND, Findings of ACL
2024](https://aclanthology.org/2024.findings-acl.854/).

| Model and dataset | Exact MIND token 1 | Probe token 1 | Delta, 95% CI | Exact MIND final mean | Probe final mean |
|---|---:|---:|---|---:|---:|
| Qwen2-HaluEval | 0.6691 | 0.7778 | +0.1087 `[+0.0808,+0.1393]` | 0.7094 | 0.8134 |
| Qwen2-TriviaQA | 0.5733 | 0.7629 | +0.1896 `[+0.1446,+0.2359]` | 0.6593 | 0.8303 |
| Mistral-HaluEval | 0.5442 | 0.7039 | +0.1597 `[+0.1280,+0.1921]` | 0.5020 | 0.7602 |
| Mistral-TriviaQA | 0.5001 | 0.7415 | +0.2414 `[+0.1914,+0.2946]` | 0.5361 | 0.8022 |

All intervals use 2000 paired bootstrap resamples grouped by source question.
The historical max-entropy/max-NLL trigger remains an A-Stitch-style conceptual
baseline rather than an exact reproduction; the exact MIND adaptation is the
primary executable prior-work baseline.

### 18.4 Cross-model boundary

The Lite detector was transferred without retraining between Qwen2 and
Mistral. Ranking partially transfers: Mistral-to-Qwen2 token-1 AUROC is `0.7517`
on HaluEval and `0.7590` on TriviaQA; Qwen2-to-Mistral is weaker at `0.6564`
and `0.6681`. Source-model alert thresholds do not transfer reliably. Using a
small target-model dev set restores empirical FPR to approximately 10%.
Consequently, the defensible claim is partial ranking transfer with required
target-model calibration, not calibration-free universal transfer.

### 18.5 Reproducible evidence artifacts

- Strict tables: `outputs/analysis/paper_tables/effective_v3/`.
- Fixed-token curves and figures:
  `outputs/analysis/fixed_token_early_warning_v3/`.
- Exact MIND scores/results: `outputs/baselines/exact_mind/`.
- Paired exact-MIND comparisons:
  `outputs/analysis/<model>/<dataset>_effective_v3/bootstrap_probe_vs_exact_mind_fixed_token.json`.
- Risk curves, case studies, and feature importance:
  `outputs/analysis/<model>/<dataset>_effective_v3/interpretability/` and
  `feature_importance/`.

The standardized logistic coefficient analysis now labels `online.hidden_*`
explicitly as `hidden_state_summary`. Across the four strict settings, hidden
summaries account for approximately `70.8%-72.5%` of total absolute
coefficient mass because there are 140 Qwen2 or 160 Mistral hidden features.
Per feature, entropy trajectory coefficients are typically larger than hidden
summary coefficients. NLL and margin/confidence trajectories provide further
non-zero mass. This should be reported together with feature counts and mean
absolute coefficients, rather than using coefficient mass alone as a causal
importance claim.

Each method/setting exports stratified cases for successful token-2 alerts,
false alarms, missed errors, and low-risk correct answers. The Probe reports
27-30 successful early-warning examples per setting under the fixed export cap,
plus 30 missed-error cases, making both the success mechanism and failure
boundary directly auditable.
