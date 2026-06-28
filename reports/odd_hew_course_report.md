# ODD-HEW：基于在线解码动态的大语言模型问答幻觉早期预警

## 一、研究背景：需要解决的问题

大语言模型在开放域问答、教育辅助和知识检索等任务中已经表现出较强的生成能力，但仍然容易产生“幻觉”：答案表面流畅、语气自信，却与事实或参考答案不一致。在问答场景中，这类错误尤其值得关注，因为用户通常期待模型直接给出可用结论。如果模型在医学、法律、金融或科学知识问题上生成错误回答，即使语言形式可信，也可能误导用户判断。

现有幻觉检测方法大多属于事后检测：模型先生成完整答案，然后系统再用检索文档、参考答案、多次采样一致性或模型内部表示判断该答案是否可靠。这类方法有价值，但存在两个不足。第一，检测发生在答案完成后，错误内容可能已经暴露给用户；第二，多次采样或外部验证通常会增加推理成本，不适合所有实时交互场景。因此，本实验关注一个更早的问题：**模型在生成答案的过程中，其 prefix-level 解码动态是否已经暴露最终答案的错误风险？**

本项目将该问题形式化为在线早期预警任务。给定问题 \(q\)，语言模型自回归生成答案 \(y_1,\ldots,y_T\)。在任意生成步 \(t\)，检测器只能观察当前前缀 \(y_{\leq t}\) 及其解码特征，并输出风险分数 \(s_t\)，用于预测最终答案是否错误。实验中 `label=1` 表示最终答案错误或存在幻觉风险，`label=0` 表示最终答案正确。当前标签主要来自 DeepSeek/API judge，因此本文将结果视为基于自动标注的风险检测实验，后续仍需要人工抽样审计。

围绕该任务，项目提出 ODD-HEW（Online Decoding Dynamics for Hallucination Early Warning）。核心思想是：幻觉风险不一定只体现在完整答案中，也可能体现在生成过程中 NLL、entropy、top1 置信度和 margin 的变化轨迹中。如果这些动态信号足够稳定，系统就可以在答案生成早期触发检索、拒答、二次验证或提醒用户谨慎。

## 二、方法：算法与模型设计

ODD-HEW 的流程如下：

```text
question -> autoregressive prefixes -> online features
         -> horizon-aware detector -> answer risk / early alert
```

首先，使用 Llama-2-7B 对问题进行自然生成，并在生成过程中保存若干 prefix。其次，为每个 prefix 构造在线解码特征。最后，训练轻量 detector 对 prefix 风险打分，并在 answer-level 聚合后评价最终检测效果。整个方法不微调大模型，只训练 logistic regression 或 MLP 等轻量分类器。

### 2.1 Online scalar uncertainty

第一类特征是当前 prefix 的即时状态，称为 scalar uncertainty，主要包括：

- 长度与位置：`step_index`、`generated_token_count`、`prefix_fraction`、`generated_eos`；
- token 置信度：`last_token_logprob`、`last_token_nll`、`last_token_prob`；
- 分布不确定性：`last_token_entropy`、`mean_token_entropy`、`max_token_entropy`；
- top1 置信与 margin：`last_top1_prob`、`last_top1_top2_margin`、`mean_top1_top2_margin`、`min_top1_top2_margin`；
- 累计难度：`mean_token_nll`、`max_token_nll`、`min_token_prob`。

这些特征反映模型当前是否低置信、高熵或难以继续生成。但单个 token 的概率可能受局部词汇影响，因此仅使用 scalar 特征并不充分。

### 2.2 Trajectory dynamics

第二类特征是动态轨迹，也是 ODD-HEW 的核心。它不只看当前一步，而是看到当前 prefix 为止，NLL、entropy 和 margin 如何变化。具体包括：

- NLL、entropy、margin 随生成进度的 slope；
- 最近窗口内 mean、max、std；
- NLL/entropy spike count；
- top1 probability drop 与 margin collapse；
- cumulative mean NLL；
- early 25%、50%、75% 阶段的聚合统计。

这一设计的假设是：错误答案往往不是在某一个 token 上突然变错，而是在生成过程中逐步积累不确定性。例如，模型可能开头很流畅，但后续 token 分布越来越分散，top1 与 top2 的差距缩小，NLL 或 entropy 持续上升。trajectory features 用于捕捉这种“走向不可靠”的过程。

### 2.3 Horizon-aware detector 与固定 FPR 报警

训练时，每个最终答案会产生多个 prefix-level 样本，这些样本共享同一个最终正确/错误标签。评估时，按 answer group 聚合多个 prefix 分数。实验设置 25%、50%、75%、100% 等 horizon，并使用 last、mean、max、top-k mean 等聚合方式。本报告重点使用 answer top3 AUROC 和 early25 top3 AUROC，分别衡量完整答案范围和早期 25% 阶段的风险排序能力。

实际报警还需要阈值。实验报告固定 FPR 下的 recall、precision 和 empirical FPR，其中重点关注 10% FPR 下的 early recall，即系统在误报率约束下能提前召回多少错误答案。

方法命名中，`online_scalar_trajectory_v2` 表示“当前 scalar 特征 + 第二版 trajectory 特征”，是主方法；`online_length_only`、`online_uncertainty_only`、`online_scalar_only`、`online_trajectory_v2_only`、`online_scalar_no_length` 和 `online_scalar_trajectory_v2_shuffled_label` 是主要基准与消融。

## 三、实验：数据集、基准与消融

### 3.1 数据集与设置

实验使用 HaluEval QA、SciQ 和 TriviaQA 三个问答数据集构造 online hallucination detection 任务。具体流程是：将问题输入 Llama-2-7B 生成自然答案；在生成过程中保存 prefix-level 特征；再由 DeepSeek/API judge 根据问题、参考答案和生成答案判断最终答案是否正确。

表 1 给出主实验统计。`num_answers` 表示 answer-level 评估样本数，positive rate 表示错误/幻觉风险样本比例。

| 数据集 | 评估答案数 | 正例率 | 生成模型 | 标签来源 |
|---|---:|---:|---|---|
| SciQ | 1000 | 0.5240 | Llama-2-7B | DeepSeek/API judge |
| HaluEval QA | 2000 | 0.7425 | Llama-2-7B | DeepSeek/API judge |
| TriviaQA | 1000 | 0.4670 | Llama-2-7B | DeepSeek/API judge |

### 3.2 主结果

表 2 展示 `online_scalar_trajectory_v2` 的核心结果。可以看到，主方法在三个数据集上都明显高于随机水平，并且 early25 AUROC 与完整答案指标接近，说明最终错误风险在生成早期已经有可检测信号。

| 数据集 | Answer Top3 AUROC | Early25 AUROC | 10% FPR Early Recall |
|---|---:|---:|---:|
| SciQ | 0.8283 | 0.8357 | 0.6260 |
| HaluEval QA | 0.7851 | 0.7963 | 0.4963 |
| TriviaQA | 0.9080 | 0.9111 | 0.7709 |

其中 TriviaQA 效果最强，answer top3 AUROC 达到 0.9080，early25 AUROC 达到 0.9111，在 10% FPR 下能提前召回 77.09% 的错误答案。HaluEval 上 answer top3 AUROC 为 0.7851，early25 AUROC 为 0.7963，10% FPR early recall 为 49.63%。SciQ 上 answer top3 AUROC 为 0.8283，early recall 为 62.60%。这说明 ODD-HEW 不只是事后判断答案，而具有较强的早期预警能力。

### 3.3 对比基准与消融实验

表 3 比较了主方法和主要消融方法的 answer top3 AUROC。

| 方法 | SciQ | HaluEval QA | TriviaQA | 特征含义 |
|---|---:|---:|---:|---|
| `online_length_only` | 0.5006 | 0.5088 | 0.5063 | 只看长度和位置 |
| `online_uncertainty_only` | 0.3469 | 0.3159 | 0.3324 | 只看当前不确定性，不含长度 |
| `online_scalar_only` | 0.7293 | 0.6195 | 0.7957 | 当前不确定性 + 长度位置 |
| `online_trajectory_v2_only` | 0.7534 | 0.7124 | 0.8125 | 只看动态轨迹 |
| `online_scalar_trajectory_v2` | 0.8283 | 0.7851 | 0.9080 | 当前 scalar + trajectory |
| `shuffled_label` | 0.2723 | 0.3408 | 0.2458 | 打乱训练标签 |

消融结果说明三点。第一，`online_length_only` 在三个数据集上都接近 0.5，说明模型不是简单利用答案长度或生成进度进行预测。第二，`online_scalar_only` 有一定效果，但明显弱于主方法。例如 HaluEval 上 scalar-only 为 0.6195，而主方法为 0.7851；TriviaQA 上 scalar-only 为 0.7957，主方法为 0.9080。第三，`online_trajectory_v2_only` 已经较强，说明轨迹动态本身是关键风险信号；但它仍低于主方法，说明当前状态和历史轨迹具有互补性。

bootstrap 对比也支持这一结论。主方法相对 scalar-only 的 answer top3 AUROC 提升为 SciQ +0.0990、HaluEval +0.1656、TriviaQA +0.1122；相对 trajectory-only 的提升为 SciQ +0.0749、HaluEval +0.0728、TriviaQA +0.0955。另一方面，shuffled-label 明显下降，说明结果不是标签随机性或数据结构泄漏造成的。

### 3.4 可解释性观察

系数组分析显示，early aggregates 与 current uncertainty 是贡献最高的两类特征。例如 HaluEval 中 early aggregates 的绝对系数占比约 0.3983，current uncertainty 约 0.2544，NLL、entropy、margin/confidence trajectory 也都有贡献。这说明检测器不是依赖单一变量，而是综合利用早期阶段统计、当前 token 不确定性和动态变化判断风险。

## 四、结论与展望

本文围绕问答场景中的大语言模型幻觉检测问题，提出并评估了 ODD-HEW 在线解码动态早期预警框架。实验结果表明，模型生成过程中的 prefix-level 解码动态确实包含最终答案是否错误的信号。`online_scalar_trajectory_v2` 在 HaluEval QA、SciQ 和 TriviaQA 上均显著优于长度基准、单点不确定性基准和 shuffled-label sanity check，说明 trajectory dynamics 是有效且必要的风险特征。

本实验的主要贡献有三点。第一，任务设置从“完整答案后的离线检测”推进到“生成过程中的早期预警”，更符合真实交互系统需求。第二，方法上提出 scalar uncertainty 与 trajectory dynamics 结合的轻量检测框架，不需要微调大模型。第三，实验上通过 length-only、uncertainty-only、scalar-only、trajectory-only、no-length 和 shuffled-label 等消融，较系统地验证了信号来源。

当前工作也存在局限。首先，标签主要依赖 DeepSeek/API judge，可能存在自动评估偏差，后续需要人工抽样审计并报告 human-judge agreement。其次，主实验使用 Llama-2-7B，尚需在更多模型上验证跨模型稳定性。第三，fixed-FPR 阈值在跨数据集时可能发生校准偏移，需要进一步研究 source-dev calibration、target-dev calibration、Platt scaling 或 isotonic calibration。最后，ODD-HEW 当前只负责检测风险，未来可以接入检索增强、拒答、二次验证或重新采样，从“预警”进一步走向“缓解幻觉”。

总体来看，ODD-HEW 证明了一个重要现象：幻觉风险并不一定要等完整答案生成后才能被识别，生成早期的解码动态已经提供了可用信号。这为低成本、在线化、可校准的问答可靠性监测提供了一个有价值的研究方向。

## 五、参考文献

[1] Stephanie Lin, Jacob Hilton, Owain Evans. TruthfulQA: Measuring How Models Mimic Human Falsehoods. arXiv:2109.07958, 2021. https://arxiv.org/abs/2109.07958

[2] Junyi Li, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, Ji-Rong Wen. HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models. arXiv:2305.11747, 2023. https://arxiv.org/abs/2305.11747

[3] Johannes Welbl, Nelson F. Liu, Matt Gardner. Crowdsourcing Multiple Choice Science Questions. arXiv:1707.06209, 2017. https://arxiv.org/abs/1707.06209

[4] Mandar Joshi, Eunsol Choi, Daniel S. Weld, Luke Zettlemoyer. TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension. arXiv:1705.03551, 2017. https://arxiv.org/abs/1705.03551

[5] Potsawee Manakul, Adian Liusie, Mark J. F. Gales. SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models. arXiv:2303.08896, 2023. https://arxiv.org/abs/2303.08896

[6] Lorenz Kuhn, Yarin Gal, Sebastian Farquhar. Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation. arXiv:2302.09664, 2023. https://arxiv.org/abs/2302.09664

[7] Amos Azaria, Tom Mitchell. The Internal State of an LLM Knows When It's Lying. arXiv:2304.13734, 2023. https://arxiv.org/abs/2304.13734

[8] Chao Chen, Kai Liu, Ze Chen, Yi Gu, Yue Wu, Mingyuan Tao, Zhihang Fu, Jieping Ye. INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection. arXiv:2402.03744, 2024. https://arxiv.org/abs/2402.03744

[9] Neeraj Varshney, Wenlin Yao, Hongming Zhang, Jianshu Chen, Dong Yu. A Stitch in Time Saves Nine: Detecting and Mitigating Hallucinations of LLMs by Validating Low-Confidence Generation. arXiv:2307.03987, 2023. https://arxiv.org/abs/2307.03987

[10] Hugo Touvron et al. Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv:2307.09288, 2023. https://arxiv.org/abs/2307.09288
