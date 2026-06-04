# AGENTS

## 项目目标

本项目用于实现 QA-LLMScan：面向非诱导问答幻觉检测的研究实验框架。当前阶段优先保证结构清晰、接口稳定、可测试、可渐进扩展。

## 编码规范

- Python 版本：`>=3.10`
- 所有新模块必须包含类型注解
- 所有公开函数、类、模块必须包含 docstring
- 复杂逻辑优先拆分为小函数
- 实验代码也应保持可读性，避免一次性脚本风格
- 默认使用标准库；新增依赖必须说明必要性
- 不允许用“伪实现”冒充真实逻辑，未实现处使用 `NotImplementedError` 或明确 `TODO`

## 目录约定

- 源码放在 `src/qallmscan/`
- 测试放在 `tests/`
- 研究规格放在 `PROJECT_SPEC.md`
- 面向使用者的说明放在 `README.md`

## 运行命令

```powershell
python -m pip install -e . --no-build-isolation
python -m qallmscan --help
python -m qallmscan spec
python -m pytest
```

## 测试命令

```powershell
python -m pytest
python -m pytest tests/test_cli.py
```

## 禁止事项

- 不要在未说明的情况下引入重量级训练框架依赖
- 不要把未验证的研究假设直接硬编码成默认事实
- 不要写“看起来能跑”的假算法占位实现
- 不要把数据路径、模型路径写死到个人机器环境
- 不要绕过类型注解和 docstring 要求
- 不要在测试中依赖外网或私有资源

## 实现优先级

### 第一优先级

- 定义稳定的数据结构
- 提供 CLI 和 pipeline 入口
- 保证测试通过

### 第二优先级

- 接入数据加载
- 增加基础评估指标
- 完善中间结果对象

### 第三优先级

- 接入真实模型
- 实现 causal scan
- 增加训练与消融实验脚本

## 协作约定

- 修改接口时同步更新 `README.md` 与 `PROJECT_SPEC.md`
- 新增模块时同步新增最小测试
- 如发现范围膨胀，优先回到“先保证骨架正确，再补算法”原则
