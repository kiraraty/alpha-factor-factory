# Alpha Factor Factory

一个把因子挖掘、策略生成、回测验证、事件信号接入和 LLM/DSL 搜索串成闭环的 AI 量化研究工厂。

这个项目最核心的价值，不是“算几个技术指标”，而是把原本分散的人肉研究流程做成了一条自动化流水线：

```text
OHLCV / 外部事件
  -> 自动构造基础因子
  -> 单因子评估与去弱留强
  -> 组合/DSL 提案
  -> 策略变异生成
  -> 回测 + 风控闸门
  -> 保留通过策略
  -> 记录历史结果与反馈
  -> 下一轮继续搜索
```

## 这个项目到底在干什么

如果用一句话概括，它做的是：

**把“想因子 -> 测因子 -> 试参数 -> 做回测 -> 复盘再迭代”这套量化研究流程，做成自动循环的搜索系统。**

它解决的不是单次回测问题，而是以下几个更难的事情：

- 怎么批量生成候选因子
- 怎么快速筛掉弱因子和过拟合因子
- 怎么把因子变成可交易策略规格
- 怎么引入 LLM 做搜索而不是只写总结
- 怎么把外部事件变成可回测的结构化信号
- 怎么让每一轮搜索结果沉淀下来，影响下一轮提案

## 为什么这个项目看起来会很强

### 1. 它不是“单个因子脚本”，而是研究工厂

很多量化项目只做到某一层：

- 要么停在特征工程
- 要么停在 IC 评估
- 要么停在单轮回测
- 要么停在让 LLM 随机提点想法

这个项目更完整，它把整个研究流程拆成了多个独立模块，并且可以自动循环。

### 2. 它把 LLM 放在“搜索器”位置，而不是“解释器”位置

这里的大模型不是用来生成日报，而是用来：

- 提组合因子
- 提 DSL 表达式
- 根据上一轮失败原因调整下一轮搜索方向
- 与规则筛选、参数搜索、walk-forward 结果一起构成闭环

这点很关键，因为它让 AI 真正参与了 alpha search，而不是只做外围包装。

### 3. 它把外部事件接进了量化流水线

项目不只吃 OHLCV，还能吃：

- 资金费率
- OI 变化
- 情绪信号
- 宏观/政策/监管事件
- 新闻与官方公告归一化后的事件表

这些外部信号会被对齐到 K 线，然后和价格因子一起进入评估与回测。

### 4. 它有历史记忆和反馈，不是一次性实验

自动运行模式会持续沉淀：

- 每轮因子榜
- 候选策略
- 通过/失败原因
- manifest
- sqlite 状态库
- 长期策略记忆与向量记忆

这让它更像一个“研究搜索系统”，而不是一批散落的回测脚本。

## 核心能力

### 1. 自动因子构建

给定 OHLCV 后，系统会自动生成一批基础特征和目标列，包括：

- `ret_*`
- `ema_*`
- `ema_spread`
- `rsi_*`
- `atr_*`
- 以及其他价格/波动/斜率类信号

然后自动构造前瞻目标收益 `forward_return_h`。

### 2. 单因子评估与初筛

系统会对每个因子打分，核心指标包括：

- `rank_ic`
- `ic_stability`
- `strategy_sharpe`
- `net_return`
- `max_drawdown`
- `total_score`

这一步的目的是快速筛掉：

- 没有预测力的因子
- 样本太少的因子
- 稳定性太差的因子
- 扣掉成本后无效的因子

### 3. 策略工厂

候选因子不会直接结束，而是继续被转成策略规格：

- `style`
- `entry_z`
- `exit_z`
- `hold_bars`
- `allow_short`

然后批量进入回测验证。

这一步的价值是把“因子效果”推到“可交易策略效果”。

### 4. LLM 组合提案

项目支持用兼容 OpenAI 协议的模型，根据当前表现最好的因子自动提出组合：

- 因子组合腿
- 权重
- 风格
- 入场/出场阈值
- 持有周期

提案会自动被落地为新的组合因子列，再进入回测。

### 5. DSL 表达式挖掘

除了直接提组合，项目还支持表达式级别的搜索：

- 规范化表达式
- canonical 去重
- 单表达式评估
- reward 排序
- 低相关贪心筛选

这部分让项目更接近真正的 alpha mining system。

### 6. ReAct 式反馈循环

项目里最有意思的一部分，是它并不是每一轮都“从零乱搜”，而是会基于前一轮反馈继续改：

- 哪类风格更容易过关
- 哪类失败原因最常出现
- 哪些历史搜索在当前市场环境下最相似
- 哪些参数组合更值得继续放大搜索

也就是说，它在做的不只是 brute force，而是带记忆的搜索。

### 7. 外部事件信号注册与抓取

项目还带了通用事件采集器，能把不同来源的事件统一成结构化表：

- CSV
- JSON
- RSS / Atom
- HTML / paginated HTML

然后进一步生成可回测的事件信号表，接入主工厂流程。

## 系统流程

### 主流程

```text
OHLCV + External Signals
  -> Align Features
  -> Add Base Factors
  -> Add Forward Return Target
  -> Evaluate All Factors
  -> Select Candidates
  -> Generate Strategy Specs
  -> Backtest Many
  -> Apply Validation Gates
  -> Save Snapshots / Pool / Manifest / DB
```

### 自动研究循环

```text
Run 1
  -> 生成候选
  -> 回测
  -> 记录失败原因 / 通过风格
Run 2
  -> 读取记忆
  -> 调整搜索空间
  -> 再提案
  -> 再验证
```

## 这个项目最适合展示给别人看的点

- 它不只是“算因子”，而是在做自动化 alpha search
- 它把 LLM 真正放进了搜索闭环
- 它能把事件信号、价格因子和策略验证串成一套系统
- 它有运行状态、历史快照、策略池和记忆层
- 它是“工厂”，不是“脚本”

## 项目结构

```text
alpha-factor-factory/
├── configs/                     # 工厂配置、事件源配置、DSL 种子
├── data/raw/                    # 仓库自带小样例数据
├── docs/                        # 工厂流程、DSL 规范、事件注册说明
├── scripts/                     # 运行入口与自动化脚本
├── src/alpha_factory/
│   ├── io.py
│   ├── features.py
│   ├── evaluator.py
│   ├── backtest.py
│   ├── walk_forward.py
│   ├── strategy_generator.py
│   ├── orchestrator.py
│   ├── llm_combo.py
│   ├── vector_memory.py
│   ├── event_crawler.py
│   └── dsl/
├── requirements.txt
└── README.md
```

## 技术栈

- Python
- pandas / numpy
- YAML 配置
- SQLite
- APScheduler
- OpenAI-compatible LLM API

## 快速开始

### 1. 创建环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 运行最小样例

仓库里自带了一份小样例数据：

- `data/raw/ohlcv_test.csv`
- `data/raw/external_signals.csv`

直接运行：

```bash
python scripts/run_factory.py --config configs/factory.yaml
```

输出会写到：

- `outputs/factor_leaderboard.csv`
- `outputs/final_candidates.csv`

### 3. 运行自动循环

```bash
python scripts/run_auto_factory.py --config configs/factory.yaml --run-once
```

如果你想长期运行：

```bash
python scripts/run_auto_factory.py --config configs/factory.yaml
```

## 样例数据说明

公开版默认保留的是小样例数据，目的是让别人 clone 后能直接理解流程。

- `ohlcv_test.csv`：小规模 OHLCV 样例
- `external_signals.csv`：外部数值信号样例
- `sample_policy_events.csv`：事件注册表示例

大体量历史实验输出、长时间运行产物和本机回测结果已经从公开版移除。

## LLM 与高级模式

项目支持两类高级搜索模式：

### 1. LLM Combo 模式

让模型从高分因子中自动提出组合建议，再回测验证。

相关入口：

- `src/alpha_factory/llm_combo.py`
- `src/alpha_factory/combo_features.py`

### 2. DSL Mining / ReAct 模式

让系统基于表达式、历史记忆和失败反馈继续迭代搜索。

相关入口：

- `scripts/run_dsl_mining.py`
- `scripts/run_react_autopilot.py`
- `src/alpha_factory/dsl/`
- `src/alpha_factory/vector_memory.py`

这部分需要你自己准备真实市场数据和 LLM key。

## 配置方式

默认主配置在 `configs/factory.yaml`。

公开版默认值偏向“先能理解流程”：

- 样例数据直接可跑
- 默认不依赖私有端点
- LLM 组合搜索默认关闭，需要时手动开启

如果你要接真实模型，可以在环境变量里配置：

- `OPENAI_API_KEY`
- `FIRECRAWL_API_KEY`

## 当前边界

这个项目已经很适合展示系统设计和研究自动化能力，但也要诚实说明：

- 公开版默认数据是小样例，不代表真实 alpha 效果
- 默认主流程仍以单标的/样例模式演示为主
- 高频/多市场/大规模生产化还需要更多数据工程和计算资源
- 这不是自动实盘系统，执行层需要单独风控

## 为什么它值得作为开源展示项目

- 方向足够硬核：AI + 量化 + 自动化研究
- 架构完整：数据、特征、评估、回测、搜索、记忆、事件
- 工程感强：配置化、状态持久化、自动循环、结果快照
- 展示差异化很明显：不是普通指标脚本，也不是单纯 LLM 套壳

## 公开版清理说明

这个公开版已经去掉了：

- 本地 `.venv`
- 历史 `outputs/`
- 参考仓 `references/AlphaGPT` 中的敏感内容
- 本机绝对路径
- 带真实 key 的本地环境脚本

## License

MIT
