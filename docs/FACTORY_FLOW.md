# AI Factor Factory 整体流程说明

本文档记录当前项目从“数据输入”到“自动循环挖掘”的完整流程，作为日常运行与后续扩展的统一参考。

## 1. 目标与边界

本项目当前定位是：

- 挖掘因子（先单因子）
- 自动生成策略参数变体
- 自动回测和风控筛选
- 定时循环并沉淀状态/结果

当前不是“全自动实盘系统”，实盘前仍建议：

- `paper trading`
- 小资金灰度
- 人工审批上线

## 2. 高层架构

```text
数据层 -> 特征/因子层 -> 因子评估层 -> 策略生成层 -> 策略回测验证层 -> 策略池
   |             |                |                 |                  |             |
   +-------------+----------------+-----------------+------------------+-------------+
                                     编排与调度（orchestrator + scheduler）
                                     状态存储（sqlite + manifest + run快照）
```

## 3. 流程分层

### 3.1 数据输入与对齐

代码入口：

- `/src/alpha_factory/io.py`

核心逻辑：

- 读取 OHLCV（必需列：`timestamp/open/high/low/close/volume`）
- 可选读取外部信号（如 `funding_rate`、`oi_change`、情绪分）
- 政策事件信号可直接接入 `policy_shock_signals_5m.csv`，例如特朗普关税、制裁和相关表态
- 用 `merge_asof(..., direction="backward")` 按时间回看对齐，避免未来函数泄漏

输出：

- 对齐后的统一特征数据帧

### 3.2 因子构建与目标定义

代码入口：

- `/src/alpha_factory/features.py`

核心逻辑：

- 自动构建基础因子：`ret_1/3/12`、`ema_12/26`、`ema_spread`、`rsi_14`、`atr_14` 等
- 构造前瞻目标：`forward_return_h`（默认 `h=3`，可配置）

输出：

- 含因子列 + 目标列的数据帧

### 3.3 单因子评估与初筛

代码入口：

- `/src/alpha_factory/evaluator.py`
- `/src/alpha_factory/pipeline.py`

核心指标：

- `rank_ic`
- `ic_stability`（滚动 IC 均值/标准差）
- `strategy_sharpe`
- `net_return`（含手续费与滑点）
- `max_drawdown`
- `total_score`

质量闸门（配置在 `configs/factory.yaml`）：

- `min_samples`
- `min_abs_rank_ic`
- `min_ic_stability`
- `min_net_return`

输出：

- `outputs/factor_leaderboard.csv`
- `outputs/final_candidates.csv`

### 3.4 策略生成（变异工厂）

代码入口：

- `/src/alpha_factory/strategy_generator.py`
- `/src/alpha_factory/models.py`

核心逻辑：

- 从候选因子（或 leaderboard fallback）生成策略规格 `StrategySpec`
- 变异维度：`style`、`entry_z`、`exit_z`、`hold_bars`、`allow_short`
- 支持外部 LLM 补丁文件：`llm_override_path`（JSON list）
- 支持在线 LLM 组合提案（`llm_combo.*`），生成 `llm_combo_*` 因子并优先进入策略回测

输出：

- 策略规格列表（用于后续批量回测）

### 3.5 策略回测与风控闸门

代码入口：

- `/src/alpha_factory/backtest.py`

核心逻辑：

- 将因子转为 zscore 信号
- 根据策略规格生成持仓路径
- 扣交易成本后评估策略指标
- 依据验证门槛自动判定 `pass_gate`

验证门槛（`strategy_validation`）：

- `min_total_return`
- `min_sharpe`
- `max_drawdown`
- `min_trades`
- `max_turnover`

输出：

- 单轮策略回测结果表（通过/失败 + 原因）

### 3.6 自动编排与状态沉淀

代码入口：

- `/src/alpha_factory/orchestrator.py`
- `/src/alpha_factory/state_store.py`
- `/src/alpha_factory/lock.py`
- `/scripts/run_auto_factory.py`

单轮编排动作：

1. 获取文件锁（避免任务重叠）
2. 记录 `runs` 表为 `running`
3. 执行因子流水线 + 策略生成 + 回测验证
4. 落库 `strategy_results`
5. 更新 `strategy_pool.csv`
6. 写每轮快照和 `last_run_manifest.json`
7. 将 `runs` 置为 `success` 或 `failed`

状态文件：

- `outputs/factory_runs.sqlite3`
- `outputs/last_run_manifest.json`
- `outputs/runs/run_*_*.csv`
- `outputs/strategy_pool.csv`

### 3.7 DSL 表达式挖掘与低相关池

代码入口：

- `scripts/run_dsl_mining.py`
- `scripts/run_react_autopilot.py`（`--proposal-mode dsl`）

核心逻辑：

- 对 LLM / 模板 / 种子表达式做 canonical 规范化
- 规范化后按 hash 去重，避免同义表达式重复回测
- 先做单因子/单表达式回测，再按 reward 与通过率排序
- 对高分表达式做低相关贪心筛选，形成策略池

输出：

- `outputs/dsl_mining_*/strategy_pool.csv`
- `outputs/react_autopilot_*/round_*_dsl_proposals.csv`
- `outputs/react_autopilot_*/round_*_dsl_eval.csv`
- `outputs/react_strategy_memory.csv`：跨轮复用的长期表达式记忆
- `outputs/react_search_policy.json`：跨轮复用的自动调参策略
- `data/raw/external_signals_policy.csv`：政策冲击外部信号表（由 `btcalt` 镜像生成）

### 3.8 外部事件注册表

代码与文档入口：

- `docs/EVENT_REGISTRY.md`

核心逻辑：

- 将宏观、政策、监管、加密原生事件统一成标准事件表
- 通过 adapter 适配不同源的 API / RSS / 页面抓取
- 统一转成可回测的数值信号，再喂给 `align_features()`
- 优先保证官方源，聚合源只做补充和兜底

输出：

- `data/raw/external_events_*.csv`
- `outputs/external_event_registry.csv`

### 3.9 通用外部事件采集器

代码入口：

- `src/alpha_factory/event_crawler.py`
- `scripts/run_event_crawl.py`

配置入口：

- `configs/event_sources.yaml`

核心逻辑：

- 从 CSV / JSON / RSS / Atom / HTML / paginated_html 统一抓取外部事件
- 规范化成统一事件表
- 可选生成对齐到 K 线的事件信号表
- 适合直接接入回测和后续 LLM 研究循环

输出：

- `outputs/external_events_normalized.csv`
- `outputs/external_event_signals.csv`
- `outputs/external_events_normalized.manifest.json`

历史档案模板：

- `configs/event_sources_history.yaml`
- `configs/event_sources_gdelt_local.yaml`

适用场景：

- GDELT 历史事件档案
- SEC 官方公告档案
- White House 历史政策档案
- USTR 贸易政策档案
- Treasury 财政与制裁档案
- BLS 宏观发布归档页

建议策略：

- `GDELT` 先扫历史新闻面，优先级低于官方源
- 官方档案负责最终定锚和去重
- 同一事件若跨源重复，以高优先级、高置信度记录为准
- 如果 GDELT 数据量太大，建议先镜像到 `data/gdelt_events/` 再离线扫

## 4. 运行模式

### 4.1 单轮研究模式

```bash
python scripts/run_factory.py --config configs/factory.yaml
```

用途：

- 快速看因子评分结果
- 调整阈值和因子空间

### 4.2 自动循环模式

单轮（编排入口）：

```bash
python scripts/run_auto_factory.py --config configs/factory.yaml --run-once
```

定时循环：

```bash
python scripts/run_auto_factory.py --config configs/factory.yaml
```

状态查看：

```bash
python scripts/show_status.py --db outputs/factory_runs.sqlite3 --limit 20
```

### 4.3 Binance 2025 批量挖掘模式（新增）

代码入口：

- `/scripts/mine_binance_2025.py`

用途：

- 针对 `btcalt` 的 `parquet` 历史库做离线因子挖掘
- 支持指定币种（例如 BTC/ETH）

示例：

```bash
python scripts/mine_binance_2025.py \
  --data-dir /path/to/market_data \
  --year 2025 \
  --timezone Asia/Shanghai \
  --symbols BTC,ETH \
  --downsample-step 1 \
  --horizon-bars 5 \
  --rolling-ic-window 999999 \
  --output-dir outputs/binance_2025_btc_eth
```

输出：

- `all_symbol_factor_scores.csv`
- `factor_aggregate_rank_2025.csv`
- `top8_each_symbol.csv`
- `skipped_symbols.csv`

## 5. 风险控制与异常处理

当前已实现：

- 文件锁防重入
- 单轮失败自动记账（`runs.status=failed` + `error_message`）
- 结果持久化可追溯
- 缺失外部信号时自动降级为仅 OHLCV

建议继续补强：

- 回测阶段分 train/valid/test + walk-forward
- 异常报警（飞书/telegram/webhook）
- LLM 调用失败重试与降级策略（程序化生成兜底，当前已具备基础降级）

## 6. 下一步扩展建议（按优先级）

1. 多因子组合层（从单因子到组合 alpha）
2. 横截面评估（跨币种 rank IC）
3. 与 freqtrade 批量回测对接（更接近真实执行）
4. paper trading + 灰度上线闭环
