# CodeAgent Guide for `ai-factor-factory`

本文件用于让代码代理快速理解项目并直接执行任务。

## 1) 项目目标

这是一个自动化因子工厂，当前主链路是：

1. 读取 K 线与外部信号
2. 生成因子并做单因子评估
3. 生成策略变体并自动回测验证
4. 将通过策略沉淀到策略池
5. 定时循环执行并记录运行状态
6. 可选调用 LLM 生成因子组合提案并回测

## 2) 关键入口

- 流程总览文档：`docs/FACTORY_FLOW.md`
- DSL 规范：`docs/DSL_SPEC.md`
- 主配置：`configs/factory.yaml`
- 单轮因子评估：`scripts/run_factory.py`
- 自动循环入口：`scripts/run_auto_factory.py`
- 运行状态查看：`scripts/show_status.py`
- Binance 2025 批量挖掘：`scripts/mine_binance_2025.py`
- LLM 组合提案配置：`configs/factory.yaml` 下 `llm_combo`
- ReAct 参数化自动流程：`scripts/run_react_autopilot.py`
- DSL 挖掘脚本：`scripts/run_dsl_mining.py`
- ReAct 支持双提案模式：`--proposal-mode combo|dsl`

## 3) 核心代码地图

- 数据加载/对齐：`src/alpha_factory/io.py`
- 因子构建：`src/alpha_factory/features.py`
- 因子评估：`src/alpha_factory/evaluator.py`
- 因子流水线：`src/alpha_factory/pipeline.py`
- 策略生成：`src/alpha_factory/strategy_generator.py`
- 回测与验证：`src/alpha_factory/backtest.py`
- 编排器：`src/alpha_factory/orchestrator.py`
- 状态库：`src/alpha_factory/state_store.py`
- 并发锁：`src/alpha_factory/lock.py`

## 4) 默认运行方式

在项目根目录执行：

```bash
source .venv/bin/activate
python scripts/run_factory.py --config configs/factory.yaml
python scripts/run_auto_factory.py --config configs/factory.yaml --run-once
python scripts/show_status.py --db outputs/factory_runs.sqlite3 --limit 20
```

启用在线 LLM 组合提案（可选）：

```bash
export QIANFAN_CODING_API_KEY="你的key"
python scripts/run_auto_factory.py --config configs/factory.yaml --run-once
```

## 5) 数据约定

- 通用 CSV 输入需包含：`timestamp, open, high, low, close, volume`
- `btcalt` 历史库（parquet）常见列是：`ts, open, high, low, close, volume`
- `ts` 为毫秒时间戳，读取时需 `unit='ms'`

## 6) 当前已知事实（避免重复踩坑）

- `btcalt/data_binance` 的 2025 数据从 `2025-02-01` 开始，不是全年 1 月 1 日起。
- 第三方大模型网关可鉴权，但偶发响应截断；要做重试和降级。
- 自动循环已实现锁文件，避免任务重叠执行。
- ReAct 已支持本地向量记忆库（SQLite）：`outputs/react_vector_memory.sqlite3`，默认开启。
- 已新增 DSL 表达式引擎（`src/alpha_factory/dsl/`），用于符号因子挖掘。
- DSL 表达式已支持规范化 + hash 去重，DSL 挖掘会额外输出低相关策略池。
- ReAct DSL 现在会读取 `outputs/react_strategy_memory.csv` 作为长期种子记忆，并在每轮结束后回写新优胜表达式。
- ReAct 现在会根据回测结果自动更新 `outputs/react_search_policy.json`，下一轮直接复用该搜索策略。
- 政策事件默认接入 `data/raw/external_signals_policy.csv`，由 `../code-m/btcalt/build_policy_shock_signals.py` 生成并镜像。
- `policy_shock_signals_5m.csv` 只保留数值列，适合直接作为外部因子合并到 5m K 线上。
- 政策事件生成脚本：`../code-m/btcalt/build_policy_shock_signals.py`
- `configs/factory.yaml` 里的自动循环间隔当前是 `30` 分钟，但这只是配置值；必须显式启动 `scripts/run_auto_factory.py` 或相关守护进程才会真的按半小时跑。
- 当前机器上没有检测到正在运行的 `ai-factor-factory` 半小时分析进程。
- 外部事件注册表文档：`docs/EVENT_REGISTRY.md`
- 外部事件优先级：官方源优先，其次聚合源补全，再统一转成数值信号。
- 通用事件采集器入口：`scripts/run_event_crawl.py`
- 通用事件采集器配置：`configs/event_sources.yaml`
- 通用事件采集器支持 `csv / json / rss / atom / html / paginated_html`，新增源优先补配置，不要先写死在代码里。
- 通用事件采集器默认走本机代理 `127.0.0.1:7897`，也可通过 `--proxy-url` 或 `AI_FACTOR_FACTORY_PROXY` 覆盖。
- Firecrawl 独立抓取工具：`scripts/run_firecrawl_scrape.py`
- Firecrawl API 封装：`src/alpha_factory/firecrawl_tool.py`
- 历史档案模板：`configs/event_sources_history.yaml`
- GDELT 本地镜像模板：`configs/event_sources_gdelt_local.yaml`
- GDELT 批量下载器：`scripts/download_gdelt_history.py`
- GDELT 历史档案类源可用 `zip_csv`，适合官方事件压缩包。
- GDELT 事件档案可直接用 `gdelt_events_zip`，会自动解析事件字段并生成统一事件表。
- GDELT 历史镜像目录可用 `gdelt_events_dir`，适合批量离线回放。
- 历史档案去重按 `event_canonical_key`，优先保留 `source_priority` 更高的记录。
- BLS 历史页请优先用 `https://www.bls.gov/bls/news-release/cpi.htm` 和 `https://www.bls.gov/bls/news-release/empsit.htm`，不是 `news.release/*.htm` 当前页。
- USTR 的新闻链接常是相对路径，`link_include_regex` 要兼容 `/about/policy-offices/press-office/press-releases/` 这类 href。
- 夜跑启动器：`scripts/run_react_overnight.sh`，会按 30 分钟循环触发 `scripts/run_react_cycle.sh`，并在本地时区 09:00 生成日报。

## 7) 代码修改约束

- 优先小步改动，保留现有目录结构。
- 新增功能尽量通过 `configs/factory.yaml` 暴露参数，不要写死。
- 输出文件默认放 `outputs/`，并保持可追溯（按 run 存档）。
- 异常要写入状态（`runs` 表 / manifest），不要静默失败。

## 8) 推荐工作流（给后续代理）

1. 先读 `docs/FACTORY_FLOW.md`
2. 再看 `configs/factory.yaml` 当前参数
3. 用 `--run-once` 验证改动
4. 用 `scripts/show_status.py` 检查结果是否落库
5. 最后再开定时模式
