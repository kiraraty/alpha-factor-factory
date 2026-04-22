# 外部事件注册表

本文档记录当前因子工厂可接入的外部事件源、获取方式、落表规范和接入优先级。目标不是“把所有新闻都抓全”，而是把不同类型事件稳定地转成可回测的统一信号。

## 1. 统一目标

外部事件最终都要变成一张标准表，再按时间对齐到 K 线：

```text
event_ts, event_type, event_group, source, impact_type, confidence, headline, url, notes
```

建议再派生出数值信号列：

```text
event_active, hours_since_event, hours_to_next_event, event_decay, event_weight
```

当前项目里的 `align_features()` 已经支持把数值/布尔型外部信号合并进 OHLCV。

## 2. 优先接入的事件源

### 2.1 加密原生事件

适合 BTC / ETH 的直接驱动信号。

- `CoinMarketCal`
  - 用途：上币、解锁、燃烧、分叉、公告、主网升级等。
  - 获取方式：优先 API，其次网页抓取/导出。
  - 适合字段：事件时间、币种、类别、可信度、标题、链接。

### 2.2 宏观日历

适合 CPI、NFP、PPI、利率决议、就业数据、GDP 这类高冲击事件。

- `Trading Economics Calendar`
  - 用途：宏观事件日历和预期/实际值。
  - 获取方式：API。
- `BLS`
  - 用途：CPI、PPI、NFP 等美国劳工统计局发布时间表。
  - 获取方式：官方 release schedule 页面 + 必要时抓取页面/日历。
- `BEA`
  - 用途：GDP、PCE、个人收入等美国经济分析局发布日程。
  - 获取方式：官方 release schedule 页面。
- `FRED`
  - 用途：宏观时间序列、利率、金融条件等。
  - 获取方式：API。

### 2.3 政策与监管

适合你提到的特朗普关税、制裁、监管表态、白宫声明。

- `White House`
  - 用途：总统声明、行政令、记者会文字稿。
  - 获取方式：press releases / statements 页面。
- `USTR`
  - 用途：关税、豁免、延期、贸易政策。
  - 获取方式：press releases 页面。
- `Treasury`
  - 用途：制裁、实体清单、财政政策。
  - 获取方式：press releases 页面。
- `OFAC`
  - 用途：制裁名单与执法公告。
  - 获取方式：官方公告/名单更新。
- `SEC EDGAR`
  - 用途：重大披露、8-K、10-Q、10-K、注册文件。
  - 获取方式：SEC 官方 API / EDGAR 接口。

### 2.4 新闻与舆情

适合补足“事件发生但官方源滞后”的情况。

- `GDELT`
  - 用途：全球新闻聚合、事件抽取、主题检索。
  - 获取方式：API。
- `CryptoPanic`
  - 用途：加密新闻聚合、市场情绪、标题流。
  - 获取方式：API。

## 3. 获取策略

建议按下面顺序构建，保证稳定性和覆盖率：

1. 官方源优先
   - 宏观、政策、监管先抓原始发布源。
   - 优点是时间戳更准，噪声更少。
2. 聚合源补全
   - 用 GDELT / CryptoPanic 补新闻面。
   - 优点是覆盖快，适合捕捉事件反应窗口。
3. 事件日历统一归一
   - 所有源统一成 `event_ts + event_type + source + headline`。
4. 数值化派生
   - 生成 `event_active / decay / count_24h / count_72h / shock_strength` 之类列。
5. 时间对齐进特征层
   - 用 backward merge，避免未来信息泄漏。

## 4. 建议的数据管道

```text
source adapters
  -> raw events
  -> normalize
  -> dedupe / canonicalize
  -> label / impact scoring
  -> feature derivation
  -> 5m / 1h / 1d alignment
  -> factor factory
```

### 4.1 source adapters

每个数据源一个 adapter，负责：

- 拉取数据
- 解析时间
- 转成统一列
- 标记来源

### 4.2 normalize

统一时区到 UTC，统一字段名，统一事件类型枚举。

### 4.3 dedupe / canonicalize

同一事件可能会从多个源出现，建议按下面规则去重：

- 同一 `event_ts` + `event_type` + `headline` 视为同一事件
- 近似标题可用 normalize 后的 hash 去重
- 聚合源仅作补充，不覆盖官方源

### 4.4 label / impact scoring

建议将事件分成：

- `macro`
- `policy`
- `regulation`
- `crypto_native`
- `news`

impact 可以先用简单等级：

- `low`
- `medium`
- `high`

后面再按历史回测收益自动调整权重。

## 5. 当前项目里的接入现状

现状：

- `data/raw/external_signals_policy.csv` 已接入
- `src/alpha_factory/io.py` 已支持外部信号读取和 `merge_asof` 对齐
- `configs/factory.yaml` 已默认指向政策冲击信号

这意味着：

- 已经可以把“政策事件”作为外部因子喂给自动挖掘
- 还缺的是“多源事件注册表”和“多 adapter 抓取器”

## 6. 下一步建议

建议按这个顺序补齐：

1. 先接 `CoinMarketCal` + `GDELT`
2. 再接 `White House / USTR / Treasury / SEC`
3. 再接 `Trading Economics / FRED / BLS / BEA`
4. 最后做统一事件池和长期记忆库

如果只想先跑 BTC / ETH，最优先的是：

- 加密原生事件
- 宏观高冲击事件
- 政策新闻事件

这三类就足够支撑第一版的自动挖掘闭环。

## 7. 当前已落地的通用采集器

代码入口：

- `scripts/run_event_crawl.py`
- `src/alpha_factory/event_crawler.py`

配置入口：

- `configs/event_sources.yaml`

当前能力：

- 支持 `csv / json / rss / atom / html / paginated_html`
- 支持 `zip_csv`，适合 GDELT 这类官方历史压缩包
- 支持 `gdelt_events_zip`，会把 GDELT 事件档案直接解析成统一事件表
- 支持 `gdelt_events_dir`，可以直接扫描本地 GDELT 历史镜像目录
- 支持本地文件和 HTTP(S) 地址
- 支持字段映射 `field_map`
- 支持统一输出事件表和可选的信号表
- 支持把事件直接变成回测可用的时间序列特征

默认产物：

- `outputs/external_events_normalized.csv`
- `outputs/external_event_signals.csv`
- `outputs/external_events_normalized.manifest.json`

## 8. 历史档案优先推荐

如果你的目标是“历史回测”，优先级建议改成：

1. `GDELT` 官方事件档案
2. `SEC` 官方新闻与披露档案
3. `BLS` 官方宏观发布档案
4. 其他政策/监管/交易所官方档案

当前这套 BLS 历史接入建议直接用官方归档索引页：

- CPI: `https://www.bls.gov/bls/news-release/cpi.htm`
- Employment Situation: `https://www.bls.gov/bls/news-release/empsit.htm`

USTR 这类站点的新闻链接常是相对路径，抓取规则要同时兼容绝对链接和 `/about/policy-offices/press-office/press-releases/` 这类 href。

当前仓库里已经准备了一个历史模板：

- `configs/event_sources_history.yaml`
- `configs/event_sources_gdelt_local.yaml`

它默认包含：

- `GDELT` 历史压缩包示例（低优先级）
- `SEC` press releases RSS
- `White House` statements / releases 分页档案
- `USTR` press releases 分页档案
- `Treasury` press releases 分页档案
- `BLS` CPI 归档页
- `BLS` employment 归档页

建议的优先级：

- `GDELT`: 10
- `USTR`: 98
- `Treasury`: 98
- `WhiteHouse`: 100
- `SEC`: 90
- `BLS`: 95

如果你要离线跑全历史，推荐先执行：

```bash
python scripts/download_gdelt_history.py --start-date 2025-01-01 --end-date 2025-12-31 --output-dir data/gdelt_events --skip-existing
python scripts/run_event_crawl.py --config configs/event_sources_gdelt_local.yaml
```
