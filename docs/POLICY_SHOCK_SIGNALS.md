# Policy Shock Signals

这份文档说明如何把 `btcalt` 里的 2025 政策事件，转成可以直接喂给因子工厂的外部信号表。

## 1. 产物

生成脚本：

```bash
python /path/to/your_event_pipeline/build_policy_shock_signals.py
```

默认会输出：

- `/path/to/event_attribution_output/policy_shock_events_2025.csv`
- `/path/to/event_attribution_output/policy_shock_bursts_2025.csv`
- `/path/to/event_attribution_output/policy_shock_signals_5m.csv`
- `data/raw/external_signals_policy.csv`

## 2. 含义

`policy_shock_events_2025.csv` 是原始政策事件子表，只保留：

- `Tariff_announcement`
- `Tariff_modification`
- `Sanction_announcement`
- `Trump_statement`

`policy_shock_signals_5m.csv` 是 5 分钟对齐后的数值特征表，核心字段包括：

- `policy_last_event_gap_hours`
- `policy_next_event_gap_hours`
- `policy_event_active`
- `policy_event_active_long`
- `policy_event_decay`
- `policy_event_decay_long`
- `policy_event_count_24h`
- `policy_event_count_72h`
- `policy_event_weight_24h`
- `policy_event_weight_72h`
- `policy_event_shock_strength`
- `policy_family_*`
- `policy_impact_*`

这些字段都可以直接作为外部因子进入 `merge_asof(..., direction="backward")`。

## 3. 默认接入点

因子工厂默认会读取：

```text
data/raw/external_signals_policy.csv
```

如果你换了 calendar 或事件源，只要保持输出列名不变，工厂就能继续用。上游原始文件仍来自 `btcalt/event_attribution_output/policy_shock_signals_5m.csv`。

## 4. 备注

- 当前源数据里没有 `2025-10-11` 的政策事件行。
- 如果外部信号文件不存在，工厂会自动退化为只用 OHLCV。
