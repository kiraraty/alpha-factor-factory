# AlphaGPT 思想借鉴与 CEX 落地规划（记录版）

更新时间：2026-03-26  
适用项目：`ai-factor-factory`（BTC/ETH，CEX K线场景）

## 1. 目标与结论

目标不是照搬 AlphaGPT 的整套工程，而是借鉴其“符号表达式挖掘”思想，接入当前 ReAct 自动工厂。

结论：
- 可以借鉴，且值得借鉴。
- 需要做 CEX 适配，不能直接复用其 DEX 数据与执行层。
- 建议路线：先做“LLM 指挥 + 符号引擎（DSL + VM）”，后续再考虑训练式 RL 生成器。

## 2. AlphaGPT 可借鉴的核心能力

1. 因子 DSL（表达式语言）
- 因子不是固定列，而是由算子组合得到的表达式。
- 优点：搜索空间更大，结构可解释。

2. StackVM 执行器
- 使用 token 序列执行表达式，输出时间序列因子。
- 优点：非法表达式可直接过滤，行为可审计。

3. 奖励驱动搜索
- 用回测奖励驱动下一轮公式生成，不是仅凭一次 prompt。
- 优点：形成可持续改进闭环。

4. 非法/低质量公式惩罚
- 栈下溢、NaN/Inf、常数因子、低交易活跃度直接惩罚。
- 优点：减少无效回测消耗。

5. 表达式去重与规范化
- 对同构表达式做 canonicalize + hash 去重。
- 优点：降低重复评估，提高迭代效率。

6. 策略池思想
- 保留低相关高质量策略群，不追单一冠军。
- 优点：组合稳定性更高，贴近实盘。

## 3. 不直接照搬的部分（必须避坑）

1. DEX 专属数据字段
- AlphaGPT 常用 `liquidity/fdv`，CEX 场景通常没有原生字段。

2. DEX 执行链路
- 其执行模块绑定 Solana/Jupiter，不适用于 CEX API。

3. 数据存储假设
- 其默认 SQL 结构与当前本地 parquet/CSV 流程不一致，迁移成本高。

## 4. CEX 适配映射（建议）

## DEX -> CEX 特征替代
- `liquidity` -> `dollar_volume(close*volume)` 或盘口深度代理
- `fdv` -> 去除，或替换为 `OI/市值代理`
- 链上微观特征 -> `funding_rate` / `open_interest` / `basis` / `spread`

## 成本模型
- DEX 成本模型替换为 CEX 成本模型：
- `net = gross - fee - slippage - spread_impact`

## 5. 目标架构（接入当前 ReAct）

新增中间层，不改主流程大框架：

1. `dsl/ops.py`
- 定义算子与 arity（如 ADD/SUB/MUL/DIV/ABS/SIGN/DELAY/DECAY/GATE）

2. `dsl/parser.py`
- 解析表达式字符串 -> token 序列
- 做表达式合法性校验

3. `dsl/vm.py`
- 执行 token 序列 -> 因子序列
- 做 NaN/Inf 清理、常量因子判定

4. `dsl/reward.py`
- 统一奖励函数（收益、夏普、回撤、换手、复杂度）

5. `dsl/canonical.py`
- 规范化与去重（避免同构表达式重复回测）

主循环接入方式：
- LLM 输出由“策略参数”升级为“DSL 表达式候选”。
- 其余继续复用现有 `backtest/OOS/memory/whitelist/cron`。

## 6. 分阶段实施计划

## P0（1-2 天）：规格冻结
- 冻结 DSL 语法与算子白名单
- 定义非法表达式处理规则
- 产出：`DSL_SPEC.md`

验收：
- 至少 30 条样例表达式可被 parser 正确识别（合法/非法分类正确）

## P1（2-3 天）：符号引擎最小版
- 实现 parser + vm + 基础算子
- 打通表达式 -> 因子序列 -> 回测

验收：
- 单轮可评估 >= 100 条表达式
- 非法表达式不会导致主流程崩溃

## P2（2-3 天）：奖励与去重
- 加入统一奖励函数
- 做 canonicalize + hash 去重 + 新颖性加分

验收：
- 重复候选率下降 >= 40%
- 单轮有效回测占比提升（相对 P1）

## P3（2-4 天）：接入 ReAct 自动循环
- LLM 改为输出 DSL JSON
- 向量记忆记录“表达式结构 + 失败模式”
- 每小时自动迭代持续运行

验收：
- 连续运行 24h 无中断
- 产出日报包含表达式维度统计

## P4（可选，后续）：训练式公式生成器
- 参考 AlphaGPT 做轻量 RL 生成器（可先小模型）
- 与 LLM 外环并行 A/B

验收：
- 在固定评估集上相对 LLM-only 方案有稳定增益

## 7. 统一奖励函数（建议模板）

```text
reward =
  0.35 * oos_total_return +
  0.25 * oos_sharpe -
  0.20 * max_drawdown -
  0.10 * turnover -
  0.10 * complexity_penalty
```

说明：
- complexity_penalty 建议与 token 长度、算子嵌套深度挂钩。
- 必须保留硬阈值门禁（如 max_turnover/max_drawdown/min_trades）。

## 8. 关键风险与控制

1. 过拟合风险
- 控制：walk-forward + OOS 必过 + 多市场分段验证

2. 搜索空间爆炸
- 控制：算子白名单、表达式长度上限、去重缓存

3. 计算成本上升
- 控制：先做 cheap precheck（常量/高缺失/低信号活跃度）

4. 实盘偏差
- 控制：paper whitelist + 成本模型持续校准

## 9. 当前执行口径（本项目）

当前采用口径：
- 先做“LLM 指挥 + 符号引擎”路线，不直接切训练式 RL。
- 保持现有自动化（每小时迭代、日报、记忆库）不被破坏。
- 任何新模块均参数化，禁止写死币种和周期。

## 10. 后续行动清单（可直接执行）

1. 输出 `DSL_SPEC.md`（算子、语法、合法性规则）
2. 新增 `src/alpha_factory/dsl/` 四件套：`ops/parser/vm/reward`
3. 在 `run_react_autopilot.py` 增加 `--proposal-mode dsl`
4. 在日报中加入表达式层指标：
- 平均公式长度
- 合法率
- 去重后有效候选数
- 各算子使用频次
