# DSL 规范（CEX 因子表达式）

更新时间：2026-03-26

## 1. 目标

本 DSL 用于让大模型输出“可执行、可审计、可去重”的因子表达式，替代自由文本策略描述。

适用场景：
- BTC/ETH 等 CEX K 线因子挖掘
- ReAct 自动循环中的候选因子生成

## 2. 语法

只支持函数式前缀语法：

```text
EXPR := VAR | NUMBER | OP(EXPRA, EXPRB, ...)
```

示例：
- `ema_spread`
- `DECAY3(ret_1)`
- `DIV(ema_spread, ADD(ABS(atr_norm_14), 1.0))`
- `GATE(price_z_60, ema_12_slope, NEG(ema_26_slope))`

不支持：
- 中缀表达式（如 `a+b`）
- 未注册算子
- 过深嵌套或过长表达式

## 3. 终端

1. `VAR`
- 必须来自当前 DataFrame 的已存在列名。
- 列名规则：`[A-Za-z_][A-Za-z0-9_]*`

2. `NUMBER`
- 支持浮点和整数，例如：`1`, `0.5`, `-2.0`
- 数值常量在执行时会广播成与索引同长度序列。

## 4. 算子白名单

## 二元算子（arity=2）
- `ADD(x,y)`：加法
- `SUB(x,y)`：减法
- `MUL(x,y)`：乘法
- `DIV(x,y)`：安全除法（分母接近 0 时置 NaN）
- `MIN(x,y)`：逐点最小
- `MAX(x,y)`：逐点最大

## 一元算子（arity=1）
- `NEG(x)`：取负
- `ABS(x)`：绝对值
- `SIGN(x)`：符号函数
- `LOG1P(x)`：`sign(x) * log1p(abs(x))`
- `TANH(x)`：双曲正切
- `DELAY1(x)`：滞后 1
- `DELAY3(x)`：滞后 3
- `DECAY3(x)`：`x + 0.8*lag1 + 0.6*lag2`
- `SMA5(x)`：5 窗口均值
- `SMA10(x)`：10 窗口均值
- `ZSCORE24(x)`：24 窗口 zscore
- `ZSCORE60(x)`：60 窗口 zscore

## 三元算子（arity=3）
- `GATE(cond,x,y)`：`cond>0` 取 `x`，否则取 `y`

## 5. 安全约束

1. 结构约束
- `max_nodes` 默认 64
- `max_depth` 默认 12

2. 数值约束
- 执行后统一处理 `Inf/-Inf -> NaN`
- 可选 `clip`：默认 `[-20, 20]`

3. 质量门禁
- 因子有效样本数不足：判失败
- 因子方差过低（近常量）：判失败
- 输出全 NaN：判失败

## 6. 非法表达式判定

以下任一情况判为非法：
- 语法错误（括号、逗号、token 非法）
- 使用未注册算子
- 算子参数个数不匹配
- 使用不在白名单的变量名
- 表达式超深/超长

## 7. 规范化与去重

已实现规则：
- 交换律规范：`ADD(a,b)` 与 `ADD(b,a)` 统一排序
- 消除冗余：`NEG(NEG(x)) -> x`
- 常量折叠：`ADD(x,0)->x`
- 规范化后做 hash 去重

落地位置：
- `src/alpha_factory/dsl/canonical.py`
- `scripts/run_dsl_mining.py`
- `scripts/run_react_autopilot.py`

## 8. 奖励函数接口（后续阶段）

推荐统一奖励：

```text
reward =
  0.35 * oos_total_return +
  0.25 * oos_sharpe -
  0.20 * max_drawdown -
  0.10 * turnover -
  0.10 * complexity_penalty
```

其中 `complexity_penalty` 与表达式节点数、深度正相关。

## 9. LLM 输出协议（建议）

LLM 只输出 JSON 数组，不输出解释：

```json
[
  {"name":"expr_001","expression":"DECAY3(ema_spread)"},
  {"name":"expr_002","expression":"DIV(ema_12_slope, ADD(ABS(atr_norm_14),1.0))"}
]
```

约束：
- 每条表达式必须可由本 DSL 解析
- 表达式长度不超过 64 节点
- 优先低换手、低回撤结构
