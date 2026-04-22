from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ops import OPS
from .parser import DSLParseError, ExprNode, count_nodes, max_depth, parse_expression


@dataclass
class EvalResult:
    ok: bool
    expression: str
    reason: str
    series: pd.Series | None
    nodes: int
    depth: int
    valid_samples: int
    std: float


def _eval_ast(
    node: ExprNode,
    df: pd.DataFrame,
    allowed_vars: set[str],
    index: pd.Index,
) -> pd.Series:
    if node.kind == "num":
        return pd.Series(float(node.value), index=index, dtype=float)
    if node.kind == "var":
        name = str(node.value)
        if name not in allowed_vars:
            raise DSLParseError(f"unknown_var:{name}")
        return pd.to_numeric(df[name], errors="coerce")
    if node.kind == "call":
        op_name = str(node.value).upper()
        op = OPS.get(op_name)
        if op is None:
            raise DSLParseError(f"unknown_op:{op_name}")
        if len(node.args) != op.arity:
            raise DSLParseError(f"arity_mismatch:{op_name}:{len(node.args)}!={op.arity}")
        args = [_eval_ast(x, df, allowed_vars, index) for x in node.args]
        return op.fn(*args)
    raise DSLParseError(f"unknown_node_kind:{node.kind}")


def eval_expression(
    expression: str,
    df: pd.DataFrame,
    allowed_vars: set[str] | None = None,
    max_nodes: int = 64,
    max_tree_depth: int = 12,
    min_valid_samples: int = 100,
    min_std: float = 1e-8,
    clip_abs: float = 20.0,
) -> EvalResult:
    expr = expression.strip()
    try:
        ast = parse_expression(expr)
    except Exception as exc:  # noqa: BLE001
        return EvalResult(
            ok=False,
            expression=expr,
            reason=f"parse_error:{type(exc).__name__}:{exc}",
            series=None,
            nodes=0,
            depth=0,
            valid_samples=0,
            std=float("nan"),
        )

    nodes = count_nodes(ast)
    depth = max_depth(ast)
    if nodes > max_nodes:
        return EvalResult(
            ok=False,
            expression=expr,
            reason=f"too_many_nodes:{nodes}>{max_nodes}",
            series=None,
            nodes=nodes,
            depth=depth,
            valid_samples=0,
            std=float("nan"),
        )
    if depth > max_tree_depth:
        return EvalResult(
            ok=False,
            expression=expr,
            reason=f"too_deep:{depth}>{max_tree_depth}",
            series=None,
            nodes=nodes,
            depth=depth,
            valid_samples=0,
            std=float("nan"),
        )

    allow = set(df.columns) if allowed_vars is None else set(allowed_vars)
    try:
        s = _eval_ast(ast, df=df, allowed_vars=allow, index=df.index)
        s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if np.isfinite(clip_abs) and clip_abs > 0:
            s = s.clip(lower=-clip_abs, upper=clip_abs)
    except Exception as exc:  # noqa: BLE001
        return EvalResult(
            ok=False,
            expression=expr,
            reason=f"eval_error:{type(exc).__name__}:{exc}",
            series=None,
            nodes=nodes,
            depth=depth,
            valid_samples=0,
            std=float("nan"),
        )

    valid = int(s.notna().sum())
    std = float(s.std(skipna=True))
    if valid < min_valid_samples:
        return EvalResult(
            ok=False,
            expression=expr,
            reason=f"insufficient_valid_samples:{valid}<{min_valid_samples}",
            series=None,
            nodes=nodes,
            depth=depth,
            valid_samples=valid,
            std=std,
        )
    if (not np.isfinite(std)) or std < min_std:
        return EvalResult(
            ok=False,
            expression=expr,
            reason=f"near_constant_factor:std={std}",
            series=None,
            nodes=nodes,
            depth=depth,
            valid_samples=valid,
            std=std,
        )

    return EvalResult(
        ok=True,
        expression=expr,
        reason="ok",
        series=s,
        nodes=nodes,
        depth=depth,
        valid_samples=valid,
        std=std,
    )
