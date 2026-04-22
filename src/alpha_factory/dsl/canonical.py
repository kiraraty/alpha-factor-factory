from __future__ import annotations

import hashlib

from .parser import ExprNode, parse_expression


COMMUTATIVE_OPS = {"ADD", "MUL", "MIN", "MAX"}
IDENTITY_RULES = {
    "ADD": {"zero"},
    "SUB": {"zero_rhs"},
    "MUL": {"one", "zero"},
    "DIV": {"one", "zero_lhs"},
}


def _is_num(node: ExprNode, value: float) -> bool:
    return node.kind == "num" and float(node.value) == float(value)


def _fmt_num(v: float) -> str:
    x = float(v)
    if x.is_integer():
        return str(int(x))
    s = f"{x:.12f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _to_text(node: ExprNode) -> str:
    if node.kind == "num":
        return _fmt_num(float(node.value))
    if node.kind == "var":
        return str(node.value)
    if node.kind == "call":
        args = ",".join(_to_text(x) for x in node.args)
        return f"{str(node.value).upper()}({args})"
    raise ValueError(f"unknown_node_kind:{node.kind}")


def canonicalize_node(node: ExprNode) -> ExprNode:
    if node.kind != "call":
        return node

    op = str(node.value).upper()
    args = tuple(canonicalize_node(x) for x in node.args)

    if op == "NEG" and len(args) == 1 and args[0].kind == "call" and str(args[0].value).upper() == "NEG":
        return args[0].args[0]

    if op == "ADD" and len(args) == 2:
        if _is_num(args[0], 0.0):
            return args[1]
        if _is_num(args[1], 0.0):
            return args[0]

    if op == "SUB" and len(args) == 2 and _is_num(args[1], 0.0):
        return args[0]

    if op == "MUL" and len(args) == 2:
        if _is_num(args[0], 0.0) or _is_num(args[1], 0.0):
            return ExprNode(kind="num", value=0.0, args=())
        if _is_num(args[0], 1.0):
            return args[1]
        if _is_num(args[1], 1.0):
            return args[0]

    if op == "DIV" and len(args) == 2:
        if _is_num(args[0], 0.0):
            return ExprNode(kind="num", value=0.0, args=())
        if _is_num(args[1], 1.0):
            return args[0]

    if op in COMMUTATIVE_OPS and len(args) == 2:
        left, right = args
        if _to_text(right) < _to_text(left):
            args = (right, left)

    return ExprNode(kind="call", value=op, args=args)


def canonicalize_expression(expression: str) -> str:
    node = parse_expression(expression)
    return _to_text(canonicalize_node(node))


def expression_signature(expression: str) -> str:
    canon = canonicalize_expression(expression)
    return hashlib.blake2b(canon.encode("utf-8"), digest_size=16).hexdigest()
