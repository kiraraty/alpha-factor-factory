from __future__ import annotations

import re
from dataclasses import dataclass


class DSLParseError(ValueError):
    pass


@dataclass(frozen=True)
class ExprNode:
    kind: str  # var / num / call
    value: str | float
    args: tuple["ExprNode", ...] = ()


_TOKEN_RE = re.compile(
    r"\s*("
    r"-?\d+(?:\.\d+)?"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[,()]"
    r")\s*"
)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


class _Parser:
    def __init__(self, text: str):
        self.text = text.strip()
        self.tokens = self._tokenize(self.text)
        self.idx = 0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        if not text:
            raise DSLParseError("empty_expression")
        out: list[str] = []
        pos = 0
        n = len(text)
        while pos < n:
            m = _TOKEN_RE.match(text, pos)
            if not m:
                raise DSLParseError(f"invalid_token_at:{pos}")
            out.append(m.group(1))
            pos = m.end()
        return out

    def _peek(self) -> str | None:
        if self.idx >= len(self.tokens):
            return None
        return self.tokens[self.idx]

    def _pop(self) -> str:
        tok = self._peek()
        if tok is None:
            raise DSLParseError("unexpected_eof")
        self.idx += 1
        return tok

    def parse(self) -> ExprNode:
        node = self._parse_expr()
        if self._peek() is not None:
            raise DSLParseError(f"trailing_token:{self._peek()}")
        return node

    def _parse_expr(self) -> ExprNode:
        tok = self._pop()
        if _NUM_RE.match(tok):
            return ExprNode(kind="num", value=float(tok), args=())
        if not _NAME_RE.match(tok):
            raise DSLParseError(f"invalid_identifier:{tok}")

        nxt = self._peek()
        if nxt == "(":
            self._pop()  # (
            args: list[ExprNode] = []
            if self._peek() == ")":
                self._pop()
                return ExprNode(kind="call", value=tok.upper(), args=tuple(args))
            while True:
                args.append(self._parse_expr())
                sep = self._peek()
                if sep == ",":
                    self._pop()
                    continue
                if sep == ")":
                    self._pop()
                    break
                raise DSLParseError(f"expected_comma_or_rparen_got:{sep}")
            return ExprNode(kind="call", value=tok.upper(), args=tuple(args))

        return ExprNode(kind="var", value=tok, args=())


def parse_expression(text: str) -> ExprNode:
    return _Parser(text).parse()


def count_nodes(root: ExprNode) -> int:
    if root.kind != "call":
        return 1
    return 1 + sum(count_nodes(x) for x in root.args)


def max_depth(root: ExprNode) -> int:
    if root.kind != "call":
        return 1
    if not root.args:
        return 1
    return 1 + max(max_depth(x) for x in root.args)
