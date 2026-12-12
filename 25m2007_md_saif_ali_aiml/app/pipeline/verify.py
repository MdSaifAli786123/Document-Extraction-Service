"""Grounding checks and safe arithmetic.

Models are good at finding values and bad at arithmetic and at admitting absence. So:
  * calculated values come back as an arithmetic expression that we evaluate here;
  * every extracted value is checked against the source text (quote present? number present?)
    and that evidence feeds the confidence score and the null decision.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from functools import lru_cache
from typing import Any

# --------------------------------------------------------------------------- safe eval

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a[0]) if len(a) == 1 and isinstance(a[0], (list, tuple)) else sum(a),
          "int": int, "float": float, "ceil": math.ceil, "floor": math.floor}


class CalcError(ValueError):
    pass


def safe_eval(expr: str, names: dict[str, Any] | None = None) -> float:
    """Evaluate +-*/ arithmetic with a few functions. No attribute access, no builtins."""
    if not isinstance(expr, str) or len(expr) > 2000:
        raise CalcError("bad expression")
    e = expr.replace("$", "").replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    e = re.sub(r"(?<=\d),(?=\d{3}\b)", "", e)  # 1,234 -> 1234
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"syntax: {exc}") from exc
    names = names or {}

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 10:
                raise CalcError("exponent too large")
            if a is None or b is None:
                raise CalcError("null operand")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(x) for x in n.elts]
        if isinstance(n, ast.Name) and n.id in names:
            v = names[n.id]
            if v is None:
                raise CalcError(f"{n.id} is null")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise CalcError(f"{n.id} is not a number")
            return v
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a, b = ev(n.left), ev(n.comparators[0])
            op = n.ops[0]
            if isinstance(op, ast.Eq):
                return abs(a - b) <= max(0.011, abs(b) * 0.005)
            if isinstance(op, ast.NotEq):
                return abs(a - b) > max(0.011, abs(b) * 0.005)
            if isinstance(op, ast.Lt):
                return a < b
            if isinstance(op, ast.LtE):
                return a <= b
            if isinstance(op, ast.Gt):
                return a > b
            if isinstance(op, ast.GtE):
                return a >= b
        raise CalcError(f"unsupported expression element: {ast.dump(n)[:80]}")

    try:
        out = ev(tree)
    except ZeroDivisionError as exc:
        raise CalcError("division by zero") from exc
    except (TypeError, OverflowError, ValueError) as exc:
        raise CalcError(str(exc)) from exc
    return out


# --------------------------------------------------------------------------- grounding

def norm_text(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^a-z0-9%$.]+", " ", s).strip()


@lru_cache(maxsize=256)
def _norm_cached(s: str) -> str:
    return norm_text(s)


_NUM_IN_TEXT = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")


@lru_cache(maxsize=256)
def numbers_in(text: str) -> frozenset[float]:
    out = set()
    for m in _NUM_IN_TEXT.finditer(text):
        t = m.group(0).replace(",", "")
        try:
            out.add(round(float(t), 4))
        except ValueError:
            pass
    return frozenset(out)


def number_grounded(x: float, text: str) -> bool:
    if x is None:
        return False
    nums = numbers_in(text)
    ax = abs(float(x))
    if round(ax, 4) in nums:
        return True
    # percentages written as fractions or vice versa are not accepted; only formatting tolerance
    for n in nums:
        if abs(n - ax) <= 0.005 + 1e-9:
            return True
    return False


def quote_score(quote: str, text: str) -> float:
    """How well a claimed verbatim quote matches the source (1.0 = found as-is)."""
    if not quote or not text:
        return 0.0
    q = norm_text(quote)
    t = _norm_cached(text)
    if not q:
        return 0.0
    if q in t:
        return 1.0
    qt = q.split()
    if not qt:
        return 0.0
    tt = set(t.split())
    hit = sum(1 for w in qt if w in tt)
    ratio = hit / len(qt)
    # contiguous fragment check for long quotes (models trim or join lines)
    if len(qt) >= 6:
        frag = " ".join(qt[: max(4, len(qt) // 2)])
        if frag in t:
            ratio = max(ratio, 0.9)
    return ratio
