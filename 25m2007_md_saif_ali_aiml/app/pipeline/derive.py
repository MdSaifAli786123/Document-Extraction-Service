"""Deterministic derivations for calculated fields.

Curated hints may declare, per field, a derivation such as
    "lease_term_months": {"fn": "months_between", "args": ["lease_commencement_date", "lease_expiration_date"],
                          "policy": "prefer"}
policy:
  fill    - use the derived value only when the extracted value is null
  prefer  - the derived value wins whenever it can be computed (arithmetic beats a model)
  check   - keep the extracted value if it is grounded in the document, otherwise use the derived one
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Callable

from app.pipeline.normalize import to_date, to_number


def _d(v: Any) -> dt.date | None:
    s = to_date(v)
    return dt.date.fromisoformat(s) if s else None


def months_between(start: Any, end: Any) -> int | None:
    """Whole months of a term running from start to end inclusive (May 1 1993 - Apr 30 1998 = 60)."""
    a, b = _d(start), _d(end)
    if not a or not b or b < a:
        return None
    b1 = b + dt.timedelta(days=1)
    months = (b1.year - a.year) * 12 + (b1.month - a.month)
    if b1.day < a.day:
        months -= 1
    # within a few days of a whole month counts as that month
    return months if months > 0 else None


def _period_months(start: Any, end: Any) -> float | None:
    a, b = _d(start), _d(end)
    if not a or not b or b < a:
        return None
    b1 = b + dt.timedelta(days=1)
    whole = (b1.year - a.year) * 12 + (b1.month - a.month)
    if b1.day == a.day:
        return float(whole)
    # partial month: prorate by days
    days = (b1 - a).days
    return round(days / 30.4375, 2)


def schedule_total(starts: Any, ends: Any, monthly: Any) -> float | None:
    if not (isinstance(starts, list) and isinstance(ends, list) and isinstance(monthly, list)):
        return None
    if not starts or not (len(starts) == len(ends) == len(monthly)):
        return None
    total = 0.0
    for s, e, m in zip(starts, ends, monthly):
        n = _period_months(s, e)
        x = to_number(m)
        if n is None or x is None:
            return None
        total += n * x
    return round(total, 2)


def annual_psf_list(monthly: Any, rsf: Any) -> list | None:
    r = to_number(rsf)
    if not isinstance(monthly, list) or not monthly or not r:
        return None
    out = []
    for m in monthly:
        x = to_number(m)
        if x is None:
            return None
        out.append(round(x * 12 / r, 2))
    return out


def ratio_round(a: Any, b: Any, digits: int = 0) -> float | int | None:
    x, y = to_number(a), to_number(b)
    if x is None or not y:
        return None
    v = round(x / y, int(digits))
    return int(v) if digits == 0 else v


def first_of(v: Any) -> Any:
    if isinstance(v, list) and v:
        return v[0]
    return None


def list_len(v: Any) -> int | None:
    return len(v) if isinstance(v, list) else None


FUNCS: dict[str, Callable[..., Any]] = {
    "months_between": months_between,
    "schedule_total": schedule_total,
    "annual_psf_list": annual_psf_list,
    "ratio_round": ratio_round,
    "first_of": first_of,
    "list_len": list_len,
}


def run_derivation(spec: dict, values: dict[str, Any]) -> Any:
    fn = FUNCS.get(spec.get("fn", ""))
    if fn is None:
        return None
    args = []
    for a in spec.get("args", []):
        if isinstance(a, str) and a in values:
            args.append(values[a])
        else:
            args.append(a)
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001 - a derivation must never break extraction
        return None
