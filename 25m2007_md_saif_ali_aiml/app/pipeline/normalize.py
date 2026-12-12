"""Deterministic value normalisation to the output contract.

Model output is never trusted to be in the right shape: every value passes through here.
numbers -> JSON numbers (no $, no separators), dates -> YYYY-MM-DD, months -> YYYY-MM,
booleans -> true/false, lists -> lists of normalised scalars, blanks -> null.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

from dateutil import parser as dparser

NULL_STRINGS = {"", "null", "none_found", "n/a", "na", "not stated", "not found", "not applicable",
                "unknown", "not specified", "not provided", "not available", "-", "--", "—", "nil"}

_NUM_TOKEN = re.compile(r"\(?-?\$?\s*\d[\d,]*(?:\.\d+)?\)?%?|\(?-?\$?\s*\.\d+\)?%?")
# digits with thousands/decimal separators in any common convention (1,234.5 / 1.234,5 / 12 345,00)
_NUM_SPAN = re.compile(r"\.\d+|\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d[\d.,]*")


def _parse_digits(t: str) -> float | None:
    """Interpret separators: when both '.' and ',' occur the last one is the decimal mark; a lone ','
    followed by groups of exactly three digits is a thousands separator, otherwise a decimal comma
    ('2,5'); repeated '.' groups are thousands (1.234.567); spaces group thousands."""
    t = re.sub(r"[   ]", "", t).rstrip(".,")
    if not t or t == ".":
        return None
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")      # 1.234,56
        else:
            t = t.replace(",", "")                         # 1,234.56
    elif "," in t:
        t = t.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", t) else t.replace(",", ".")
    elif t.count(".") > 1:
        t = t.replace(".", "")                             # 1.234.567
    try:
        return float(t)
    except ValueError:
        return None


_CURRENCY_STR_RE = re.compile(r"^[$€£₹]\s*[+-]?[\d,]+(\.\d+)?$|^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "eighteen": 18, "twenty": 20, "twenty-four": 24, "thirty": 30, "thirty-six": 36,
    "forty-eight": 48, "sixty": 60,
}


def is_null(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return True
    if isinstance(v, str) and v.strip().lower() in NULL_STRINGS:
        return True
    return False


def to_number(v: Any) -> float | int | None:
    if is_null(v) or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        s = str(v).strip()
        low = s.lower()
        if low in _WORD_NUMBERS:
            return _WORD_NUMBERS[low]
        s2 = s.replace("−", "-").replace("–", "-")
        m = _NUM_SPAN.search(s2)
        if not m:
            return None
        x = _parse_digits(m.group(0))
        if x is None:
            return None
        before = s2[:m.start()].rstrip(" $€£₹ ")
        after = s2[m.end():]
        neg = (before.endswith("-")
               or (before.endswith("(") and after.lstrip(" %").startswith(")"))
               or re.match(r"\s*-(?!\d)", after) is not None)      # 1,234- (accounting style)
        if neg:
            x = -x
        # scale words right after the number: "$1.2 million"
        rest = after[:12].lower()
        if re.match(r"\s*(million|mm\b|m\b)", rest):
            x *= 1_000_000
        elif re.match(r"\s*(billion|bn\b)", rest):
            x *= 1_000_000_000
        elif re.match(r"\s*(thousand|k\b)", rest):
            x *= 1_000
    if math.isnan(x) or math.isinf(x):
        return None
    if x.is_integer() and abs(x) < 1e15:
        return int(x)
    return x


_DEFAULT_A = dt.datetime(1900, 1, 1)
_DEFAULT_B = dt.datetime(1904, 2, 2)


def _parse_dt(s: str) -> tuple[dt.datetime | None, bool]:
    """Parse a date string. Returns (datetime, has_day)."""
    s = s.strip()
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)
    s = s.replace("^", "")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}([T ].*)?", s):
        try:
            return dt.datetime.fromisoformat(s[:10]), True
        except ValueError:
            pass
    try:
        a = dparser.parse(s, default=_DEFAULT_A, fuzzy=True, dayfirst=False)
        b = dparser.parse(s, default=_DEFAULT_B, fuzzy=True, dayfirst=False)
    except (ValueError, OverflowError, TypeError):
        return None, False
    if a.year != b.year:  # no year in the string -> not a usable date
        return None, False
    return a, a.day == b.day


def to_date(v: Any) -> str | None:
    if is_null(v) or isinstance(v, bool):
        return None
    if isinstance(v, dt.datetime):
        return v.date().isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, (int, float)):
        # Excel serial date
        if 20000 < v < 80000:
            return (dt.date(1899, 12, 30) + dt.timedelta(days=int(v))).isoformat()
        return None
    d, has_day = _parse_dt(str(v))
    if d is None:
        return None
    if not (1900 <= d.year <= 2200):
        return None
    return d.date().isoformat() if has_day else d.replace(day=1).date().isoformat()


def to_month(v: Any) -> str | None:
    if is_null(v) or isinstance(v, bool):
        return None
    if isinstance(v, str) and re.fullmatch(r"\s*\d{4}-\d{1,2}\s*", v):
        y, m = v.strip().split("-")
        return f"{int(y):04d}-{int(m):02d}"
    d = to_date(v)
    return d[:7] if d else None


def to_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if is_null(v):
        return None
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("true", "yes", "y", "t", "1"):
        return True
    if s in ("false", "no", "n", "f", "0", "none"):
        return False
    return None


def to_string(v: Any) -> str | float | int | None:
    if is_null(v):
        return None
    if isinstance(v, list):
        vals = [x for x in v if not is_null(x)]
        if not vals:
            return None
        v = "; ".join(str(x) for x in vals)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = re.sub(r"[ \t]+", " ", str(v)).strip()
    s = re.sub(r"\s*\n\s*", " ", s)
    if not s or s.lower() in NULL_STRINGS:
        return None
    # The contract forbids currency-formatted strings: such a value is really a number.
    if _CURRENCY_STR_RE.match(s):
        return to_number(s)
    return s


SCALAR_TYPES = ("string", "number", "integer", "percent", "date", "month", "year", "boolean")


def normalize_value(v: Any, ftype: str) -> Any:
    """Normalise one value for a field type ('number', 'date', 'list[date]', ...)."""
    if ftype.startswith("list"):
        inner = ftype[5:-1] if ftype.startswith("list[") else "string"
        if is_null(v):
            return None
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("["):
                try:
                    import json
                    v = json.loads(s)
                except ValueError:
                    v = [x for x in re.split(r";|\n", s) if x.strip()]
            else:
                v = [x for x in re.split(r";|\n", s) if x.strip()] if (";" in s or "\n" in s) else [s]
        if not isinstance(v, list):
            v = [v]
        out = [normalize_value(x, inner) for x in v]
        return out
    if ftype in ("number", "percent"):
        return to_number(v)
    if ftype == "year":
        if isinstance(v, str):
            s = re.sub(r"(?<=\d)\s+(?=\d)", "", v)  # forms print "19 93"
            m = re.search(r"\b(1[89]\d\d|2[01]\d\d)\b", s)
            return int(m.group(1)) if m else None
        n = to_number(v)
        return int(round(n)) if n is not None and 1800 <= n <= 2199 else None
    if ftype == "integer":
        n = to_number(v)
        return None if n is None else int(round(n))
    if ftype == "date":
        return to_date(v)
    if ftype == "month":
        return to_month(v)
    if ftype == "boolean":
        return to_bool(v)
    return to_string(v)


def values_equal(a: Any, b: Any, ftype: str = "string") -> bool:
    """Loose equality used to compare two extractions of the same field."""
    if is_null(a) and is_null(b):
        return True
    if isinstance(a, list) or isinstance(b, list):
        la = a if isinstance(a, list) else ([] if is_null(a) else [a])
        lb = b if isinstance(b, list) else ([] if is_null(b) else [b])
        if len(la) != len(lb):
            return False
        inner = ftype[5:-1] if ftype.startswith("list[") else "string"
        return all(values_equal(x, y, inner) for x, y in zip(la, lb))
    if is_null(a) or is_null(b):
        return False
    if isinstance(a, bool) or isinstance(b, bool) or ftype == "boolean":
        from_a, from_b = to_bool(a), to_bool(b)
        return from_a is not None and from_a == from_b
    na, nb = to_number(a) if not isinstance(a, bool) else None, to_number(b) if not isinstance(b, bool) else None
    if ftype in ("number", "integer", "percent", "year") or (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
    ):
        if na is None or nb is None:
            return False
        return abs(na - nb) <= max(0.01, abs(nb) * 0.005)
    if ftype in ("date", "month"):
        return str(a) == str(b)
    sa = re.sub(r"[^\w]+", " ", str(a).lower()).strip()
    sb = re.sub(r"[^\w]+", " ", str(b).lower()).strip()
    return sa == sb
