"""Field results and the final, contract-valid result object."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.pipeline.normalize import is_null, normalize_value
from app.pipeline.schema import Schema


@dataclass
class Cell:
    value: Any = None
    citation: str = ""
    confidence: float = 0.0
    pages: list[int] = field(default_factory=list)
    cells: list[str] = field(default_factory=list)


def make_citation(loc: str, snippet: str, max_len: int = 300) -> str:
    snippet = re.sub(r"\s+", " ", str(snippet or "")).strip()
    if len(snippet) > max_len:
        snippet = snippet[: max_len - 3].rstrip() + "..."
    return f"[{loc}] {snippet}".strip()


def finalize_cell(c: Cell | None, ftype: str) -> dict:
    c = c or Cell()
    v = normalize_value(c.value, ftype)
    if isinstance(v, list):
        v = [x for x in v]  # keep alignment (nulls inside lists are allowed)
        if not v:
            v = []
    null = v is None or (isinstance(v, list) and len(v) == 0)
    conf = float(c.confidence) if isinstance(c.confidence, (int, float)) else 0.5
    conf = round(min(1.0, max(0.0, conf)), 3)
    out: dict[str, Any] = {"value": v, "citation": "" if v is None else (c.citation or ""), "confidence": conf}
    if not null:
        pages = sorted({int(p) for p in c.pages if isinstance(p, int) or (isinstance(p, str) and p.isdigit())})
        pages = [p for p in pages if p >= 1]
        if pages:
            out["page_numbers"] = pages
        locs = [str(x) for x in c.cells if x]
        if locs:
            out["source_locations"] = list(dict.fromkeys(locs))
    return out


def build_result(rows: list[dict[str, Cell]], sch: Schema, metadata: dict) -> dict:
    entries = []
    for row in rows or [{}]:
        entry = {}
        for k, f in sch.fields.items():
            fc = finalize_cell(row.get(k), f.type)
            if fc["value"] is None and f.false_if_absent and row:
                fc = {"value": False, "citation": "[Rule] not stated in document; field list says false otherwise",
                      "confidence": max(fc["confidence"], 0.8)}
            if fc["value"] is None and f.zero_if_absent and row:
                # The field list defines absence as 0 (e.g. "Deposit held ... 0 if none").
                fc = {"value": 0, "citation": "[Rule] blank in document; field list says 0 if none",
                      "confidence": max(fc["confidence"], 0.8)}
            entry[k] = fc
        entries.append(entry)
    if not entries:
        entries = [{k: finalize_cell(None, f.type) for k, f in sch.fields.items()}]
    return {"entries": entries, "metadata": metadata}


_CURRENCY_STR_RE = re.compile(r"^[$€£₹]\s*[+-]?[\d,]+(\.\d+)?$|^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


def contract_errors(result: dict, sch: Schema) -> list[str]:
    """Same checks as tools/validate.py, run before we ever publish a result."""
    errs: list[str] = []
    entries = result.get("entries")
    if not isinstance(entries, list) or not entries:
        return ["entries must be a non-empty list"]
    allowed = {"value", "citation", "confidence", "page_numbers", "source_locations"}
    for i, e in enumerate(entries):
        for k in sch.fields:
            if k not in e:
                errs.append(f"entries[{i}].{k} missing")
        for k, fr in e.items():
            if k not in sch.fields:
                errs.append(f"entries[{i}].{k} not in schema")
                continue
            if set(fr) - allowed or not {"value", "citation", "confidence"} <= set(fr):
                errs.append(f"entries[{i}].{k} bad keys")
            v = fr.get("value")
            ok_scalar = lambda x: x is None or isinstance(x, (str, bool, int, float))  # noqa: E731
            if not (ok_scalar(v) or (isinstance(v, list) and all(ok_scalar(x) for x in v))):
                errs.append(f"entries[{i}].{k} bad value type")
            if isinstance(v, str) and _CURRENCY_STR_RE.match(v.strip()):
                errs.append(f"entries[{i}].{k} currency string")
            c = fr.get("confidence")
            if not isinstance(c, (int, float)) or isinstance(c, bool) or not 0 <= c <= 1:
                errs.append(f"entries[{i}].{k} bad confidence")
            if not isinstance(fr.get("citation"), str):
                errs.append(f"entries[{i}].{k} bad citation")
    meta = result.get("metadata", {})
    for k in ("model_calls", "tokens_in", "tokens_out", "latency_ms"):
        if not isinstance(meta.get(k), int) or meta[k] < 0:
            errs.append(f"metadata.{k} invalid")
    if not isinstance(meta.get("cost_usd"), (int, float)) or meta["cost_usd"] < 0:
        errs.append("metadata.cost_usd invalid")
    return errs[:50]


def is_empty_value(v: Any) -> bool:
    return is_null(v) or (isinstance(v, list) and not v)
