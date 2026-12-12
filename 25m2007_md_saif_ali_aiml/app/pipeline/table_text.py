"""Table extraction from paginated text (digital PDFs, OCR'd scans, DOCX).

* Document-level fields (property, report year, ...) come from the single-entry extractor run
  on the first pages.
* Rows are transcribed page by page, concurrently, by a cheap model in a compact columnar JSON
  format (cuts output tokens ~3x vs. per-cell objects). Each call sees the tail of the previous
  page and the head of the next page so wrapped cells that cross a page break stay whole, and
  emits only rows that START on its page, so nothing is duplicated.
* Every cell is verified against the page text (numbers must be present, strings must be
  found). Pages with unsupported cells or failing arithmetic checks are re-read by a model
  from another provider, and cell by cell the grounded reading wins; when neither reading is
  supported, the cell becomes null.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from app.config import get_settings
from app.logging_setup import log
from app.pipeline.documents import Document, Page
from app.pipeline.extract_single import extract_single
from app.pipeline.llm import LLMError, chat_json
from app.pipeline.normalize import is_null, normalize_value, to_number, values_equal
from app.pipeline.output import Cell, make_citation
from app.pipeline.schema import FieldSpec, Schema
from app.pipeline.verify import CalcError, number_grounded, quote_score, safe_eval

logger = logging.getLogger("table_text")

ROWS_SYSTEM = """You transcribe the rows of a table from one page of a document into JSON for an automated system that is scored on exact correctness.

Rules:
- Output one row per table record defined by the field list (the primary field identifies a record). Skip column headers, section headers, blank lines, and total/subtotal lines unless the field list says they are records.
- Only output records whose primary field appears on the CURRENT PAGE. The previous/next page excerpts are context only: use them to finish text that wraps across the page break, or to know the section a record falls under.
- Copy values exactly. Numbers as JSON numbers: no $ or thousands separators, negative numbers negative (parentheses mean negative), percentages as the printed number (-46.78 for "-46.78%"). Dates YYYY-MM-DD. Text exactly as printed, with wrapped lines joined by single spaces.
- A cell that is empty, "N/A" or "-" on the page is null (unless the field says otherwise). Never invent values.
- Fields marked [may need calculation] can be computed from the same row.

Answer: {"columns": [<field keys in the given order>], "rows": [[...values in column order...], ...]}"""


def _page_context(pages: list[Page], i: int, n_lines: int = 18) -> tuple[str, str]:
    prev = pages[i - 1].text.splitlines()[-n_lines:] if i > 0 else []
    nxt = pages[i + 1].text.splitlines()[:n_lines] if i + 1 < len(pages) else []
    return "\n".join(prev), "\n".join(nxt)


async def _rows_for_page(pages: list[Page], i: int, fields: list[FieldSpec], sch: Schema,
                         models: list[str], deadline, task: str) -> list[dict]:
    p = pages[i]
    prev, nxt = _page_context(pages, i)
    keys = [f.key for f in fields]
    fl = "\n".join(f.prompt_line() + (" [PRIMARY]" if f.primary else "") for f in fields)
    user = (f"FIELD LIST '{sch.name}': {sch.description}\nColumns to output (in this order):\n{fl}\n\n"
            f"--- END OF PREVIOUS PAGE (context only) ---\n{prev or '(none)'}\n\n"
            f"=== CURRENT PAGE {p.number} ===\n{p.text}\n=== END OF CURRENT PAGE ===\n\n"
            f"--- START OF NEXT PAGE (context only) ---\n{nxt or '(none)'}")

    def validate(data):
        if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
            raise ValueError("no rows list")

    est_rows = max(5, p.text.count("\n") // 2)
    res = await chat_json([{"role": "system", "content": ROWS_SYSTEM}, {"role": "user", "content": user}],
                          models, max_tokens=min(16000, 400 + est_rows * len(keys) * 12), task=task,
                          validate=validate, deadline=deadline)
    cols = res.data.get("columns") or keys
    out = []
    for r in res.data["rows"]:
        if isinstance(r, dict):
            row = {k: r.get(k) for k in keys}
        elif isinstance(r, list):
            row = {c: (r[j] if j < len(r) else None) for j, c in enumerate(cols) if c in keys}
        else:
            continue
        row["_page"] = p.number
        out.append(row)
    return out


def _cell_supported(v: Any, f: FieldSpec, text: str) -> bool:
    if is_null(v):
        return True
    nv = normalize_value(v, f.type)
    if nv is None:
        return False
    if f.type in ("number", "integer", "percent", "year") and not f.computed:
        x = to_number(nv)
        return x is not None and (x == 0 or number_grounded(x, text))
    if f.type == "string":
        return quote_score(str(nv), text) >= 0.85
    return True


def _row_checks_ok(row: dict, checks: list[str]) -> bool:
    names = {k: to_number(v) if not isinstance(v, bool) else None for k, v in row.items() if not k.startswith("_")}
    for c in checks:
        try:
            if safe_eval(c, names) is False:
                return False
        except CalcError:
            continue
    return True


def _context_text(pages: list[Page], i: int) -> str:
    prev, nxt = _page_context(pages, i)
    return f"{prev}\n{pages[i].text}\n{nxt}"


async def _page_rows_verified(pages, i, fields, sch, deadline, warnings) -> list[dict]:
    s = get_settings()
    text = _context_text(pages, i)
    prim = sch.primary
    try:
        rows_a = await _rows_for_page(pages, i, fields, sch, s.model_extract_a, deadline, f"rows_p{pages[i].number}_a")
    except LLMError as exc:
        rows_a = None
        warnings.append(f"page {pages[i].number}: primary row extraction failed ({exc})")

    def bad_cells(rows):
        n = 0
        for r in rows:
            for f in fields:
                if not _cell_supported(r.get(f.key), f, text):
                    n += 1
            if sch.row_checks and not _row_checks_ok(r, sch.row_checks):
                n += 1
        return n

    if rows_a is not None and bad_cells(rows_a) == 0:
        for r in rows_a:
            r["_conf"] = 0.93
        return rows_a

    # second opinion from another provider
    try:
        rows_b = await _rows_for_page(pages, i, fields, sch, s.model_extract_b, deadline, f"rows_p{pages[i].number}_b")
    except LLMError as exc:
        rows_b = None
        warnings.append(f"page {pages[i].number}: second row extraction failed ({exc})")
    if rows_a is None and rows_b is None:
        return []
    if rows_a is None or rows_b is None:
        rows = rows_a or rows_b or []
        for r in rows:
            for f in fields:
                if not _cell_supported(r.get(f.key), f, text):
                    r[f.key] = None
            r["_conf"] = 0.75
        return rows

    def key_of(r):
        return normalize_value(r.get(prim), "string") if prim else None

    idx_b = {key_of(r): r for r in rows_b}
    merged: list[dict] = []
    for ra in rows_a:
        rb = idx_b.pop(key_of(ra), None)
        row = {"_page": ra["_page"]}
        for f in fields:
            va, vb = ra.get(f.key), (rb.get(f.key) if rb else None)
            sa, sb = _cell_supported(va, f, text), (_cell_supported(vb, f, text) if rb else False)
            if rb is not None and values_equal(normalize_value(va, f.type), normalize_value(vb, f.type), f.type):
                row[f.key] = va if sa or not sb else vb
            elif sa and not is_null(va) and (not sb or is_null(vb)):
                row[f.key] = va
            elif sb and not is_null(vb):
                row[f.key] = vb
            elif sa:
                row[f.key] = va
            else:
                row[f.key] = None
        row["_conf"] = 0.85 if rb is not None else 0.7
        merged.append(row)
    # rows only B found: keep if their primary value is on the page
    for k, rb in idx_b.items():
        if k and quote_score(str(k), pages[i].text) >= 0.99:
            for f in fields:
                if not _cell_supported(rb.get(f.key), f, text):
                    rb[f.key] = None
            rb["_conf"] = 0.7
            merged.append(rb)
    return merged


async def extract_text_table(doc: Document, sch: Schema, deadline=None,
                             warnings: list[str] | None = None) -> tuple[list[dict[str, Cell]], dict[str, Cell]]:
    warnings = warnings if warnings is not None else []
    pages = [p for p in doc.pages if p.text.strip()]
    if not pages:
        warnings.append("no readable text")
        return [], {}
    row_fields = sch.row_fields()
    doc_fields = sch.doc_fields()

    async def doc_part():
        if not doc_fields:
            return {}
        head = Document(kind=doc.kind, filename=doc.filename, pages=pages[:3] + ([pages[-1]] if len(pages) > 3 else []))
        return await extract_single(head, sch, fields=doc_fields, deadline=deadline, warnings=warnings)

    async def rows_part():
        sem = asyncio.Semaphore(8)

        async def one(i):
            async with sem:
                return await _page_rows_verified(pages, i, row_fields, sch, deadline, warnings)

        return await asyncio.gather(*(one(i) for i in range(len(pages))))

    doc_cells, per_page = await asyncio.gather(doc_part(), rows_part())

    prim = sch.primary
    seen: dict[Any, dict] = {}
    ordered: list[dict] = []
    for rows in per_page:
        for r in rows:
            k = normalize_value(r.get(prim), "string") if prim else None
            if prim and k is None:
                continue
            if prim and k in seen:
                old = seen[k]
                if sum(not is_null(r.get(f.key)) for f in row_fields) > sum(not is_null(old.get(f.key)) for f in row_fields):
                    old.update(r)
                continue
            seen[k] = r
            ordered.append(r)

    out_rows: list[dict[str, Cell]] = []
    page_text = {p.number: p.text for p in pages}
    for r in ordered:
        pg = r.get("_page")
        lines = page_text.get(pg, "").splitlines()
        key = str(r.get(prim) or "")
        anchor = next((ln.strip() for ln in lines if key and key in ln), "")
        cells: dict[str, Cell] = {}
        for f in row_fields:
            v = r.get(f.key)
            if is_null(v):
                cells[f.key] = Cell(value=None, confidence=0.8)
                continue
            snippet = anchor if f.type != "string" or not anchor or str(v)[:20] in anchor else str(v)
            cells[f.key] = Cell(value=v, citation=make_citation(f"Page {pg}", snippet or str(v)),
                                confidence=r.get("_conf", 0.85), pages=[pg] if pg else [])
        out_rows.append(cells)
    log(logger, logging.INFO, "text table extracted", rows=len(out_rows), pages=len(pages))
    return out_rows, doc_cells
