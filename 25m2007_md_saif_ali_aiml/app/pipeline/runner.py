"""End-to-end extraction for one document: parse -> OCR -> route -> verify -> contract result.

Routing depends only on the document and the field list, never on the field list's name:
  * field list without a primary field         -> single-entry extraction (extract_single)
  * primary field + spreadsheet / CSV           -> LLM plan + deterministic interpreter (table_grid)
                                                   (falls back to text-table extraction)
  * primary field + PDF / DOCX                  -> page-wise row extraction (table_text)

Status:
  SUCCESS  every field was attempted; fallbacks that still produced the data (a second model
           failing, a spreadsheet plan replaced by text extraction) are noted in warnings only
  PARTIAL  a valid result, but data may be missing (a page could not be read or OCR'd, an
           extraction chunk or the arbiter failed, the soft deadline was reached); unaffected
           fields are still returned
  FAILED   the file cannot be read at all (corrupt, encrypted, empty); the error says why.
           A run that cannot finish (hard deadline, queue wait past the limit, an unexpected bug)
           ends PARTIAL with every field null (null_outcome), never without output.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import logging
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.logging_setup import log
from app.pipeline import documents as docs_mod
from app.pipeline.documents import Document, UnreadableDocument, UnsupportedDocument, document_text
from app.pipeline.extract_single import extract_single
from app.pipeline.llm import UsageTracker, usage_var
from app.pipeline.ocr import ocr_document
from app.pipeline.output import Cell, build_result, contract_errors
from app.pipeline.schema import Schema, compile_schema, parse_schema
from app.pipeline.table_grid import extract_grid_table
from app.pipeline.table_text import extract_text_table

logger = logging.getLogger("runner")

_pool: cf.ProcessPoolExecutor | None = None


def _get_pool() -> cf.ProcessPoolExecutor:
    global _pool
    if _pool is None:
        n = get_settings().parse_processes or min(4, os.cpu_count() or 2)
        _pool = cf.ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"))
    return _pool


async def parse_in_pool(path: Path, kind: str | None, timeout: float | None = None) -> Document:
    if timeout is None:
        # Large workbooks parse at ~3k rows/s: scale the limit with size (300 s + 12 s/MB, <= 900 s),
        # still well inside the 1200 s soft deadline.
        timeout = min(900.0, 300.0 + 12.0 * path.stat().st_size / 1e6)
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(_get_pool(), docs_mod.parse_document, str(path), kind, get_settings().ocr_dpi)
    try:
        return await asyncio.wait_for(fut, timeout=timeout)
    except cf.process.BrokenProcessPool as exc:
        global _pool
        _pool = None  # rebuild next time (a parser crashed hard, e.g. malformed file)
        raise UnreadableDocument(f"parser crashed: {exc}") from exc


@dataclass
class JobOutcome:
    status: str                      # SUCCESS | PARTIAL | FAILED
    result: dict | None = None
    error: dict | None = None
    warnings: list[str] = field(default_factory=list)


class StageTracker:
    def __init__(self, cb=None):
        self.cb = cb

    async def set(self, stage: str) -> None:
        if self.cb:
            try:
                await self.cb(stage)
            except Exception:  # noqa: BLE001 - progress reporting must never fail a job
                pass


async def run_extraction(path: Path, schema_raw: Any, *, kind: str | None = None,
                         started_at: float | None = None, on_stage=None,
                         soft_deadline_s: float | None = None) -> JobOutcome:
    s = get_settings()
    t0 = started_at or time.time()
    mono0 = time.monotonic() - (time.time() - t0)
    soft = soft_deadline_s if soft_deadline_s is not None else s.job_soft_deadline_s
    deadline = mono0 + soft
    tracker = UsageTracker()
    token = usage_var.set(tracker)
    stage = StageTracker(on_stage)
    warnings: list[str] = []
    try:
        try:
            sch = parse_schema(schema_raw)
        except ValueError as exc:
            return JobOutcome("FAILED", error={"code": "BAD_SCHEMA", "message": str(exc)})

        await stage.set("PARSING")
        try:
            doc = await parse_in_pool(path, kind)
        except (UnreadableDocument, UnsupportedDocument) as exc:
            return JobOutcome("FAILED", error={"code": "DOCUMENT_UNREADABLE", "message": str(exc)})
        except asyncio.TimeoutError:
            return JobOutcome("FAILED", error={"code": "PARSE_TIMEOUT", "message": "parsing took too long"})
        warnings.extend(doc.warnings)

        n_ocr = sum(1 for p in doc.pages if p.needs_ocr)
        await stage.set("OCR" if n_ocr else "PREPARING")
        _, ocr_warn = await asyncio.gather(compile_schema(sch), ocr_document(doc, deadline))
        warnings.extend(ocr_warn)
        log(logger, logging.INFO, "document ready", kind=doc.kind, pages=len(doc.pages), sheets=len(doc.sheets),
            ocr_pages=n_ocr, schema=sch.name, table=sch.is_table)

        await stage.set("EXTRACTING")
        tier_stats: dict = {}
        rows: list[dict[str, Cell]]
        if not sch.is_table:
            rows = [await extract_single(doc, sch, deadline=deadline, warnings=warnings, stats=tier_stats)]
        else:
            rows = await _extract_table(doc, sch, deadline, warnings)

        await stage.set("FINALIZING")
        meta = tracker.as_metadata()
        meta["latency_ms"] = int((time.time() - t0) * 1000)
        meta["pipeline"] = {
            "route": "single" if not sch.is_table else ("grid" if doc.is_grid else "text_table"),
            "document_kind": doc.kind, "pages": len(doc.pages), "ocr_pages": n_ocr,
            "llm_cache_hits": tracker.cache_hits, "llm_failures": tracker.failures,
            "cost_usd_if_uncached": round(tracker.cost_usd + tracker.cached_cost_usd, 6),
            "field_tiers": tier_stats or None,
            "warnings": warnings[:20],
        }
        result = build_result(rows, sch, meta)
        errs = contract_errors(result, sch)
        if errs:
            log(logger, logging.ERROR, "result failed contract check", errors=errs[:10])
            return JobOutcome("FAILED", error={"code": "CONTRACT_VIOLATION", "message": "; ".join(errs[:5])})
        status = "PARTIAL" if any(is_degrading(w) for w in warnings) else "SUCCESS"
        return JobOutcome(status, result=result, warnings=warnings)
    finally:
        usage_var.reset(token)


def null_outcome(schema_raw: Any, reason: str, started_at: float | None = None) -> JobOutcome:
    """A contract-valid result with every field null, for a run that could not finish (hard
    deadline, an unexpected bug). Valid output with nothing guessed beats no output: the job is
    PARTIAL, the reason is in metadata.pipeline.warnings and the traceback is in the logs.
    Returns FAILED only if even the field list is unusable."""
    try:
        sch = parse_schema(schema_raw)
    except ValueError as exc:
        return JobOutcome("FAILED", error={"code": "BAD_SCHEMA", "message": str(exc)})
    meta = {"model_calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0,
            "latency_ms": int((time.time() - (started_at or time.time())) * 1000),
            "pipeline": {"warnings": [reason], "note": "run did not finish; usage of the interrupted run is not recorded"}}
    result = build_result([{}], sch, meta)
    if contract_errors(result, sch):
        return JobOutcome("FAILED", error={"code": "INTERNAL_ERROR", "message": reason[:500]})
    return JobOutcome("PARTIAL", result=result, warnings=[reason])


# Warnings that only record a fallback which still produced the data. They are reported in
# metadata.pipeline.warnings but do not make the job PARTIAL. Everything else (a page that could
# not be read or OCR'd, a failed extraction chunk or arbiter, the deadline) means data may be missing.
_INFO_WARNINGS = (
    "one extractor failed",              # the other extractor + review still covered every field
    "second opinion failed",             # first reader's answers kept; only the cross-check is missing
    "second row extraction failed",      # primary rows kept; only the cross-check is missing
    "spreadsheet plan unusable",         # fell back to text-table extraction
    "table plan accepted with problems", # rows produced; problems listed for the reader
)


def is_degrading(warning: str) -> bool:
    w = warning.lower()
    return not any(w.startswith(p) or f": {p}" in w for p in _INFO_WARNINGS)


async def _extract_table(doc: Document, sch: Schema, deadline: float, warnings: list[str]) -> list[dict[str, Cell]]:
    rows: list[dict[str, Cell]] = []
    doc_cells: dict[str, Cell] = {}
    got = None
    if doc.is_grid:
        got = await extract_grid_table(doc, sch, deadline=deadline, warnings=warnings)
        if got is None or not got[0]:
            warnings.append("spreadsheet plan unusable; fell back to text-table extraction")
            got = None
    if got is None:
        if doc.is_grid:
            # Render sheets as pseudo-pages of ~60 rows so the page-wise extractor can work.
            doc = _grid_as_pages(doc)
        got = await extract_text_table(doc, sch, deadline=deadline, warnings=warnings)
    rows, doc_cells = got
    # doc-level fields the table step did not produce
    missing = [f for f in sch.doc_fields() if f.key not in doc_cells]
    if missing:
        extra = await extract_single(_head(doc), sch, fields=missing, deadline=deadline, warnings=warnings)
        doc_cells.update(extra)
    if not rows:
        rows = [{}]
        warnings.append("no table rows found")
    for r in rows:
        for k, c in doc_cells.items():
            r[k] = c
    return rows


def _head(doc: Document) -> Document:
    if doc.is_grid:
        return doc
    return Document(kind=doc.kind, filename=doc.filename, pages=doc.pages[:3])


def _grid_as_pages(doc: Document, rows_per_page: int = 60) -> Document:
    from app.pipeline.documents import Page, render_sheet_rows

    pages = []
    n = 1
    for sh in doc.sheets:
        for r0 in range(1, sh.n_rows + 1, rows_per_page):
            txt = render_sheet_rows(sh, r0, r0 + rows_per_page - 1)
            if txt.strip():
                pages.append(Page(number=n, text=f"[Sheet {sh.name}]\n{txt}", source="text"))
                n += 1
    return Document(kind="pdf", filename=doc.filename, pages=pages)


__all__ = ["run_extraction", "JobOutcome", "document_text"]
