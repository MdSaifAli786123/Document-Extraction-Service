"""Table extraction from spreadsheets / CSV: "LLM plans, code executes".

Sending a 3,000-row rent roll through a model row by row is slow, expensive and invites
transcription errors. Instead a model reads a compact preview of the workbook and writes a JSON
*extraction plan* (which rows are records, which column feeds which field, how child rows of a
block are aggregated, where section headers are). A small interpreter applies the plan to every
row, so values are copied exactly and every value carries its cell reference.

The plan is then checked: rows found, primary keys unique, types plausible, and arithmetic row
checks (e.g. rent + other charges == total). If checks fail the model gets the evidence and
repairs the plan (max 2 rounds). Fields that need judgement rather than copying (e.g. a
Revenue/Expense/Other category) use a `classify` op, answered by one batched cheap call.

Plan format (JSON):
{
  "tables": [{
     "sheet": "Report1", "first_row": 8, "last_row": null,
     "record": {"all": [cond...], "none": [cond...]},
     "stop":   [cond...],                       # optional: stop scanning at the first match
     "section": {"all": [cond...], "value_col": "B"},   # optional section header rows
     "block": true,                            # record row + following non-record rows
     "fields": {"<key>": op, ...}
  }],
  "doc_fields": {"<key>": {"value": ..., "cell": "Sheet!A3"}},
  "checks": ["monthly_rent + monthly_other_charges == monthly_total_charges"]
}
cond: {"col":"A","regex":"..."} | {"col":"A","nonempty":true} | {"col":"A","empty":true}
      | {"col":"A","numeric":true} | {"any_numeric":"C:N"} | {"no_numeric":"C:N"}
op:   {"op":"cell","col":"A","default":0} | {"op":"block_first","col":"L"}
      | {"op":"block_sum","value_col":"I","label_col":"H","include":"regex","exclude":"regex","default":0}
      | {"op":"block_lookup","label_col":"G","label":"regex","value_col":"I"}
      | {"op":"count_nonzero","cols":"C:N"} | {"op":"sum","cols":"C:N"}
      | {"op":"section"} | {"op":"classify","labels":[...],"inputs":["k1","k2"],"instruction":"..."}
      | {"op":"expr","expr":"a - b"} | {"op":"const","value":...} | {"op":"null"}
      optional on cell ops: "regex": "pattern with (group)" to cut a substring;
      "default": value used when the cell is empty (e.g. 0 when the field says "0 if none")
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings
from app.logging_setup import log
from app.pipeline.documents import Document, Sheet, col_index, col_letter, fmt_cell, render_sheet_rows
from app.pipeline.llm import LLMError, chat_json
from app.pipeline.normalize import is_null, normalize_value, to_number, values_equal
from app.pipeline.output import Cell, make_citation
from app.pipeline.schema import FieldSpec, Schema
from app.pipeline.verify import CalcError, quote_score, safe_eval

logger = logging.getLogger("table_grid")


class PlanError(Exception):
    pass


# --------------------------------------------------------------------------- preview

def _sheet_preview(sheet: Sheet, head: int = 45, tail: int = 25, mid: int = 15) -> str:
    n = sheet.n_rows
    parts = [f"### Sheet '{sheet.name}' - {n} rows x {sheet.n_cols} cols (columns A..{col_letter(max(1, sheet.n_cols))})"
             + (" [hidden]" if sheet.hidden else "")]
    if sheet.merged:
        parts.append("Merged ranges: " + ", ".join(sheet.merged[:30]))
    if n <= head + tail + mid + 10:
        parts.append(render_sheet_rows(sheet, 1, n))
    else:
        parts.append(render_sheet_rows(sheet, 1, head))
        m0 = n // 2
        parts.append(f"... (rows {head + 1}-{m0 - 1} omitted) ...")
        parts.append(render_sheet_rows(sheet, m0, m0 + mid))
        parts.append(f"... (rows {m0 + mid + 1}-{n - tail} omitted) ...")
        parts.append(render_sheet_rows(sheet, n - tail + 1, n))
    return "\n".join(parts)


def workbook_preview(doc: Document, max_chars: int = 60000) -> str:
    out = []
    for s in doc.sheets:
        out.append(_sheet_preview(s))
    text = "\n\n".join(out)
    return text[:max_chars]


# --------------------------------------------------------------------------- interpreter

def _cols(spec: str) -> list[int]:
    spec = str(spec).replace(" ", "")
    out: list[int] = []
    for part in spec.split(","):
        if ":" in part:
            a, b = part.split(":", 1)
            ia, ib = col_index(a), col_index(b)
            out.extend(range(min(ia, ib), max(ia, ib) + 1))
        elif part:
            out.append(col_index(part))
    return out


def _is_num(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    if isinstance(v, str):
        s = v.strip()
        return bool(re.fullmatch(r"\(?-?\$?\s*[\d,]*\.?\d+\)?%?", s)) and any(ch.isdigit() for ch in s)
    return False


def _nonempty(v: Any) -> bool:
    return v is not None and not (isinstance(v, str) and not v.strip())


@dataclass
class _Ctx:
    sheet: Sheet
    regex_cache: dict = field(default_factory=dict)

    def rx(self, pattern: str):
        r = self.regex_cache.get(pattern)
        if r is None:
            try:
                r = re.compile(pattern)
            except re.error as exc:
                raise PlanError(f"bad regex {pattern!r}: {exc}") from exc
            self.regex_cache[pattern] = r
        return r


def _cond(ctx: _Ctx, r: int, c: dict) -> bool:
    s = ctx.sheet
    if "any_numeric" in c:
        return any(_is_num(s.cell(r, j)) for j in _cols(c["any_numeric"]))
    if "no_numeric" in c:
        return not any(_is_num(s.cell(r, j)) for j in _cols(c["no_numeric"]))
    if "all_empty" in c:
        return not any(_nonempty(s.cell(r, j)) for j in _cols(c["all_empty"]))
    col = c.get("col")
    if not col:
        raise PlanError(f"condition without col: {c}")
    v = s.cell(r, col_index(col))
    if c.get("nonempty"):
        if not _nonempty(v):
            return False
    if c.get("empty"):
        if _nonempty(v):
            return False
    if c.get("numeric"):
        if not _is_num(v):
            return False
    if "regex" in c:
        if v is None:
            return False
        if not ctx.rx(c["regex"]).search(fmt_cell(v)):
            return False
    if "not_regex" in c:
        if v is not None and ctx.rx(c["not_regex"]).search(fmt_cell(v)):
            return False
    return True


def _match(ctx: _Ctx, r: int, spec: Any) -> bool:
    if spec is None:
        return False
    if isinstance(spec, list):
        return all(_cond(ctx, r, c) for c in spec)
    if isinstance(spec, dict):
        if "all" in spec or "none" in spec or "any" in spec:
            if "all" in spec and not all(_cond(ctx, r, c) for c in spec["all"]):
                return False
            if "any" in spec and spec["any"] and not any(_cond(ctx, r, c) for c in spec["any"]):
                return False
            if "none" in spec and any(_cond(ctx, r, c) for c in spec["none"]):
                return False
            return True
        return _cond(ctx, r, spec)
    return False


def _ref(sheet: Sheet, r: int, c: int) -> str:
    return f"{sheet.name}!{col_letter(c)}{r}"


def _cut(ctx: _Ctx, v: Any, op: dict) -> Any:
    pat = op.get("regex")
    if pat and v is not None:
        m = ctx.rx(pat).search(fmt_cell(v))
        if not m:
            return None
        return (m.group(1) if m.groups() else m.group(0)).strip()
    if isinstance(v, str):
        return v.strip()
    return v


def _eval_op(ctx: _Ctx, op: dict, rec_row: int, block: list[int], section: tuple[Any, str] | None):
    """Returns (value, [cell refs])."""
    s = ctx.sheet
    kind = op.get("op")
    if kind == "cell":
        c = col_index(op["col"])
        v = s.cell(rec_row, c)
        if not _nonempty(v):
            return op.get("default"), []
        return _cut(ctx, v, op), [_ref(s, rec_row, c)]
    if kind == "block_first":
        c = col_index(op["col"])
        for r in block:
            v = s.cell(r, c)
            if _nonempty(v):
                return _cut(ctx, v, op), [_ref(s, r, c)]
        return op.get("default"), []
    if kind in ("block_sum", "block_count"):
        vc = col_index(op["value_col"]) if kind == "block_sum" else None
        lc = col_index(op["label_col"]) if op.get("label_col") else None
        inc = ctx.rx(op["include"]) if op.get("include") else None
        exc = ctx.rx(op["exclude"]) if op.get("exclude") else None
        total, refs, n = 0.0, [], 0
        for r in block:
            if lc is not None:
                lab = s.cell(r, lc)
                if not _nonempty(lab):
                    continue
                t = fmt_cell(lab)
                if inc and not inc.search(t):
                    continue
                if exc and exc.search(t):
                    continue
            if kind == "block_count":
                n += 1
                continue
            v = s.cell(r, vc)
            x = to_number(v) if _nonempty(v) else None
            if x is None:
                continue
            total += x
            n += 1
            refs.append(_ref(s, r, vc))
        if kind == "block_count":
            return n, []
        if n == 0:
            return op.get("default", 0), []
        return round(total, 6), refs
    if kind == "block_lookup":
        lc, vc = col_index(op["label_col"]), col_index(op["value_col"])
        rx = ctx.rx(op["label"])
        for r in block:
            lab = s.cell(r, lc)
            if _nonempty(lab) and rx.search(fmt_cell(lab)):
                v = s.cell(r, vc)
                return v, [_ref(s, r, vc)]
        return op.get("default"), []
    if kind in ("count_nonzero", "sum"):
        cols = _cols(op["cols"])
        vals = [(c, to_number(s.cell(rec_row, c))) for c in cols]
        if kind == "count_nonzero":
            return sum(1 for _, x in vals if x not in (None, 0)), [_ref(s, rec_row, cols[0]) + ":" + col_letter(cols[-1]) + str(rec_row)]
        nums = [x for _, x in vals if x is not None]
        return (round(sum(nums), 6) if nums else None), [_ref(s, rec_row, c) for c, x in vals if x is not None]
    if kind == "section":
        if section is None:
            return None, []
        return section[0], [section[1]]
    if kind == "const":
        return op.get("value"), []
    if kind in ("null", "classify", "expr"):
        return None, []
    raise PlanError(f"unknown op {kind!r}")


@dataclass
class GridRow:
    values: dict[str, Any]
    refs: dict[str, list[str]]
    sheet: str
    row: int


def run_plan(doc: Document, plan: dict, sch: Schema) -> list[GridRow]:
    tables = plan.get("tables")
    if not isinstance(tables, list) or not tables:
        raise PlanError("plan has no tables")
    sheets = {s.name: s for s in doc.sheets}
    row_keys = [f.key for f in sch.row_fields()]
    out: list[GridRow] = []
    for t in tables:
        sheet = sheets.get(t.get("sheet")) or (doc.sheets[0] if len(doc.sheets) == 1 else None)
        if sheet is None:
            raise PlanError(f"sheet {t.get('sheet')!r} not found; sheets are {list(sheets)}")
        ctx = _Ctx(sheet)
        fields = t.get("fields") or {}
        first = int(t.get("first_row") or 1)
        last = int(t.get("last_row") or sheet.n_rows)
        last = min(last, sheet.n_rows)
        record_spec = t.get("record")
        if not record_spec:
            raise PlanError("table has no record rule")
        section = None
        sec_spec = t.get("section")
        sec_col = col_index(sec_spec["value_col"]) if sec_spec and sec_spec.get("value_col") else None
        use_block = bool(t.get("block"))
        r = first
        rec_rows: list[int] = []
        sec_at: dict[int, tuple | None] = {}
        stop_rows: set[int] = set()
        while r <= last:
            if t.get("stop") and _match(ctx, r, t["stop"]):
                stop_rows.add(r)
                break
            if _match(ctx, r, record_spec):
                rec_rows.append(r)
                sec_at[r] = section
            elif sec_spec and _match(ctx, r, sec_spec):
                v = sheet.cell(r, sec_col) if sec_col else None
                if _nonempty(v):
                    section = (fmt_cell(v).strip(), _ref(sheet, r, sec_col))
            r += 1
        end = r - 1 if stop_rows else last
        for i, rr in enumerate(rec_rows):
            if use_block:
                # record row + following rows up to the next record (or the end of the table)
                nxt = rec_rows[i + 1] if i + 1 < len(rec_rows) else end + 1
                block = list(range(rr, nxt))
            else:
                block = [rr]
            vals: dict[str, Any] = {}
            refs: dict[str, list[str]] = {}
            for k in row_keys:
                op = fields.get(k)
                if not isinstance(op, dict):
                    vals[k], refs[k] = None, []
                    continue
                v, rf = _eval_op(ctx, op, rr, block, sec_at.get(rr))
                vals[k], refs[k] = v, rf
            out.append(GridRow(values=vals, refs=refs, sheet=sheet.name, row=rr))
    return out


def _apply_exprs(rows: list[GridRow], plan_fields: dict, sch: Schema) -> None:
    exprs = {k: op["expr"] for k, op in plan_fields.items() if isinstance(op, dict) and op.get("op") == "expr" and op.get("expr")}
    if not exprs:
        return
    for gr in rows:
        names = {k: (to_number(v) if not isinstance(v, bool) else None) for k, v in gr.values.items()}
        for k, e in exprs.items():
            if k not in sch.fields:
                continue
            try:
                v = safe_eval(e, names)
                gr.values[k] = round(v, 6) if isinstance(v, float) else v
            except CalcError:
                gr.values[k] = None


def _merged_fields(plan: dict) -> dict:
    merged: dict = {}
    for t in plan.get("tables", []):
        for k, op in (t.get("fields") or {}).items():
            merged.setdefault(k, op)
    return merged


# --------------------------------------------------------------------------- validation

@dataclass
class PlanReport:
    n_rows: int
    problems: list[str]
    check_pass: float
    failing_examples: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems


def evaluate_rows(rows: list[GridRow], sch: Schema, checks: list[str]) -> PlanReport:
    problems: list[str] = []
    prim = sch.primary
    if not rows:
        return PlanReport(0, ["no record rows matched the record rule"], 0.0, [])
    if prim:
        keys = [normalize_value(r.values.get(prim), "string") for r in rows]
        empty = sum(1 for k in keys if k is None)
        if empty:
            problems.append(f"{empty} rows have an empty primary field '{prim}'")
        first_at: dict = {}
        dup_refs: list[str] = []
        for k, r in zip(keys, rows):
            if k is None:
                continue
            if k in first_at:
                dup_refs.append(f"{k!r} at {r.sheet}!row {r.row} (first at row {first_at[k]})")
            else:
                first_at[k] = r.row
        if dup_refs:
            problems.append(
                f"{len(dup_refs)} rows repeat a primary value already seen, e.g. {dup_refs[:5]}. Each record must "
                "appear once: the later rows probably belong to a different section (summary, future residents, "
                "another listing); stop the table before it or exclude it.")
    for f in sch.row_fields():
        if f.type in ("number", "integer", "percent"):
            raw = [r.values.get(f.key) for r in rows]
            bad = [v for v in raw if v is not None and not isinstance(v, bool) and to_number(v) is None]
            if len(bad) > max(1, len(rows) // 20):
                problems.append(f"field '{f.key}' expects numbers but got values like {bad[:3]}")
    # arithmetic checks
    total, passed, failing = 0, 0, []
    for gr in rows:
        names = {k: to_number(v) if not isinstance(v, bool) else None for k, v in gr.values.items()}
        for c in checks:
            try:
                res = safe_eval(c, names)
            except CalcError:
                continue
            total += 1
            if res is True:
                passed += 1
            elif len(failing) < 6:
                failing.append(f"row {gr.sheet}!{gr.row}: check `{c}` failed with "
                               + json.dumps({k: gr.values.get(k) for k in re.findall(r"[A-Za-z_]\w*", c) if k in gr.values}, default=str))
    rate = passed / total if total else 1.0
    if total and rate < 0.97:
        problems.append(f"row checks pass on only {rate:.0%} of rows")
    return PlanReport(len(rows), problems, rate, failing)


# --------------------------------------------------------------------------- LLM planning

PLAN_SYSTEM = """You write extraction plans for spreadsheets. A program (not you) will apply your plan to every row of the workbook, so the plan must be exact and general: it must work for all rows, including the ones you cannot see in the preview.

""" + __doc__.split("Plan format (JSON):", 1)[1] + """
Guidelines:
- Cell values are shown as `R<row> | A=... | B=...`; empty cells are omitted. Columns are Excel letters, rows are 1-based.
- `record` must select exactly the rows that are table rows for the field list (one entry per row). Use regexes on identifier columns and numeric tests; exclude header, section, blank, total/subtotal and summary rows UNLESS the field list says such rows count.
- Stop before summary/report sections below the table with `stop` (or `last_row`).
- When one logical record spans several physical rows (e.g. a unit line followed by charge lines), set "block": true; the block is the record row plus all following non-record rows up to the next record. Note the record row itself can carry the first child line.
- `section`: rows that are headers for the rows below them (e.g. a label with no amounts); `value_col` is where the header text is.
- Fields that are the same for the whole document go in `doc_fields` with the exact value (already formatted as the field asks) and the cell it came from; use null when absent.
- Use `classify` only for fields that need judgement (a category from a fixed set of labels); give the labels and which other field keys to use as inputs plus a precise instruction.
- Use `expr` for row fields computed from other row fields.
- `checks`: arithmetic relations between numeric row fields that must hold on every row (they are used to validate your plan), e.g. "a + b == c". Only include relations that are certain.
- Every row field of the field list must appear in `fields` (use {"op":"null"} if the document truly does not have it).
Return only the JSON plan."""


def _plan_user(doc: Document, sch: Schema, feedback: str | None, prev_plan: dict | None) -> str:
    fl = "\n".join(f.prompt_line() + (" [PRIMARY: identifies a row]" if f.primary else "")
                   + (" [document-level]" if f.scope == "document" else "") for f in sch.fields.values())
    parts = [f"FIELD LIST '{sch.name}': {sch.description}\n{fl}",
             f"WORKBOOK PREVIEW:\n{workbook_preview(doc)}"]
    if prev_plan is not None:
        parts.append(f"YOUR PREVIOUS PLAN:\n{json.dumps(prev_plan)}")
    if feedback:
        parts.append(f"PROBLEMS FOUND WHEN RUNNING IT:\n{feedback}\nReturn a corrected full plan.")
    return "\n\n".join(parts)


async def _request_plan(doc: Document, sch: Schema, deadline, models: list[str], feedback=None, prev=None,
                        tag: str = "grid_plan"):
    def validate(data):
        if not isinstance(data, dict) or not isinstance(data.get("tables"), list) or not data["tables"]:
            raise ValueError("plan needs a non-empty tables list")

    res = await chat_json(
        [{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": _plan_user(doc, sch, feedback, prev)}],
        models, max_tokens=8000, task=tag, validate=validate, deadline=deadline,
    )
    return res


CLASSIFY_SYSTEM = """You label rows of a financial table. For each item choose exactly one label from the allowed list, following the instruction. Answer JSON: {"labels": {"<id>": "<label>", ...}}"""


async def _classify(rows: list[GridRow], key: str, op: dict, deadline) -> None:
    s = get_settings()
    labels = [str(x) for x in op.get("labels") or []]
    inputs = op.get("inputs") or []
    if not labels:
        return
    uniq: dict[str, list[GridRow]] = {}
    for gr in rows:
        item = {k: gr.values.get(k) for k in inputs}
        uniq.setdefault(json.dumps(item, default=str, sort_keys=True), []).append(gr)
    items = list(uniq.items())
    for start in range(0, len(items), 150):
        chunk = items[start:start + 150]
        listing = "\n".join(f'{i}: {k}' for i, (k, _) in enumerate(chunk, start))
        user = (f"Allowed labels: {labels}\nInstruction: {op.get('instruction', '')}\n\nItems (id: fields):\n{listing}")

        def validate(data):
            if not isinstance(data, dict) or not isinstance(data.get("labels"), dict):
                raise ValueError("no labels")

        try:
            res = await chat_json([{"role": "system", "content": CLASSIFY_SYSTEM}, {"role": "user", "content": user}],
                                  s.model_cheap, max_tokens=40 * len(chunk) + 200, task=f"classify_{key}",
                                  validate=validate, deadline=deadline)
        except LLMError as exc:
            log(logger, logging.WARNING, "classification failed", field=key, error=str(exc)[:200])
            continue
        lab = res.data["labels"]
        lower = {l.lower(): l for l in labels}
        for i, (_, grs) in enumerate(chunk, start):
            v = lab.get(str(i))
            v = lower.get(str(v).strip().lower()) if v is not None else None
            for gr in grs:
                gr.values[key] = v


def _doc_field_cells(plan: dict, doc: Document, sch: Schema) -> dict[str, Cell]:
    out: dict[str, Cell] = {}
    dfs = plan.get("doc_fields") or {}
    sheets = {s.name: s for s in doc.sheets}
    for f in sch.doc_fields():
        d = dfs.get(f.key)
        if not isinstance(d, dict):
            out[f.key] = Cell(value=None, confidence=0.5)
            continue
        v = normalize_value(d.get("value"), f.type)
        ref = str(d.get("cell") or "")
        cell_text = ""
        m = re.match(r"^(?:'?(.+?)'?!)?\$?([A-Z]+)\$?(\d+)$", ref.strip())
        if m:
            sh = sheets.get(m.group(1)) if m.group(1) else doc.sheets[0]
            if sh is None and doc.sheets:
                sh = doc.sheets[0]
            if sh is not None:
                cell_text = fmt_cell(sh.cell(int(m.group(3)), col_index(m.group(2))))
                ref = f"{sh.name}!{m.group(2)}{m.group(3)}"
        if v is None:
            out[f.key] = Cell(value=None, confidence=0.7)
            continue
        support = quote_score(str(d.get("value")), cell_text) if cell_text else 0.0
        if f.type in ("date", "month", "number", "integer", "year", "percent") and cell_text:
            support = max(support, 0.8)  # reformatted values rarely match the raw cell text
        conf = 0.95 if support >= 0.8 else (0.8 if cell_text else 0.6)
        out[f.key] = Cell(value=v, citation=make_citation(ref or "Sheet", cell_text or d.get("value")),
                          confidence=conf, cells=[ref] if m else [])
    return out


@dataclass
class _Attempt:
    plan: dict
    rows: list[GridRow]
    report: PlanReport
    model: str

    @property
    def rank(self) -> tuple:
        return (0 if self.report.problems else 1, self.report.check_pass, self.report.n_rows)


def _execute(doc: Document, sch: Schema, plan: dict) -> tuple[list[GridRow], PlanReport]:
    rows = run_plan(doc, plan, sch)
    _apply_exprs(rows, _merged_fields(plan), sch)
    plan_checks = [c for c in (plan.get("checks") or []) if isinstance(c, str)]
    return rows, evaluate_rows(rows, sch, list(sch.row_checks) + plan_checks)


def _feedback(att, error: str | None = None) -> str:
    if error:
        return f"The plan could not be executed: {error}"
    rep, rows = att.report, att.rows
    sample = rows[:3] + rows[-2:] if rows else []
    return ("\n".join(f"- {p}" for p in rep.problems)
            + ("\nFailing rows:\n" + "\n".join(rep.failing_examples) if rep.failing_examples else "")
            + f"\nRows produced: {rep.n_rows}. Sample output rows: "
            + json.dumps([{"_row": f"{g.sheet}!{g.row}", **g.values} for g in sample], default=str)[:4000])


async def _plan_rounds(doc, sch, models: list[str], deadline, rounds: int, tag: str,
                       feedback: str | None = None, prev: dict | None = None):
    """Ask `models` for a plan, run it, and let the same model repair it up to `rounds-1` times."""
    best = None
    plan = prev
    for attempt in range(rounds):
        try:
            res = await _request_plan(doc, sch, deadline, models, feedback, plan, tag)
        except LLMError as exc:
            log(logger, logging.WARNING, "planner failed", planner=tag, error=str(exc)[:200])
            break
        plan = res.data
        try:
            rows, report = _execute(doc, sch, plan)
        except (PlanError, ValueError, KeyError, TypeError, IndexError) as exc:
            feedback = _feedback(None, str(exc))
            log(logger, logging.WARNING, "plan execution error", planner=tag, attempt=attempt, error=str(exc)[:300])
            continue
        att = _Attempt(plan, rows, report, res.model)
        log(logger, logging.INFO, "plan executed", planner=tag, model=res.model, attempt=attempt,
            rows=report.n_rows, problems=report.problems, check_pass=round(report.check_pass, 3))
        if best is None or att.rank > best.rank:
            best = att
        if report.ok:
            break
        feedback = _feedback(att)
    return best


def _agreement(a, b, sch: Schema) -> float:
    """Share of row-field cells on which two executed plans produce the same value."""
    prim = sch.primary
    if not prim or not a.rows or not b.rows:
        return 0.0

    def index(att):
        return {normalize_value(g.values.get(prim), "string"): g.values for g in att.rows}

    ia, ib = index(a), index(b)
    keys = set(ia) | set(ib)
    judged = {k for k, op in _merged_fields(a.plan).items() if isinstance(op, dict) and op.get("op") == "classify"}
    fields = [f for f in sch.row_fields() if f.key not in judged]
    total = agree = 0
    for k in keys:
        ra, rb = ia.get(k), ib.get(k)
        for f in fields:
            total += 1
            if ra is not None and rb is not None and values_equal(
                    normalize_value(ra.get(f.key), f.type), normalize_value(rb.get(f.key), f.type), f.type):
                agree += 1
    return agree / total if total else 0.0


async def extract_grid_table(doc: Document, sch: Schema, deadline=None,
                             warnings: list[str] | None = None) -> tuple[list[dict[str, Cell]], dict[str, Cell]] | None:
    """Returns (rows, doc_cells) or None when no usable plan could be produced.

    Two cheap planners from different providers write plans independently and both plans are
    executed. If both pass validation and produce the same rows, the plan is accepted (two
    independent readings of the layout agree). Otherwise the strong model plans, seeing the
    problems found, and the best-validated plan wins. Cheap models alone are not trusted: in our
    tests a cheap planner produced plans that passed every automatic check and were still wrong.
    """
    s = get_settings()
    warnings = warnings if warnings is not None else []
    a, b = await asyncio.gather(
        _plan_rounds(doc, sch, s.model_plan_a, deadline, 2, "plan_a"),
        _plan_rounds(doc, sch, s.model_plan_b, deadline, 2, "plan_b"),
    )
    chosen = None
    agreement = 0.0
    if a and b and a.report.ok and b.report.ok:
        agreement = _agreement(a, b, sch)
        log(logger, logging.INFO, "cheap planners compared", agreement=round(agreement, 4))
        if agreement >= 0.995:
            chosen = a
    if chosen is None:
        cands = [x for x in (a, b) if x is not None]
        seed = max(cands, key=lambda x: x.rank) if cands else None
        if seed is not None and seed.report.ok:
            fb = (f"Two independent plans disagree on {100 * (1 - agreement):.1f}% of the cells. Check the column "
                  "mapping and record rule carefully against the preview and return the correct plan.")
        else:
            fb = _feedback(seed) if seed else None
        strong = await _plan_rounds(doc, sch, s.model_strong, deadline, 2, "plan_strong", fb,
                                    seed.plan if seed else None)
        cands = [x for x in (strong, a, b) if x is not None]
        if not cands:
            warnings.append("table planning failed with every model")
            return None
        # prefer the strong plan when it validates; otherwise the best-validated candidate
        chosen = strong if strong is not None and strong.report.ok else max(cands, key=lambda x: x.rank)
    plan, rows, report = chosen.plan, chosen.rows, chosen.report
    if report.problems:
        warnings.append("table plan accepted with problems: " + "; ".join(p[:200] for p in report.problems))
    if sch.primary:
        # Safety net: one entry per primary value; the first occurrence is the main table.
        seen_keys: set = set()
        deduped = []
        for gr in rows:
            k = normalize_value(gr.values.get(sch.primary), "string")
            if k is not None and k in seen_keys:
                continue
            seen_keys.add(k)
            deduped.append(gr)
        rows = deduped
    # judgement fields
    for k, op in _merged_fields(plan).items():
        if isinstance(op, dict) and op.get("op") == "classify" and k in sch.fields:
            await _classify(rows, k, op, deadline)
    base_conf = (0.98 if agreement >= 0.995 else 0.95) if report.ok else (0.8 if report.check_pass >= 0.8 else 0.6)
    out_rows: list[dict[str, Cell]] = []
    plan_fields = _merged_fields(plan)
    for gr in rows:
        cells: dict[str, Cell] = {}
        for f in sch.row_fields():
            v = gr.values.get(f.key)
            refs = gr.refs.get(f.key, [])
            op = plan_fields.get(f.key) or {}
            conf = base_conf if op.get("op") not in ("classify",) else min(base_conf, 0.85)
            if is_null(v):
                cells[f.key] = Cell(value=None, confidence=conf * 0.9)
                continue
            loc = refs[0] if refs else f"{gr.sheet}!R{gr.row}"
            snippet = fmt_cell(v) if op.get("op") in ("cell", "block_first", "block_lookup") else (
                f"{op.get('op')} -> {fmt_cell(v)}")
            cells[f.key] = Cell(value=v, citation=make_citation(loc, snippet), confidence=conf,
                                cells=[x for x in refs if ":" not in x][:20])
        out_rows.append(cells)
    doc_cells = _doc_field_cells(plan, doc, sch)
    return out_rows, doc_cells
