"""Single-entry extraction (no primary field): leases, OMs, loan summaries, ...

Strategy ("cheap ensemble, strong arbiter"):
  1. Two cheap models from different providers extract every field independently, each giving a
     value, a verbatim quote, its page/cell, and an arithmetic expression for calculated values.
  2. Fields where both agree are accepted. Fields where they disagree (incl. value vs null) go to
     a strong model, which sees both candidates with their evidence and decides, null allowed.
  3. Calculated values are evaluated by us from the expression; curated derivations (term months,
     schedule totals, per-RSF rents) override model arithmetic.
  4. Every value is checked against the source: quote found? number present? That evidence sets
     the confidence, and weak, ungrounded values become null (a wrong value costs more than null).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from app.logging_setup import log
from app.pipeline.derive import run_derivation
from app.pipeline.documents import Document, document_text
from app.pipeline.llm import LLMError, chat_json
from app.pipeline.normalize import is_null, normalize_value, to_number, values_equal
from app.pipeline.output import Cell, make_citation
from app.pipeline.schema import FieldSpec, Schema
from app.pipeline.verify import CalcError, number_grounded, quote_score, safe_eval

logger = logging.getLogger("extract_single")

MAX_DOC_CHARS = 420_000  # ~105k tokens; larger documents are narrowed to relevant pages

SYSTEM = """You are a meticulous commercial real estate document abstractor. You extract field values from ONE document for an automated system whose output is scored for exact correctness.

Rules:
1. Use only what the document says. Never infer from market norms, never guess. If a value is not stated in the document (and cannot be computed from figures the document states, when the field allows computation), return null. A wrong value is much worse than null.
2. For every field return:
   - "value": the value, already in the requested type. Numbers as JSON numbers (no $, no commas; negative numbers negative). Dates as "YYYY-MM-DD". Months as "YYYY-MM". Percentages as the number printed (5.25 for "5.25%"). Booleans true/false. Lists as JSON arrays. Strings trimmed.
   - "quote": a short verbatim snippet (max ~200 characters) copied exactly from the document that supports the value. Empty string when value is null.
   - "loc": where the quote is: the page number from the "=== [Page N] ===" marker (e.g. 3), or the cell like "Sheet1!B7" for spreadsheets.
   - "calc": ONLY when the value had to be calculated: an arithmetic expression using numbers from the document, e.g. "2845*19" or "(1932*12+1990*12)". For a list of calculated numbers give a list of expressions. Otherwise omit or null.
   - "confidence": 0.0-1.0, your probability that the value is exactly right.
3. Handwritten, amended or later provisions govern over earlier printed ones (e.g. a struck-through amount replaced by a handwritten one: use the handwritten one). A later rider or amendment governs over the main lease body.
4. Read definitions carefully: a field asking for one thing (e.g. execution date) must not be filled with a related but different thing (e.g. commencement date).
5. Text marked [struck: ...] was crossed out and is NOT in force. Text marked [handwritten: ...] was written by hand and IS in force.
6. Buildings are often named by their street address (e.g. "1201 Third Avenue", "One Market Plaza"). When the document names the property that way, the address-style name IS the property/building name: return it without city, state or ZIP rather than null.
7. Options are stand-alone choices. A right to terminate (or renew, expand, purchase) that exists only as a remedy for an event or a landlord action (casualty/fire damage, condemnation, relocation by the landlord, landlord default) is NOT an early-termination (or renewal, expansion, purchase) option. Only a clause that lets the party end or extend the lease by its own choice (usually with notice and often a fee) counts.

Answer with a JSON object: {"fields": {"<key>": {"value": ..., "quote": "...", "loc": ..., "calc": ..., "confidence": ...}, ...}} containing every requested key."""

ARBITER_SYSTEM = """You are the senior reviewer in a commercial real estate document abstraction pipeline. Two junior extractors disagreed on some fields. For each disputed field, read the document and decide the correct value yourself: pick one candidate, give a different value, or return null if the document does not state it. A wrong value is much worse than null; never guess.

Same output rules as the extractors: value already typed (numbers as JSON numbers, dates YYYY-MM-DD, lists as arrays), "quote" verbatim from the document, "loc" page number or cell, "calc" expression when you computed it, "confidence" 0-1, plus a one-sentence "reason".
Buildings are often named by their street address; such a name is a valid property/building name (without city, state or ZIP).
A right to terminate that exists only as a remedy for an event or landlord action (casualty, condemnation, relocation, landlord default) is not an early-termination option; only a stand-alone right to end the lease by choice counts. The same applies to renewal, expansion and purchase options.
Answer: {"fields": {"<key>": {"value": ..., "quote": "...", "loc": ..., "calc": ..., "confidence": ..., "reason": "..."}}}"""


@dataclass
class Candidate:
    value: Any = None
    quote: str = ""
    loc: Any = None
    calc: Any = None
    confidence: float = 0.5
    model: str = ""


def _field_block(fields: list[FieldSpec]) -> str:
    return "\n".join(f.prompt_line() for f in fields)


def _select_text(doc: Document, fields: list[FieldSpec], budget: int = MAX_DOC_CHARS) -> str:
    """Whole document if it fits; otherwise the pages most related to the requested fields."""
    full = document_text(doc)
    if len(full) <= budget or doc.is_grid:
        return full[: budget * 2] if doc.is_grid else full
    terms = set()
    for f in fields:
        for w in re.findall(r"[a-zA-Z]{4,}", f"{f.name} {f.description}"):
            terms.add(w.lower())
    scored = []
    for p in doc.pages:
        t = p.text.lower()
        scored.append((sum(t.count(w) for w in terms) / (1 + len(t) / 3000), p))
    keep, used = set(), 0
    for p in doc.pages[:3]:  # first pages hold the parties / summary
        keep.add(p.number)
        used += len(p.text)
    for score, p in sorted(scored, key=lambda x: -x[0]):
        if used + len(p.text) > budget:
            continue
        keep.add(p.number)
        used += len(p.text)
    return "\n\n".join(f"=== [Page {p.number}] ===\n{p.text}" for p in doc.pages if p.number in keep and p.text.strip())


def _parse_candidates(data: dict, fields: list[FieldSpec], model: str) -> dict[str, Candidate]:
    out: dict[str, Candidate] = {}
    raw = data.get("fields", data) if isinstance(data, dict) else {}
    for f in fields:
        r = raw.get(f.key)
        if not isinstance(r, dict):
            out[f.key] = Candidate(value=r if not isinstance(r, dict) else None, model=model, confidence=0.4)
            continue
        conf = r.get("confidence", 0.5)
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 0.5
        out[f.key] = Candidate(value=r.get("value"), quote=str(r.get("quote") or ""), loc=r.get("loc", r.get("page")),
                               calc=r.get("calc"), confidence=max(0.0, min(1.0, conf)), model=model)
    return out


def _apply_calc(c: Candidate, f: FieldSpec) -> None:
    """Replace model arithmetic by our own evaluation of its expression."""
    if c.calc in (None, "", []):
        return
    try:
        if isinstance(c.calc, list) and f.is_list:
            vals = [safe_eval(str(e)) for e in c.calc]
            if all(isinstance(v, (int, float)) for v in vals):
                c.value = [round(v, 2) for v in vals]
        elif isinstance(c.calc, str) and not f.is_list and f.type in ("number", "integer", "percent", "year"):
            v = safe_eval(c.calc)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                c.value = int(round(v)) if f.type in ("integer", "year") else round(v, 2)
    except CalcError:
        pass


def _norm(c: Candidate, f: FieldSpec) -> Any:
    v = normalize_value(c.value, f.type)
    if isinstance(v, list) and not v:
        return None
    return v


def _loc_page(loc: Any) -> int | None:
    if isinstance(loc, int):
        return loc
    if isinstance(loc, str):
        m = re.search(r"(\d+)", loc) if "!" not in loc else None
        return int(m.group(1)) if m else None
    if isinstance(loc, list) and loc:
        return _loc_page(loc[0])
    return None


def _evidence(c: Candidate, f: FieldSpec, doc: Document, full_text: str) -> float:
    """0..1 support for a candidate in the source text."""
    v = _norm(c, f)
    if v is None:
        return 1.0
    page_text = full_text
    pg = _loc_page(c.loc)
    if pg and not doc.is_grid:
        for p in doc.pages:
            if p.number == pg:
                page_text = p.text
                break
    qs = quote_score(c.quote, page_text) if c.quote else 0.0
    if qs < 0.8 and c.quote:
        qs = max(qs, quote_score(c.quote, full_text) * 0.9)
    # Numeric values should appear in the quote/doc unless they were calculated.
    if f.type in ("number", "integer", "percent") and not f.is_list and not c.calc:
        x = to_number(v)
        if x is not None and x != 0 and not number_grounded(x, c.quote or "") and not number_grounded(x, page_text):
            if f.computed:
                return min(qs, 0.6)
            return min(qs, 0.3)
    return qs


FIELDS_PER_CALL = 25


async def _extract(doc_text: str, fields: list[FieldSpec], models: list[str], kind: str, deadline, task: str):
    """One extraction pass. Very large field lists are split into concurrent groups so no single
    answer approaches the output-token limit (a truncated answer would lose every field)."""
    if len(fields) > FIELDS_PER_CALL + 5:
        groups = [fields[i:i + FIELDS_PER_CALL] for i in range(0, len(fields), FIELDS_PER_CALL)]
        parts = await asyncio.gather(*(_extract_once(doc_text, g, models, kind, deadline, f"{task}_g{j}")
                                       for j, g in enumerate(groups)))
        merged: dict[str, Candidate] = {}
        for part in parts:
            merged.update(part)
        return merged
    return await _extract_once(doc_text, fields, models, kind, deadline, task)


async def _extract_once(doc_text: str, fields: list[FieldSpec], models: list[str], kind: str, deadline, task: str):
    s = get_settings()
    loc_hint = "cell like Sheet1!B7" if kind in ("xlsx", "csv") else "page number"
    user = (f"DOCUMENT:\n{doc_text}\n\n=== END OF DOCUMENT ===\n\n"
            f"Extract these fields (loc = {loc_hint}):\n{_field_block(fields)}")
    keys = [f.key for f in fields]

    def validate(data):
        fl = data.get("fields") if isinstance(data, dict) else None
        if not isinstance(fl, dict):
            raise ValueError("no fields object")
        missing = [k for k in keys if k not in fl]
        if len(missing) > max(2, len(keys) // 4):
            raise ValueError(f"missing {len(missing)} fields")

    out_budget = min(16000, 1000 + 320 * len(fields))
    res = await chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                          models, max_tokens=out_budget, task=task, validate=validate, deadline=deadline)
    _ = s
    return _parse_candidates(res.data, fields, res.model)


async def _arbitrate(doc_text: str, fields: list[FieldSpec], ca: dict, cb: dict, kind: str, deadline):
    s = get_settings()
    lines = []
    for f in fields:
        a, b = ca.get(f.key, Candidate()), cb.get(f.key, Candidate())
        lines.append(json.dumps({
            "key": f.key, "definition": f.prompt_line()[2:],
            "candidate_1": {"value": a.value, "quote": a.quote, "loc": a.loc, "calc": a.calc},
            "candidate_2": {"value": b.value, "quote": b.quote, "loc": b.loc, "calc": b.calc},
        }, default=str))
    user = (f"DOCUMENT:\n{doc_text}\n\n=== END OF DOCUMENT ===\n\nDisputed fields (one JSON per line):\n"
            + "\n".join(lines))

    def validate(data):
        if not isinstance(data, dict) or not isinstance(data.get("fields"), dict):
            raise ValueError("no fields object")

    res = await chat_json([{"role": "system", "content": ARBITER_SYSTEM}, {"role": "user", "content": user}],
                          s.model_strong, max_tokens=min(16000, 800 + 300 * len(fields)), task="arbiter",
                          validate=validate, deadline=deadline)
    return _parse_candidates(res.data, fields, res.model)


def _to_cell(c: Candidate, f: FieldSpec, doc: Document, conf: float) -> Cell:
    v = _norm(c, f)
    if v is None:
        return Cell(value=[] if f.is_list and c.value == [] else None, confidence=round(conf, 3))
    cell = Cell(value=v, confidence=round(conf, 3))
    loc = c.loc
    if doc.is_grid:
        ref = str(loc) if loc else ""
        if ref and "!" not in ref and doc.sheets:
            ref = f"{doc.sheets[0].name}!{ref}"
        cell.citation = make_citation(ref or "Sheet", c.quote)
        if ref and re.match(r".+![A-Z]+\d+$", ref):
            cell.cells = [ref]
    else:
        pg = _loc_page(loc)
        cell.citation = make_citation(f"Page {pg}" if pg else "Document", c.quote)
        if pg:
            cell.pages = [pg]
    return cell


# --------------------------------------------------------------------------- doubt & agreement

_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "by", "with", "as", "at", "be", "is", "are",
         "any", "such", "all", "this", "that", "which", "shall", "will", "hereof", "thereof", "its", "per"}


_NEGATIONS = {"not", "no", "without", "never", "none", "nor", "unless", "except"}


def _tokens(v: Any) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", str(v).lower())
            if w not in _STOP and (len(w) > 1 or w.isdigit())}


def _absent_default(f: FieldSpec) -> Any:
    """What absence means for this field according to its own description."""
    if f.false_if_absent:
        return False
    if f.zero_if_absent:
        return 0
    return None


def _canon(c: Candidate | None, f: FieldSpec) -> Any:
    if c is None:
        return None
    v = _norm(c, f)
    return _absent_default(f) if v is None else v


def _is_phrase(v: Any) -> bool:
    return isinstance(v, str) and len(_tokens(v)) >= 5


def _agree(a: Candidate, b: Candidate, f: FieldSpec) -> bool:
    """Same answer? Absence semantics applied; long phrases compared by meaning-bearing words."""
    va, vb = _canon(a, f), _canon(b, f)
    if values_equal(va, vb, f.type):
        return True
    if f.type == "string" and _is_phrase(va) and _is_phrase(vb):
        ta, tb = _tokens(va), _tokens(vb)
        if (ta & _NEGATIONS) != (tb & _NEGATIONS):
            return False  # "not unreasonably withheld" vs "may be withheld": opposite meaning
        # every number must match: same words with different amounts are different answers
        if {t for t in ta if t[0].isdigit()} != {t for t in tb if t[0].isdigit()}:
            return False
        inter = len(ta & tb)
        return inter / min(len(ta), len(tb)) >= 0.7 and inter / max(len(ta), len(tb)) >= 0.5
    return False


def _verbatim_score(c: Candidate, f: FieldSpec, full_text: str) -> float:
    """Prefer the candidate whose own value text is found in the document (graders favour verbatim)."""
    v = _norm(c, f)
    if not isinstance(v, str):
        return 0.0
    return quote_score(v, full_text)


def _doubt(c: Candidate, f: FieldSpec, doc: Document, full_text: str) -> tuple[float, list[str]]:
    """How doubtful is one model's answer, judged from evidence we can check ourselves."""
    reasons: list[str] = []
    d = 0.0
    v = _norm(c, f)
    if f.hard:
        d += 0.6
        reasons.append("hard field")
    if v is None:
        if c.value not in (None, "", [], "null") and not (isinstance(c.value, list) and not c.value):
            d += 1.0
            reasons.append("value did not parse as the field type")
        elif c.confidence < 0.8:
            d += 0.6
            reasons.append("unsure it is absent")
        return d, reasons
    ev = _evidence(c, f, doc, full_text)
    if ev < 0.8:
        d += 0.6
        reasons.append(f"weak evidence {ev:.2f}")
    if c.confidence < 0.8:
        d += 0.4
        reasons.append(f"low self-confidence {c.confidence:.2f}")
    if f.computed and not c.calc and f.type in ("number", "integer", "percent"):
        d += 0.3
        reasons.append("computed without an expression")
    return d, reasons


DOUBT_THRESHOLD = 0.6


def _resolve_pair(fields, ra, rb, doc, full_text, gated: bool, stats: dict):
    """Combine two extractions. Returns (final cells, disputed fields)."""
    final: dict[str, Cell] = {}
    disputed: list[FieldSpec] = []
    for f in fields:
        a, b = ra[f.key], rb[f.key]
        if not gated:  # original ensemble rule: exact agreement or the arbiter
            va, vb = _norm(a, f), _norm(b, f)
            if values_equal(va, vb, f.type):
                ea, eb = _evidence(a, f, doc, full_text), _evidence(b, f, doc, full_text)
                best = a if ea >= eb else b
                conf = 0.9 if va is None else (0.97 if max(ea, eb) >= 0.8 else (0.85 if max(ea, eb) >= 0.5 else 0.7))
                final[f.key] = _to_cell(best, f, doc, conf)
                stats["cheap_agree"] = stats.get("cheap_agree", 0) + 1
            else:
                disputed.append(f)
            continue
        ea, eb = _evidence(a, f, doc, full_text), _evidence(b, f, doc, full_text)
        va, vb = _canon(a, f), _canon(b, f)
        if _agree(a, b, f):
            if va is not None and max(ea, eb) < 0.4 and f.hard and not f.computed:
                disputed.append(f)          # both agree, but nothing in the document supports it
                stats["agree_but_unsupported"] = stats.get("agree_but_unsupported", 0) + 1
                continue
            if f.hard and min(a.confidence, b.confidence) < 0.75:
                # Judgement call where one reader is unsure: agreement alone is not evidence
                # (both cheap models read a relocation clause as a termination option).
                disputed.append(f)
                stats["agree_but_unsure"] = stats.get("agree_but_unsure", 0) + 1
                continue
            best = max((a, b), key=lambda x: (_evidence(x, f, doc, full_text) >= 0.8,
                                              -len(str(_norm(x, f) or "")) if f.type == "string" else 0,
                                              _evidence(x, f, doc, full_text)))
            conf = 0.9 if va is None else (0.97 if max(ea, eb) >= 0.8 else (0.85 if max(ea, eb) >= 0.5 else 0.7))
            # Calibration (sample set): every wrong answer that had 0.97 was a long phrase on which
            # the readers agreed in meaning but not word for word, and exact wording is what is scored.
            if not values_equal(va, vb, f.type):
                conf = min(conf, 0.8)
            elif _is_phrase(va):
                conf = min(conf, 0.88)
            cell = _to_cell(best, f, doc, conf)
            if cell.value is None and va is not None:  # absence default (false / 0) agreed on
                cell = Cell(value=va, citation="[Rule] not provided in the document; field list defines absence",
                            confidence=0.85)
            final[f.key] = cell
            stats["cheap_agree"] = stats.get("cheap_agree", 0) + 1
            continue
        # Disagreement: settle it with evidence when the field is not a judgement call.
        if not f.hard:
            ga = va is not None and ea >= 0.9
            gb = vb is not None and eb >= 0.9
            if ga != gb:
                win, ev = (a, ea) if ga else (b, eb)
                lose_ev = eb if ga else ea
                if lose_ev < 0.5:
                    final[f.key] = _to_cell(win, f, doc, 0.85)
                    stats["evidence_resolved"] = stats.get("evidence_resolved", 0) + 1
                    continue
        disputed.append(f)
    return final, disputed


async def _arbitrate_into(final, disputed, ra, rb, doc, doc_text, full_text, deadline, warnings, stats):
    if not disputed:
        return
    log(logger, logging.INFO, "fields sent to arbiter", fields=[f.key for f in disputed])
    stats["strong"] = stats.get("strong", 0) + len(disputed)
    arb = None
    try:
        arb = await _arbitrate(_arbiter_context(doc, disputed, ra, rb or {}, doc_text),
                               disputed, ra, rb or {}, doc.kind, deadline)
    except LLMError as exc:
        warnings.append(f"arbiter failed on {len(disputed)} fields: {exc}")
    for f in disputed:
        if arb and f.key in arb:
            c = arb[f.key]
            _apply_calc(c, f)
            ev = _evidence(c, f, doc, full_text)
            v = _norm(c, f)
            if v is None:
                final[f.key] = _to_cell(c, f, doc, 0.75)
                continue
            # A field reached the arbiter because the cheap readers disagreed or were unsure, so
            # its answer is never reported as certain as an agreed one.
            conf = min(c.confidence, 0.9) * (1.0 if ev >= 0.8 else (0.85 if ev >= 0.5 else 0.6))
            # Null discipline: an unsupported low-confidence answer is dropped.
            final[f.key] = Cell(value=None, confidence=0.5) if conf < 0.35 else _to_cell(c, f, doc, conf)
        else:
            # No arbiter: keep the better-grounded candidate only if it is well supported.
            cands = [x for x in (ra.get(f.key), (rb or {}).get(f.key)) if x is not None]
            best = max(cands, key=lambda x: (_evidence(x, f, doc, full_text) if _norm(x, f) is not None else 0,
                                             x.confidence))
            ev = _evidence(best, f, doc, full_text)
            if _norm(best, f) is not None and ev >= 0.8 and best.confidence >= 0.7:
                final[f.key] = _to_cell(best, f, doc, 0.6)
            else:
                final[f.key] = Cell(value=None, confidence=0.4)


async def extract_single(doc: Document, sch: Schema, fields: list[FieldSpec] | None = None,
                         deadline: float | None = None, warnings: list[str] | None = None,
                         stats: dict | None = None) -> dict[str, Cell]:
    """Extract one value per field. Returns {key: Cell}.

    EXTRACT_STRATEGY selects how much model effort each field gets (see DESIGN.md for the experiment):
      ensemble - two cheap models on every field, strong arbiter on any exact disagreement
      gated    - two cheap models; doubt judged from evidence before paying for the strong model
      cascade  - one cheap model; a second only on doubtful fields; strong model only on remaining doubt
    """
    s = get_settings()
    warnings = warnings if warnings is not None else []
    stats = stats if stats is not None else {}
    fields = fields or list(sch.fields.values())
    doc_text = _select_text(doc, fields)
    full_text = document_text(doc)
    if not doc_text.strip():
        warnings.append("document has no readable text")
        return {f.key: Cell(value=None, confidence=0.3) for f in fields}
    strategy = s.extract_strategy
    stats["strategy"] = strategy
    stats["fields"] = stats.get("fields", 0) + len(fields)

    if strategy == "cascade":
        try:
            ra = await _extract(doc_text, fields, s.model_extract_a, doc.kind, deadline, "extract_a")
        except LLMError:
            ra = None
        if ra is None:
            try:
                ra = await _extract(doc_text, fields, s.model_extract_b, doc.kind, deadline, "extract_b")
            except LLMError as exc:
                warnings.append(f"extraction failed: {exc}")
                return {f.key: Cell(value=None, confidence=0.0) for f in fields}
        for f in fields:
            _apply_calc(ra[f.key], f)
        final: dict[str, Cell] = {}
        doubtful: list[FieldSpec] = []
        for f in fields:
            d, why = _doubt(ra[f.key], f, doc, full_text)
            if d >= DOUBT_THRESHOLD:
                doubtful.append(f)
            else:
                c = ra[f.key]
                v = _canon(c, f)
                cell = _to_cell(c, f, doc, 0.92 if _norm(c, f) is not None else 0.85)
                if cell.value is None and v is not None:
                    cell = Cell(value=v, citation="[Rule] not provided in the document; field list defines absence",
                                confidence=0.85)
                final[f.key] = cell
        stats["tier1_accepted"] = stats.get("tier1_accepted", 0) + len(final)
        if doubtful:
            ctx = _arbiter_context(doc, doubtful, ra, {}, doc_text)
            try:
                rb = await _extract(ctx, doubtful, s.model_extract_b, doc.kind, deadline, "extract_b_doubtful")
            except LLMError as exc:
                warnings.append(f"second opinion failed: {exc}")
                rb = None
            if rb is not None:
                for f in doubtful:
                    _apply_calc(rb[f.key], f)
                part, disputed = _resolve_pair(doubtful, {f.key: ra[f.key] for f in doubtful}, rb, doc, full_text,
                                               True, stats)
                final.update(part)
            else:
                disputed = doubtful
            await _arbitrate_into(final, disputed, ra, rb or {}, doc, doc_text, full_text, deadline, warnings, stats)
        apply_derivations(final, sch, full_text)
        return final

    ra, rb = await asyncio.gather(
        _extract(doc_text, fields, s.model_extract_a, doc.kind, deadline, "extract_a"),
        _extract(doc_text, fields, s.model_extract_b, doc.kind, deadline, "extract_b"),
        return_exceptions=True,
    )
    if isinstance(ra, Exception) and isinstance(rb, Exception):
        log(logger, logging.WARNING, "both extractors failed; trying strong model", error=str(ra)[:200])
        try:
            ra = await _extract(doc_text, fields, s.model_strong, doc.kind, deadline, "extract_strong")
        except LLMError as exc:
            warnings.append(f"extraction failed: {exc}")
            return {f.key: Cell(value=None, confidence=0.0) for f in fields}
        rb = None
    elif isinstance(ra, Exception) or isinstance(rb, Exception):
        warnings.append("one extractor failed; results rely on a single model plus review")
        ra = rb if isinstance(ra, Exception) else ra
        rb = None
    for cands in (ra, rb):
        if cands:
            for f in fields:
                _apply_calc(cands[f.key], f)

    if rb is None:  # single surviving extraction: doubtful fields go to the strong model
        final = {}
        disputed = []
        for f in fields:
            d, _ = _doubt(ra[f.key], f, doc, full_text)
            if d >= DOUBT_THRESHOLD:
                disputed.append(f)
            else:
                final[f.key] = _to_cell(ra[f.key], f, doc, 0.85)
        await _arbitrate_into(final, disputed, ra, {}, doc, doc_text, full_text, deadline, warnings, stats)
    else:
        final, disputed = _resolve_pair(fields, ra, rb, doc, full_text, strategy != "ensemble", stats)
        await _arbitrate_into(final, disputed, ra, rb, doc, doc_text, full_text, deadline, warnings, stats)
    apply_derivations(final, sch, full_text)
    return final


def _arbiter_context(doc: Document, disputed: list[FieldSpec], ca: dict, cb: dict, doc_text: str) -> str:
    """The strong model is ~20x the price of the extractors, so it reads only the relevant pages:
    the first two pages (parties / summary), every page either extractor cited for a disputed
    field and its neighbours, and the pages that best match each disputed field's wording.
    Falls back to the whole text when that selection would cover most of the document anyway."""
    if doc.is_grid or len(doc.pages) <= 6:
        return doc_text
    numbers = {p.number for p in doc.pages}
    keep: set[int] = {doc.pages[0].number}
    for f in disputed:
        for c in (ca.get(f.key), cb.get(f.key)):
            pg = _loc_page(c.loc) if c else None
            if pg:
                keep.update({pg - 1, pg, pg + 1})
        terms = {w.lower() for w in re.findall(r"[a-zA-Z]{5,}", f"{f.name} {f.description} {f.hint}")}
        terms -= {"which", "where", "their", "there", "these", "those", "value", "number", "lease", "tenant",
                  "landlord", "premises", "stated", "otherwise", "document"}
        scored = sorted(((sum(p.text.lower().count(t) for t in terms), p.number) for p in doc.pages), reverse=True)
        keep.update(n for s, n in scored[:1] if s > 0)
    keep &= numbers
    if len(keep) >= 0.85 * len(doc.pages):
        return doc_text
    return "\n\n".join(f"=== [Page {p.number}] ===\n{p.text}" for p in doc.pages if p.number in keep and p.text.strip())


def apply_derivations(final: dict[str, Cell], sch: Schema, full_text: str) -> None:
    """Curated deterministic rules (see derive.py) for calculated fields."""
    if not sch.derive:
        return
    values = {k: c.value for k, c in final.items()}
    for key, spec in sch.derive.items():
        if key not in final:
            continue
        f = sch.fields[key]
        derived = run_derivation(spec, values)
        if derived is None or (isinstance(derived, list) and not derived):
            continue
        derived = normalize_value(derived, f.type)
        cur = final[key]
        policy = spec.get("policy", "fill")
        cur_v = normalize_value(cur.value, f.type)
        replace = False
        if is_null(cur_v) or (isinstance(cur_v, list) and not cur_v):
            replace = policy in ("fill", "prefer", "check")
        elif policy == "prefer":
            replace = not values_equal(cur_v, derived, f.type)
        elif policy == "check":
            if not values_equal(cur_v, derived, f.type):
                x = to_number(cur_v) if not isinstance(cur_v, list) else None
                grounded = x is not None and number_grounded(x, full_text)
                replace = not grounded
        elif policy == "align" and isinstance(cur_v, list) and isinstance(derived, list):
            replace = len(cur_v) != len(derived) or not values_equal(cur_v, derived, f.type)
        if replace:
            args = ", ".join(str(a) for a in spec.get("args", []))
            final[key] = Cell(value=derived, citation=f"[Calculated] {spec.get('fn')}({args})",
                              confidence=0.9, pages=cur.pages)
            values[key] = derived
