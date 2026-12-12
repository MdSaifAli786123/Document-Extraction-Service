"""Field lists: parsing, type inference, enrichment.

A field list (the `schema` form field) is the customer's first draft. We turn it into
`FieldSpec`s with:
  * a value type (number, date, list[date], ...) that drives normalisation,
  * a scope: "document" (same value for every row) or "row",
  * an instruction: the original description plus our own extraction guidance.

Guidance comes from two places:
  1. Curated hints (app/hints/*.json) written from what the sample answers taught us. They are
     looked up by schema name AND field key, and only ever add guidance.
  2. For field lists we have never seen, a cheap LLM "compiler" pass infers type, scope and a
     clarified instruction. Its output is cached by schema hash. If that call fails we fall back
     to keyword heuristics, so an unfamiliar field list can never fail a job.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.logging_setup import log

logger = logging.getLogger("schema")

HINTS_DIR = Path(__file__).resolve().parent.parent / "hints"

VALID_TYPES = {"string", "number", "integer", "percent", "date", "month", "year", "boolean",
               "list[string]", "list[number]", "list[date]", "list[integer]"}


class SchemaError(ValueError):
    pass


@dataclass
class FieldSpec:
    key: str
    name: str
    description: str
    primary: bool = False
    type: str = "string"
    scope: str = "row"                 # "document" | "row"
    computed: bool = False
    hint: str = ""                     # extra guidance (curated or compiled)
    hard: bool = False                 # needs reasoning; prefer the strong model on disagreement

    @property
    def zero_if_absent(self) -> bool:
        """The field list itself says a missing value is 0 ("0 if none", "0 if blank")."""
        if self.type not in ("number", "integer", "percent"):
            return False
        return bool(re.search(r"\b0 if (none|blank|empty|not|no\b|there)", f"{self.description} {self.hint}".lower()))

    @property
    def false_if_absent(self) -> bool:
        """A yes/no field whose description makes absence mean false ("true if ..., false otherwise")."""
        if self.type != "boolean":
            return False
        return bool(re.search(r"false otherwise|false if (not|none|no\b|absent|there)|true or false|true/false|yes or no",
                              f"{self.description} {self.hint}".lower()))

    @property
    def is_list(self) -> bool:
        return self.type.startswith("list")

    def prompt_line(self) -> str:
        t = self.type
        extra = f" Guidance: {self.hint}" if self.hint else ""
        comp = " [may need calculation]" if self.computed else ""
        return f'- "{self.key}" ({self.name}; type={t}{comp}): {self.description}{extra}'


@dataclass
class Schema:
    name: str
    description: str
    fields: dict[str, FieldSpec]
    raw: dict = field(default_factory=dict)
    # Optional domain rules from curated hints: deterministic derivations / consistency checks.
    derive: dict = field(default_factory=dict)
    row_checks: list[str] = field(default_factory=list)

    @property
    def primary(self) -> str | None:
        for k, f in self.fields.items():
            if f.primary:
                return k
        return None

    @property
    def is_table(self) -> bool:
        return self.primary is not None

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True).encode()).hexdigest()[:16]

    def doc_fields(self) -> list[FieldSpec]:
        return [f for f in self.fields.values() if f.scope == "document"]

    def row_fields(self) -> list[FieldSpec]:
        return [f for f in self.fields.values() if f.scope != "document"]


# --------------------------------------------------------------------------- parsing

def parse_schema(raw: Any) -> Schema:
    """Validate the shape of a field list. Raises SchemaError (-> HTTP 400) when unusable."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw.lstrip("﻿"))
        except ValueError as exc:
            raise SchemaError(f"schema is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise SchemaError("schema must be a JSON object")
    fields = raw.get("fields")
    if isinstance(fields, list):
        # Tolerate a list of field objects carrying their own key ({"key": ..., "name": ..., ...}).
        as_map = {}
        for item in fields:
            if isinstance(item, dict):
                k = item.get("key") or item.get("id") or item.get("name")
                if isinstance(k, str) and k:
                    as_map[k] = item
        fields = as_map
    if not isinstance(fields, dict) or not fields:
        raise SchemaError("schema must have a non-empty `fields` object")
    specs: dict[str, FieldSpec] = {}
    n_primary = 0
    for key, f in fields.items():
        if not isinstance(key, str) or not key:
            raise SchemaError("field keys must be non-empty strings")
        if isinstance(f, str):
            f = {"name": key, "description": f}
        if not isinstance(f, dict):
            f = {}
        p = f.get("primary")
        primary = p is True or (isinstance(p, str) and p.strip().lower() in ("true", "yes", "1")) or p == 1
        n_primary += primary
        specs[key] = FieldSpec(
            key=key,
            name=str(f.get("name") or key),
            description=str(f.get("description") or ""),
            primary=primary,
        )
    if n_primary > 1:
        # Be lenient: keep the first one as primary rather than failing the document.
        seen = False
        for s in specs.values():
            if s.primary:
                if seen:
                    s.primary = False
                seen = True
    sch = Schema(name=str(raw.get("name") or "schema"), description=str(raw.get("description") or ""),
                 fields=specs, raw=raw)
    for s in specs.values():
        s.type = heuristic_type(s)
        s.scope = heuristic_scope(s, sch)
        s.computed = heuristic_computed(s)
    return sch


# --------------------------------------------------------------------------- heuristics

def heuristic_type(f: FieldSpec) -> str:
    """Keyword fallback, used only when no curated hint exists and the LLM compiler fails.

    The field's own name/key is the strongest signal; the description is used for format cues.
    """
    desc = f.description.lower()
    name = f"{f.name} {f.key.replace('_', ' ')}".lower()
    d = f"{name} {desc}"
    plural_entities = r"\b(brokers|amenities|names|parties|guarantors|tenants|lenders|unit types|floor plans|exhibits|contacts)\b"
    is_count = re.search(r"\bnumber of\b|\bhow many\b|\bcount\b", d)
    list_word = re.search(r"\blist\b", name) and not re.search(r"\blist(ed|ing)? price\b", name)
    if not is_count and (re.search(r"\blist of\b|\bone list item\b", desc) or desc.startswith("list") or list_word
                         or re.search(plural_entities, f.name.lower())):
        if re.search(r"\bdates?\b", name):
            return "list[date]"
        if re.search(r"\b(rent|amount|months?|count|number|price|rate|psf|rsf|sf|fee)\b", name):
            return "list[number]"
        return "list[string]"
    if re.search(r"\btrue if\b|\btrue/false\b|\byes/no\b|\btrue or false\b|\byes or no\b|\bwhether\b.*\btrue\b", desc) \
            or (f.name.strip().endswith("?") and not re.search(r"\bhow (many|much)\b", desc)):
        return "boolean"
    if re.search(r"\bone of\b\s*:", desc):  # enumerated labels
        return "string"
    explicit_number = re.search(r"\bas a (percentage )?number\b|\bas a whole number\b|\bpercentage number\b", desc)
    # free-text cues beat numeric words ("150% of the last monthly rent" is a phrase)
    if not explicit_number and re.search(
            r"short phrase|as the \w+ states it|as stated|wording|in words|as a string|verbatim|commentary", desc):
        return "string"
    if "yyyy-mm-dd" in desc:
        return "date"
    if re.search(r"yyyy-mm\b", desc):
        return "month"
    display = re.sub(r"\(.*?\)", "", f.name.lower()).strip()
    if re.search(r"four-digit year|4-digit year", desc) or re.search(r"(^year\b|\byear$)", display):
        return "year"
    if re.search(r"percentage number|as a percentage", desc):
        return "percent"
    if re.search(r"%|\bpercent|\bpct\b|\bcap rate\b|\boccupancy\b", name):
        return "percent"
    if re.search(r"\bdate\b", name) or f.key.lower().endswith("_date") \
            or re.search(r"^(the )?(calendar )?date\b|\bdate (the|on which|when|of the)\b", desc):
        return "date"
    if re.search(r"exactly as (written|shown|printed)|\bname\b|\bcode\b|\baddress\b|\bidentifier\b|\bid\b|\bzip\b|\bpostal\b|\bstatus\b|\btype\b|\bsuite\b|\bunit (number|no)\b|\bphone\b", name + " " + desc) \
            and not re.search(r"\bas a number\b|\bwhole number\b|\bcount\b", desc):
        return "string"
    if re.search(r"\bwhole number\b|\bcount\b|\bnumber of\b|\bhow many\b|\bin (whole )?months\b|\bmonths\b", d):
        return "integer"
    if re.search(r"\bas a number\b|\bnumber\b|\bamount\b|\bsquare f|\bsq\.? ?ft|\brent\b|\bprice\b|\bratio\b|\bacres\b|\brate\b|\bvalue of the\b|\bbalance\b|\bdeposit\b|\btotal\b|\bnoi\b|\bsf\b", d):
        return "number"
    return "string"


def heuristic_scope(f: FieldSpec, sch: Schema) -> str:
    if not any(x.primary for x in sch.fields.values()):
        return "document"
    if f.primary:
        return "row"
    d = f.description.lower()
    if re.search(r"same for every row|same value in every|whole document|applies to the whole|report header|from the header", d):
        return "document"
    return "row"


def heuristic_computed(f: FieldSpec) -> bool:
    d = f.description.lower()
    return bool(re.search(r"\bcompute|\bcalculat|\bdivided by\b|\bsum of\b|\btimes\b|\bmultipl|\bcount of\b|rounded", d))


# --------------------------------------------------------------------------- curated hints

def _load_hints(schema_name: str) -> dict:
    p = HINTS_DIR / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', schema_name)}.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        log(logger, logging.WARNING, "bad hints file", path=str(p))
        return {}


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def apply_curated_hints(sch: Schema) -> set[str]:
    """Apply curated hints per key; return the keys they covered.

    Hints are an optional accelerator, never a dependency: a field list that merely reuses a
    known name gets hints only for the keys that actually match, and every other key goes to
    the LLM compiler. List-level rules (derivations, row checks, extra description) are applied
    only when every field they reference exists in this field list.
    """
    hints = _load_hints(sch.name)
    if not hints:
        return set()
    fh = hints.get("fields", {})
    covered: set[str] = set()
    for key, spec in sch.fields.items():
        h = fh.get(key)
        if not isinstance(h, dict):
            continue
        covered.add(key)
        if h.get("type") in VALID_TYPES:
            spec.type = h["type"]
        if h.get("scope") in ("document", "row"):
            spec.scope = h["scope"]
        if "computed" in h:
            spec.computed = bool(h["computed"])
        if h.get("hint"):
            spec.hint = h["hint"]
        spec.hard = bool(h.get("hard", spec.hard))
    if not covered:
        return covered
    # The list-level description hint describes the curated list's rows; only trust it when the
    # incoming list is essentially that list.
    if hints.get("description_hint") and len(covered) >= 0.8 * len(sch.fields):
        sch.description = f"{sch.description} {hints['description_hint']}".strip()
    if isinstance(hints.get("derive"), dict):
        sch.derive = {k: v for k, v in hints["derive"].items()
                      if k in sch.fields and all(a in sch.fields for a in v.get("args", []))}
    if isinstance(hints.get("row_checks"), list):
        sch.row_checks = [c for c in hints["row_checks"] if isinstance(c, str)
                          and all(t in sch.fields for t in _IDENT.findall(c))]
    return covered


# --------------------------------------------------------------------------- LLM compiler

COMPILER_PROMPT = """You prepare a field list for a document-extraction system working on commercial real estate documents (leases, rent rolls, operating statements, budgets, offering memoranda, box scores, loan documents, etc.).

For every field decide:
- "type": one of string, number, integer, percent, date, month, year, boolean, list[string], list[number], list[date], list[integer].
  number = any amount/area/rate; percent = a percentage written as a number (5.25 for 5.25%); date = full calendar date (output YYYY-MM-DD); month = YYYY-MM; year = four-digit year; list[...] only when the description asks for a list.
  Codes, identifiers, ZIP codes, names, phrases and descriptions are strings even if they contain digits.
- "scope": "document" if the value is the same for the whole document (header values, property name, report date) or "row" if it varies per table row. When the field list has no primary field, everything is "document".
- "computed": true if the value may have to be calculated from other figures rather than read directly.
- "hard": true if finding the value needs reading several clauses or reasoning (e.g. rent schedules, renewal options, free rent), false for values that sit in one obvious place.
- "hint": one or two sentences of practical guidance to find the exact value and format, including where it is typically found in such documents and what to return when it is absent (null unless the description says otherwise). Do not contradict the description.

Return JSON: {"fields": {"<key>": {"type": ..., "scope": ..., "computed": ..., "hard": ..., "hint": ...}, ...}}"""


async def compile_schema(sch: Schema) -> None:
    """Fill in types/scopes/hints. Curated hints cover the keys they match; the LLM compiler covers the rest."""
    from app.pipeline.llm import LLMError, chat_json

    covered = apply_curated_hints(sch)
    todo = {k: f for k, f in sch.fields.items() if k not in covered}
    if not todo:
        return
    s = get_settings()
    listing = {k: {"name": f.name, "description": f.description, **({"primary": True} if f.primary else {})}
               for k, f in todo.items()}
    user = (f"Field list name: {sch.name}\nDescription: {sch.description}\n"
            f"Primary field: {sch.primary or '(none: one entry per document)'}\n\n"
            f"Fields:\n{json.dumps(listing, indent=1)}")

    def validate(data):
        if not isinstance(data, dict) or not isinstance(data.get("fields"), dict):
            raise ValueError("missing fields")

    try:
        res = await chat_json(
            [{"role": "system", "content": COMPILER_PROMPT}, {"role": "user", "content": user}],
            s.model_cheap, max_tokens=6000, task="schema_compile", validate=validate,
        )
    except LLMError as exc:
        log(logger, logging.WARNING, "schema compile failed; using heuristics", error=str(exc)[:200])
        return
    out = res.data["fields"]
    for key, spec in todo.items():
        h = out.get(key)
        if not isinstance(h, dict):
            continue
        t = str(h.get("type", "")).strip().lower()
        if t in VALID_TYPES:
            # Guard against the compiler turning explicit strings into numbers.
            if not (spec.type == "string" and re.search(r"as a string|exactly as (written|shown)|short phrase", spec.description.lower()) and t not in ("string",)):
                spec.type = t
        if sch.primary and h.get("scope") in ("document", "row") and not spec.primary:
            spec.scope = h["scope"]
        if "computed" in h:
            spec.computed = bool(h["computed"]) or spec.computed
        spec.hard = bool(h.get("hard", False))
        if isinstance(h.get("hint"), str):
            spec.hint = h["hint"][:600]
