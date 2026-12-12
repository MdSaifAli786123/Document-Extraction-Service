#!/usr/bin/env python3
"""Robustness run: documents and field lists the pipeline has never seen.

Generates variants of the sample documents under data/outliers/ and runs each through the
full pipeline, printing status, warnings and a compact view of the values, plus automatic
checks where the expected answer is known (e.g. the semicolon CSV must equal the original).

  python scripts/robustness.py
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.eval import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
os.environ.setdefault("DATA_DIR", str(ROOT / "data"))

S = ROOT / "sample" / "sample-data-documents"
SC = ROOT / "sample" / "schemas"
OUT = ROOT / "data" / "outliers"

PROPERTY_SUMMARY = {  # unseen single-entry field list, different keys and wording
    "name": "property_snapshot",
    "description": "High-level facts about the property being marketed.",
    "fields": {
        "asset_name": {"name": "Asset", "description": "Name of the apartment community."},
        "full_address": {"name": "Address", "description": "Full address including city, state and ZIP."},
        "total_units": {"name": "Unit Count", "description": "How many apartment units the property has."},
        "completion_year": {"name": "Year Completed", "description": "Year construction was completed."},
        "avg_unit_size": {"name": "Average Unit Size", "description": "Average unit size in square feet."},
        "pct_leased": {"name": "Leased %", "description": "Percentage of units currently leased."},
        "presenting_firm": {"name": "Listing Broker", "description": "Firm marketing the property."},
        "amenities": {"name": "Community Amenities", "description": "List of community amenities mentioned."},
    },
}
NOT_IN_DOC = {  # null discipline: none of these are in the OM
    "name": "loan_terms",
    "description": "Financing terms of an existing loan on the property.",
    "fields": {
        "lender_name": {"name": "Lender", "description": "Name of the lender of the existing mortgage loan."},
        "loan_amount": {"name": "Loan Amount", "description": "Original principal amount of the existing loan, as a number."},
        "interest_rate": {"name": "Interest Rate", "description": "Note rate of the existing loan, as a percentage number."},
        "maturity_date": {"name": "Maturity Date", "description": "Loan maturity date, YYYY-MM-DD."},
        "property_name": {"name": "Property", "description": "Name of the property securing the loan."},
    },
}
UNIT_MIX = {  # unseen table field list on a PDF
    "name": "unit_mix",
    "description": "The subject property's unit mix table: one row per floor plan.",
    "fields": {
        "property": {"name": "Property", "description": "Property name. Same for every row."},
        "plan": {"name": "Floor Plan", "description": "Floor plan name from the unit mix table.", "primary": True},
        "beds_baths": {"name": "Bed/Bath", "description": "Bedroom / bathroom description of the plan."},
        "unit_count": {"name": "Units", "description": "Number of units of this plan."},
        "sf": {"name": "Square Feet", "description": "Unit size in square feet."},
        "market_rent": {"name": "Market Rent", "description": "Market rent per month for the plan, as a number."},
    },
}
DOCX_TABLE_SCHEMA = {
    "name": "tenant_list",
    "description": "Tenant roster of a small retail center: one row per suite.",
    "fields": {
        "center": {"name": "Center", "description": "Name of the shopping center. Same for every row."},
        "suite": {"name": "Suite", "description": "Suite number.", "primary": True},
        "tenant": {"name": "Tenant", "description": "Tenant name; null if the suite is vacant."},
        "sf": {"name": "Square Feet", "description": "Suite size."},
        "annual_rent": {"name": "Annual Rent", "description": "Annual base rent as a number."},
        "lease_expiration": {"name": "Expiration", "description": "Lease expiration date, YYYY-MM-DD."},
    },
}


def make_cases() -> list[tuple[str, Path, dict, str]]:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    box_schema = json.loads((SC / "boxscore.json").read_text(encoding="utf-8"))

    # 1. semicolon CSV with CRLF + BOM
    rows = list(csv.reader(open(S / "boxscore_001.csv", encoding="utf-8")))
    p = OUT / "boxscore_semicolon.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh, delimiter=";", lineterminator="\r\n").writerows(rows)
    cases.append(("csv_semicolon", p, box_schema, "same_as:boxscore_001"))

    # 2. XLSX: junk sheet first, shuffled columns, header moved down
    import openpyxl

    wb = openpyxl.Workbook()
    junk = wb.active
    junk.title = "Notes"
    junk["A1"] = "Prepared by asset management - internal"
    ws = wb.create_sheet("BoxScore")
    header_idx = 5
    hdr = rows[header_idx]
    order = list(range(len(hdr)))
    random.Random(7).shuffle(order)
    for r_i, r in enumerate(rows[:header_idx]):
        ws.cell(r_i + 3, 1, r[0] or None)
    for r_i, r in enumerate(rows[header_idx:]):
        for c_new, c_old in enumerate(order):
            v = r[c_old] if c_old < len(r) else None
            try:
                v = float(v) if v not in (None, "") and v.replace(".", "", 1).isdigit() else (v or None)
            except AttributeError:
                pass
            ws.cell(header_idx + 3 + r_i, c_new + 1, v)
    p = OUT / "boxscore_shuffled.xlsx"
    wb.save(p)
    cases.append(("xlsx_shuffled_cols", p, box_schema, "same_as:boxscore_001"))

    # 3. budget PDF as scanned images (no text layer)
    import pymupdf

    src = pymupdf.open(S / "budget_001.pdf")
    dst = pymupdf.open()
    for pg in src:
        pix = pg.get_pixmap(dpi=110, colorspace=pymupdf.csGRAY)
        np_ = dst.new_page(width=pg.rect.width, height=pg.rect.height)
        np_.insert_image(np_.rect, stream=pix.tobytes("jpeg", jpg_quality=70))
    p = OUT / "budget_scanned.pdf"
    dst.save(p)
    cases.append(("pdf_scanned_table", p, json.loads((SC / "budget_variance.json").read_text(encoding="utf-8")),
                  "same_as:budget_001"))

    # 4. DOCX with a table (unseen table field list)
    import docx

    d = docx.Document()
    d.add_heading("Maple Grove Shopping Center - Tenant Roster", 1)
    d.add_paragraph("As of June 30, 2026. All figures annual.")
    t = d.add_table(rows=1, cols=5)
    for c, h in zip(t.rows[0].cells, ["Suite", "Tenant", "SF", "Annual Rent", "Lease Exp."]):
        c.text = h
    data = [("101", "Bluebird Coffee LLC", "1,450", "$43,500", "03/31/2029"),
            ("102", "Vacant", "1,200", "-", ""),
            ("103", "Summit Dental, P.C.", "2,300", "$71,300", "12/31/2031"),
            ("104A", "QuickPrint Inc.", "900", "$26,100", "08/31/2027")]
    for row in data:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = v
    p = OUT / "tenant_roster.docx"
    d.save(p)
    cases.append(("docx_table_unseen_schema", p, DOCX_TABLE_SCHEMA,
                  "expect:4 rows; 102 tenant null; 104A rent 26100; 103 exp 2031-12-31"))

    # 5. unseen schemas on the OM
    cases.append(("unseen_single_schema", S / "om_001.pdf", PROPERTY_SUMMARY, "expect:188 units, 2022, 71"))
    cases.append(("fields_not_in_doc", S / "om_001.pdf", NOT_IN_DOC, "expect:all null except property_name"))
    cases.append(("unseen_table_schema_pdf", S / "om_001.pdf", UNIT_MIX, "expect:rows = unit types of the OM"))

    # 6. broken inputs
    p = OUT / "corrupt.pdf"
    p.write_bytes(b"%PDF-1.7\n" + os.urandom(2000))
    cases.append(("corrupt_pdf", p, box_schema, "expect:FAILED with clear error"))
    p = OUT / "empty.csv"
    p.write_bytes(b"\n\n")
    cases.append(("empty_csv", p, box_schema, "expect:FAILED with clear error"))
    return cases


def compact(result: dict, limit: int = 6) -> str:
    ents = result["entries"]
    out = [f"{len(ents)} entries"]
    for e in ents[:limit]:
        out.append("   " + json.dumps({k: v["value"] for k, v in e.items()}, ensure_ascii=False)[:400])
    return "\n".join(out)


def compare(result: dict, truth_doc: str, schema: dict) -> str:
    sys.path.insert(0, str(ROOT / "tools"))
    from validate import score

    truth = json.loads((ROOT / "sample" / "sample-data-output-validated" / f"{truth_doc}.json").read_text(encoding="utf-8"))
    rep = score(result, truth, schema)
    return f"score vs original truth: {rep['score']:.3f} (halluc={len(rep['hallucinations'])}, misses={len(rep['misses'])}, extra={len(rep['extra_rows'])}, missing={len(rep['missing_rows'])})"


async def main():
    from app.pipeline.runner import run_extraction

    cases = make_cases()

    async def run(case):
        name, path, schema, expect = case
        t0 = time.time()
        oc = await run_extraction(path, json.dumps(schema), started_at=t0)
        return case, oc, time.time() - t0

    results = await asyncio.gather(*(run(c) for c in cases))
    for (name, path, schema, expect), oc, secs in results:
        meta = (oc.result or {}).get("metadata", {})
        print(f"\n=== {name}  [{path.name}]  -> {oc.status} in {secs:.0f}s, cost ${meta.get('cost_usd', 0):.4f}")
        print(f"   expectation: {expect}")
        if oc.error:
            print(f"   error: {oc.error}")
        if oc.warnings:
            print(f"   warnings: {oc.warnings[:4]}")
        if oc.result:
            if expect.startswith("same_as:"):
                print("   " + compare(oc.result, expect.split(":", 1)[1], schema))
            else:
                print("   " + compact(oc.result))


if __name__ == "__main__":
    asyncio.run(main())
