#!/usr/bin/env python3
"""Extreme edge cases: inputs a hidden test set could contain that the samples do not.

Each case states the behaviour we require and checks it automatically where possible.

  python scripts/edge_cases.py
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
OUT = ROOT / "data" / "edge"


def schema(name: str) -> dict:
    return json.loads((SC / f"{name}.json").read_text(encoding="utf-8"))


def truth(doc: str) -> dict:
    return json.loads((ROOT / "sample" / "sample-data-output-validated" / f"{doc}.json").read_text(encoding="utf-8"))


def truth_values(doc: str) -> dict:
    """{field: value} of the first entry of a sample answer file."""
    return {k: v["value"] for k, v in truth(doc)["entries"][0].items()}


def make_cases():
    import docx
    import openpyxl
    import pymupdf

    OUT.mkdir(parents=True, exist_ok=True)
    cases = []

    # 1. a scanned lease delivered as Word: only page images, no text
    lease = pymupdf.open(S / "lease_001.pdf")
    d = docx.Document()
    for i in (1, 17):  # reference page + rent schedule page
        d.add_picture(io.BytesIO(lease[i].get_pixmap(dpi=110).tobytes("png")))
    p = OUT / "scanned_lease_in_word.docx"
    d.save(p)
    summary = json.loads((ROOT / "eval" / "extra" / "lease_summary.json").read_text(encoding="utf-8"))
    # expected values come from the (git-ignored) sample answers at runtime, never from this file
    t1 = truth_values("lease_001")
    cases.append(("image_only_docx", p, summary,
                  lambda r: _expect(r, tenant=t1["tenant_name"], rsf=t1["rentable_square_footage"],
                                    term_start=t1["lease_commencement_date"],
                                    starting_monthly_rent=(t1["rent_schedule_monthly_rent"] or [None])[0])))

    # 2. European number formatting in a CSV
    rows = list(csv.reader(open(S / "boxscore_001.csv", encoding="utf-8")))
    hdr = rows[5]
    for r in rows[6:]:
        for j, h in enumerate(hdr):
            if h in ("Avg. Rent",) and r[j]:
                r[j] = f"{float(r[j]):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
            if h.startswith("%") and r[j]:
                r[j] = r[j].replace(".", ",")
    p = OUT / "boxscore_eu.csv"
    with open(p, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, delimiter=";").writerows(rows)
    cases.append(("eu_number_csv", p, schema("boxscore"), lambda r: _score(r, "boxscore_001", schema("boxscore"))))

    # 3. very large field list: lease fields + OM fields (69 keys) on a lease
    big = schema("lease_abstraction")
    for k, v in schema("offering_memorandum")["fields"].items():
        big["fields"][f"om_{k}"] = v
    big["name"] = "lease_plus_om"
    t3 = truth_values("lease_003")
    cases.append(("70_field_schema", S / "lease_003.pdf", big,
                  lambda r: _expect(r, tenant_name=t3["tenant_name"], rentable_square_footage=t3["rentable_square_footage"],
                                    lease_term_months=t3["lease_term_months"], om_asking_price=None, om_noi_t12=None)))

    # 4. T12 split across two sheets (table continues on sheet 2)
    wb = openpyxl.load_workbook(S / "t12_001.xlsx")
    ws = wb.worksheets[0]
    ws2 = wb.create_sheet("Report1 (cont.)")
    for r in range(1, 8):
        for c in range(1, ws.max_column + 1):
            ws2.cell(r, c, ws.cell(r, c).value)
    out_r = 8
    for r in range(90, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            ws2.cell(out_r, c, ws.cell(r, c).value)
            ws.cell(r, c).value = None
        out_r += 1
    p = OUT / "t12_two_sheets.xlsx"
    wb.save(p)
    cases.append(("table_across_sheets", p, schema("operating_statement_lines"),
                  lambda r: _score(r, "t12_001", schema("operating_statement_lines"))))

    # 5. wrong field list for the document: rent-roll fields on a lease -> no invented rows
    cases.append(("mismatched_schema", S / "lease_002.docx", schema("rent_roll_units"),
                  lambda r: f"{len(r['entries'])} entries; non-null row values: "
                            f"{sum(1 for e in r['entries'] for k, v in e.items() if v['value'] not in (None, [], 0) and k not in ('property_name', 'report_period'))}"))

    # 6. blank scanned pages
    blank = pymupdf.open()
    for _ in range(2):
        pg = blank.new_page()
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 600, 800), False)
        pix.set_rect(pix.irect, (255,))
        pg.insert_image(pg.rect, pixmap=pix)
    p = OUT / "blank_scan.pdf"
    blank.save(p)
    cases.append(("blank_scan", p, schema("lease_abstraction"),
                  lambda r: f"non-null values: {sum(1 for e in r['entries'] for v in e.values() if v['value'] not in (None, [], False, 0))}"))

    # 7. encrypted PDF
    p = OUT / "encrypted.pdf"
    src = pymupdf.open(S / "budget_001.pdf")
    src.save(p, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
    cases.append(("encrypted_pdf", p, schema("budget_variance"), None))

    # 8. large CSV: 40,000 rent-roll style rows
    p = OUT / "big_rentroll.csv"
    rng = random.Random(1)
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Rent Roll", "Lakeside Towers", "As of 03/2026"])
        w.writerow([])
        w.writerow(["Unit", "Type", "SqFt", "Status", "Resident", "Market Rent", "Rent", "Other", "Total",
                    "Deposit", "Balance", "Move In", "Lease Start", "Lease End"])
        for i in range(40000):
            rent = rng.randint(1200, 3500)
            other = rng.choice([0, 25, 50, 75])
            w.writerow([f"{1 + i // 400:02d}-{i % 400 + 1:03d}", rng.choice(["A1", "B2", "C3"]), rng.randint(600, 1400),
                        "Occupied No Notice", f"Resident {i}", rent + 100, rent, other, rent + other,
                        rng.choice([0, 500]), 0, "01/15/2024", "01/15/2025", "01/14/2026"])
    cases.append(("40k_row_csv", p, schema("rent_roll_units"),
                  lambda r: f"{len(r['entries'])} entries (expect 40000); "
                            f"first={ {k: v['value'] for k, v in r['entries'][0].items() if k in ('unit_number', 'monthly_rent', 'monthly_total_charges', 'report_period')} }"))
    return cases


def _expect(result: dict, **expected) -> str:
    e = result["entries"][0]
    bad = {k: (e[k]["value"], v) for k, v in expected.items() if e[k]["value"] != v and
           not (isinstance(v, (int, float)) and isinstance(e[k]["value"], (int, float)) and abs(e[k]["value"] - v) < 0.01)}
    return "all expected values correct" if not bad else f"MISMATCH {bad}"


def _score(result: dict, truth_doc: str, sch: dict) -> str:
    sys.path.insert(0, str(ROOT / "tools"))
    from validate import score

    rep = score(result, truth(truth_doc), sch)
    return (f"score vs original: {rep['score']:.3f} (halluc={len(rep['hallucinations'])}, "
            f"rows {rep['rows']['predicted']}/{rep['rows']['truth']})")


async def main():
    from app.pipeline.runner import run_extraction

    cases = make_cases()

    async def run(case):
        name, path, sch, check = case
        t0 = time.time()
        oc = await run_extraction(path, json.dumps(sch), started_at=t0)
        return case, oc, time.time() - t0

    for (name, path, sch, check), oc, secs in await asyncio.gather(*(run(c) for c in cases)):
        meta = (oc.result or {}).get("metadata", {})
        print(f"\n=== {name} [{path.name}] -> {oc.status} in {secs:.0f}s, cost ${meta.get('cost_usd', 0):.4f}")
        if oc.error:
            print(f"   error: {oc.error}")
        if oc.warnings:
            print(f"   warnings: {[w[:120] for w in oc.warnings[:3]]}")
        if oc.result and check:
            print(f"   {check(oc.result)}")


if __name__ == "__main__":
    asyncio.run(main())
