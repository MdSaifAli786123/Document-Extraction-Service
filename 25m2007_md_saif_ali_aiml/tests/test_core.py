"""Offline tests (no model calls): normalisation, arithmetic, plan interpreter, queue, API."""
from __future__ import annotations

import asyncio
import json
import os

import pytest

os.environ.setdefault("REDIS_URL", "memory://")
os.environ.setdefault("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "test"))

from app.pipeline.documents import Document, Sheet, detect_kind, UnsupportedDocument  # noqa: E402
from app.pipeline.normalize import normalize_value, values_equal  # noqa: E402
from app.pipeline.output import build_result, contract_errors, Cell  # noqa: E402
from app.pipeline.schema import parse_schema  # noqa: E402
from app.pipeline.table_grid import run_plan, evaluate_rows  # noqa: E402
from app.pipeline.verify import CalcError, safe_eval, number_grounded, quote_score  # noqa: E402
from app.pipeline.derive import months_between, schedule_total  # noqa: E402


# ------------------------------------------------------------------ normalisation
@pytest.mark.parametrize("raw,ftype,expected", [
    ("$4,250.00", "number", 4250),
    ("(1,234.50)", "number", -1234.5),
    ("-46.78%", "percent", -46.78),
    ("approximately 1,892 square feet", "number", 1892),
    ("N/A", "percent", None),
    ("March 5, 2004", "date", "2004-03-05"),
    ("05/01/04", "date", "2004-05-01"),
    ("4th day of March, 2012", "date", "2012-03-04"),
    ("Feb 2023", "month", "2023-02"),
    ("20 07", "year", 2007),
    ("yes", "boolean", True),
    ("$1,803", "string", 1803),           # currency strings are forbidden by the contract
    ("  Suite 1150A ", "string", "Suite 1150A"),
    ("", "string", None),
    (["05/01/04", "05/01/05"], "list[date]", ["2004-05-01", "2005-05-01"]),
    ("['9']", "list[number]", [9]),
])
def test_normalize(raw, ftype, expected):
    assert normalize_value(raw, ftype) == expected


def test_values_equal_tolerance():
    assert values_equal(100.0, 100.4, "number")
    assert not values_equal(100.0, 101.0, "number")
    assert values_equal("Suite 700", "suite 700.", "string")
    assert values_equal(None, [], "list[string]")


# ------------------------------------------------------------------ arithmetic & grounding
def test_safe_eval():
    assert safe_eval("2845*19") == 54055
    assert safe_eval("round(1932*12/1892, 2)") == 12.25
    assert safe_eval("a + b == c", {"a": 1, "b": 2, "c": 3}) is True
    for bad in ("__import__('os')", "().__class__", "open('x')", "a.b"):
        with pytest.raises(CalcError):
            safe_eval(bad, {"a": 1})


def test_grounding():
    text = "SECURITY DEPOSIT: $ [struck: 2,400] [handwritten: 2150]"
    assert number_grounded(2150, text)
    assert not number_grounded(2151, text)
    assert quote_score("Security deposit: $ 2,400", text) > 0.5


def test_derivations():
    assert months_between("2004-05-01", "2009-04-30") == 60
    assert months_between("2013-09-01", "2024-03-31") == 127
    assert schedule_total(["2030-10-01"], ["2032-04-30"], [1500]) == 28500


# ------------------------------------------------------------------ plan interpreter
def _sheet():
    rows = [
        ["Report"], [None],
        ["Unit", "Type", "Status", "Code", "Amount", "Label"],
        ["U-1", "A1", "Occupied", "Rent", 1000, None],
        [None, None, None, "Pet", 25, None],
        [None, None, None, None, 1025, "Charge Total:"],
        ["U-2", "B2", "Vacant", None, 0, None],
        [None, None, None, None, 0, "Charge Total:"],
        ["Total", None, None, None, 1025, None],
    ]
    width = max(len(r) for r in rows)
    return Sheet(name="S1", rows=[r + [None] * (width - len(r)) for r in rows])


def test_plan_blocks():
    doc = Document(kind="xlsx", filename="x.xlsx", sheets=[_sheet()])
    sch = parse_schema({"name": "t", "fields": {
        "unit": {"name": "Unit", "description": "unit id", "primary": True},
        "rent": {"name": "Rent", "description": "rent charge as a number"},
        "other": {"name": "Other", "description": "other charges as a number"},
        "total": {"name": "Total", "description": "charge total as a number"},
    }})
    plan = {"tables": [{"sheet": "S1", "first_row": 4, "block": True,
                        "record": {"all": [{"col": "A", "regex": r"^U-\d+$"}]},
                        "stop": [{"col": "A", "regex": "^Total"}],
                        "fields": {"unit": {"op": "cell", "col": "A"},
                                   "rent": {"op": "block_sum", "value_col": "E", "label_col": "D", "include": "^Rent$", "default": 0},
                                   "other": {"op": "block_sum", "value_col": "E", "label_col": "D", "exclude": "^Rent$", "default": 0},
                                   "total": {"op": "block_lookup", "label_col": "F", "label": "Charge Total", "value_col": "E"}}}]}
    rows = run_plan(doc, plan, sch)
    assert [r.values for r in rows] == [
        {"unit": "U-1", "rent": 1000, "other": 25, "total": 1025},
        {"unit": "U-2", "rent": 0, "other": 0, "total": 0},
    ]
    rep = evaluate_rows(rows, sch, ["rent + other == total"])
    assert rep.ok and rep.check_pass == 1.0
    assert rows[0].refs["rent"] == ["S1!E4"]


# ------------------------------------------------------------------ output contract
def test_build_result_is_contract_valid():
    sch = parse_schema(json.dumps({"name": "x", "fields": {
        "a": {"name": "A", "description": "amount as a number"},
        "d": {"name": "D", "description": "date, YYYY-MM-DD"},
        "l": {"name": "L", "description": "List of names"}}}))
    res = build_result([{"a": Cell(value="$1,250.00", citation="[Page 1] $1,250.00", confidence=0.9, pages=[1]),
                         "d": Cell(value=None, citation="should be dropped"),
                         "l": Cell(value=["X", "Y"], confidence=1.4)}], sch,
                       {"model_calls": 1, "tokens_in": 1, "tokens_out": 1, "cost_usd": 0.0, "latency_ms": 5})
    assert contract_errors(res, sch) == []
    e = res["entries"][0]
    assert e["a"]["value"] == 1250 and e["a"]["page_numbers"] == [1]
    assert e["d"] == {"value": None, "citation": "", "confidence": 0.0}
    assert e["l"]["confidence"] == 1.0


def test_detect_kind():
    assert detect_kind("a.pdf", b"%PDF-1.7") == "pdf"
    assert detect_kind("a.csv", b"a,b,c\n1,2,3") == "csv"
    with pytest.raises(UnsupportedDocument):
        detect_kind("notes.md", b"# hello, world, foo, bar")


# ------------------------------------------------------------------ queue guarantees
def test_store_lifecycle():
    import fakeredis

    from app.store import JobStore

    async def go():
        st = JobStore(fakeredis.FakeAsyncRedis(decode_responses=True))
        job, created = await st.create_job(org="o1", filename="f.csv", kind="csv", file_path="/x",
                                           schema_json="{}", webhook_url=None, idem_hash="h1")
        assert created and job["status"] == "PENDING"
        dup, created2 = await st.create_job(org="o1", filename="f.csv", kind="csv", file_path="/x",
                                            schema_json="{}", webhook_url=None, idem_hash="h1")
        assert not created2 and dup["job_id"] == job["job_id"]
        assert await st.get_job(job["job_id"], "other-org") is None          # tenant isolation
        jid = await st.claim(timeout=0.1)
        assert jid == job["job_id"]
        await st.mark_running(jid, "worker-A")
        # worker A is cut off: heartbeat disappears -> reaped on the second consecutive scan
        await st.r.delete(f"hb:{jid}")
        assert await st.reap() == []
        assert await st.reap() == [jid]
        assert (await st.get_job(jid, "o1"))["status"] == "PENDING"
        assert not await st.heartbeat_if_owner(jid, "worker-A")               # A learns it lost the job
        jid2 = await st.claim(timeout=0.1)
        assert jid2 == jid
        await st.mark_running(jid2, "worker-B")
        assert not await st.finish(jid, "SUCCESS", result={"entries": [], "metadata": {}}, owner="worker-A")
        assert await st.heartbeat_if_owner(jid, "worker-B")
        assert await st.finish(jid, "SUCCESS", result={"entries": [], "metadata": {}}, owner="worker-B")
        assert not await st.finish(jid, "FAILED", error={"code": "X", "message": "late"})  # terminal never changes
        assert (await st.get_job(jid, "o1"))["status"] == "SUCCESS"
        await st.ack(jid)
        assert await st.r.llen("q:processing") == 0

    asyncio.run(go())


# ------------------------------------------------------------------ API validation
def test_api_validation(tmp_path):
    from fastapi.testclient import TestClient

    from app.api import app

    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        schema = json.dumps({"name": "s", "fields": {"a": {"name": "A", "description": "x"}}})
        r = c.post("/jobs", files={"file": ("a.csv", b"a,b\n1,2\n")}, data={"schema": schema})
        assert r.status_code == 202 and r.json()["status"] == "PENDING"
        jid = r.json()["job_id"]
        assert c.get(f"/jobs/{jid}").status_code == 200
        assert c.get(f"/jobs/{jid}", headers={"X-Organization-Id": "other"}).status_code == 404
        assert c.post("/jobs", files={"file": ("a.csv", b"a,b\n")}, data={"schema": "{bad"}).status_code == 400
        assert c.post("/jobs", data={"schema": schema}).status_code == 400
        assert c.post("/jobs", files={"file": ("a.png", b"\x89PNG....")}, data={"schema": schema}).status_code == 400
        assert c.get("/jobs/does-not-exist").status_code == 404


# ------------------------------------------------------------------ doubt / agreement rules
def test_agreement_rules():
    from app.pipeline.extract_single import Candidate, _agree
    from app.pipeline.schema import FieldSpec

    boolean = FieldSpec(key="loc", name="LC", description="true if required, false otherwise.", type="boolean")
    assert _agree(Candidate(value=None), Candidate(value=False), boolean)        # absence means false
    assert not _agree(Candidate(value=True), Candidate(value=None), boolean)
    phrase = FieldSpec(key="fee", name="Late fee", description="as stated, short phrase", type="string")
    assert _agree(Candidate(value="the greater of (a) $40.00, or (b) 4% of the unpaid rent"),
                  Candidate(value="Greater of $40.00 or 4% of the unpaid rent or other payment"), phrase)
    assert not _agree(Candidate(value="$125.00 late charge plus interest at 4% above base rate"),
                      Candidate(value="$250.00 late charge plus interest at 4% above base rate"), phrase)
    assert not _agree(Candidate(value="With consent of Landlord, not unreasonably withheld"),
                      Candidate(value="With consent of Landlord, which may be withheld in its discretion"), phrase)
    short = FieldSpec(key="suite", name="Suite", description="suite", type="string")
    assert not _agree(Candidate(value="Suite 700"), Candidate(value="Suite 700W"), short)
    assert values_equal(False, False, "boolean") and not values_equal(True, False, "boolean")


@pytest.mark.parametrize("raw,expected", [
    ("1.234,56", 1234.56), ("(1.234,56)", -1234.56), ("1,234-", -1234), ("€ 2.500,00", 2500),
    ("12 345,00", 12345), ("$4,250.00", 4250), ("(1,234.50)", -1234.5), ("2,5", 2.5), ("1,234", 1234),
    ("1.234.567", 1234567), ("-487,261", -487261), ("$1.2 million", 1200000), (".5", 0.5),
])
def test_number_conventions(raw, expected):
    from app.pipeline.normalize import to_number
    assert abs(to_number(raw) - expected) < 1e-9


def test_reused_name_does_not_skip_compiler(monkeypatch):
    """A field list that reuses a curated name but has different keys must still be compiled."""
    from app.pipeline import llm, schema as schema_mod

    sch = parse_schema(json.dumps({"name": "boxscore", "fields": {
        "property_name": {"name": "Property", "description": "Property name."},
        "code": {"name": "Code", "description": "Unit type code.", "primary": True},
        "vacant": {"name": "Vacant", "description": "Vacant units of this type."},
    }}))
    seen = {}

    async def fake_chat_json(messages, models, **kw):
        seen["prompt"] = messages[-1]["content"]

        class R:
            data = {"fields": {"vacant": {"type": "integer", "scope": "row", "hint": "From the Vacant column."}}}
        return R()

    monkeypatch.setattr(llm, "chat_json", fake_chat_json)
    asyncio.run(schema_mod.compile_schema(sch))
    assert '"vacant"' in seen["prompt"] and '"code"' not in seen["prompt"]   # only uncovered keys compiled
    assert sch.fields["vacant"].type == "integer"
    assert sch.fields["property_name"].scope == "document"                    # curated hint still applied


def test_partial_hint_match_drops_rules_with_missing_fields():
    from app.pipeline.schema import apply_curated_hints

    sch = parse_schema(json.dumps({"name": "rent_roll_units", "fields": {
        "unit_number": {"name": "Unit", "description": "Unit number.", "primary": True},
        "monthly_rent": {"name": "Rent", "description": "Monthly rent."},
    }}))
    apply_curated_hints(sch)
    assert sch.row_checks == []          # check references monthly_total_charges, which is absent


def test_partial_only_when_data_may_be_missing():
    from app.pipeline.runner import is_degrading

    assert not is_degrading("one extractor failed; results rely on a single model plus review")
    assert not is_degrading("page 4: second row extraction failed (timeout)")
    assert not is_degrading("spreadsheet plan unusable; fell back to text-table extraction")
    assert is_degrading("OCR failed on page 3: 502 Bad Gateway")
    assert is_degrading("page 2: primary row extraction failed (deadline)")
    assert is_degrading("arbiter failed on 4 fields: timeout")


def test_webhook_ssrf_guard():
    from app.webhook import check_webhook_url

    for bad in ("http://localhost:9000/x", "http://127.0.0.1/x", "http://169.254.169.254/latest/meta-data",
                "http://[::1]/x", "http://0.0.0.0/x", "ftp://example.com/x", "http:///nohost"):
        assert check_webhook_url(bad, allow_private=True), bad
    assert check_webhook_url("http://10.0.0.5/hook", allow_private=False)
    assert check_webhook_url("http://10.0.0.5/hook", allow_private=True) is None
    assert check_webhook_url("https://hooks.example.com/done", allow_private=False) is None


def test_lenient_inputs():
    """Inputs that follow the spirit of the contract must not become failed documents."""
    sch = parse_schema({"name": "s", "fields": {"unit": {"name": "U", "description": "x", "primary": "true"}}})
    assert sch.primary == "unit" and sch.is_table
    sch = parse_schema({"name": "s", "fields": [{"key": "tenant", "name": "Tenant", "description": "x"}]})
    assert list(sch.fields) == ["tenant"]
    assert detect_kind("export.xls", b"unit,rent,sqft\n101,1200,700\n102,1300,750\n") == "csv"
    assert detect_kind("data.dat", "a;b\n1;2\n".encode("utf-16")) == "csv"
    with pytest.raises(UnsupportedDocument):
        detect_kind("legacy.xls", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)


def test_backoff_never_sleeps_past_deadline(monkeypatch):
    import time as _time

    from app.pipeline import llm

    calls = []

    async def always_throttled(model, body):
        calls.append(model)
        raise llm._Transient("HTTP 429: slow down", retry_after=900.0)

    monkeypatch.setattr(llm, "_post_once", always_throttled)
    monkeypatch.setattr(llm, "_cache_get", lambda key: None)
    t0 = _time.monotonic()
    with pytest.raises(llm.LLMError):
        asyncio.run(llm.chat_json([{"role": "user", "content": "x"}],
                                  ["anthropic/claude-haiku-5.5", "openai/gpt-6-luna"],
                                  task="t", deadline=_time.monotonic() + 3))
    assert _time.monotonic() - t0 < 10          # not 900 s, not even the 60 s cap
    assert set(calls) == {"anthropic/claude-haiku-5.5", "openai/gpt-6-luna"}   # fell back instead of waiting


def test_xlsx_streaming_keeps_merged_ranges(tmp_path, monkeypatch):
    """Large workbooks are read in streaming mode; merged ranges must survive (read from the XML)."""
    import openpyxl

    from app.pipeline import documents

    p = tmp_path / "merged.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Rent & Roll"
    ws["A1"] = "Rent Roll"
    ws.merge_cells("A1:D1")
    ws.merge_cells("B3:C3")
    for i in range(5, 20):
        ws.append([f"U{i}", i * 10, i * 100, "Occupied"])
    wb.create_sheet("Second")["A1"] = "x"
    wb.save(p)
    full = documents.parse_xlsx(p)
    monkeypatch.setattr(documents, "READ_ONLY_XLSX_MB", 0.0)   # force streaming mode
    stream = documents.parse_xlsx(p)
    assert [s.rows for s in stream.sheets] == [s.rows for s in full.sheets]
    assert sorted(stream.sheets[0].merged) == sorted(full.sheets[0].merged) == ["A1:D1", "B3:C3"]
    assert stream.sheets[0].name == "Rent & Roll" and stream.sheets[1].merged == []


def test_schema_with_bom_or_utf16_is_accepted():
    from app.api import _decode_text

    sch = json.dumps({"name": "x", "fields": {"a": {"name": "A", "description": "d"}}})
    assert parse_schema(chr(0xFEFF) + sch).fields
    assert parse_schema((chr(0xFEFF) + sch).encode("utf-8")).fields
    assert json.loads(_decode_text(sch.encode("utf-16")))["name"] == "x"
    assert json.loads(_decode_text(chr(0xFEFF).encode("utf-8") + sch.encode()))["name"] == "x"


def test_unfinished_run_still_gives_valid_output(monkeypatch, tmp_path):
    """Hard deadline or an unexpected crash: PARTIAL with a contract-valid all-null result, not FAILED."""
    import fakeredis

    from app import worker as worker_mod
    from app.pipeline import runner
    from app.store import JobStore

    sch = {"name": "t", "fields": {"unit": {"name": "Unit", "description": "Unit", "primary": True},
                                   "rent": {"name": "Rent", "description": "Monthly rent"}}}
    out = runner.null_outcome(json.dumps(sch), "INTERNAL_ERROR: boom")
    assert out.status == "PARTIAL" and not contract_errors(out.result, parse_schema(sch))
    assert all(f["value"] is None and f["citation"] == "" for f in out.result["entries"][0].values())
    assert out.result["metadata"]["pipeline"]["warnings"] == ["INTERNAL_ERROR: boom"]

    async def crash(*a, **k):
        raise RuntimeError("unexpected bug")

    monkeypatch.setattr(runner, "run_extraction", crash)

    async def go():
        st = JobStore(fakeredis.FakeAsyncRedis(decode_responses=True))
        f = tmp_path / "a.csv"
        f.write_text("unit,rent\n1,2\n")
        job, _ = await st.create_job(org="", filename="a.csv", kind="csv", file_path=str(f), schema_json=json.dumps(sch),
                                     webhook_url=None, idem_hash="h")
        jid = await st.claim(timeout=0.1)
        await worker_mod.Worker(st).process(jid)
        return await st.get_job(jid, "")

    j = asyncio.run(go())
    assert j["status"] == "PARTIAL" and j["result"]["entries"][0]["rent"]["value"] is None


def test_gateway_rejecting_json_mode_is_retried_without_it(monkeypatch):
    from app.pipeline import llm

    seen = []

    async def gateway(model, body):
        seen.append("response_format" in body)
        if "response_format" in body:
            raise llm.LLMError("HTTP 400: {\"error\": \"json_object is not supported for this model\"}")
        return {"choices": [{"message": {"content": "{\"fields\": {}}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    monkeypatch.setattr(llm, "_post_once", gateway)
    monkeypatch.setattr(llm, "_cache_get", lambda key: None)
    monkeypatch.setattr(llm, "_cache_put", lambda key, val: None)
    res = asyncio.run(llm.chat_json([{"role": "user", "content": "x"}], ["anthropic/claude-haiku-5.5"], task="t"))
    assert res.data == {"fields": {}} and seen == [True, False]
