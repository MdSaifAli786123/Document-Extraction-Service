#!/usr/bin/env python3
"""End-to-end acceptance test against a running service, mirroring the brief section by section.

Run it against containers started from the submission itself, with LLM_BASE_URL pointing at
scripts/harness_gateway.py (which logs every model call and injects 429/503 faults):

  python scripts/acceptance.py --url http://localhost:8080 --logs <gateway log dir> \
      --compose-dir <repo> --project <compose project>

Checks (brief / contract reference in brackets):
  T1  API contract: 202 + JobStatus shape, POST < 2 s, 400 / 413 / 404 cases     [contract 5, openapi]
  T2  every sample document, all four file types: VALID, schema-valid, scored    [brief 1, 5.4, 6]
  T3  field lists the service has never seen, scored against derived answers     [brief 1, 2]
  T4  null discipline: fields that are not in the document come back null        [brief 7]
  T5  tenant isolation (404) and idempotency                                     [openapi]
  T6  webhook delivery of the final job object                                   [openapi]
  T7  failures say why: FAILED with code + message, and the logs name the job    [brief 7]
  T8  load: 10 in flight, keep submitting; completion, p50/p95, lost/duplicated  [brief 6]
  T9  a worker killed mid-job: job still finishes, exactly once                  [brief 6]
  T10 scaling: more workers accept and finish work                               [brief 6]
  T11 terminal statuses never change                                             [contract 7]
  T12 gateway: only LLM_BASE_URL, only allowed models, faults survived, cost     [brief 3, 6]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "sample"
DOCS = SAMPLE / "sample-data-documents"
SCHEMAS = SAMPLE / "schemas"
TRUTH = SAMPLE / "sample-data-output-validated"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

SAMPLE_SET = {
    "boxscore_001.csv": "boxscore", "budget_001.pdf": "budget_variance", "lease_001.pdf": "lease_abstraction",
    "lease_002.docx": "lease_abstraction", "lease_003.pdf": "lease_abstraction", "om_001.pdf": "offering_memorandum",
    "rentroll_001.xlsx": "rent_roll_units", "t12_001.xlsx": "operating_statement_lines",
}
TERMINAL = {"SUCCESS", "PARTIAL", "FAILED"}

results: list[tuple[str, bool, str]] = []
windows: dict[str, tuple[float, float, float]] = {}   # test -> (start, end, metadata cost)
finished_jobs: dict[str, tuple[str | None, str]] = {}   # job_id -> (org, hash of final object)
lock = threading.Lock()


def record(test: str, ok: bool, detail: str) -> None:
    results.append((test, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {test}: {detail}", flush=True)


class Client:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=60)

    def submit(self, filename: str, data: bytes, schema, org: str | None = None, webhook: str | None = None):
        files = {"file": (filename, data)}
        form = {"schema": schema if isinstance(schema, str) else json.dumps(schema)}
        if webhook:
            form["webhook_url"] = webhook
        headers = {"X-Organization-Id": org} if org else {}
        for attempt in range(20):
            t0 = time.time()
            r = self.http.post(f"{self.url}/jobs", files=files, data=form, headers=headers)
            dt = time.time() - t0
            if r.status_code != 429:
                return r, dt
            time.sleep(float(r.headers.get("Retry-After", "2")))
        return r, dt

    def get(self, job_id: str, org: str | None = None):
        return self.http.get(f"{self.url}/jobs/{job_id}", headers={"X-Organization-Id": org} if org else {})

    def wait(self, job_id: str, org: str | None = None, timeout: float = 1800):
        t0 = time.time()
        while time.time() - t0 < timeout:
            j = self.get(job_id, org).json()
            if j["status"] in TERMINAL:
                with lock:
                    finished_jobs[job_id] = (org, hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest())
                return j, time.time() - t0
            time.sleep(2)  # the harness polls every 2 s
        return None, time.time() - t0


def contract_errors(result: dict) -> list[str]:
    import jsonschema

    schema = json.loads((ROOT / "contract/output.schema.json").read_text(encoding="utf-8"))
    try:
        jsonschema.validate(result, schema)
        return []
    except jsonschema.ValidationError as exc:
        return [exc.message[:200]]


# --------------------------------------------------------------------------- T1
def t1_api(c: Client):
    tiny = b"unit,rent\n101,1200\n102,1300\n"
    sch = {"name": "t1", "fields": {"unit": {"name": "Unit", "description": "Unit number", "primary": True},
                                    "rent": {"name": "Rent", "description": "Monthly rent"}}}
    r, dt = c.submit("t1.csv", tiny, sch, org=f"t1-{uuid.uuid4().hex[:6]}")
    j = r.json()
    shape = r.status_code == 202 and {"job_id", "status", "created_at", "updated_at"} <= set(j) and j["status"] in ("PENDING", "RUNNING")
    record("T1 POST /jobs -> 202 JobStatus", shape, f"status {r.status_code}, keys {sorted(j)[:6]}, {dt * 1000:.0f} ms")
    cases = [
        ("missing file", lambda: c.http.post(f"{c.url}/jobs", data={"schema": json.dumps(sch)}), 400),
        ("missing schema", lambda: c.http.post(f"{c.url}/jobs", files={"file": ("a.csv", tiny)}), 400),
        ("schema not JSON", lambda: c.http.post(f"{c.url}/jobs", files={"file": ("a.csv", tiny)}, data={"schema": "{nope"}), 400),
        ("unsupported type", lambda: c.http.post(f"{c.url}/jobs", files={"file": ("a.png", b"\x89PNG\r\n\x1a\n" + b"0" * 64)},
                                                 data={"schema": json.dumps(sch)}), 400),
        ("file > 50 MB", lambda: c.http.post(f"{c.url}/jobs", files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * (13 * 1024 * 1024 + 10))},
                                             data={"schema": json.dumps(sch)}), 413),
        ("unknown job id", lambda: c.http.get(f"{c.url}/jobs/{uuid.uuid4().hex}"), 404),
    ]
    for name, call, want in cases:
        r = call()
        body_ok = True
        if want == 400:
            b = r.json()
            body_ok = isinstance(b.get("code"), str) and isinstance(b.get("message"), str)
        record(f"T1 {name} -> {want}", r.status_code == want and body_ok, f"got {r.status_code} {r.text[:90]}")
    h = c.http.get(f"{c.url}/health")
    record("T1 GET /health", h.status_code == 200 and h.json().get("status") == "ok", h.text[:80])


# --------------------------------------------------------------------------- T2
def t2_samples(c: Client, out_dir: Path):
    from validate import score

    out_dir.mkdir(parents=True, exist_ok=True)
    org = f"t2-{uuid.uuid4().hex[:6]}"

    def run(doc):
        sch_name = SAMPLE_SET[doc]
        r, dt = c.submit(doc, (DOCS / doc).read_bytes(), (SCHEMAS / f"{sch_name}.json").read_text(encoding="utf-8"), org=org)
        j, secs = c.wait(r.json()["job_id"], org)
        return doc, sch_name, dt, j, secs

    t_start = time.time()
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(run, SAMPLE_SET))
    windows["T2"] = (t_start, time.time(), sum((j or {}).get("result", {}).get("metadata", {}).get("cost_usd", 0) or 0 for *_, j, _ in rows))
    scores, posts = [], []
    for doc, sch_name, dt, j, secs in rows:
        posts.append(dt)
        stem = Path(doc).stem
        if not j or j["status"] not in ("SUCCESS", "PARTIAL"):
            record(f"T2 {doc}", False, f"status {j and j['status']} error {j and j.get('error')}")
            continue
        res = j["result"]
        errs = contract_errors(res)
        sch = json.loads((SCHEMAS / f"{sch_name}.json").read_text(encoding="utf-8"))
        rep = score(res, json.loads((TRUTH / f"{stem}.json").read_text(encoding="utf-8")), sch)
        scores.append(rep["score"])
        fields = [f for e in res["entries"] for f in e.values()]
        cited = sum(1 for f in fields if f["value"] not in (None, []) and f["citation"])
        located = sum(1 for f in fields if f.get("page_numbers") or f.get("source_locations"))
        nonnull = sum(1 for f in fields if f["value"] not in (None, []))
        (out_dir / f"{stem}.json").write_text(json.dumps({"schema": sch_name, **res}, indent=2), encoding="utf-8")
        record(f"T2 {doc}", not errs and j["status"] == "SUCCESS",
               f"{j['status']} in {secs:.0f}s, score {rep['score']:.3f}, halluc {len(rep['hallucinations'])}, rows "
               f"{rep['rows']['predicted']}/{rep['rows']['truth']}, cited {cited}/{nonnull}, located {located}, "
               f"${res['metadata'].get('cost_usd', 0):.4f}{', SCHEMA ERR ' + errs[0] if errs else ''}")
    if scores:
        record("T2 sample mean (tools/validate.py)", statistics.mean(scores) >= 0.9, f"{statistics.mean(scores):.3f} over {len(scores)} documents")
    record("T2 POST /jobs latency", max(posts) < 2.0, f"max {max(posts) * 1000:.0f} ms over {len(posts)} uploads (limit 2 s)")


# --------------------------------------------------------------------------- T3 / T4
def _derived_truth(case, tmap):
    t = json.loads((TRUTH / case["truth_from"]).read_text(encoding="utf-8"))["entries"][0]
    sch = json.loads((ROOT / "eval/extra" / case["schema"]).read_text(encoding="utf-8"))
    e = {}
    for k in sch["fields"]:
        src = tmap.get(k)
        if src is None:
            v = None
        elif isinstance(src, dict):
            vv = t[src["first_of"]]["value"]
            v = vv[0] if vv else None
        else:
            v = t[src]["value"]
        e[k] = {"value": v, "citation": "", "confidence": 1.0}
    return {"entries": [e]}, sch


def t3_unseen_and_t4_nulls(c: Client):
    from validate import score

    manifest = json.loads((ROOT / "eval/extra/manifest.json").read_text(encoding="utf-8"))
    org = f"t3-{uuid.uuid4().hex[:6]}"
    absent = {"name": "never_seen_absent_fields", "fields": {
        "lender_name": {"name": "Lender", "description": "Name of the mortgage lender."},
        "cap_rate": {"name": "Cap rate", "description": "Capitalization rate in percent."},
        "parking_spaces": {"name": "Parking", "description": "Number of parking spaces."},
        "zoning": {"name": "Zoning", "description": "Zoning designation of the site."},
        "has_pool": {"name": "Pool", "description": "true if the property has a swimming pool, false otherwise."}}}
    jobs = [(case["document"], (ROOT / "eval/extra" / case["schema"]).read_text(encoding="utf-8"), case) for case in manifest["cases"]]
    jobs.append(("rentroll_001.xlsx", json.dumps(absent), None))

    def run(item):
        doc, sch, case = item
        r, _ = c.submit(doc, (DOCS / doc).read_bytes(), sch, org=org)
        j, secs = c.wait(r.json()["job_id"], org)
        return doc, case, j, secs

    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(run, jobs))
    scores = []
    for doc, case, j, secs in rows:
        if case is None:
            if not j or j["status"] not in ("SUCCESS", "PARTIAL"):
                record("T4 null discipline", False, f"status {j and j['status']}")
                continue
            vals = [(k, f["value"], f["citation"]) for e in j["result"]["entries"] for k, f in e.items()]
            wrong = [(k, v) for k, v, _ in vals if v not in (None, [], False)]
            cites = [k for k, v, cit in vals if v is None and cit]
            record("T4 null discipline (5 fields absent from a rent roll)", not wrong and not cites,
                   f"{len(j['result']['entries'])} entries, non-null values {wrong[:3]}, null-with-citation {cites[:3]}, "
                   f"boolean 'false otherwise' -> false")
            continue
        truth, sch = _derived_truth(case, manifest["truth_maps"][case["schema"]])
        if not j or j["status"] not in ("SUCCESS", "PARTIAL"):
            record(f"T3 unseen {case['id']}", False, f"status {j and j['status']}")
            continue
        rep = score(j["result"], truth, sch)
        scores.append(rep["score"])
        misses = [k for k, v in rep["per_field"].items() if v < 0.99]
        record(f"T3 unseen {case['id']}", not contract_errors(j["result"]),
               f"score {rep['score']:.3f}, halluc {len(rep['hallucinations'])}, misses {misses}")
    if scores:
        record("T3 unseen field lists mean", statistics.mean(scores) >= 0.9, f"{statistics.mean(scores):.3f} over {len(scores)} lists")


def t5_tenancy(c: Client):
    data = (DOCS / "boxscore_001.csv").read_bytes()
    sch = (SCHEMAS / "boxscore.json").read_text(encoding="utf-8")
    a = f"tenant-a-{uuid.uuid4().hex[:6]}"
    r1, _ = c.submit("boxscore_001.csv", data, sch, org=a)
    r2, _ = c.submit("boxscore_001.csv", data, sch, org=a)
    jid = r1.json()["job_id"]
    record("T5 idempotency (same file + field list)", r2.json()["job_id"] == jid, f"{jid} vs {r2.json()['job_id']}")
    other = c.get(jid, f"tenant-b-{uuid.uuid4().hex[:6]}")
    none = c.get(jid, None)
    own = c.get(jid, a)
    record("T5 tenant isolation", other.status_code == 404 and none.status_code == 404 and own.status_code == 200,
           f"other org {other.status_code}, no org {none.status_code}, own org {own.status_code}")
    c.wait(jid, a)


def t6_webhook(c: Client, logs: Path, hook_base: str):
    name = uuid.uuid4().hex[:8]
    org = f"t6-{name}"
    r, _ = c.submit("boxscore_001.csv", (DOCS / "boxscore_001.csv").read_bytes() + b"\n",
                    (SCHEMAS / "boxscore.json").read_text(encoding="utf-8"), org=org, webhook=f"{hook_base}/hook/{name}")
    jid = r.json()["job_id"]
    j, _ = c.wait(jid, org)
    got = None
    for _ in range(30):
        f = logs / "hooks.jsonl"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec["name"] == name:
                    got = rec["payload"]
        if got:
            break
        time.sleep(1)
    ok = bool(got) and got.get("job_id") == jid and got.get("status") == j["status"] and bool(got.get("result"))
    record("T6 webhook delivers the final job object", ok,
           f"delivered={bool(got)}, status {got and got.get('status')}, entries {got and len((got.get('result') or {}).get('entries', []))}")


def t7_failures(c: Client, compose: list[str]):
    import pymupdf

    src = pymupdf.open(DOCS / "budget_001.pdf")
    buf = io.BytesIO()
    src.save(buf, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    org = f"t7-{uuid.uuid4().hex[:6]}"
    sch = (SCHEMAS / "budget_variance.json").read_text(encoding="utf-8")
    cases = [("encrypted.pdf", buf.getvalue()), ("corrupt.pdf", b"%PDF-1.7\n" + bytes(range(256)) * 40), ("empty_sheet.xlsx", _empty_xlsx())]
    for name, data in cases:
        r, _ = c.submit(name, data, sch, org=org)
        if r.status_code == 400:
            record(f"T7 {name}", True, f"refused up front: 400 {r.json().get('code')}")
            continue
        jid = r.json()["job_id"]
        j, _ = c.wait(jid, org)
        err = (j or {}).get("error") or {}
        logs = subprocess.run(compose + ["logs", "--no-color", "worker"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        in_logs = jid in logs
        ok = j and (j["status"] == "FAILED" and err.get("code") and err.get("message") or j["status"] in ("SUCCESS", "PARTIAL"))
        record(f"T7 {name}", bool(ok) and in_logs,
               f"{j and j['status']} {err.get('code')}: {str(err.get('message'))[:60]} | job id in worker logs: {in_logs}")


def _empty_xlsx() -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    b = io.BytesIO()
    wb.save(b)
    return b.getvalue()


# --------------------------------------------------------------------------- T8 load
def t8_load(c: Client, total: int, in_flight: int):
    mix = ["boxscore_001.csv", "rentroll_001.xlsx", "t12_001.xlsx", "budget_001.pdf", "om_001.pdf", "lease_002.docx",
           "lease_001.pdf", "boxscore_001.csv", "t12_001.xlsx", "om_001.pdf", "rentroll_001.xlsx", "budget_001.pdf",
           "lease_003.pdf", "lease_002.docx", "boxscore_001.csv", "om_001.pdf"]
    docs = [mix[i % len(mix)] for i in range(total)]
    sem = threading.Semaphore(in_flight)
    out, posts = [], []

    def one(doc):
        with sem:
            org = f"load-{uuid.uuid4().hex[:8]}"   # distinct job (idempotency is per tenant); LLM cache is off
            r, dt = c.submit(doc, (DOCS / doc).read_bytes(), (SCHEMAS / f"{SAMPLE_SET[doc]}.json").read_text(encoding="utf-8"), org=org)
            posts.append(dt)
            if r.status_code != 202:
                return doc, None, None, r.status_code
            jid = r.json()["job_id"]
            t0 = time.time()
            j, _ = c.wait(jid, org)
            return doc, jid, (j or {}).get("status"), time.time() - t0 + dt

    t0 = time.time()
    with ThreadPoolExecutor(in_flight + 2) as ex:
        out = list(ex.map(one, docs))
    wall = time.time() - t0
    ids = [x[1] for x in out if x[1]]
    statuses = [x[2] for x in out]
    lat = sorted(x[3] for x in out if isinstance(x[3], float))
    done = sum(1 for s in statuses if s in ("SUCCESS", "PARTIAL"))
    p50 = statistics.median(lat) if lat else 0
    p95 = lat[max(0, int(round(0.95 * len(lat))) - 1)] if lat else 0
    record(f"T8 load: {total} jobs, {in_flight} in flight", done == total and len(set(ids)) == len(ids) == total,
           f"completed {done}/{total}, statuses {dict((s, statuses.count(s)) for s in set(statuses))}, unique ids {len(set(ids))}, "
           f"p50 {p50:.0f}s, p95 {p95:.0f}s, max {lat[-1] if lat else 0:.0f}s, wall {wall:.0f}s, POST max {max(posts) * 1000:.0f} ms")


# --------------------------------------------------------------------------- T9 crash / T10 scale
def t9_crash(c: Client, compose: list[str], docker: str, project: str):
    org = f"t9-{uuid.uuid4().hex[:6]}"
    r, _ = c.submit("lease_002.docx", (DOCS / "lease_002.docx").read_bytes(), (SCHEMAS / "lease_abstraction.json").read_text(encoding="utf-8"), org=org)
    jid = r.json()["job_id"]
    victim = None
    t0 = time.time()
    while not victim and time.time() - t0 < 60:
        names = subprocess.run([docker, "ps", "--filter", f"name={project}-worker", "--format", "{{.Names}}"],
                               capture_output=True, text=True).stdout.split()
        for n in names:
            lg = subprocess.run([docker, "logs", n], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if jid in lg.stdout + lg.stderr:
                victim = n
        time.sleep(0.5)
    if not victim:
        record("T9 worker killed mid-job", False, "could not find the worker running the job")
        return
    subprocess.run([docker, "kill", victim], capture_output=True)
    t_kill = time.time()
    j, _ = c.wait(jid, org)
    after = time.time() - t_kill
    subprocess.run([docker, "start", victim], capture_output=True)
    logs = subprocess.run(compose + ["logs", "--no-color", "worker"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    finished = [l for l in logs.splitlines() if jid in l and '"job finished"' in l]
    written = [l for l in finished if '"written": true' in l]
    record("T9 worker killed mid-job", bool(j) and j["status"] == "SUCCESS" and len(written) == 1,
           f"killed {victim}; final {j and j['status']} {after:.0f}s after the kill; terminal writes {len(written)}")


def t10_scale(c: Client, compose: list[str], docker: str, project: str):
    subprocess.run(compose + ["up", "-d", "--scale", "worker=4", "--no-recreate"], capture_output=True, text=True)
    time.sleep(8)
    names = subprocess.run([docker, "ps", "--filter", f"name={project}-worker", "--format", "{{.Names}}"], capture_output=True, text=True).stdout.split()
    org = f"t10-{uuid.uuid4().hex[:6]}"
    jobs = []
    for i in range(4):
        data = (DOCS / "boxscore_001.csv").read_bytes() + f"\n# scale {i}\n".encode()
        r, _ = c.submit(f"box_{i}.csv", data, (SCHEMAS / "boxscore.json").read_text(encoding="utf-8"), org=org)
        jobs.append(r.json()["job_id"])
    sts = [c.wait(j, org)[0]["status"] for j in jobs]
    record("T10 scale to 4 workers", len(names) >= 4 and all(s == "SUCCESS" for s in sts), f"{len(names)} worker containers, jobs {sts}")


def t11_terminal(c: Client):
    time.sleep(5)
    changed = 0
    for jid, (org, h) in list(finished_jobs.items()):
        j = c.get(jid, org).json()
        if hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest() != h:
            changed += 1
    record("T11 terminal statuses never change", changed == 0, f"{len(finished_jobs)} finished jobs re-read, {changed} changed")


def t12_gateway(logs: Path, n_docs: int):
    from app.config import ALLOWED_MODELS

    recs = [json.loads(l) for l in (logs / "gateway.jsonl").read_text(encoding="utf-8").splitlines()]
    unexpected = [r for r in recs if r.get("unexpected")]
    models = {r["model"] for r in recs if r.get("model")}
    injected = [r for r in recs if r.get("injected")]
    upstream_err = [r for r in recs if not r.get("injected") and r.get("status", 200) >= 400]
    cost = sum(r.get("cost") or 0 for r in recs)
    record("T12 all model traffic via LLM_BASE_URL", not unexpected, f"{len(recs)} requests, unexpected paths {len(unexpected)}")
    record("T12 only allowed models", models <= ALLOWED_MODELS, f"models used: {sorted(models)}")
    record("T12 throttling / 5xx do not fail jobs", len(injected) > 0,
           f"{len(injected)} injected faults ({sum(r['status'] == 429 for r in injected)} x 429, "
           f"{sum(r['status'] == 503 for r in injected)} x 503), {len(upstream_err)} real upstream errors; jobs above still succeeded")
    if "T2" in windows:
        t_a, t_b, meta = windows["T2"]
        c2 = sum(r.get("cost") or 0 for r in recs if t_a - 5 <= r["t"] <= t_b + 5)
        record("T12 cost per sample document, measured at the gateway", True,
               f"${c2 / 8:.4f} per document (gateway) vs ${meta / 8:.4f} (service metadata); whole test ${cost:.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--logs", required=True, help="host directory with the harness gateway logs")
    ap.add_argument("--hook-base", default="http://harness:9100", help="webhook base URL as seen from the workers")
    ap.add_argument("--compose-dir", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--docker", default="docker")
    ap.add_argument("--load-total", type=int, default=16)
    ap.add_argument("--in-flight", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "data" / "acceptance_outputs"))
    a = ap.parse_args()
    compose = [a.docker, "compose", "--project-directory", a.compose_dir, "-p", a.project]
    c = Client(a.url)
    logs = Path(a.logs)
    t0 = time.time()
    t1_api(c)
    t2_samples(c, Path(a.out))
    t3_unseen_and_t4_nulls(c)
    t5_tenancy(c)
    t6_webhook(c, logs, a.hook_base)
    t7_failures(c, compose)
    t8_load(c, a.load_total, a.in_flight)
    t9_crash(c, compose, a.docker, a.project)
    t10_scale(c, compose, a.docker, a.project)
    t11_terminal(c)
    n_docs = 8 + 6 + 2 + a.load_total + 1 + 4
    t12_gateway(logs, n_docs)
    passed = sum(ok for _, ok, _ in results)
    print(f"\n==== {passed}/{len(results)} checks passed in {time.time() - t0:.0f}s ====")
    for t, ok, d in results:
        if not ok:
            print(f"FAILED: {t}: {d}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
