# Document Extraction Service

Takes a commercial real estate document (PDF, DOCX, XLSX or CSV) and a field list, and returns
the extracted values as contract-valid JSON. See [DESIGN.md](DESIGN.md) for how it works and why.

## Run it

```bash
cp .env.example .env          # then put your key in LLM_API_KEY
docker compose up --build     # redis + api on :8080 + 2 workers
curl localhost:8080/health    # {"status":"ok","version":"1.0.0"}
```

All model traffic goes through `LLM_BASE_URL` / `LLM_API_KEY` (read at runtime; compose also
takes them from the shell environment). Nothing else is needed. If `LLM_BASE_URL` is missing,
the service still starts but logs a warning and falls back to the public OpenRouter URL.

Submit a document and poll for the result:

```bash
curl -s -X POST localhost:8080/jobs \
  -F "file=@lease.pdf" \
  -F "schema=<lease_abstraction.json"          # -> 202 {"job_id": "...", "status": "PENDING", ...}

curl -s localhost:8080/jobs/<job_id>           # PENDING -> RUNNING (stage) -> SUCCESS | PARTIAL | FAILED
```

Optional: `X-Organization-Id` header (tenant isolation: other tenants get 404), `webhook_url`
form field (the final job object is POSTed there).

### Scaling

```bash
docker compose up --scale worker=6      # each worker runs WORKER_CONCURRENCY (default 6) jobs at once
```

Workers share one Redis queue; adding workers adds throughput linearly until the model gateway's
rate limit is the bottleneck. Tunables are in `.env.example`.

### Logs

Every log line is JSON with the `job_id`, so `docker compose logs worker | grep <job_id>` shows a
job's whole story: stages, every model call (model, tokens, latency), retries, warnings, and for a
failed job the error code, message and traceback.

## Evaluate on the sample set

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt   # (bin/ on Linux/macOS)
python scripts/eval.py                          # in-process, no docker needed
python scripts/eval.py --http http://localhost:8080   # same, through the running service
python tools/validate.py outputs/ --schema-dir sample/schemas --truth-dir sample/sample-data-output-validated
python -m pytest -q tests                       # offline unit tests (no model calls)
```

`scripts/eval.py` writes `outputs/<document>.json`, scores them with `tools/validate.py` and
appends one line per document to `eval/history.csv` (git sha, score, cost, latency).

## Acceptance test (everything the brief asks, end to end)

```bash
python scripts/acceptance.py --url http://localhost:8080 --logs <gateway logs> \
    --compose-dir . --project <compose project>
```

`scripts/acceptance.py` drives a running service through 12 groups of checks and
`scripts/harness_gateway.py` stands in for the graders' gateway (it forwards to OpenRouter, logs
every call and injects ~15 % 429/503 faults). Last run, service started **from the submission
zip on an empty Docker** with `LLM_CACHE=0` ([eval/acceptance_report.txt](eval/acceptance_report.txt)):
**39/39 checks passed.**

| Area | Result |
|---|---|
| Clean-machine start | `docker compose up` on an empty Docker (pull + build + start) → `/health` in **54.6 s**; 2–6 s once the image exists |
| API contract | 202 + JobStatus, `POST /jobs` ≤ 130 ms, 400 (missing file / schema, bad JSON, unsupported type), 413 (> 50 MB), 404 |
| Sample set, all four file types | 8/8 SUCCESS, mean **0.965**, 0 hallucinations, every non-null value cited with page / cell |
| Unseen field lists | mean **0.971**, 0 hallucinations |
| Null discipline | 5 fields absent from the document → all null, empty citations; "false otherwise" → false |
| Tenancy, idempotency, webhook | other tenant 404; same file + list → same job; webhook delivers the final job |
| Failures say why | encrypted / corrupt PDF, empty XLSX → FAILED with code + message, job id in the logs |
| Load, 10 in flight, cache off, faults on | **16/16 SUCCESS**, p50 27 s, p95 56 s, no lost or duplicated jobs |
| Worker killed mid-job | SUCCESS 94 s after the kill, exactly one terminal write |
| Scaling | `--scale worker=4`: all jobs SUCCESS |
| Terminal statuses | 40 finished jobs re-read: none changed |
| Gateway rules | 400 calls, all via `LLM_BASE_URL`, only allowed models, 52 injected faults survived; cost measured at the gateway **$0.0234 / document** (service metadata: $0.0233) |

## Scores on the sample set

`python tools/validate.py outputs/ --schema-dir sample/schemas --truth-dir sample/sample-data-output-validated`:
every output prints `VALID`.

| Document | Kind | Score | Rows | Halluc. | Cost (USD) | Latency |
|---|---|---|---|---|---|---|
| boxscore_001 | CSV | **1.000** | 10/10 | 0 | 0.0017 | 9 s |
| budget_001 | PDF (digital) | **0.999** | 55/55 | 0 | 0.0125 | 50 s |
| lease_001 | PDF (scanned, 25 p) | **0.900** | 1/1 | 0 | 0.0628 | 52 s |
| lease_002 | DOCX (+2 embedded page images) | **0.950** | 1/1 | 0 | 0.0344 | 45 s |
| lease_003 | PDF (scanned, 21 p) | **0.850** | 1/1 | 0 | 0.0827 | 60 s |
| om_001 | PDF (mixed, 22 p) | **1.000** | 1/1 | 0 | 0.0232 | 20 s |
| rentroll_001 | XLSX (3,058 rows) | **1.000** | 325/325 | 0 | 0.0036 | 26 s |
| t12_001 | XLSX | **0.999** | 119/119 | 0 | 0.0040 | 51 s |
| **Mean** | | **0.962** | | **0** | **0.028** | |

Uncached runs of the final code (`LLM_CACHE=0`; the four single-entry documents were re-run after
the last prompt change). **Every remaining miss is free-text wording** (an article added or
dropped, an amount written in words as well as digits, a trailing qualifier); no value is wrong
and none is invented. Lease scores move by ±0.025 between runs on that wording alone (0.962–0.968
over the last runs). The curated hints use invented examples only; a much earlier version quoted
sample answers as format examples and scored 0.975.

**Unseen field lists** (`python scripts/eval.py --extra`): five cases with new keys and wording
and no curated hints, scored against answers derived at runtime from the sample answers: **0.957–0.972** on the final code; the only misses are `suite` returned as "214W" where the answer key has "Suite 214W".

**How the extraction strategy was chosen** (`--strategy ensemble|gated|cascade`, DESIGN.md):
evidence-gated doubt scored 0.965 on 9 single-entry cases, against 0.957 for the plain ensemble
and 0.959 for the single-reader cascade. On the full sample set it costs 25 % less than the
previous version at the same score.

Every iteration is in [eval/history.csv](eval/history.csv): 0.950 → 0.975 → 0.978 → 0.975, then
0.966 / 0.959 with invented hint examples, 0.968 with the address-name rule; cost fell from $0.058
to $0.025 per document.

Load test (`scripts/load_test.py --in-flight 10 --total 20 --unique`, final code in Docker):
20/20 SUCCESS, p50 30 s, p95 59 s, `POST /jobs` p50 77 ms, no lost or duplicated jobs.

Time limits: a job whose budget is already spent (e.g. after a long queue) ends as a
contract-valid PARTIAL within seconds instead of hanging; `Retry-After` is capped at 60 s and a
backoff never sleeps past the deadline.

Verified with Docker, starting from a fresh `git clone` of the final commit (Docker 29.9):
- `GET /health` answers 13 s after `docker compose up --build` (6.5–11.8 s for `up` alone in
  earlier runs); no startup warnings with `.env` in place.
- The sample set over HTTP, cold cache: the table above, all 8 SUCCESS, 0 hallucinations.
- **Crash test:** `docker kill` on the worker running a job, 0.6 s after it started. The other
  worker picked it up as attempt 2 and wrote SUCCESS exactly once, 122 s after the kill.
- Webhook guard: `http://169.254.169.254/...` and `http://localhost/...` are refused with 400,
  a public URL is accepted.

Extreme edge cases (`scripts/edge_cases.py`), all behave:
- a scanned lease pasted into Word (images only);
- European number formats (`1.234,56`);
- a 70-field list;
- a table continuing on a second sheet;
- a field list that doesn't fit the document (no invented rows);
- blank scans (all null);
- an encrypted PDF (clear FAILED);
- a 40,000-row CSV (40,000 rows for $0.0035).

Robustness (`scripts/robustness.py`):
- Unseen field lists (single-entry and table), fields absent from the document (all null), a
  semicolon CSV, an XLSX with shuffled columns, the budget PDF converted to scanned images
  (0.997) and a DOCX table all behave.
- Corrupt and empty files fail with a clear error code.
