# DESIGN

## Summary (one page)

**Result on the sample set:** mean **0.962–0.968** over the last cold runs (`tools/validate.py`), all 8 outputs VALID, **0 hallucinations, 0 missing/extra rows, every miss is free-text wording**, **$0.025–0.028 per document** (OCR included). Unseen field lists: **0.957–0.972**. 10 documents in flight: p50 27–29 s, p95 52–56 s.

**Core idea: pay for certainty only where the evidence says it is missing.** Each value climbs a ladder of increasingly expensive checks and stops at the first rung that settles it:

| Rung | What settles a value | Cost |
|---|---|---|
| 0. Code | parsing, spreadsheet plans run on every row, arithmetic, derivations, normalisation, absence rules read from the field list | $0 |
| 1. Two cheap readers | gpt-6-luna + claude-haiku-5.5 (different providers → independent errors), each with quote + page | ~$0.005 / doc |
| 2. Evidence | do they agree *in meaning*? is the quote in the document? is the number on that page? is one reader unsure? | $0 |
| 3. Strong model | claude-sonnet-5.5 sees both readings, their evidence, and only the cited pages | only on real doubt |

**What counts as doubt** is the key decision. Not doubt: `false` vs `null` on a "false otherwise" field, the same answer worded differently, one reader's quote found in the document and the other's not. Doubt: real disagreement on a judgement field; *agreement on a judgement field where one reader is unsure*; agreement nothing in the document supports. This rule beat a plain two-model ensemble and a one-reader cascade in a measured experiment (Appendix A).

**Routes** depend only on the document and the field list, never on the list's name: no primary field → the ladder above; primary field + XLSX/CSV → **"LLM plans, code executes"** (two cheap planners write a JSON plan, code runs it on every row, cell-cited; Sonnet only if the plans disagree); primary field + PDF/DOCX → page-wise rows, every cell checked against its page. Models never do arithmetic: calculated values come back as expressions and are evaluated by a restricted AST evaluator.

**Field lists are a first draft, not a dependency.** Curated hints exist for the six sample lists but apply **per key**; every key they do not cover goes through a cheap LLM "compiler" (types, scope, guidance), with keyword heuristics as the last fallback. Derivations and row checks apply only when every field they reference exists. Hint examples are invented, never taken from the sample answers.

**Service.** FastAPI + Redis reliable queue (`BLMOVE` pending → processing, heartbeats, reaper, max 3 attempts). The terminal status is a `WATCH/MULTI` compare-and-set, written once; each run carries an **owner token**, so a worker cut off from Redis and reaped stops its run within 10 s and cannot ack, notify or clean up for the new owner. `POST /jobs` returns in ~60–300 ms; identical file + field list is idempotent; `X-Organization-Id` isolates tenants. Deadlines count from submission (soft 20 min → PARTIAL with what exists, hard 27 min). Provider errors: backoff + jitter, `Retry-After`, shared 429 cooldown, cross-provider fallback. `docker compose up --scale worker=N` scales out.

**Status semantics.** SUCCESS = every field attempted (fallbacks that still produced data are listed in `metadata.pipeline.warnings`); PARTIAL = data may be missing (page unread or not OCR'd, chunk or arbiter failed, deadline); FAILED = unreadable input or internal error, with code and message.

**Honest caveats.**
- *Cost in metadata is an estimate* when the gateway does not report `usage.cost`; it then comes from the price table in `app/config.py`. The scored cost is the grader's own measurement.
- *LLM cache* (`LLM_CACHE=1`) is on by default; keys hash the full request (document text included), so one tenant's document can never answer another's request. All numbers above are from cold-cache runs (`LLM_CACHE=0`, or a fresh container).
- *Hints were written against the samples*, so expect lower accuracy on new documents; the 0.972 on unseen lists reuses the sample documents.
- *Webhooks* refuse loopback, link-local (cloud metadata) and reserved targets at submission and again after DNS resolution; private networks stay allowed (a harness on the same Docker network) unless `WEBHOOK_ALLOW_PRIVATE=0`.
- *Git history:* the first seven commits were made within seconds of each other from code written before the repository was initialised; everything after that was committed as it was done.

---

## Appendix

### A. How the doubt rule was chosen (`eval/history.csv`)

The arbiter log of the first version showed Sonnet being paid on every lease for `letter_of_credit_required` / `renewal_option_exists` / `early_termination_right`, and for wording differences in `late_fee`. None of that was doubt. Investigating it exposed a bug: `values_equal(True, True)` was **False** because booleans went down the numeric path; the old ensemble's boolean accuracy was an accident of paying Sonnet for every boolean.

Three strategies on 9 single-entry cases (4 sample documents + 5 **unseen field lists** with answers derived at runtime). The cheap readings were identical across runs, so only the decision logic differed:

| Strategy | Sample | Unseen lists | All 9 | Cost if uncached |
|---|---|---|---|---|
| ensemble: Sonnet on any exact disagreement (bug fixed) | 0.956 | 0.957 | 0.957 | $0.316 |
| **gated: evidence-defined doubt (default)** | **0.956** | **0.972** | **0.965** | $0.323 |
| cascade: one cheap reader, second only on doubtful fields | 0.942 | 0.972 | 0.959 | **$0.227** |
| cascade v2: second reader on all non-numeric fields | 0.956 | 0.943 | 0.949 | $0.326 |

- **Why gated wins:** both cheap readers read a relocation clause ("tenant may terminate *instead of being moved*") as an early-termination option, one only 60 % sure. The ensemble accepted their agreement; "agreement on a judgement field needs both readers confident" catches it.
- **Why the cascade loses:** a *grounded but incomplete* answer (a bare "airport" for a submarket whose full name is "<City> International Airport") is in the text, so no evidence check flags it, but a second cheap reader disagrees. It stays available as `EXTRACT_STRATEGY=cascade` (~30 % cheaper, −0.006).
- On the full sample set gated cost 25 % less than the ensemble; Sonnet settles 0–2 of 40 lease fields instead of 4–7.

**Generalisation round (measured, then kept or rejected).** Three generic ideas were tested on the 9 single-entry cases with identical cached model answers where possible:
- *Kept:* "buildings are often named by their street address; that is the property name". The curated hint said "not the street address with city", which made the arbiter null a correct, quoted name; with the rule both readers agree and the arbiter is not needed. It sits in the reader prompt, so it helps unseen field lists too.
- *Kept:* "a right that exists only as a remedy (casualty, condemnation, relocation, landlord default) is not an option". The curated lease hint had it, but unseen field lists did not: the readers called a relocation remedy an early-termination option and the arbiter's call varied run to run. In the reader prompt it now holds for every field list; the lease with a real stand-alone option still returns true.
- *Rejected:* snapping near-verbatim free text to the document's exact span. The answer key's free text is not consistently verbatim (sometimes shorter, sometimes paraphrased), so it fired once in 9 cases and made that answer slightly worse.
- *Rejected:* telling the arbiter "a quoted value beats an unsure null". It flipped a correct `false` (a relocation clause read as a termination right) to a wrong `true`. Wrong values cost more than nulls, so the arbiter keeps the final say on disputed fields.

**Confidence** follows the path a value took, calibrated on the sample leases (every wrong answer previously carried 0.97, all of them long phrases the readers agreed on in meaning only): exact agreement with strong evidence 0.97; long phrase 0.88; agreement in meaning only 0.8; evidence-resolved disagreement 0.85; arbiter answers at most 0.9 × evidence factor; unsupported answers become null.

### B. Spreadsheets: plans from two cheap planners

A model reads a compact preview and writes a plan: which rows are records, blocks (a unit line plus its charge lines), the column for each field, `block_sum` / `count_nonzero`, section tracking, and `classify` for judgement fields such as the T12 category. `table_grid.run_plan` applies it to every row, so values are exact and cell-cited; a 40,000-row CSV costs $0.0035. Plans are validated (row count, unique keys, numeric types, arithmetic row checks) and repaired with the evidence.

| Planner | Score (rent roll / T12 / box score) | Cost per file |
|---|---|---|
| haiku | 1.000 on all three | ~1/20 of Sonnet |
| luna | 1.000 on all three | ~1/20 of Sonnet |
| Sonnet | 1.000 on all three | $0.015–0.077 |
| deepseek | 0.941 / 0.856, and its plans **passed every automatic check** | — |

Because a wrong plan can pass every check, both cheap plans are executed and compared cell by cell; at ≥ 99.5 % agreement the plan is accepted, otherwise Sonnet plans (this happened on the rent roll in the final run: $0.039 instead of $0.004, same score).

### C. OCR and parsing

OCR model chosen by a side-by-side test on two scanned pages (a handwritten amendment that strikes out one rent figure and writes in another, and a rent table): all four candidates read the table; qwen missed the strike-through and took 67–150 s per page; glm's $0 was promotional pricing and it spends hidden reasoning tokens; **haiku: 5–8 s per page, struck and handwritten figures marked correctly (`[struck: …] [handwritten: …]`), ~$0.001 per page.** Only pages without a usable text layer are OCR'd. Digital PDF pages are rebuilt on a character grid from word positions so table columns stay aligned. DOCX keeps reading order, estimates pages, and turns embedded page images (≥ 500 px) into OCR pages.

### D. Edge cases (`scripts/robustness.py`, `scripts/edge_cases.py`)

| Input | Behaviour |
|---|---|
| Scanned lease pasted into Word (images only) | page images become OCR pages in place; checked values correct (used to FAIL) |
| Scanned page inside a text DOCX | read (the sample DOCX lease has two; they were silently ignored) |
| `1.234,56`, `12 345,00`, `1,234-`, `€ 2.500,00` | parsed correctly (were wrong values, the costliest error) |
| 70-field list | split into concurrent groups of 25; no output truncation |
| Table continuing on a second sheet; semicolon CSV; shuffled columns | 0.999 / 1.000 / 1.000 against the original answers |
| Budget PDF converted to images | 0.997 |
| Field list that does not fit the document; blank scans; absent fields | **no invented rows or values**; nulls |
| Field list reusing a known name with different keys | unmatched keys compiled, not left untyped (test) |
| `"primary": "true"` as a string; fields given as a list; CSV named `.dat` / `.xls` | accepted (content decides the type); legacy binary Office files and images get 400 |
| Job whose time budget is already spent (long queue) | contract-valid PARTIAL in < 4 s, no model calls, instead of a hang or FAILED |
| Gateway sends `Retry-After: 900` | capped at 60 s; a backoff that would cross the deadline falls back to the next model instead |
| Corrupt / encrypted / empty file | FAILED with `DOCUMENT_UNREADABLE` and a reason |

### E. Service measurements

- Final code in Docker, 10 in flight, 20 unique jobs: 20/20 SUCCESS, p50 30 s, p95 59 s, `POST /jobs` p50 77 ms, no lost or duplicated jobs (earlier version: 16/16, p50 75 s, p95 129 s).
- **Clean machine:** on an empty Docker, `docker compose up` (pull + build + start) took 88 s to `/health`, over the 60 s the brief allows if build time counts. Fixed by installing with uv (parallel downloads), installing PyMuPDF without its optional layout/LLM add-ons (onnxruntime, numpy, networkx: ~45 MB never imported; parsing every sample and edge file is byte-identical without them), and building the image once instead of per service: **54.6 s**. With the image present: 2–6 s.
- **Acceptance run** (`scripts/acceptance.py`, from the submission zip, cache off, a test gateway injecting ~15 % 429/503): 39/39 checks; gateway-measured cost $0.0234 per sample document.
- **Crash test** (final code): `docker kill` on the worker running a job → the other worker runs attempt 2 → SUCCESS 122 s after the kill, exactly one terminal status.

| Job | Model |
|---|---|
| OCR | claude-haiku-5.5 (→ gpt-6-luna → glm-5.3-flash) |
| Readers, planners, row transcription, classification | gpt-6-luna + claude-haiku-5.5 ($0.10/$0.50 per M tokens) |
| Arbiter / plan tiebreak (doubt only) | claude-sonnet-5.5 (→ gpt-6.1-sol → gemini-3.1-pro) |

Gemini models reason by default (flash used 227 output tokens on a two-field reply), so they are last-resort fallbacks. Final cold run per document: box score $0.002, rent roll $0.004 ($0.039 when the cheap plans disagree and Sonnet plans), T12 $0.004, OM $0.011, budget $0.013, DOCX lease $0.028, scanned leases $0.059 / $0.078 (OCR and arbiter calls vary run to run). **Total development spend: about $7.70 of $10.**

### F. What broke, and where the answers are arguable

| Problem | Fix |
|---|---|
| Sonnet paid for non-doubts; `True == True` compared numerically | evidence-defined doubt; comparison fixed; tests |
| Both cheap readers wrong but agreeing (relocation clause) | judgement fields need both readers confident |
| Rent roll 330/325 rows (a "future residents" list) | repeated primary key → plan repair; dedupe as a net |
| "0 if none" deposits came back null | absence rules read from the field descriptions |
| Scanned pages inside DOCX ignored; image-only DOCX failed | embedded images become OCR pages |
| European / accounting number formats misread | locale-aware separator parsing |
| Hints quoted sample answers as format examples (0.975) | invented examples, checked against every answer (0.959–0.966) |
| A misleading hint nulled an address-style building name | generic naming rule in the reader prompt (0.968, every miss is wording) |
| Reused list name skipped the compiler for unknown keys | hints per key; compiler on the rest |
| A partitioned worker could run a job twice and ack the new owner's entry | owner token checked by heartbeat, finish, ack, webhook, cleanup |
| fakeredis `BLMOVE` returned instantly, starving the event loop | instant empty claims sleep briefly |
| Clean-machine `docker compose up` took 88 s to `/health` (brief: 60 s) | uv, PyMuPDF without unused add-ons, image built once: 54.6 s |
| 10 MB workbook (150k rows) used ~1 GB RAM: a 50 MB upload could OOM a worker and every job on it | streaming mode from 3 MB (193 MB peak), merged ranges read from the XML, parse timeout scales with size |
| Field list with a UTF-8 BOM or in UTF-16 → 400 (a failed document) | decoded and accepted |
| Hard deadline / unexpected bug → FAILED with no output | PARTIAL with a contract-valid all-null result, reason in metadata, traceback in logs |
| Unseen lease lists: a relocation remedy read as an early-termination option (a wrong value) | generic "remedy is not an option" rule in the reader prompt |
| Gateway rejecting JSON mode in other words → model skipped | any 400/422 in JSON mode retried once without `response_format` |
| Zip shipped CRLF copies of LF files (looks modified after unzip on Linux) | working tree refreshed; `make_submission.py` refuses CRLF copies |

- **budget_001, one GL comment:** the answer moves a sentence to the end of the comment; in the PDF it is mid-comment, as we extract it.
- **lease_002 `total_base_rent`** = 19 × monthly rent ignores the 3 abated months; we follow the answer's convention.
- Remaining misses are free-text wording (an article added or dropped, an amount written in words as well as digits, a trailing parenthetical); the brief says the real scorer is more lenient on free text.

### G. With another week

1. Learn the doubt thresholds and confidence from a larger labelled set (logistic calibration of the evidence features) instead of hand-set cut-offs.
2. Per-field routing from history: fields the readers never disagree on take one reader.
3. Prompt caching of the shared document prefix for the two readers.
4. PDF tables through the plan route (cell grid from word coordinates).
5. Object storage for uploads, a dead-letter list, Prometheus metrics.
