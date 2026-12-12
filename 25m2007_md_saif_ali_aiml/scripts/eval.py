#!/usr/bin/env python3
"""Eval loop: run the sample set, write outputs/, score with tools/validate.py, log history.

  python scripts/eval.py                       # in-process pipeline (no docker needed)
  python scripts/eval.py --http http://localhost:8080   # through the running service
  python scripts/eval.py --only lease_001,t12_001 --label "try haiku arbiter"

Every run appends one line per document to eval/history.csv (git sha, label, score, cost,
latency, model calls) so the effect of each change is visible over time.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if v.strip() and not os.environ.get(k.strip()):
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def build_extra(sample: Path, only, items: list) -> tuple[Path, Path]:
    """Materialise eval/extra: schemas + truths derived from the sample answers (kept under data/)."""
    extra = ROOT / "eval" / "extra"
    man = json.loads((extra / "manifest.json").read_text(encoding="utf-8"))
    sdir, tdir = ROOT / "data" / "extra_schemas", ROOT / "data" / "extra_truth"
    sdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    for case in man["cases"]:
        if only and case["id"] not in only:
            continue
        schema = json.loads((extra / case["schema"]).read_text(encoding="utf-8"))
        (sdir / f"{schema['name']}.json").write_text(json.dumps(schema), encoding="utf-8")
        src = json.loads((sample / "sample-data-output-validated" / case["truth_from"]).read_text(encoding="utf-8"))
        src_entry = src["entries"][0]
        entry = {}
        for key, m in man["truth_maps"][case["schema"]].items():
            if m is None:
                v = None
            elif isinstance(m, dict) and "first_of" in m:
                lst = src_entry[m["first_of"]]["value"]
                v = lst[0] if isinstance(lst, list) and lst else None
            else:
                v = src_entry[m]["value"]
            entry[key] = {"value": v, "citation": "", "confidence": 1.0}
        (tdir / f"{case['id']}.json").write_text(json.dumps({"schema": schema["name"], "entries": [entry],
                                                             "metadata": {}}), encoding="utf-8")
        items.append((case["id"], sample / "sample-data-documents" / case["document"], schema["name"],
                      extra / case["schema"]))
    return sdir, tdir


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "nogit"


async def run_direct(items, out_dir: Path) -> dict:
    from app.pipeline.runner import run_extraction

    async def one(doc_id, path, schema_name, schema_path):
        t0 = time.time()
        oc = await run_extraction(path, schema_path.read_text(encoding="utf-8"), started_at=t0)
        return doc_id, schema_name, oc.status, oc.result, oc.error, time.time() - t0

    results = await asyncio.gather(*(one(*it) for it in items))
    return {r[0]: r for r in results}


async def run_http(items, base: str) -> dict:
    import httpx

    async with httpx.AsyncClient(timeout=60) as c:
        jobs = {}
        for doc_id, path, schema_name, schema_path in items:
            with open(path, "rb") as fh:
                r = await c.post(f"{base}/jobs", files={"file": (path.name, fh)},
                                 data={"schema": schema_path.read_text(encoding="utf-8")})
            r.raise_for_status()
            jobs[doc_id] = (r.json()["job_id"], schema_name, time.time())
        out = {}
        while len(out) < len(jobs):
            await asyncio.sleep(2)
            for doc_id, (jid, schema_name, t0) in jobs.items():
                if doc_id in out:
                    continue
                d = (await c.get(f"{base}/jobs/{jid}")).json()
                if d["status"] in ("SUCCESS", "PARTIAL", "FAILED"):
                    out[doc_id] = (doc_id, schema_name, d["status"], d.get("result"), d.get("error"), time.time() - t0)
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", help="base URL of a running service (default: in-process)")
    ap.add_argument("--only", help="comma-separated document ids")
    ap.add_argument("--label", default="", help="free text stored in history")
    ap.add_argument("--sample-dir", default=str(ROOT / "sample"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--extra", action="store_true",
                    help="run eval/extra: unseen field lists on the sample documents (answers derived at runtime)")
    ap.add_argument("--strategy", help="EXTRACT_STRATEGY for this run (ensemble | gated | cascade)")
    args = ap.parse_args()
    if args.strategy:
        os.environ["EXTRACT_STRATEGY"] = args.strategy

    load_dotenv(ROOT / ".env")
    os.environ.setdefault("DATA_DIR", str(ROOT / "data"))
    sample = Path(args.sample_dir)
    out_dir = Path(args.out or (ROOT / "data" / "extra_outputs" if args.extra else ROOT / "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    items = []
    schema_dir = sample / "schemas"
    truth_dir = sample / "sample-data-output-validated"
    if args.extra:
        schema_dir, truth_dir = build_extra(sample, only, items)
    else:
        with open(sample / "manifest.csv", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if only and row["document_id"] not in only:
                    continue
                items.append((row["document_id"], sample / "sample-data-documents" / row["file"], row["schema_name"],
                              sample / "schemas" / f"{row['schema_name']}.json"))

    t0 = time.time()
    results = asyncio.run(run_http(items, args.http.rstrip("/")) if args.http else run_direct(items, out_dir))
    wall = time.time() - t0

    for doc_id, (_, schema_name, status, result, error, secs) in results.items():
        if result:
            payload = {"schema": schema_name, **result}
            (out_dir / f"{doc_id}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        else:
            print(f"!! {doc_id}: {status} {error}")

    # Score with the official validator.
    validator = ROOT / "tools" / "validate.py"
    scores: dict[str, float] = {}
    if validator.exists():
        proc = subprocess.run([sys.executable, str(validator), str(out_dir), "--schema-dir", str(schema_dir),
                               "--truth-dir", str(truth_dir)],
                              capture_output=True, text=True)
        print(proc.stdout)
        for m in re.finditer(r"SCORE\s+(\S+)\.json: ([\d.]+)", proc.stdout):
            scores[m.group(1)] = float(m.group(2))
        if proc.returncode != 0:
            print("VALIDATOR REPORTED CONTRACT VIOLATIONS")

    hist = ROOT / "eval" / "history.csv"
    hist.parent.mkdir(exist_ok=True)
    new = not hist.exists()
    ts = dt.datetime.now().isoformat(timespec="seconds")
    total_cost = 0.0
    with open(hist, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")  # repository files are LF (.gitattributes)
        if new:
            w.writerow(["timestamp", "git_sha", "label", "mode", "document", "status", "score", "cost_usd",
                        "latency_s", "model_calls", "cache_hits"])
        for doc_id, (_, _, status, result, _, secs) in sorted(results.items()):
            meta = (result or {}).get("metadata", {})
            total_cost += meta.get("cost_usd", 0) or 0
            label = (f"[{os.environ.get('EXTRACT_STRATEGY')}] " if args.strategy else "") + args.label
            w.writerow([ts, git_sha(), label, "http" if args.http else "direct", doc_id, status,
                        scores.get(doc_id, ""), meta.get("cost_usd", ""), round(secs, 1), meta.get("model_calls", ""),
                        (meta.get("pipeline") or {}).get("llm_cache_hits", "")])
    print(f"\n{'doc':22s} {'status':8s} {'score':>6s} {'cost$':>8s} {'uncached$':>9s} {'secs':>6s} calls")
    equiv_total = 0.0
    for doc_id, (_, _, status, result, _, secs) in sorted(results.items()):
        meta = (result or {}).get("metadata", {})
        equiv = (meta.get("pipeline") or {}).get("cost_usd_if_uncached", meta.get("cost_usd", 0)) or 0
        equiv_total += equiv
        print(f"{doc_id:22s} {status:8s} {scores.get(doc_id, float('nan')):6.3f} {meta.get('cost_usd', 0):8.4f} "
              f"{equiv:9.4f} {secs:6.1f} {meta.get('model_calls', 0)}")
    if scores:
        print(f"\nMEAN SCORE {sum(scores.values()) / len(scores):.3f}   total cost ${total_cost:.4f}"
              f"   if uncached ${equiv_total:.4f}   wall {wall:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
