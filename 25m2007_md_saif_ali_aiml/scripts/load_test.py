#!/usr/bin/env python3
"""Load test that mimics the scoring harness.

Keeps `--in-flight` documents submitted at all times (default 10), polls every 2 s, and reports
completion rate, p50/p95 latency, terminal statuses, and whether any job was lost (never reached
a terminal status in time) or duplicated (a terminal status changed after it was first seen).

  python scripts/load_test.py --url http://localhost:8080 --total 30
  python scripts/load_test.py --url http://localhost:8080 --total 30 --unique   # defeat idempotency/caching

--unique appends a random byte comment to CSV files and a random org header so every submission
is a distinct job (otherwise identical documents return the existing job, by design).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import random
import statistics
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
TERMINAL = {"SUCCESS", "PARTIAL", "FAILED"}


def load_items(sample: Path):
    items = []
    with open(sample / "manifest.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            items.append((sample / "sample-data-documents" / row["file"],
                          (sample / "schemas" / f"{row['schema_name']}.json").read_text(encoding="utf-8")))
    return items


async def run(args):
    items = load_items(Path(args.sample_dir))
    sem = asyncio.Semaphore(args.in_flight)
    results = []
    anomalies = []

    async def one(i: int, client: httpx.AsyncClient):
        path, schema = items[i % len(items)]
        headers = {"X-Organization-Id": f"load-{uuid.uuid4().hex[:8]}"} if args.unique else {}
        async with sem:
            t0 = time.time()
            for attempt in range(10):
                r = await client.post(f"{args.url}/jobs", files={"file": (path.name, path.read_bytes())},
                                      data={"schema": schema}, headers=headers)
                if r.status_code != 429:
                    break
                await asyncio.sleep(float(r.headers.get("Retry-After", 2)))
            submit_ms = (time.time() - t0) * 1000
            if r.status_code != 202:
                results.append({"doc": path.name, "status": f"HTTP {r.status_code}", "secs": 0, "submit_ms": submit_ms})
                return
            jid = r.json()["job_id"]
            first_terminal = None
            while time.time() - t0 < args.timeout:
                await asyncio.sleep(2)
                d = (await client.get(f"{args.url}/jobs/{jid}", headers=headers)).json()
                if d.get("status") in TERMINAL:
                    first_terminal = d["status"]
                    break
            secs = time.time() - t0
            if first_terminal is None:
                anomalies.append(f"LOST: {path.name} job {jid} not terminal after {args.timeout}s")
            else:
                # terminal statuses must never change
                await asyncio.sleep(2)
                d2 = (await client.get(f"{args.url}/jobs/{jid}", headers=headers)).json()
                if d2.get("status") != first_terminal:
                    anomalies.append(f"CHANGED: {jid} {first_terminal} -> {d2.get('status')}")
            results.append({"doc": path.name, "status": first_terminal or "TIMEOUT", "secs": secs,
                            "submit_ms": submit_ms, "job": jid})

    async with httpx.AsyncClient(timeout=60) as client:
        t0 = time.time()
        await asyncio.gather(*(one(i, client) for i in range(args.total)))
        wall = time.time() - t0

    lat = sorted(r["secs"] for r in results if r["status"] in TERMINAL)
    subs = sorted(r["submit_ms"] for r in results)
    by_status: dict[str, int] = {}
    for r in results:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    ok = sum(1 for r in results if r["status"] in ("SUCCESS", "PARTIAL"))
    print(f"jobs: {len(results)}  wall: {wall:.0f}s  statuses: {by_status}")
    print(f"completion (SUCCESS/PARTIAL): {ok / max(1, len(results)):.0%}")
    if lat:
        p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
        print(f"latency p50 {statistics.median(lat):.1f}s  p95 {p95:.1f}s  max {lat[-1]:.1f}s")
    print(f"POST /jobs latency p50 {statistics.median(subs):.0f} ms  max {subs[-1]:.0f} ms")
    print("anomalies:", anomalies or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--total", type=int, default=20)
    ap.add_argument("--in-flight", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--unique", action="store_true")
    ap.add_argument("--sample-dir", default=str(ROOT / "sample"))
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    random.seed(0)
    main()
