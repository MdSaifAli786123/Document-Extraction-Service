"""A stand-in for the graders' gateway, used by scripts/acceptance.py.

Runs as a container on the compose network (so no host firewall is involved):

  * /api/v1/chat/completions  forwards to the real gateway (UPSTREAM) with the caller's key,
    logs model / status / tokens / cost per call, and injects faults (FAULT_RATE: half 429 with
    Retry-After, half 503) so the service has to cope with throttling the way the brief says;
  * any other path is logged as unexpected and refused (proves all traffic uses LLM_BASE_URL);
  * /hook/{name}  records webhook deliveries.

Logs go to $GATEWAY_LOG_DIR/gateway.jsonl and hooks.jsonl.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app.config import PRICES

UPSTREAM = os.environ.get("UPSTREAM", "https://openrouter.ai/api/v1").rstrip("/")
FAULT_RATE = float(os.environ.get("FAULT_RATE", "0.15"))
LOG_DIR = Path(os.environ.get("GATEWAY_LOG_DIR", "/logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI()
client = httpx.AsyncClient(timeout=httpx.Timeout(300, connect=20))


def _write(name: str, rec: dict) -> None:
    with open(LOG_DIR / name, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


@app.post("/hook/{name}")
async def hook(name: str, request: Request):
    body = await request.body()
    try:
        payload = json.loads(body)
    except ValueError:
        payload = {"raw": body.decode("utf-8", "replace")[:500]}
    _write("hooks.jsonl", {"t": time.time(), "name": name, "payload": payload})
    return {"ok": True}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def gateway(path: str, request: Request):
    body = await request.body()
    try:
        req = json.loads(body) if body else {}
    except ValueError:
        req = {}
    rec = {"t": time.time(), "path": "/" + path, "method": request.method, "model": req.get("model")}
    if request.method != "POST" or path != "api/v1/chat/completions":
        rec.update(status=404, unexpected=True)
        _write("gateway.jsonl", rec)
        return JSONResponse({"error": {"message": f"unexpected path /{path}"}}, status_code=404)
    r = random.random()
    if r < FAULT_RATE / 2:
        rec.update(status=429, injected=True)
        _write("gateway.jsonl", rec)
        return JSONResponse({"error": {"message": "rate limited (injected by test gateway)"}}, status_code=429,
                            headers={"Retry-After": "2"})
    if r < FAULT_RATE:
        rec.update(status=503, injected=True)
        _write("gateway.jsonl", rec)
        return JSONResponse({"error": {"message": "upstream unavailable (injected by test gateway)"}}, status_code=503)
    t0 = time.time()
    try:
        up = await client.post(f"{UPSTREAM}/chat/completions", content=body,
                               headers={"Authorization": request.headers.get("authorization", ""),
                                        "Content-Type": "application/json"})
    except httpx.HTTPError as exc:
        rec.update(status=599, error=str(exc)[:200])
        _write("gateway.jsonl", rec)
        return JSONResponse({"error": {"message": "upstream transport error"}}, status_code=502)
    rec.update(status=up.status_code, ms=int((time.time() - t0) * 1000))
    try:
        usage = up.json().get("usage") or {}
        tin, tout = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        cost = usage.get("cost")
        if cost is None and rec["model"] in PRICES:
            pin, pout = PRICES[rec["model"]]
            cost = tin * pin + tout * pout
        rec.update(tokens_in=tin, tokens_out=tout, cost=cost)
    except ValueError:
        pass
    _write("gateway.jsonl", rec)
    return Response(content=up.content, status_code=up.status_code, media_type="application/json")
