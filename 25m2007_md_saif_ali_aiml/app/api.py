"""HTTP API (contract/openapi.yaml): POST /jobs, GET /jobs/{job_id}, GET /health.

POST /jobs only validates, stores the upload and enqueues: it never waits on extraction.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from app import __version__
from app.config import get_settings, startup_warnings
from app.logging_setup import log, setup_logging
from app.pipeline.documents import UnsupportedDocument, detect_kind
from app.pipeline.schema import SchemaError, parse_schema
from app.store import JobStore, make_redis
from app.webhook import check_webhook_url

logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s.log_level)
    for w in startup_warnings(s):
        log(logger, logging.WARNING, w)
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    app.state.store = JobStore(make_redis(s.redis_url))
    worker = None
    if os.environ.get("EMBEDDED_WORKER", "0") == "1":
        # Single-process mode for local development and tests (no separate worker container).
        from app.worker import Worker

        worker = Worker(app.state.store)
        await worker.start()
    log(logger, logging.INFO, "api started", version=__version__, embedded_worker=bool(worker))
    yield
    if worker:
        await worker.stop(grace_s=5)


app = FastAPI(title="Document Extraction Service", version=__version__, lifespan=lifespan)


def _decode_text(raw: bytes) -> str:
    """Field lists sent as a file part: UTF-8 (with or without BOM) or UTF-16 with BOM."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def _err(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message}, headers=headers)


@app.get("/health")
async def health(request: Request):
    try:
        await asyncio.wait_for(request.app.state.store.r.ping(), timeout=2)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=503, content={"status": "unavailable", "detail": str(exc)[:200]})
    return {"status": "ok", "version": __version__}


@app.post("/jobs", status_code=202)
async def create_job(request: Request, x_organization_id: str | None = Header(default=None)):
    s = get_settings()
    store: JobStore = request.app.state.store
    org = (x_organization_id or "").strip()
    max_bytes = s.max_upload_mb * 1024 * 1024
    clen = request.headers.get("content-length")
    if clen and clen.isdigit() and int(clen) > max_bytes + 1024 * 1024:
        return _err(413, "FILE_TOO_LARGE", f"file exceeds {s.max_upload_mb} MB")
    try:
        form = await request.form(max_part_size=max_bytes + 1)
    except Exception as exc:  # noqa: BLE001
        return _err(400, "BAD_REQUEST", f"expected multipart/form-data: {exc}")

    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        return _err(400, "MISSING_FILE", "multipart field `file` is required")
    schema_field = form.get("schema")
    if isinstance(schema_field, UploadFile):
        schema_text = _decode_text(await schema_field.read())
    else:
        schema_text = schema_field
    if isinstance(schema_text, str):
        schema_text = schema_text.lstrip("﻿").strip()  # a BOM from Windows editors is not an error
    if not schema_text:
        return _err(400, "MISSING_SCHEMA", "multipart field `schema` is required")
    try:
        schema_obj = json.loads(schema_text)
        parse_schema(schema_obj)
    except (ValueError, SchemaError) as exc:
        return _err(400, "BAD_SCHEMA", str(exc))
    webhook = form.get("webhook_url")
    webhook = webhook.strip() if isinstance(webhook, str) and webhook.strip() else None
    if webhook:
        reason = check_webhook_url(webhook)
        if reason:
            return _err(400, "BAD_WEBHOOK_URL", f"webhook_url refused: {reason}")

    # Backpressure: accept generously, but refuse politely if the queue is pathologically deep.
    if await store.queue_depth() >= s.max_queue_depth:
        return _err(429, "QUEUE_FULL", "too many queued jobs, retry later", headers={"Retry-After": "10"})

    # Persist the upload while hashing it (idempotency key = file bytes + canonical field list).
    filename = Path(upload.filename or "upload").name[:200]
    tmp_dir = s.uploads_dir / uuid.uuid4().hex
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dest = tmp_dir / (filename or "upload")
    h = hashlib.sha256()
    size = 0
    head = b""
    with open(dest, "wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            if len(head) < 8192:
                head += chunk[: 8192 - len(head)]
            size += len(chunk)
            if size > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                tmp_dir.rmdir()
                return _err(413, "FILE_TOO_LARGE", f"file exceeds {s.max_upload_mb} MB")
            h.update(chunk)
            out.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        tmp_dir.rmdir()
        return _err(400, "EMPTY_FILE", "uploaded file is empty")
    try:
        kind = detect_kind(filename, head)
        if kind == "zip":
            from app.pipeline.documents import _sniff_zip_kind

            kind = _sniff_zip_kind(dest) or "zip"
        if kind not in ("pdf", "docx", "xlsx", "csv"):
            raise UnsupportedDocument(f"unsupported file type: {filename}")
    except UnsupportedDocument as exc:
        dest.unlink(missing_ok=True)
        tmp_dir.rmdir()
        return _err(400, "UNSUPPORTED_FILE_TYPE", f"{exc}. Supported: PDF, DOCX, XLSX, CSV")

    h.update(b"\x00")
    h.update(json.dumps(schema_obj, sort_keys=True).encode())
    job, created = await store.create_job(
        org=org, filename=filename, kind=kind, file_path=str(dest), schema_json=json.dumps(schema_obj),
        webhook_url=webhook, idem_hash=h.hexdigest(),
    )
    if not created:
        dest.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
    log(logger, logging.INFO, "job accepted", job_id=job["job_id"], filename=filename, kind=kind,
        size=size, duplicate=not created)
    return JSONResponse(status_code=202, content=job)


@app.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request, x_organization_id: str | None = Header(default=None)):
    store: JobStore = request.app.state.store
    job = await store.get_job(job_id, (x_organization_id or "").strip())
    if job is None:
        return _err(404, "NOT_FOUND", "unknown job id")
    if job["status"] not in ("SUCCESS", "PARTIAL"):
        job["result"] = None
    return job
