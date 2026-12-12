"""Job state + reliable work queue on Redis.

Keys
  job:{id}          hash: status, stage, timestamps, org, file path, schema, result/error JSON
  q:pending         list of job ids waiting for a worker
  q:processing      list of job ids claimed by a worker (BLMOVE from q:pending, atomic)
  hb:{id}           heartbeat key with TTL, refreshed by the worker running the job
  idem:{org}:{hash} job id of an identical earlier submission (file bytes + field list)

Guarantees
  * No lost jobs: a job leaves q:processing only after its terminal status is written. If a
    worker dies, its heartbeat expires and the reaper moves the job back to q:pending
    (at most MAX_ATTEMPTS times, then it is FAILED with a clear error).
  * No duplicated results: the terminal transition is a WATCH/MULTI check-and-set, so the first
    terminal status wins and is never changed afterwards.
  * No double runs after a partition: each run records an owner token. Requeueing clears it, the
    old worker's heartbeat notices within 10 s and cancels its run, and only the owner may write
    the terminal status, ack the queue entry, send the webhook or delete the upload.
  * Horizontal scale: any number of worker processes/containers can BLMOVE from the same queue.
"""
from __future__ import annotations

import datetime as dt
import json
import time
import uuid
from typing import Any

TERMINAL = {"SUCCESS", "PARTIAL", "FAILED"}
PENDING_Q = "q:pending"
PROCESSING_Q = "q:processing"
HEARTBEAT_TTL_S = 45
MAX_ATTEMPTS = 3
JOB_TTL_S = 7 * 24 * 3600


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


_memory_redis = None


def make_redis(url: str):
    """redis://... for real deployments; memory:// for single-process local runs and tests."""
    global _memory_redis
    if url.startswith("memory://"):
        import fakeredis

        if _memory_redis is None:
            _memory_redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        return _memory_redis
    import redis.asyncio as aioredis

    return aioredis.from_url(url, decode_responses=True, health_check_interval=30,
                             socket_keepalive=True, retry_on_timeout=True)


class JobStore:
    def __init__(self, redis):
        self.r = redis
        self._suspects: set[str] = set()

    # ------------------------------------------------------------------ create / read
    async def create_job(self, *, org: str, filename: str, kind: str, file_path: str, schema_json: str,
                         webhook_url: str | None, idem_hash: str) -> tuple[dict, bool]:
        idem_key = f"idem:{org}:{idem_hash}"
        existing = await self.r.get(idem_key)
        if existing:
            job = await self.get_job(existing, org)
            if job and job["status"] != "FAILED":
                return job, False
        job_id = uuid.uuid4().hex
        ts = now_iso()
        mapping = {
            "job_id": job_id, "status": "PENDING", "stage": "QUEUED", "created_at": ts, "updated_at": ts,
            "created_epoch": f"{time.time():.3f}", "org": org, "filename": filename, "kind": kind,
            "file_path": file_path, "schema": schema_json, "webhook_url": webhook_url or "", "attempts": "0",
        }
        key = f"job:{job_id}"
        async with self.r.pipeline(transaction=True) as p:
            p.hset(key, mapping=mapping)
            p.expire(key, JOB_TTL_S)
            p.set(idem_key, job_id, ex=JOB_TTL_S)
            p.rpush(PENDING_Q, job_id)
            await p.execute()
        return self._public(mapping), True

    async def get_raw(self, job_id: str) -> dict | None:
        data = await self.r.hgetall(f"job:{job_id}")
        return data or None

    async def get_job(self, job_id: str, org: str | None) -> dict | None:
        data = await self.get_raw(job_id)
        if not data:
            return None
        if (data.get("org") or "") != (org or ""):
            return None  # tenant isolation: indistinguishable from "not found"
        return self._public(data)

    @staticmethod
    def _public(d: dict) -> dict:
        out: dict[str, Any] = {
            "job_id": d["job_id"], "status": d["status"], "stage": d.get("stage") or None,
            "created_at": d["created_at"], "updated_at": d["updated_at"], "result": None, "error": None,
        }
        if d["status"] in ("SUCCESS", "PARTIAL") and d.get("result"):
            out["result"] = json.loads(d["result"])
        if d.get("error"):
            out["error"] = json.loads(d["error"])
        return out

    # ------------------------------------------------------------------ queue
    async def queue_depth(self) -> int:
        return int(await self.r.llen(PENDING_Q))

    async def claim(self, timeout: float = 5.0) -> str | None:
        job_id = await self.r.blmove(PENDING_Q, PROCESSING_Q, timeout, "LEFT", "RIGHT")
        if job_id:
            await self.heartbeat(job_id)
        return job_id

    async def heartbeat(self, job_id: str) -> None:
        await self.r.set(f"hb:{job_id}", "1", ex=HEARTBEAT_TTL_S)

    async def ack(self, job_id: str) -> None:
        async with self.r.pipeline(transaction=True) as p:
            p.lrem(PROCESSING_Q, 0, job_id)
            p.delete(f"hb:{job_id}")
            await p.execute()

    async def mark_running(self, job_id: str, owner: str = "") -> dict | None:
        """PENDING -> RUNNING (no-op if already terminal), recording which claim owns the run."""
        key = f"job:{job_id}"
        data = await self.get_raw(job_id)
        if not data:
            return None
        if data["status"] in TERMINAL:
            return data
        attempts = str(int(data.get("attempts", "0")) + 1)
        await self.r.hset(key, mapping={"status": "RUNNING", "stage": "STARTING", "updated_at": now_iso(),
                                        "attempts": attempts, "owner": owner})
        data.update(status="RUNNING", attempts=attempts, owner=owner)
        return data

    async def owns(self, job_id: str, owner: str) -> bool:
        return (await self.r.hget(f"job:{job_id}", "owner")) == owner

    async def heartbeat_if_owner(self, job_id: str, owner: str) -> bool:
        """Refresh the heartbeat only while this claim still owns the job (False = ownership lost)."""
        if not await self.owns(job_id, owner):
            return False
        await self.heartbeat(job_id)
        return True

    async def set_stage(self, job_id: str, stage: str) -> None:
        key = f"job:{job_id}"
        st = await self.r.hget(key, "status")
        if st and st not in TERMINAL:
            await self.r.hset(key, mapping={"stage": stage, "updated_at": now_iso()})

    async def finish(self, job_id: str, status: str, result: dict | None = None, error: dict | None = None,
                     owner: str | None = None) -> bool:
        """Write a terminal status exactly once. Returns False if the job was already terminal, or
        if `owner` is given and that claim no longer owns the job (it was reaped and requeued)."""
        assert status in TERMINAL
        from redis.exceptions import WatchError

        key = f"job:{job_id}"
        mapping = {"status": status, "stage": "DONE", "updated_at": now_iso(),
                   "result": json.dumps(result) if result is not None else "",
                   "error": json.dumps(error) if error is not None else ""}
        async with self.r.pipeline(transaction=True) as p:
            while True:
                try:
                    await p.watch(key)
                    cur, cur_owner = await p.hmget(key, ["status", "owner"])
                    if cur is None or cur in TERMINAL or (owner is not None and cur_owner != owner):
                        await p.unwatch()
                        return False
                    p.multi()
                    p.hset(key, mapping=mapping)
                    await p.execute()
                    return True
                except WatchError:
                    continue

    # ------------------------------------------------------------------ recovery
    async def reap(self) -> list[str]:
        """Requeue jobs whose worker stopped heart-beating (seen twice in a row, to avoid racing a fresh claim)."""
        ids = await self.r.lrange(PROCESSING_Q, 0, -1)
        requeued: list[str] = []
        now_suspects: set[str] = set()
        for job_id in ids:
            if await self.r.exists(f"hb:{job_id}"):
                continue
            if job_id not in self._suspects:
                now_suspects.add(job_id)
                continue
            removed = await self.r.lrem(PROCESSING_Q, 1, job_id)
            if not removed:
                continue  # another reaper got it
            data = await self.get_raw(job_id)
            if not data or data["status"] in TERMINAL:
                continue
            if int(data.get("attempts", "0")) >= MAX_ATTEMPTS:
                await self.finish(job_id, "FAILED", error={
                    "code": "WORKER_LOST", "message": f"worker stopped responding {MAX_ATTEMPTS} times while processing"})
                continue
            # Clearing the owner tells a worker that is merely partitioned (not dead) to stop:
            # its heartbeat sees the change, cancels its run and skips ack / webhook / cleanup.
            await self.r.hset(f"job:{job_id}", mapping={"status": "PENDING", "stage": "REQUEUED",
                                                        "updated_at": now_iso(), "owner": ""})
            await self.r.lpush(PENDING_Q, job_id)
            requeued.append(job_id)
        self._suspects = now_suspects
        return requeued
