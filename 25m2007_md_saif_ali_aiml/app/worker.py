"""Background worker: claims jobs from Redis and runs the extraction pipeline.

One process runs WORKER_CONCURRENCY job slots on an asyncio loop (jobs are I/O bound: they mostly
wait on the model gateway; CPU-heavy parsing runs in a process pool). Scale out with
`docker compose up --scale worker=N`: every worker claims from the same queue.

Per job: RUNNING -> heartbeat every 10 s -> pipeline under a hard deadline measured from
submission -> exactly-once terminal status -> optional webhook -> ack -> delete the upload.
Every failure path writes a FAILED status with a code and message, and logs the traceback.
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import time
import uuid
from pathlib import Path


from app.config import get_settings, startup_warnings
from app.logging_setup import job_id_var, log, setup_logging
from app.store import TERMINAL, JobStore, make_redis
from app.webhook import send_webhook

logger = logging.getLogger("worker")


class Worker:
    def __init__(self, store: JobStore, concurrency: int | None = None):
        self.store = store
        self.concurrency = concurrency or get_settings().worker_concurrency
        self.stopping = asyncio.Event()
        self.active: set[str] = set()
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        for i in range(self.concurrency):
            self._tasks.append(asyncio.create_task(self._slot(i), name=f"slot-{i}"))
        self._tasks.append(asyncio.create_task(self._reaper(), name="reaper"))
        log(logger, logging.INFO, "worker started", slots=self.concurrency, pid=os.getpid())

    async def stop(self, grace_s: float = 20.0) -> None:
        self.stopping.set()
        deadline = time.monotonic() + grace_s
        while self.active and time.monotonic() < deadline:
            await asyncio.sleep(0.5)
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        # Unfinished jobs keep no heartbeat and are re-queued by another worker's reaper.

    async def _reaper(self) -> None:
        while not self.stopping.is_set():
            try:
                requeued = await self.store.reap()
                if requeued:
                    log(logger, logging.WARNING, "requeued jobs from a lost worker", jobs=requeued)
            except Exception as exc:  # noqa: BLE001
                log(logger, logging.WARNING, "reaper error", error=str(exc))
            try:
                # heartbeat TTL 45 s + two consecutive misses at 15 s -> a dead worker's job is
                # back in the queue within ~75 s (measured ~2 min with the earlier 90 s / 30 s).
                await asyncio.wait_for(self.stopping.wait(), timeout=15)
            except asyncio.TimeoutError:
                pass

    async def _slot(self, i: int) -> None:
        while not self.stopping.is_set():
            t0 = time.monotonic()
            try:
                job_id = await self.store.claim(timeout=3)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - redis hiccup: back off and retry
                log(logger, logging.WARNING, "claim failed", error=str(exc))
                await asyncio.sleep(2)
                continue
            if not job_id:
                # A blocking pop that returns instantly (non-blocking backend, closed
                # connection) must not turn into a busy loop that starves the event loop.
                if time.monotonic() - t0 < 0.5:
                    await asyncio.sleep(0.5)
                continue
            self.active.add(job_id)
            try:
                await self.process(job_id)
            finally:
                self.active.discard(job_id)

    async def _heartbeat(self, job_id: str, owner: str, lost: asyncio.Event, run: dict) -> None:
        while True:
            await asyncio.sleep(10)
            try:
                if not await self.store.heartbeat_if_owner(job_id, owner):
                    # Reaped while we were cut off from Redis and handed to another worker:
                    # stop spending on a run whose result can no longer be written.
                    log(logger, logging.WARNING, "lost ownership of job; cancelling this run")
                    lost.set()
                    if run.get("task"):
                        run["task"].cancel()
                    return
            except Exception:  # noqa: BLE001 - Redis unreachable: keep running, retry next tick
                pass

    async def process(self, job_id: str) -> None:
        from app.pipeline.runner import null_outcome, run_extraction

        s = get_settings()
        token = job_id_var.set(job_id)
        owner = uuid.uuid4().hex
        lost = asyncio.Event()
        run: dict = {}
        hb = asyncio.create_task(self._heartbeat(job_id, owner, lost, run))
        job = None
        try:
            job = await self.store.mark_running(job_id, owner)
            if job is None or job["status"] in TERMINAL:
                await self.store.ack(job_id)
                return
            created = float(job.get("created_epoch") or time.time())
            remaining = s.job_hard_deadline_s - (time.time() - created)
            log(logger, logging.INFO, "job started", filename=job.get("filename"), kind=job.get("kind"),
                queued_s=round(time.time() - created, 1), attempt=job.get("attempts"))
            # A run that cannot finish (queue wait past the limit, hard deadline, unexpected bug)
            # still ends with a contract-valid result: every field null, reason in the metadata.
            if remaining <= 5:
                log(logger, logging.ERROR, "job waited in the queue past its time limit")
                outcome = null_outcome(job["schema"], "DEADLINE_EXCEEDED: waited in the queue past the time limit", created)
            else:
                async def on_stage(stage: str) -> None:
                    await self.store.set_stage(job_id, stage)

                run["task"] = asyncio.create_task(
                    run_extraction(Path(job["file_path"]), job["schema"], kind=job.get("kind") or None,
                                   started_at=created, on_stage=on_stage))
                try:
                    outcome = await asyncio.wait_for(run["task"], timeout=remaining)
                except asyncio.CancelledError:
                    if lost.is_set():
                        return  # the new owner finishes the job; nothing of ours may be written
                    raise
                except asyncio.TimeoutError:
                    log(logger, logging.ERROR, "job hit hard deadline")
                    outcome = null_outcome(job["schema"], f"DEADLINE_EXCEEDED: extraction exceeded "
                                                          f"{int(s.job_hard_deadline_s)} s", created)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("job crashed", extra={"fields": {"error": str(exc)}})
                    outcome = null_outcome(job["schema"], f"INTERNAL_ERROR: {type(exc).__name__}: {exc}"[:500], created)

            wrote = await self.store.finish(job_id, outcome.status, result=outcome.result, error=outcome.error,
                                            owner=owner)
            meta = (outcome.result or {}).get("metadata", {})
            log(logger, logging.INFO if outcome.status != "FAILED" else logging.ERROR, "job finished",
                status=outcome.status, written=wrote, error=outcome.error, warnings=outcome.warnings[:10],
                cost_usd=meta.get("cost_usd"), model_calls=meta.get("model_calls"), latency_ms=meta.get("latency_ms"),
                entries=len((outcome.result or {}).get("entries", [])))
        finally:
            hb.cancel()
            try:
                final = await self.store.get_raw(job_id)
                # A run that lost ownership must not ack (that would drop the new owner's queue
                # entry), re-send the webhook or delete the upload the new owner is reading.
                mine = final is not None and final.get("owner", "") in (owner, "") and not lost.is_set()
                if final and mine and final["status"] in TERMINAL:
                    await self.store.ack(job_id)
                    if final.get("webhook_url"):
                        asyncio.create_task(send_webhook(final["webhook_url"], self.store._public(final)))
                    if job and os.environ.get("KEEP_UPLOADS", "0") != "1":
                        _cleanup(job.get("file_path"))
            except Exception as exc:  # noqa: BLE001
                log(logger, logging.WARNING, "post-job bookkeeping failed", error=str(exc))
            job_id_var.reset(token)


def _cleanup(path: str | None) -> None:
    if not path:
        return
    try:
        p = Path(path)
        p.unlink(missing_ok=True)
        if p.parent.exists() and not any(p.parent.iterdir()):
            p.parent.rmdir()
    except OSError:
        pass


async def main() -> None:
    s = get_settings()
    setup_logging(s.log_level)
    for w in startup_warnings(s):
        log(logger, logging.WARNING, w)
    store = JobStore(make_redis(s.redis_url))
    # wait for redis
    for _ in range(60):
        try:
            await store.r.ping()
            break
        except Exception:  # noqa: BLE001
            await asyncio.sleep(1)
    w = Worker(store)
    await w.start()
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass
    await stop.wait()
    log(logger, logging.INFO, "worker shutting down", active=len(w.active))
    await w.stop()


if __name__ == "__main__":
    asyncio.run(main())
