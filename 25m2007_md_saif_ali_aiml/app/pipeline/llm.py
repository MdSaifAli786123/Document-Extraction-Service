"""The single gateway to language models.

* Only models in ALLOWED_MODELS can be called; anything else raises before a request is made.
* Every call goes to LLM_BASE_URL with LLM_API_KEY (OpenAI-compatible /chat/completions).
* Transient failures (429, 5xx, timeouts, connection resets) are retried with exponential
  backoff + jitter, honouring Retry-After. A 429 also sets a short process-wide cooldown so
  concurrent calls stop hammering the provider. After retries a call falls back to the next
  model in its list (a different provider where possible).
* Responses that are not usable JSON get one corrective retry, then fall back.
* Usage (calls, tokens, cost) is recorded per job through a context variable.
* Successful responses are cached on disk keyed by the full request, so re-running the same
  document (eval loop, duplicate submission) costs nothing.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.config import ALLOWED_MODELS, PRICES, get_settings
from app.logging_setup import log

logger = logging.getLogger("llm")

MAX_RETRY_AFTER_S = 60.0  # upper bound on a provider's Retry-After we are willing to honour


class LLMError(Exception):
    """A model call failed after all retries and fallbacks."""


class ModelNotAllowed(LLMError):
    pass


# --------------------------------------------------------------------------- usage tracking

@dataclass
class ModelUsage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


@dataclass
class UsageTracker:
    models: dict[str, ModelUsage] = field(default_factory=dict)
    failures: int = 0
    cache_hits: int = 0
    cached_cost_usd: float = 0.0       # what the cache hits would have cost (eval comparisons)

    def add(self, model: str, tin: int, tout: int, cost: float) -> None:
        mu = self.models.setdefault(model, ModelUsage())
        mu.calls += 1
        mu.tokens_in += tin
        mu.tokens_out += tout
        mu.cost_usd += cost

    def add_failed_call(self, model: str) -> None:
        mu = self.models.setdefault(model, ModelUsage())
        mu.calls += 1
        self.failures += 1

    @property
    def calls(self) -> int:
        return sum(m.calls for m in self.models.values())

    @property
    def tokens_in(self) -> int:
        return sum(m.tokens_in for m in self.models.values())

    @property
    def tokens_out(self) -> int:
        return sum(m.tokens_out for m in self.models.values())

    @property
    def cost_usd(self) -> float:
        return sum(m.cost_usd for m in self.models.values())

    def as_metadata(self) -> dict:
        return {
            "model_calls": self.calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
            "models": {
                k: {"calls": v.calls, "tokens_in": v.tokens_in, "tokens_out": v.tokens_out,
                    "cost_usd": round(v.cost_usd, 6)}
                for k, v in sorted(self.models.items())
            },
        }


usage_var: contextvars.ContextVar[UsageTracker | None] = contextvars.ContextVar("usage", default=None)


def _track(model: str, tin: int, tout: int, cost: float) -> None:
    t = usage_var.get()
    if t is not None:
        t.add(model, tin, tout, cost)


# --------------------------------------------------------------------------- JSON parsing

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def parse_json_loose(text: str) -> Any:
    """Parse a model's JSON answer, tolerating code fences, prose around it and trailing commas."""
    if text is None:
        raise ValueError("empty response")
    s = text.strip()
    s = _FENCE_RE.sub("", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Take the outermost {...} or [...] block.
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON object in response")
    start = min(starts)
    end = max(s.rfind("}"), s.rfind("]"))
    if end <= start:
        raise ValueError("unterminated JSON")
    body = s[start:end + 1]
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", body)  # trailing commas
        return json.loads(repaired)


# --------------------------------------------------------------------------- client

class _Gateway:
    """Process-wide HTTP client + concurrency control."""

    def __init__(self) -> None:
        s = get_settings()
        self._client: httpx.AsyncClient | None = None
        self._sem: asyncio.Semaphore | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.cooldown_until = 0.0
        self.max_conc = s.llm_max_concurrency

    def _ensure(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:  # new event loop (tests / scripts): rebuild loop-bound objects
            s = get_settings()
            self._loop = loop
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(s.llm_timeout_s, connect=20.0),
                limits=httpx.Limits(max_connections=max(32, self.max_conc * 2)),
            )
            self._sem = asyncio.Semaphore(self.max_conc)

    @property
    def client(self) -> httpx.AsyncClient:
        self._ensure()
        assert self._client is not None
        return self._client

    @property
    def sem(self) -> asyncio.Semaphore:
        self._ensure()
        assert self._sem is not None
        return self._sem


_gateway: _Gateway | None = None


def gateway() -> _Gateway:
    global _gateway
    if _gateway is None:
        _gateway = _Gateway()
    return _gateway


class _Transient(Exception):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class _BadOutput(Exception):
    pass


def _cache_path(key: str) -> Path:
    return get_settings().cache_dir / "llm" / key[:2] / f"{key}.json"


def _cache_get(key: str) -> dict | None:
    if not get_settings().llm_cache:
        return None
    p = _cache_path(key)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cache_put(key: str, value: dict) -> None:
    if not get_settings().llm_cache:
        return
    p = _cache_path(key)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{random.randint(0, 1 << 30)}.tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass


def _cost_from(model: str, usage: dict) -> float:
    c = usage.get("cost")
    if isinstance(c, (int, float)) and c >= 0:
        return float(c)
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout


async def _post_once(model: str, body: dict) -> dict:
    s = get_settings()
    gw = gateway()
    if not s.llm_api_key:
        raise LLMError("LLM_API_KEY is not set")
    # Respect a cooldown set by a recent 429 from any concurrent call.
    wait = gw.cooldown_until - time.monotonic()
    if wait > 0:
        await asyncio.sleep(wait + random.uniform(0, 0.5))
    headers = {
        "Authorization": f"Bearer {s.llm_api_key}",
        "Content-Type": "application/json",
        "X-Title": "doc-extraction-service",
    }
    async with gw.sem:
        try:
            resp = await gw.client.post(f"{s.llm_base_url}/chat/completions", json=body, headers=headers)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _Transient(f"transport error: {type(exc).__name__}: {exc}") from exc
    if resp.status_code == 429 or resp.status_code >= 500 or resp.status_code in (408, 409, 425):
        ra = resp.headers.get("retry-after")
        try:
            retry_after = float(ra) if ra else None
        except ValueError:
            retry_after = None  # an HTTP-date or garbage: fall back to our own backoff
        if retry_after is not None:
            # A gateway may ask for minutes; a job has 30 in total. Cap it, then fall back to
            # another provider rather than sleeping the job past its deadline.
            retry_after = max(0.0, min(retry_after, MAX_RETRY_AFTER_S))
        if resp.status_code == 429:
            gw.cooldown_until = max(gw.cooldown_until, time.monotonic() + (retry_after or 2.0))
        raise _Transient(f"HTTP {resp.status_code}: {resp.text[:300]}", retry_after)
    if resp.status_code >= 400:
        raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    try:
        data = resp.json()
    except ValueError as exc:
        raise _Transient(f"non-JSON gateway response: {resp.text[:200]}") from exc
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        code = err.get("code") if isinstance(err, dict) else None
        msg = json.dumps(err)[:300]
        if code in (429, 500, 502, 503, 504, 408) or code is None:
            raise _Transient(f"gateway error: {msg}")
        raise LLMError(f"gateway error: {msg}")
    if not data.get("choices"):
        raise _Transient("no choices in response")
    return data


@dataclass
class LLMResult:
    data: Any
    text: str
    model: str
    cached: bool = False


async def chat_json(
    messages: list[dict],
    models: list[str],
    *,
    max_tokens: int = 4000,
    temperature: float = 0.0,
    task: str = "llm",
    validate=None,
    reasoning_effort: str | None = None,
    deadline: float | None = None,
    attempts_per_model: int = 5,
    json_mode: bool = True,
) -> LLMResult:
    """Call the first model that returns valid output. `validate(data)` may raise to reject it.

    json_mode=True parses the answer as JSON; json_mode=False returns the raw text (OCR).
    """
    for m in models:
        if m not in ALLOWED_MODELS:
            raise ModelNotAllowed(f"model {m!r} is not on the allowed list")
    last_err: Exception | None = None
    for model in models:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        cached = _cache_get(key)
        if cached is not None:
            try:
                data = parse_json_loose(cached["text"]) if json_mode else cached["text"]
                if validate:
                    validate(data)
                t = usage_var.get()
                if t is not None:
                    t.cache_hits += 1
                    t.cached_cost_usd += float(cached.get("cost") or 0.0)
                return LLMResult(data=data, text=cached["text"], model=model, cached=True)
            except Exception:  # noqa: BLE001 - stale/invalid cache entry, just call again
                pass

        bad_output_retries = 0
        transient = 0
        dropped_format = False
        while True:
            if deadline is not None and time.monotonic() > deadline:
                raise LLMError(f"{task}: deadline reached before a successful call")
            t0 = time.monotonic()
            try:
                data = await _post_once(model, body)
                usage = data.get("usage") or {}
                tin, tout = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
                call_cost = _cost_from(model, usage)
                _track(model, tin, tout, call_cost)
                choice = data["choices"][0]
                text = (choice.get("message") or {}).get("content") or ""
                if isinstance(text, list):  # some providers return content parts
                    text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
                finish = choice.get("finish_reason")
                try:
                    parsed = parse_json_loose(text) if json_mode else text
                    if validate:
                        validate(parsed)
                except Exception as exc:  # noqa: BLE001
                    if finish == "length":
                        raise _BadOutput(f"output truncated at max_tokens={max_tokens}") from exc
                    raise _BadOutput(f"unusable output: {exc}") from exc
                log(logger, logging.INFO, "llm call ok", task=task, model=model, tokens_in=tin,
                    tokens_out=tout, ms=int((time.monotonic() - t0) * 1000))
                _cache_put(key, {"text": text, "model": model, "cost": call_cost})
                return LLMResult(data=parsed, text=text, model=model)
            except _Transient as exc:
                transient += 1
                last_err = exc
                t = usage_var.get()
                if t is not None:
                    t.failures += 1
                if transient >= attempts_per_model:
                    log(logger, logging.WARNING, "llm giving up on model", task=task, model=model, error=str(exc))
                    break
                delay = exc.retry_after if exc.retry_after else min(30.0, 1.5 * (2 ** (transient - 1)))
                delay += random.uniform(0, 1.0)
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= delay:
                        # Sleeping would cross the deadline: try the next model now instead.
                        log(logger, logging.WARNING, "llm backoff would pass the deadline; next model",
                            task=task, model=model)
                        break
                    delay = min(delay, left)
                log(logger, logging.WARNING, "llm transient error, retrying", task=task, model=model,
                    attempt=transient, delay_s=round(delay, 1), error=str(exc)[:200])
                await asyncio.sleep(delay)
            except _BadOutput as exc:
                last_err = exc
                bad_output_retries += 1
                log(logger, logging.WARNING, "llm unusable output", task=task, model=model, error=str(exc)[:200])
                if bad_output_retries > 1 or "truncated" in str(exc):
                    break
                body = dict(body)
                body["messages"] = messages + [{
                    "role": "user",
                    "content": "Your previous answer was not valid JSON matching the requested format. "
                               "Reply again with ONLY the JSON object, nothing else.",
                }]
            except LLMError as exc:
                last_err = exc
                msg = str(exc)
                # Some providers / gateways reject response_format, and not always by name
                # ("json_object not supported", a bare 400 / 422). Retry once without it: the
                # answer is still parsed and validated as JSON.
                if not dropped_format and "response_format" in body and (
                        "response_format" in msg or "json" in msg.lower() or msg.startswith(("HTTP 400", "HTTP 422"))):
                    dropped_format = True
                    body = dict(body)
                    body.pop("response_format", None)
                    continue
                log(logger, logging.WARNING, "llm non-retryable error", task=task, model=model, error=msg[:300])
                break
    raise LLMError(f"{task}: all models failed; last error: {last_err}")


def image_part(jpeg_bytes: bytes, mime: str = "image/jpeg") -> dict:
    import base64
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(jpeg_bytes).decode()}"}}
