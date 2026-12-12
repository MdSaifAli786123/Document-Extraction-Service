"""Runtime configuration. Everything comes from environment variables.

LLM_BASE_URL / LLM_API_KEY are mandated by the contract; all model traffic goes through them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# The only models we are allowed to call (assignment brief, section 3).
ALLOWED_MODELS: frozenset[str] = frozenset({
    "google/gemini-3.8-flash",
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-haiku-5.5",
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6-luna",
    "openai/gpt-6.1-sol",
    "z-ai/glm-5.3-flash",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "deepseek/deepseek-v3.2",
})

# USD per token (prompt, completion), from the OpenRouter model list (Nov 2026).
# Only used when the gateway does not report `usage.cost` itself.
PRICES: dict[str, tuple[float, float]] = {
    "google/gemini-3.8-flash": (0.825e-6, 4.125e-6),
    "google/gemini-3.1-pro-preview": (2.0e-6, 12.0e-6),
    "anthropic/claude-haiku-5.5": (0.10e-6, 0.50e-6),
    "anthropic/claude-sonnet-5.5": (2.0e-6, 10.0e-6),
    "openai/gpt-6-luna": (0.10e-6, 0.50e-6),
    "openai/gpt-6.1-sol": (2.0e-6, 10.0e-6),
    "z-ai/glm-5.3-flash": (0.12e-6, 0.38e-6),
    "qwen/qwen3-vl-235b-a22b-instruct": (0.21e-6, 1.90e-6),
    "deepseek/deepseek-v3.2": (0.26e-6, 0.38e-6),
}


DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def startup_warnings(s: "Settings") -> list[str]:
    out = []
    if not s.llm_base_url_from_env:
        out.append(f"LLM_BASE_URL is not set; falling back to {DEFAULT_BASE_URL}")
    if not s.llm_api_key:
        out.append("LLM_API_KEY is not set; every model call will fail")
    return out


def _models(name: str, default: str) -> list[str]:
    raw = os.environ.get(name, default)
    return [m.strip() for m in raw.split(",") if m.strip()]


@dataclass(frozen=True)
class Settings:
    # The gateway must come from LLM_BASE_URL. The fallback exists only so a local run without the
    # variable still starts; api and worker log a warning at startup whenever it is used.
    llm_base_url: str = field(default_factory=lambda: (os.environ.get("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/"))
    llm_base_url_from_env: bool = field(default_factory=lambda: bool(os.environ.get("LLM_BASE_URL", "").strip()))
    llm_api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))

    redis_url: str = field(default_factory=lambda: os.environ.get("REDIS_URL", "redis://redis:6379/0"))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DATA_DIR", "/data")))

    # Concurrency / limits
    worker_concurrency: int = field(default_factory=lambda: _int("WORKER_CONCURRENCY", 6))
    llm_max_concurrency: int = field(default_factory=lambda: _int("LLM_MAX_CONCURRENCY", 12))
    parse_processes: int = field(default_factory=lambda: _int("PARSE_PROCESSES", 0))  # 0 = cpu count
    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 50))
    max_queue_depth: int = field(default_factory=lambda: _int("MAX_QUEUE_DEPTH", 1000))
    # Webhooks never go to loopback / link-local (cloud metadata) / reserved addresses. Private
    # networks stay allowed by default because a test harness on the same Docker network has a
    # private address; set WEBHOOK_ALLOW_PRIVATE=0 on an internet-facing deployment.
    webhook_allow_private: bool = field(default_factory=lambda: os.environ.get("WEBHOOK_ALLOW_PRIVATE", "1") != "0")

    # Deadlines: the harness gives 1800 s from submission, queue time included.
    job_soft_deadline_s: float = field(default_factory=lambda: _float("JOB_SOFT_DEADLINE_S", 1200))
    job_hard_deadline_s: float = field(default_factory=lambda: _float("JOB_HARD_DEADLINE_S", 1620))
    llm_timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_S", 180))

    # Model routing. Comma separated lists: first is primary, rest are fallbacks.
    # Cheap text extraction (two different providers so their errors are independent).
    model_extract_a: list[str] = field(default_factory=lambda: _models("MODEL_EXTRACT_A", "openai/gpt-6-luna,anthropic/claude-haiku-5.5,deepseek/deepseek-v3.2"))
    model_extract_b: list[str] = field(default_factory=lambda: _models("MODEL_EXTRACT_B", "anthropic/claude-haiku-5.5,openai/gpt-6-luna,deepseek/deepseek-v3.2"))
    # Strong model used only to arbitrate disagreements / failed checks.
    model_strong: list[str] = field(default_factory=lambda: _models("MODEL_STRONG", "anthropic/claude-sonnet-5.5,openai/gpt-6.1-sol,google/gemini-3.1-pro-preview"))
    # Spreadsheet planning: two cheap planners from different providers; the strong model only
    # when they disagree or fail validation (see table_grid.extract_grid_table and DESIGN.md).
    model_plan_a: list[str] = field(default_factory=lambda: _models("MODEL_PLAN_A", "anthropic/claude-haiku-5.5,openai/gpt-6-luna"))
    model_plan_b: list[str] = field(default_factory=lambda: _models("MODEL_PLAN_B", "openai/gpt-6-luna,anthropic/claude-haiku-5.5"))
    # Page OCR for scanned pages.
    # Chosen by a side-by-side test on two scanned lease pages (see DESIGN.md): haiku was the
    # fastest, marked handwriting/strike-through correctly, and costs ~$0.001 per page.
    model_ocr: list[str] = field(default_factory=lambda: _models("MODEL_OCR", "anthropic/claude-haiku-5.5,openai/gpt-6-luna,z-ai/glm-5.3-flash"))
    # Cheap structured tasks (schema compilation, classification, table rows).
    model_cheap: list[str] = field(default_factory=lambda: _models("MODEL_CHEAP", "openai/gpt-6-luna,anthropic/claude-haiku-5.5,deepseek/deepseek-v3.2"))

    # How much model effort each single-entry field gets: ensemble | gated | cascade (see DESIGN.md).
    extract_strategy: str = field(default_factory=lambda: os.environ.get("EXTRACT_STRATEGY", "gated").strip().lower())
    ocr_dpi: int = field(default_factory=lambda: _int("OCR_DPI", 150))
    llm_cache: bool = field(default_factory=lambda: os.environ.get("LLM_CACHE", "1") not in ("0", "false", "no"))
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """For tests / scripts that change env vars."""
    global _settings
    _settings = None
