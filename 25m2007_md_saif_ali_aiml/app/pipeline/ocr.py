"""OCR for pages without a usable text layer, using a vision model through the gateway.

Pages are transcribed concurrently. Handwriting and strike-throughs are marked explicitly
because in leases they carry meaning (an amended security deposit, a crossed-out date).
A page whose OCR fails keeps whatever text layer it had and is reported as a warning, so one
bad page degrades the result to PARTIAL instead of failing the job.
"""
from __future__ import annotations

import asyncio
import logging

from app.config import get_settings
from app.logging_setup import log
from app.pipeline.documents import Document
from app.pipeline.llm import LLMError, chat_json, image_part

logger = logging.getLogger("ocr")

OCR_PROMPT = """Transcribe ALL text on this document page exactly as written.
- Keep the reading order and line breaks. Keep every number, date, $ sign, % sign and punctuation exactly.
- Render tables as Markdown pipe tables, one table row per line, keeping every column (empty cells stay empty).
- Form layouts (label on the left, value on the right): write "LABEL: value" on one line.
- Handwritten text: write it inline as [handwritten: ...].
- Text that is crossed out or struck through: write it as [struck: ...]. If a struck value is replaced by a handwritten one, write both, e.g. "$ [struck: 2,400] [handwritten: 2150]".
- Checkboxes: [x] checked, [ ] unchecked. Signatures: [signature] or [signature: Name] if legible.
- Photos, maps or logos without text: write [image: short description].
- Do not summarise, translate, correct or add commentary. Output only the transcription."""


async def ocr_page(jpeg: bytes, page_no: int, deadline: float | None) -> str:
    s = get_settings()
    msgs = [{"role": "user", "content": [{"type": "text", "text": OCR_PROMPT}, image_part(jpeg)]}]
    res = await chat_json(msgs, s.model_ocr, max_tokens=6000, task=f"ocr_p{page_no}",
                          json_mode=False, deadline=deadline)
    text = res.data.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    return text


async def ocr_document(doc: Document, deadline: float | None = None) -> list[str]:
    """OCR every page flagged needs_ocr, in place. Returns warnings."""
    todo = [p for p in doc.pages if p.needs_ocr and p.image]
    if not todo:
        return []
    warnings: list[str] = []

    async def one(p):
        try:
            text = await ocr_page(p.image, p.number, deadline)
            if p.text.strip() and len(text) < len(p.text) * 0.5:
                # OCR returned much less than the text layer: keep both.
                p.text = p.text + "\n" + text
            else:
                p.text = text
            p.source = "ocr"
        except LLMError as exc:
            warnings.append(f"OCR failed on page {p.number}: {exc}")
            log(logger, logging.WARNING, "ocr page failed", page=p.number, error=str(exc)[:200])
        finally:
            p.image = None  # free memory

    await asyncio.gather(*(one(p) for p in todo))
    log(logger, logging.INFO, "ocr done", pages=len(todo), failed=len(warnings))
    return warnings
