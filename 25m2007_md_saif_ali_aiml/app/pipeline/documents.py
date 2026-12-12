"""Turn PDF / DOCX / XLSX / CSV files into one intermediate representation.

Everything in this module is synchronous, CPU-bound and free of LLM calls, so it runs in a
worker process pool (PyMuPDF is not thread-safe, and parsing should not block the event loop).

* PDF pages with a usable text layer -> layout-preserving text (words placed on a character
  grid by their x position, so table columns stay aligned and wrapped cells stay beside
  their row). Pages without one (scans, image-only pages) are rendered to JPEG and flagged
  for OCR by a vision model.
* DOCX -> body paragraphs and tables in reading order (incl. text boxes, tracked insertions),
  with page numbers estimated from rendered/explicit page breaks.
* XLSX / CSV -> every sheet as a grid of typed values addressed like Excel (Sheet!B7).
"""
from __future__ import annotations

import csv
import datetime as dt
import html
import io
import re
import statistics
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_KINDS = ("pdf", "docx", "xlsx", "csv")


class UnsupportedDocument(Exception):
    pass


class UnreadableDocument(Exception):
    pass


@dataclass
class Page:
    number: int                      # 1-based
    text: str = ""
    source: str = "text"            # "text" | "ocr" | "docx"
    needs_ocr: bool = False
    image: bytes | None = None      # JPEG, only when needs_ocr


@dataclass
class Sheet:
    name: str
    rows: list[list[Any]]           # rows[r-1][c-1]
    merged: list[str] = field(default_factory=list)
    hidden: bool = False

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def cell(self, r: int, c: int) -> Any:
        if 1 <= r <= len(self.rows):
            row = self.rows[r - 1]
            if 1 <= c <= len(row):
                return row[c - 1]
        return None


@dataclass
class Document:
    kind: str
    filename: str
    pages: list[Page] = field(default_factory=list)
    sheets: list[Sheet] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_grid(self) -> bool:
        return self.kind in ("xlsx", "csv")


# --------------------------------------------------------------------------- helpers

def col_letter(c: int) -> str:
    s = ""
    while c > 0:
        c, rem = divmod(c - 1, 26)
        s = chr(65 + rem) + s
    return s


def col_index(letters: str) -> int:
    n = 0
    for ch in letters.strip().upper():
        if not ("A" <= ch <= "Z"):
            raise ValueError(f"bad column {letters!r}")
        n = n * 26 + (ord(ch) - 64)
    return n


def detect_kind(filename: str, head: bytes) -> str:
    """Decide the document kind from magic bytes first, extension second."""
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if head.startswith(b"%PDF") or b"%PDF" in head[:1024]:
        return "pdf"
    if head.startswith(b"PK"):
        if ext in ("xlsx", "xlsm", "xltx", "xltm"):
            return "xlsx"
        if ext in ("docx", "docm", "dotx"):
            return "docx"
        try:  # look inside the zip
            with zipfile.ZipFile(io.BytesIO(head)) as zf:  # may fail on partial head; fall through
                names = zf.namelist()
            if any(n.startswith("xl/") for n in names):
                return "xlsx"
            if any(n.startswith("word/") for n in names):
                return "docx"
        except Exception:  # noqa: BLE001
            pass
        return {"xlsx": "xlsx", "docx": "docx"}.get(ext, "zip")
    if ext in ("csv", "tsv", "txt"):
        return "csv"
    if ext == "pdf":
        return "pdf"
    # Unknown or misleading extension (none, .dat, a CSV export saved as .xls): the content
    # decides. Delimited text is a CSV; anything else (images, legacy binary Office) is refused.
    if _looks_tabular(head):
        return "csv"
    if ext:
        raise UnsupportedDocument(f"unsupported file type .{ext} for {filename!r}")
    raise UnsupportedDocument(f"unsupported file type for {filename!r}")


def _looks_tabular(head: bytes) -> bool:
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            text = head[:4096].decode("utf-16", errors="ignore")
        except UnicodeDecodeError:
            return False
    else:
        if b"\x00" in head[:4096]:
            return False  # binary
        text = head[:4096].decode("utf-8", errors="ignore")
    lines = [l for l in text.splitlines() if l.strip()][:20]
    if len(lines) < 2:
        return False
    return sum(l.count(",") + l.count(";") + l.count("\t") for l in lines) >= len(lines)


def _sniff_zip_kind(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
    except zipfile.BadZipFile:
        return None
    if any(n.startswith("xl/") for n in names):
        return "xlsx"
    if any(n.startswith("word/") for n in names):
        return "docx"
    return None


def _fmt_value(v: Any) -> Any:
    if isinstance(v, dt.datetime):
        if v.hour == v.minute == v.second == 0:
            return v.date().isoformat()
        return v.isoformat(sep=" ")
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, dt.time):
        return v.isoformat()
    if isinstance(v, str):
        return v.replace("\r\n", "\n").replace("\r", "\n")
    return v


# --------------------------------------------------------------------------- PDF

def _layout_text(page) -> str:
    """Rebuild a page's text on a character grid so columns line up (like pdftotext -layout)."""
    words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, wno
    if not words:
        return ""
    widths = [(w[2] - w[0]) / max(1, len(w[4])) for w in words if w[4].strip()]
    cw = statistics.median(widths) if widths else 5.0
    cw = max(cw, page.rect.width / 220.0)  # cap line width ~220 chars
    heights = [w[3] - w[1] for w in words]
    tol = max(1.5, statistics.median(heights) * 0.45) if heights else 2.5
    lines: list[list] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        ym = (w[1] + w[3]) / 2
        if lines and abs(lines[-1][0] - ym) <= tol:
            lines[-1][1].append(w)
        else:
            lines.append([ym, [w]])
    out: list[str] = []
    prev_y = None
    line_h = statistics.median(heights) if heights else 10
    for ym, ws in lines:
        if prev_y is not None and ym - prev_y > line_h * 2.2:
            out.append("")  # keep paragraph / block gaps visible
        prev_y = ym
        s = ""
        for w in sorted(ws, key=lambda w: w[0]):
            col = int(w[0] / cw)
            if len(s) < col:
                s += " " * (col - len(s))
            elif s:
                s += " "
            s += w[4]
        out.append(s.rstrip())
    return "\n".join(out)


def _text_quality(text: str) -> float:
    """Share of characters that look like real text (detects broken font encodings)."""
    t = re.sub(r"\s", "", text)
    if not t:
        return 0.0
    good = sum(1 for ch in t if ch.isalnum() or ch in ".,;:$%()-/&'\"#*+@!?[]")
    return good / len(t)


def _image_coverage(page) -> float:
    area = page.rect.width * page.rect.height or 1.0
    covered = 0.0
    try:
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            covered += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    except Exception:  # noqa: BLE001
        return 0.0
    return min(1.0, covered / area)


def _render_jpeg(page, dpi: int) -> bytes:
    import pymupdf

    # Keep the long side <= ~2000 px: enough for 8pt text, bounded image-token cost.
    long_side_in = max(page.rect.width, page.rect.height) / 72.0
    dpi = int(min(dpi, 2000 / max(long_side_in, 1e-6)))
    pix = page.get_pixmap(dpi=max(dpi, 72), colorspace=pymupdf.csGRAY)
    return pix.tobytes("jpeg", jpg_quality=82)


def parse_pdf(path: Path, ocr_dpi: int = 150) -> Document:
    import pymupdf

    try:
        pdf = pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001
        raise UnreadableDocument(f"cannot open PDF: {exc}") from exc
    if pdf.needs_pass:
        if not pdf.authenticate(""):
            raise UnreadableDocument("PDF is password protected")
    doc = Document(kind="pdf", filename=path.name)
    for i, page in enumerate(pdf):
        try:
            text = _layout_text(page)
        except Exception as exc:  # noqa: BLE001
            doc.warnings.append(f"page {i + 1}: text extraction failed ({exc})")
            text = ""
        n_chars = len(re.sub(r"\s", "", text))
        coverage = _image_coverage(page)
        quality = _text_quality(text)
        needs_ocr = (
            n_chars < 40
            or quality < 0.6
            or (coverage > 0.35 and n_chars < 400)
        )
        if n_chars < 40 and coverage < 0.02 and not page.get_drawings():
            needs_ocr = False  # genuinely blank page
        p = Page(number=i + 1, text=text, source="text", needs_ocr=needs_ocr)
        if needs_ocr:
            try:
                p.image = _render_jpeg(page, ocr_dpi)
            except Exception as exc:  # noqa: BLE001
                doc.warnings.append(f"page {i + 1}: render failed ({exc})")
                p.needs_ocr = False
        doc.pages.append(p)
    if not doc.pages:
        raise UnreadableDocument("PDF has no pages")
    return doc


# --------------------------------------------------------------------------- DOCX

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A_BLIP = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
_R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
_V_IMAGEDATA = "{urn:schemas-microsoft-com:vml}imagedata"
_R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
MIN_IMAGE_PX = 500  # smaller images are logos/icons, not scanned pages or exhibits


def _docx_page_image(blob: bytes) -> bytes | None:
    """Embedded picture -> grayscale JPEG for OCR, or None if it is small/undecodable."""
    import pymupdf

    try:
        pix = pymupdf.Pixmap(blob)
    except Exception:  # noqa: BLE001 - EMF/WMF and other formats we cannot decode
        return None
    if pix.width < MIN_IMAGE_PX or pix.height < MIN_IMAGE_PX:
        return None
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.colorspace and pix.colorspace.n != 1:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
    long_side = max(pix.width, pix.height)
    if long_side > 2000:
        f = 2000 / long_side
        pix = pymupdf.Pixmap(pix, int(pix.width * f), int(pix.height * f), None)
    return pix.tobytes("jpeg", jpg_quality=82)


def _para_text(p_el) -> tuple[str, int]:
    """Text of a <w:p>, plus the number of page breaks it contains."""
    parts: list[str] = []
    breaks = 0
    for el in p_el.iter():
        tag = el.tag
        if tag == _W + "t":
            parts.append(el.text or "")
        elif tag == _W + "tab":
            parts.append("\t")
        elif tag in (_W + "br", _W + "cr"):
            if el.get(_W + "type") == "page":
                breaks += 1
            else:
                parts.append("\n")
        elif tag == _W + "lastRenderedPageBreak":
            breaks += 1
    return "".join(parts), breaks


def parse_docx(path: Path) -> Document:
    try:
        import docx  # python-docx
        d = docx.Document(str(path))
    except Exception as exc:  # noqa: BLE001
        raise UnreadableDocument(f"cannot open DOCX: {exc}") from exc
    body = d.element.body
    # DOCX has no fixed pages. Page numbers are estimated: explicit page/section breaks plus
    # line-overflow (paragraph lines = ceil(chars / 75), 50 lines per page). These constants
    # reproduce the page citations of the sample answers to within one page.
    CPL, LPP = 75, 50
    page = 1
    lines = 0
    buf: dict[int, list[str]] = {1: []}
    images: dict[int, bytes] = {}
    seen_rids: set[str] = set()

    def emit(line: str) -> None:
        nonlocal page, lines
        n = max(1, -(-len(line) // CPL))
        if lines + n > LPP:
            # the paragraph starts on this page and its overflow continues on the next one
            page += 1
            lines = n - (LPP - lines) if n > LPP else n
        else:
            lines += n
        buf.setdefault(page, []).append(line)

    def hard_break(k: int = 1) -> None:
        nonlocal page, lines
        page += k
        lines = 0

    def image_break() -> None:
        # an embedded page image starts a new page unless the current one is still empty
        if lines or page in images or any(x.strip() for x in buf.get(page, [])):
            hard_break()

    def embedded_images(el) -> list[bytes]:
        out = []
        rids = [b.get(_R_EMBED) for b in el.iter(_A_BLIP)] + [v.get(_R_ID) for v in el.iter(_V_IMAGEDATA)]
        for rid in rids:
            if not rid or rid in seen_rids:
                continue
            seen_rids.add(rid)
            part = d.part.related_parts.get(rid)
            jpeg = _docx_page_image(part.blob) if part is not None else None
            if jpeg:
                out.append(jpeg)
        return out

    for child in body.iterchildren():
        tag = child.tag
        # Scanned pages / exhibits pasted into the document become their own OCR page, in place.
        for jpeg in embedded_images(child):
            image_break()
            images[page] = jpeg
            hard_break()
        if tag == _W + "p":
            text, breaks = _para_text(child)
            # a page break at the very start of a paragraph belongs before its text
            if breaks and not text.strip():
                hard_break(breaks)
                continue
            emit(text)
            if breaks:
                hard_break(breaks)
            # Every section break starts a page in the reference rendering of the sample DOCX
            # (fitted against its answer-file page citations; see DESIGN.md).
            if child.find(f"{_W}pPr/{_W}sectPr") is not None:
                hard_break()
        elif tag == _W + "tbl":
            for tr in child.iter(_W + "tr"):
                cells: list[str] = []
                for tc in tr.iter(_W + "tc"):
                    ct = " ".join(_para_text(p)[0] for p in tc.iter(_W + "p")).strip()
                    if not cells or cells[-1] != ct:  # merged cells repeat their text
                        cells.append(ct)
                emit("| " + " | ".join(cells) + " |")
            emit("")
    doc = Document(kind="docx", filename=path.name)
    for n in sorted(set(buf) | set(images)):
        text = "\n".join(buf.get(n, [])).strip("\n")
        if n in images:
            doc.pages.append(Page(number=n, text=text, source="docx", needs_ocr=True, image=images[n]))
        elif text.strip():
            doc.pages.append(Page(number=n, text=text, source="docx"))
    if not doc.pages:
        raise UnreadableDocument("DOCX contains no text and no readable images")
    return doc


# --------------------------------------------------------------------------- XLSX

READ_ONLY_XLSX_MB = 3.0
_MERGE_RE = re.compile(rb'<(?:\w+:)?mergeCell\s+ref="([A-Z]+\d+:[A-Z]+\d+)"')


def _merged_ranges_from_xml(path: Path, limit: int = 200) -> dict[str, list[str]]:
    """Merged ranges per sheet name, read straight from the workbook XML (streaming, low memory)."""
    out: dict[str, list[str]] = {}
    try:
        with zipfile.ZipFile(path) as zf:
            wb_xml = zf.read("xl/workbook.xml")
            rels = zf.read("xl/_rels/workbook.xml.rels")
            targets = {m.group(1).decode(): m.group(2).decode()
                       for m in re.finditer(rb'<Relationship[^>]*\bId="([^"]+)"[^>]*\bTarget="([^"]+)"', rels)}
            targets.update({m.group(2).decode(): m.group(1).decode()
                            for m in re.finditer(rb'<Relationship[^>]*\bTarget="([^"]+)"[^>]*\bId="([^"]+)"', rels)})
            for m in re.finditer(rb'<(?:\w+:)?sheet\b[^>]*>', wb_xml):
                tag = m.group(0)
                name = re.search(rb'\bname="([^"]*)"', tag)
                rid = re.search(rb'\br:id="([^"]*)"', tag) or re.search(rb'\bid="([^"]*)"', tag)
                if not name or not rid:
                    continue
                target = targets.get(rid.group(1).decode(), "")
                part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
                if part not in zf.namelist():
                    continue
                refs: dict[str, None] = {}   # ordered set: a match in the window overlap is seen twice
                tail = b""
                with zf.open(part) as fh:
                    while len(refs) < limit:
                        chunk = fh.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        buf = tail + chunk
                        refs.update((x.group(1).decode(), None) for x in _MERGE_RE.finditer(buf))
                        tail = buf[-200:]
                out[html.unescape(name.group(1).decode("utf-8", "replace"))] = list(refs)[:limit]
    except (zipfile.BadZipFile, KeyError, OSError):
        return {}
    return out


def parse_xlsx(path: Path) -> Document:
    import openpyxl

    size_mb = path.stat().st_size / 1e6
    # openpyxl's full mode holds every cell object: a 10 MB workbook (150k rows) took ~1 GB of RAM,
    # and a worker running several jobs would be OOM-killed on a 50 MB upload. Streaming mode uses
    # a few MB; it cannot report merged ranges, which are recovered from the sheet XML instead.
    read_only = size_mb > READ_ONLY_XLSX_MB
    try:
        wb = openpyxl.load_workbook(path, data_only=True, read_only=read_only)
    except Exception as exc:  # noqa: BLE001
        raise UnreadableDocument(f"cannot open XLSX: {exc}") from exc
    doc = Document(kind="xlsx", filename=path.name)
    xml_merged = _merged_ranges_from_xml(path) if read_only else {}
    for ws in wb.worksheets:
        rows: list[list[Any]] = []
        for row in ws.iter_rows(values_only=True):
            rows.append([_fmt_value(v) for v in row])
        # trim trailing empty rows/cols
        while rows and all(v is None or (isinstance(v, str) and not v.strip()) for v in rows[-1]):
            rows.pop()
        width = 0
        for r in rows:
            for j in range(len(r) - 1, -1, -1):
                if r[j] is not None and not (isinstance(r[j], str) and not r[j].strip()):
                    width = max(width, j + 1)
                    break
        rows = [r[:width] + [None] * (width - len(r[:width])) for r in rows]
        merged = xml_merged.get(ws.title, []) if read_only else [str(m) for m in ws.merged_cells.ranges]
        hidden = getattr(ws, "sheet_state", "visible") != "visible"
        doc.sheets.append(Sheet(name=ws.title, rows=rows, merged=merged, hidden=hidden))
    wb.close()
    if not doc.sheets or all(s.n_rows == 0 for s in doc.sheets):
        raise UnreadableDocument("XLSX has no data")
    return doc


# --------------------------------------------------------------------------- CSV

def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


_NUMERIC_CSV = re.compile(r"^-?(0|[1-9]\d*)(\.\d+)?$")


def _csv_value(s: str) -> Any:
    s2 = s.strip()
    if s2 == "":
        return None
    if _NUMERIC_CSV.match(s2):
        try:
            return int(s2) if "." not in s2 else float(s2)
        except ValueError:
            return s
    return s


def parse_csv(path: Path) -> Document:
    raw = path.read_bytes()
    if not raw.strip():
        raise UnreadableDocument("CSV is empty")
    text = _decode(raw)
    sample = text[:20000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delim = dialect.delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in (",", ";", "\t", "|")}
        delim = max(counts, key=counts.get)
    reader = csv.reader(io.StringIO(text), delimiter=delim)
    rows = [[_csv_value(v) for v in r] for r in reader]
    while rows and all(v is None for v in rows[-1]):
        rows.pop()
    width = max((len(r) for r in rows), default=0)
    rows = [r + [None] * (width - len(r)) for r in rows]
    # drop fully empty trailing columns
    while width and all(r[width - 1] is None for r in rows):
        width -= 1
        rows = [r[:width] for r in rows]
    doc = Document(kind="csv", filename=path.name)
    doc.sheets.append(Sheet(name="Sheet1", rows=rows))
    return doc


# --------------------------------------------------------------------------- entry point

def parse_document(path: str | Path, kind: str | None = None, ocr_dpi: int = 150) -> Document:
    path = Path(path)
    if kind is None:
        with open(path, "rb") as fh:
            head = fh.read(8192)
        kind = detect_kind(path.name, head)
    if kind in ("zip",):
        kind = _sniff_zip_kind(path) or kind
    if kind == "pdf":
        return parse_pdf(path, ocr_dpi)
    if kind == "docx":
        return parse_docx(path)
    if kind == "xlsx":
        return parse_xlsx(path)
    if kind == "csv":
        return parse_csv(path)
    raise UnsupportedDocument(f"unsupported document kind {kind!r}")


# --------------------------------------------------------------------------- rendering for prompts

def fmt_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return repr(round(v, 6))
    return str(v).replace("\n", " ").strip()


def render_sheet_rows(sheet: Sheet, r0: int, r1: int, max_cell_chars: int = 80) -> str:
    """Rows r0..r1 (1-based, inclusive) as `R12 | A=... | C=...` lines, empty cells omitted."""
    out = []
    for r in range(max(1, r0), min(sheet.n_rows, r1) + 1):
        row = sheet.rows[r - 1]
        cells = [f"{col_letter(c + 1)}={fmt_cell(v)[:max_cell_chars]}" for c, v in enumerate(row)
                 if v is not None and fmt_cell(v) != ""]
        if cells:
            out.append(f"R{r} | " + " | ".join(cells))
    return "\n".join(out)


def document_text(doc: Document, max_sheet_rows: int = 4000) -> str:
    """Whole document as page/sheet-tagged text for the single-entry extraction path."""
    parts: list[str] = []
    if doc.is_grid:
        for s in doc.sheets:
            parts.append(f"=== [Sheet {s.name}] ({s.n_rows} rows x {s.n_cols} cols){' (hidden)' if s.hidden else ''} ===")
            parts.append(render_sheet_rows(s, 1, max_sheet_rows))
    else:
        for p in doc.pages:
            if p.text.strip():
                parts.append(f"=== [Page {p.number}] ===\n{p.text}")
    return "\n\n".join(parts)
