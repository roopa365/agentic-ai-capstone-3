"""Extract text from all supported file types, chunk it, and upsert into ChromaDB."""

from __future__ import annotations

import argparse
import contextlib
import csv
import email
from email import policy as email_policy
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Iterable, Sequence
import xml.etree.ElementTree as ET
import zipfile

import chromadb

DEFAULT_KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
DEFAULT_DB_DIR = Path(__file__).resolve().parent / "chroma_db"
UPSERT_BATCH_SIZE = 250

# Text, code, config, and documentation extensions readable as plain text.
TEXT_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".rst", ".adoc", ".org", ".tex", ".log",
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx",
    ".java", ".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".cs", ".go",
    ".rs", ".rb", ".php", ".swift", ".kt", ".kts", ".scala", ".r", ".m",
    ".sql", ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".properties",
    ".css", ".scss", ".less", ".graphql", ".proto", ".tf", ".dockerfile",
}

# Known non-text binary formats without embedded text layers.
SKIP_BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".tiff", ".tif",
    ".mp3", ".mp4", ".wav", ".flac", ".ogg", ".avi", ".mov", ".mkv", ".webm",
    ".exe", ".dll", ".so", ".dylib", ".pyd", ".pyc", ".pyo", ".class", ".o",
    ".obj", ".lib", ".a", ".bin", ".wasm", ".ttf", ".otf", ".woff", ".woff2",
    ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz", ".zip",
}

Segment = tuple[str, str | None]  # (text, optional location label)


def _normalize_whitespace(text: str) -> str:
    """Normalize horizontal whitespace while preserving meaningful line breaks."""
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.splitlines()]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping boundary-aware chunks."""
    clean = _normalize_whitespace(text)
    if not clean:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if len(clean) <= chunk_size:
        return [clean]

    effective_overlap = max(0, min(overlap, chunk_size - 1))
    chunks: list[str] = []
    start = 0
    total_len = len(clean)

    while start < total_len:
        hard_end = min(start + chunk_size, total_len)
        end = hard_end

        if hard_end < total_len:
            min_break = start + max(1, chunk_size // 2)
            window = clean[start:hard_end]
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                if pos != -1 and (start + pos) >= min_break:
                    end = start + pos + (1 if sep == ". " else 0)
                    break

        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total_len:
            break

        next_start = max(start + 1, end - effective_overlap)
        if next_start < end and not clean[next_start - 1].isspace():
            space_pos = clean.find(" ", next_start, end)
            if space_pos != -1:
                next_start = space_pos + 1
        start = max(start + 1, next_start)

    return chunks


def _decode_text_bytes(raw: bytes) -> str | None:
    """Decode bytes into text if they represent a readable text file."""
    if not raw:
        return ""

    # UTF-16 BOMs legitimately contain null bytes, so check them before rejecting \x00.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            return None

    sample = raw[:8192]
    if b"\x00" in sample:
        return None

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            # Reject high ratios of non-printable control bytes.
            sample_text = text[:4096]
            if sample_text:
                ctrl = sum(1 for ch in sample_text if ord(ch) < 32 and ch not in "\n\r\t")
                if ctrl / len(sample_text) > 0.05:
                    return None
            return text
        except UnicodeDecodeError:
            continue
    return None


def _is_likely_header_cell(value: Any) -> bool:
    """Return True if a spreadsheet/table cell looks like a column header label."""
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return False
    text = str(value).strip()
    if not text or len(text) > 60:
        return False
    # Reject pure numbers or alphanumeric IDs with many digits (e.g., AIT26BEAE003).
    if re.fullmatch(r"[\d.,/%+-]+", text):
        return False
    digits = sum(ch.isdigit() for ch in text)
    if digits >= 3:
        return False
    return True


def _format_tabular_rows(
    rows: Iterable[Sequence[Any]],
    sheet_name: str | None = None,
) -> str:
    """Format rows from spreadsheets/CSVs/tables with headers and section banners."""
    lines: list[str] = []
    headers: list[str] | None = None
    section: str | None = None

    for raw_row in rows:
        cells = [("" if c is None else str(c).strip()) for c in raw_row]
        non_empty = [(idx, val) for idx, val in enumerate(cells) if val]
        if not non_empty:
            continue

        # Single-cell non-numeric rows in spreadsheets are usually section/title banners.
        if len(non_empty) == 1:
            only_val = non_empty[0][1]
            if not re.fullmatch(r"[\d.,/%+-]+", only_val) and len(only_val) > 3:
                if headers is None or len(headers) > 1:
                    section = only_val
                    continue

        # Detect header rows (multi-column rows where all non-empty cells look like column names).
        if len(non_empty) >= 2 and all(_is_likely_header_cell(val) for _, val in non_empty):
            headers = [cells[i] if i < len(cells) and cells[i] else f"Col{i + 1}" for i in range(len(cells))]
            continue

        prefix_parts: list[str] = []
        if sheet_name:
            prefix_parts.append(f"Sheet: {sheet_name}")
        if section:
            prefix_parts.append(f"Section: {section}")
        prefix = f"[{' | '.join(prefix_parts)}] " if prefix_parts else ""

        if headers:
            pairs = []
            for idx, val in non_empty:
                col = headers[idx] if idx < len(headers) and headers[idx] else f"Col{idx + 1}"
                pairs.append(f"{col}: {val}")
            lines.append(f"{prefix}{' | '.join(pairs)}")
        else:
            lines.append(f"{prefix}{' | '.join(val for _, val in non_empty)}")

    return "\n".join(lines)


def _strip_inline_html(text: str) -> str:
    """Clean lightweight HTML tags emitted by markdown converters."""
    text = re.sub(r"</?(?:mark|sup|sub|span|u|b|i)\b[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    return text


def _extract_pdf(path: Path) -> list[Segment]:
    """Extract layout-aware text per page from a PDF."""
    import pymupdf

    segments: list[Segment] = []
    with pymupdf.open(path) as doc:
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                import pymupdf4llm

                page_chunks = pymupdf4llm.to_markdown(doc, page_chunks=True)
            for idx, item in enumerate(page_chunks, start=1):
                page_num = item.get("metadata", {}).get("page_number", idx)
                text = _strip_inline_html(item.get("text", "")).strip()
                if text:
                    segments.append((text, f"page {page_num}"))
        except Exception:
            segments.clear()

        # Fallback per page if pymupdf4llm produced nothing.
        if not segments:
            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text", sort=True).strip()
                if text:
                    segments.append((text, f"page {idx}"))
    return segments


def _extract_xlsx(path: Path) -> list[Segment]:
    """Extract sheets from .xlsx/.xlsm workbooks."""
    import openpyxl

    segments: list[Segment] = []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for name in wb.sheetnames:
            ws = wb[name]
            formatted = _format_tabular_rows(ws.iter_rows(values_only=True), sheet_name=name)
            if formatted:
                segments.append((formatted, f"sheet {name}"))
    finally:
        wb.close()
    return segments


def _extract_xls(path: Path) -> list[Segment]:
    """Extract sheets from legacy .xls workbooks."""
    import xlrd

    segments: list[Segment] = []
    book = xlrd.open_workbook(str(path))
    for sheet in book.sheets():
        rows = [sheet.row_values(r) for r in range(sheet.nrows)]
        formatted = _format_tabular_rows(rows, sheet_name=sheet.name)
        if formatted:
            segments.append((formatted, f"sheet {sheet.name}"))
    return segments


def _extract_csv(path: Path, delimiter: str | None = None) -> list[Segment]:
    """Extract structured rows from CSV or TSV files."""
    text = _decode_text_bytes(path.read_bytes())
    if not text:
        return []
    if delimiter is None:
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",\t;|")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    formatted = _format_tabular_rows(reader)
    return [(formatted, None)] if formatted else []


def _extract_docx(path: Path) -> list[Segment]:
    """Extract paragraphs and tables in document order from .docx files."""
    from docx import Document as DocxDocument
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table as DocxTable
    from docx.text.paragraph import Paragraph as DocxParagraph

    doc = DocxDocument(str(path))
    parts: list[str] = []
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = DocxParagraph(child, doc).text.strip()
            if para:
                parts.append(para)
        elif isinstance(child, CT_Tbl):
            table = DocxTable(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            formatted = _format_tabular_rows(rows)
            if formatted:
                parts.append(formatted)
    joined = "\n\n".join(parts).strip()
    return [(joined, None)] if joined else []


def _extract_pptx(path: Path) -> list[Segment]:
    """Extract slide titles, text frames, tables, and speaker notes from .pptx files."""
    from pptx import Presentation

    prs = Presentation(str(path))
    segments: list[Segment] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
                if txt:
                    parts.append(txt)
            if shape.has_table:
                rows = [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]
                formatted = _format_tabular_rows(rows)
                if formatted:
                    parts.append(formatted)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")
        joined = "\n".join(parts).strip()
        if joined:
            segments.append((joined, f"slide {idx}"))
    return segments


def _extract_opendocument(path: Path) -> list[Segment]:
    """Extract text from OpenDocument files (.odt, .ods, .odp)."""
    with zipfile.ZipFile(path, "r") as zf:
        if "content.xml" not in zf.namelist():
            return []
        xml_bytes = zf.read("content.xml")
    root = ET.fromstring(xml_bytes)

    # For spreadsheets (.ods), parse table:table elements into formatted rows.
    ns_table = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    tables = root.findall(f".//{ns_table}table")
    if path.suffix.lower() == ".ods" or tables:
        segments: list[Segment] = []
        for tbl in tables:
            name = tbl.attrib.get(f"{ns_table}name")
            rows: list[list[str]] = []
            for row_el in tbl.findall(f"{ns_table}table-row"):
                cells = ["".join(cell.itertext()).strip() for cell in row_el.findall(f"{ns_table}table-cell")]
                if any(cells):
                    rows.append(cells)
            formatted = _format_tabular_rows(rows, sheet_name=name)
            if formatted:
                segments.append((formatted, f"sheet {name}" if name else None))
        if segments:
            return segments

    text = "\n".join(t.strip() for t in root.itertext() if t and t.strip())
    return [(text, None)] if text else []


def _extract_epub(path: Path) -> list[Segment]:
    """Extract readable chapter text from .epub archives."""
    segments: list[Segment] = []
    with zipfile.ZipFile(path, "r") as zf:
        html_names = sorted(
            n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))
        )
        for idx, name in enumerate(html_names, start=1):
            raw = zf.read(name)
            text = _html_bytes_to_text(raw)
            if text:
                segments.append((text, f"section {idx}"))
    return segments


def _html_bytes_to_text(raw: bytes) -> str:
    """Strip scripts/styles from HTML/XHTML bytes and return clean text."""
    decoded = _decode_text_bytes(raw)
    if not decoded:
        return ""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(decoded, "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        body = soup.get_text("\n", strip=True)
        if title and title not in body[:200]:
            return f"{title}\n\n{body}".strip()
        return body.strip()
    except ImportError:
        cleaned = re.sub(r"<(script|style|noscript)\b[^>]*>.*?</\1>", " ", decoded, flags=re.IGNORECASE | re.DOTALL)
        return re.sub(r"<[^>]+>", " ", cleaned).strip()


def _extract_html(path: Path) -> list[Segment]:
    """Extract clean text from HTML/XHTML files."""
    text = _html_bytes_to_text(path.read_bytes())
    return [(text, None)] if text else []


def _extract_xml(path: Path) -> list[Segment]:
    """Extract readable text from XML/SVG files."""
    decoded = _decode_text_bytes(path.read_bytes())
    if not decoded:
        return []
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(decoded, "xml")
        text = soup.get_text("\n", strip=True)
    except ImportError:
        try:
            root = ET.fromstring(decoded)
            text = "\n".join(t.strip() for t in root.itertext() if t and t.strip())
        except ET.ParseError:
            text = decoded
    if not text:
        text = decoded
    return [(text, None)] if text.strip() else []


def _extract_json(path: Path) -> list[Segment]:
    """Extract formatted text from JSON or JSONL/NDJSON files."""
    decoded = _decode_text_bytes(path.read_bytes())
    if not decoded:
        return []
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        lines: list[str] = []
        for raw_line in decoded.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                lines.append(json.dumps(obj, ensure_ascii=False))
            except json.JSONDecodeError:
                lines.append(line)
        joined = "\n".join(lines).strip()
        return [(joined, None)] if joined else []

    try:
        obj = json.loads(decoded)
        pretty = json.dumps(obj, indent=2, ensure_ascii=False)
        return [(pretty, None)] if pretty.strip() else []
    except json.JSONDecodeError:
        return [(decoded, None)] if decoded.strip() else []


def _extract_rtf(path: Path) -> list[Segment]:
    """Extract plain text from RTF files without external dependencies."""
    decoded = _decode_text_bytes(path.read_bytes())
    if not decoded:
        return []
    # Drop common metadata groups and RTF control words.
    text = re.sub(r"\{\\(?:fonttbl|colortbl|stylesheet|info|\*\\[^}]+)[^{}]*\}", "", decoded)
    text = re.sub(r"\\par\b|\\line\b", "\n", text)
    text = re.sub(r"\\tab\b", "\t", text)
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252", "ignore"), text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return [(text.strip(), None)] if text.strip() else []


def _extract_eml(path: Path) -> list[Segment]:
    """Extract headers and body text from .eml email files."""
    msg = email.message_from_bytes(path.read_bytes(), policy=email_policy.default)
    header_lines = [
        f"{k}: {msg[k]}"
        for k in ("Subject", "From", "To", "Date")
        if msg.get(k)
    ]
    body_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_disposition() == "attachment":
                continue
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True) or b""
            if ctype == "text/plain":
                txt = _decode_text_bytes(payload)
                if txt:
                    body_parts.append(txt.strip())
            elif ctype == "text/html" and not body_parts:
                txt = _html_bytes_to_text(payload)
                if txt:
                    body_parts.append(txt.strip())
    else:
        payload = msg.get_payload(decode=True) or b""
        if msg.get_content_type() == "text/html":
            txt = _html_bytes_to_text(payload)
        else:
            txt = _decode_text_bytes(payload)
        if txt:
            body_parts.append(txt.strip())

    combined = "\n".join(header_lines + ["", *body_parts]).strip()
    return [(combined, None)] if combined else []


def _extract_sqlite(path: Path) -> list[Segment]:
    """Extract table schemas and rows from read-only SQLite databases."""
    segments: list[Segment] = []
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        cur = conn.cursor()
        tables = [
            row[0]
            for row in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        for table in tables:
            cols = [info[1] for info in cur.execute(f'PRAGMA table_info("{table}")').fetchall()]
            rows = cur.execute(f'SELECT * FROM "{table}" LIMIT 2000').fetchall()
            if cols or rows:
                formatted = _format_tabular_rows([cols, *rows], sheet_name=table)
                if formatted:
                    segments.append((formatted, f"table {table}"))
    return segments


def _extract_plain_text(path: Path) -> list[Segment]:
    """Read any UTF/ANSI text file safely."""
    decoded = _decode_text_bytes(path.read_bytes())
    if decoded and decoded.strip():
        return [(decoded, None)]
    return []


EXTENSION_EXTRACTORS: dict[str, Callable[[Path], list[Segment]]] = {
    ".pdf": _extract_pdf,
    ".xlsx": _extract_xlsx,
    ".xlsm": _extract_xlsx,
    ".xltx": _extract_xlsx,
    ".xltm": _extract_xlsx,
    ".xls": _extract_xls,
    ".csv": lambda p: _extract_csv(p, None),
    ".tsv": lambda p: _extract_csv(p, "\t"),
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".odt": _extract_opendocument,
    ".ods": _extract_opendocument,
    ".odp": _extract_opendocument,
    ".epub": _extract_epub,
    ".html": _extract_html,
    ".htm": _extract_html,
    ".xhtml": _extract_html,
    ".xml": _extract_xml,
    ".svg": _extract_xml,
    ".json": _extract_json,
    ".jsonl": _extract_json,
    ".ndjson": _extract_json,
    ".rtf": _extract_rtf,
    ".eml": _extract_eml,
    ".sqlite": _extract_sqlite,
    ".sqlite3": _extract_sqlite,
    ".db": _extract_sqlite,
}


def _sniff_zip_extractor(path: Path) -> Callable[[Path], list[Segment]] | None:
    """Identify Office/OpenDocument/EPUB formats inside extensionless ZIP containers."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "word/document.xml" in names:
                return _extract_docx
            if "xl/workbook.xml" in names:
                return _extract_xlsx
            if "ppt/presentation.xml" in names:
                return _extract_pptx
            if "mimetype" in names:
                mime = zf.read("mimetype").decode("utf-8", "ignore").strip()
                if "epub" in mime:
                    return _extract_epub
                if "opendocument" in mime:
                    return _extract_opendocument
            if "content.xml" in names:
                return _extract_opendocument
    except zipfile.BadZipFile:
        return None
    return None


def extract_segments(path: Path) -> tuple[list[Segment], str]:
    """Detect file type (by extension or magic bytes) and extract text segments.

    Returns (segments, status) where status is 'ok', 'empty', or 'unsupported'.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return [], "empty"

    suffix = path.suffix.lower()
    if suffix in SKIP_BINARY_EXTENSIONS:
        return [], "unsupported"

    extractor = EXTENSION_EXTRACTORS.get(suffix)
    if extractor is None and suffix in TEXT_EXTENSIONS:
        extractor = _extract_plain_text

    if extractor is None:
        header = path.read_bytes()[:16]
        if header.startswith(b"%PDF-"):
            extractor = _extract_pdf
        elif header.startswith(b"PK\x03\x04"):
            extractor = _sniff_zip_extractor(path)
            if extractor is None:
                return [], "unsupported"
        elif header.startswith(b"{\\rtf"):
            extractor = _extract_rtf
        elif header.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            # Legacy OLE2 compound binary (e.g., .xls or .doc). Try xlrd first.
            try:
                segs = _extract_xls(path)
                return (segs, "ok") if segs else ([], "empty")
            except Exception:
                return [], "unsupported"
        elif header.startswith(b"SQLite format 3"):
            extractor = _extract_sqlite
        else:
            extractor = _extract_plain_text

    segs = extractor(path)
    if not segs:
        # Distinguish unreadable binary from genuinely empty text.
        if extractor is _extract_plain_text and _decode_text_bytes(path.read_bytes()) is None:
            return [], "unsupported"
        return [], "empty"
    return segs, "ok"


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_kb_files(kb_dir: Path) -> list[Path]:
    """List all non-hidden files recursively under kb_dir in deterministic order."""
    files: list[Path] = []
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(kb_dir).parts
        if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
            continue
        files.append(path)
    return files


def ingest_directory(
    kb_dir: Path = DEFAULT_KB_DIR,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = "ece_knowledge",
    chunk_size: int = 500,
    overlap: int = 50,
    force: bool = False,
) -> int:
    """Extract and index all supported files under kb_dir into ChromaDB idempotently."""
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)

    existing_state: dict[str, tuple[str | None, int | None, int | None]] = {}
    if collection.count() > 0:
        existing = collection.get(include=["metadatas"])
        for meta in existing.get("metadatas") or []:
            if not meta or "source" not in meta:
                continue
            existing_state.setdefault(
                meta["source"],
                (meta.get("file_hash"), meta.get("chunk_size"), meta.get("overlap")),
            )

    docs: list[str] = []
    ids: list[str] = []
    metas: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    stale_sources: set[str] = set()

    for path in _iter_kb_files(kb_dir):
        rel_source = path.relative_to(kb_dir).as_posix()
        file_hash = _file_sha256(path)
        prev = existing_state.get(rel_source)

        if not force and prev == (file_hash, chunk_size, overlap):
            seen_sources.add(rel_source)
            continue

        try:
            segments, status = extract_segments(path)
        except Exception as exc:
            print(f"[skip:error] {rel_source}: {exc}")
            continue

        if status != "ok":
            print(f"[skip:{status}] {rel_source}")
            continue

        seen_sources.add(rel_source)
        if prev is not None:
            stale_sources.add(rel_source)

        file_type = path.suffix.lower() or "no_ext"
        chunk_idx = 0
        for seg_text, location in segments:
            for piece in chunk_text(seg_text, chunk_size=chunk_size, overlap=overlap):
                meta: dict[str, Any] = {
                    "source": rel_source,
                    "file_type": file_type,
                    "chunk_index": chunk_idx,
                    "file_hash": file_hash,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                }
                if location:
                    meta["location"] = location
                docs.append(piece)
                ids.append(f"{rel_source}::chunk_{chunk_idx}")
                metas.append(meta)
                chunk_idx += 1

    # Remove chunks for deleted files or modified files before upserting new chunks.
    removed_sources = set(existing_state) - seen_sources
    for source in sorted(stale_sources | removed_sources):
        collection.delete(where={"source": source})

    for start in range(0, len(docs), UPSERT_BATCH_SIZE):
        end = start + UPSERT_BATCH_SIZE
        collection.upsert(
            documents=docs[start:end],
            ids=ids[start:end],
            metadatas=metas[start:end],
        )

    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest all supported knowledge base files into ChromaDB.")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", type=str, default="ece_knowledge")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--force", action="store_true", help="Re-extract and re-embed all files.")
    args = parser.parse_args()

    total = ingest_directory(
        kb_dir=args.kb_dir,
        db_dir=args.db_dir,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        force=args.force,
    )
    print(f"Ingestion complete. Collection '{args.collection}' now holds {total} chunks.")


if __name__ == "__main__":
    main()
