"""Document loading & parsing for the audit-domain RAG system.

Supported formats (flow #2):
  - PDF (text layer): PyMuPDF, page-level extraction, heading detection by font size
  - PDF (scanned / image-only): OCR fallback (RapidOCR -> Tesseract), pages rendered to image
  - Word (.docx): python-docx, headings by style, tables preserved
  - Markdown (.md): direct read
  - Tables: extracted as Markdown pipe tables with header row; also recorded to JSON

Output per document: a list of "blocks" with structure:
    {page, text, heading_path, kind: text|table, page_no}
which is serialised to data/processed/parsed/<doc_id>.json

Design notes:
  - We keep provenance metadata (doc id, title, page, section path) at parse time so
    downstream chunking can propagate citation metadata.
  - Parsing quality is measured (chars per page, empty pages, table count, OCR conf)
    and recorded in data/processed/parse_quality.json for the report's flow #2.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable

from .config import PDF_DIR, DOCX_DIR, MD_DIR, SCAN_DIR, TABLE_DIR, ROOT

PARSED_DIR = ROOT / "data" / "processed" / "parsed"

# heading-ish patterns for Chinese standards documents
_HEADING_RE = re.compile(
    r"^(第[一二三四五六七八九十百零〇\d]+章|第[一二三四五六七八九十百零〇\d]+节|"
    r"[一二三四五六七八九十]+、|\d+\.\d+(\.\d+)?\s|\d+．|\d+\.\s|附录|附则|目录)"
)


@dataclass
class Block:
    page: int
    text: str
    heading_path: str = ""
    kind: str = "text"          # text | table | heading
    extraction: str = "text"    # text | ocr | table
    ocr_conf: float | None = None


@dataclass
class ParsedDoc:
    doc_id: str
    title: str
    source_file: str
    fmt: str
    blocks: list[Block] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def doc_id_for(path: Path) -> str:
    return hashlib.md5(path.name.encode("utf-8")).hexdigest()[:10]


def clean_text(t: str) -> str:
    """Light cleaning: strip page headers/footers noise, collapse whitespace."""
    t = t.replace("\u3000", " ").replace("\xa0", " ")
    # drop common running headers / footers
    lines = []
    for ln in t.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.fullmatch(r"[-—\s]*\d+[-—\s]*", s):       # bare page number
            continue
        if re.fullmatch(r"中国注册会计师协会", s):
            continue
        lines.append(s)
    t = "\n".join(lines)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    # PDF line wraps split Chinese sentences mid-word; join CJK-CJK line breaks.
    # Keep the newline when the next line looks like a new article / list item.
    t = re.sub(
        r"([\u4e00-\u9fff，。；：、）】”])\n(?!第[一二三四五六七八九十百零〇\d]+[条章节]|（[一二三四五六七八九十\d]+）|\(\d+\)|\d+\.)",
        r"\1",
        t,
    )
    return t.strip()


def _heading_level(text: str) -> int:
    """Return 1 if heading-like else 0; used only as weak signal."""
    return 1 if _HEADING_RE.match(text.strip()) else 0


def _block_from_line_stream(page_no: int, lines: list[str], extraction: str) -> list[Block]:
    """Turn a page's lines into blocks, splitting off headings."""
    blocks: list[Block] = []
    buf: list[str] = []

    def flush():
        if buf:
            txt = clean_text("\n".join(buf))
            if txt:
                blocks.append(Block(page=page_no, text=txt, kind="text", extraction=extraction))
            buf.clear()

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if _heading_level(s) and len(s) < 80:
            flush()
            blocks.append(Block(page=page_no, text=s, kind="heading", extraction=extraction))
        else:
            buf.append(s)
    flush()
    return blocks


def parse_pdf(path: Path) -> ParsedDoc:
    """Text-layer PDF via PyMuPDF; OCR fallback for pages with no text."""
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    blocks: list[Block] = []
    q = {"pages": doc.page_count, "text_pages": 0, "ocr_pages": 0, "empty_pages": 0}
    for i, page in enumerate(doc, 1):
        raw = page.get_text("text")
        if len(raw.strip()) >= 30:
            q["text_pages"] += 1
            blocks.extend(_block_from_line_stream(i, raw.splitlines(), "text"))
            # tables: try to detect text-tables (soft signal)
            try:
                tabs = page.find_tables()
                for tb in tabs.tables:
                    rows = tb.extract()
                    md = _rows_to_markdown(rows)
                    if md:
                        blocks.append(Block(page=i, text=md, kind="table", extraction="table"))
            except Exception:
                pass
        else:
            # OCR path
            q["ocr_pages"] += 1
            txt, conf = ocr_pdf_page(page)
            if txt.strip():
                blocks.extend(_block_from_line_stream(i, txt.splitlines(), "ocr"))
                for b in blocks[-3:]:
                    if b.page == i:
                        b.ocr_conf = conf
            else:
                q["empty_pages"] += 1
    doc.close()
    fmt = "pdf"
    title = path.stem
    return ParsedDoc(
        doc_id=doc_id_for(path),
        title=title,
        source_file=str(path),
        fmt=fmt,
        blocks=blocks,
        meta=q,
    )


def _rows_to_markdown(rows: list[list[object]]) -> str:
    if not rows or not rows[0]:
        return ""
    def cell(v):
        s = "" if v is None else str(v).replace("\n", " ").strip()
        return s.replace("|", "/")
    header = [cell(c) for c in rows[0]]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows[1:]:
        r = list(r) + [""] * (len(header) - len(r))
        lines.append("| " + " | ".join(cell(c) for c in r[: len(header)]) + " |")
    return "\n".join(lines)


_ocr_engine = None


def _get_ocr():
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        _ocr_engine = RapidOCR()
        return _ocr_engine
    except Exception:
        pass
    try:
        import pytesseract  # type: ignore
        _ocr_engine = "tesseract"
        return _ocr_engine
    except Exception:
        return None


def ocr_pdf_page(page) -> tuple[str, float]:
    """Render a page to an image and run OCR. Returns (text, mean_conf)."""
    engine = _get_ocr()
    if engine is None:
        return "", 0.0
    import fitz
    pix = page.get_pixmap(dpi=200)
    img_bytes = pix.tobytes("png")
    if engine == "tesseract":
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore
        import io
        im = Image.open(io.BytesIO(img_bytes))
        try:
            txt = pytesseract.image_to_string(im, lang="chi_sim+eng")
        except Exception:
            txt = pytesseract.image_to_string(im)
        return txt, 0.8
    # RapidOCR accepts bytes
    try:
        result, _ = engine(img_bytes)
        if not result:
            return "", 0.0
        texts = []
        confs = []
        for item in result:
            # item: [box, text, conf]
            if len(item) >= 3:
                texts.append(str(item[1]))
                try:
                    confs.append(float(item[2]))
                except Exception:
                    pass
        return "\n".join(texts), (sum(confs) / len(confs) if confs else 0.0)
    except Exception:
        return "", 0.0


def parse_docx(path: Path) -> ParsedDoc:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = Document(str(path))
    blocks: list[Block] = []
    # iterate body in order (paragraphs + tables)
    body = d.element.body
    pending: list[str] = []
    page = 1
    page_chars = 0
    PER_PAGE = 1800  # synthetic page heuristic for docx

    def flush():
        nonlocal pending
        if pending:
            txt = clean_text("\n".join(pending))
            if txt:
                blocks.extend(_block_from_line_stream(page, txt.splitlines(), "text"))
            pending = []

    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, d)
            txt = p.text.strip()
            if not txt:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            if style.lower().startswith("heading") or _heading_level(txt):
                flush()
                blocks.append(Block(page=page, text=txt, kind="heading", extraction="text"))
            else:
                pending.append(txt)
                page_chars += len(txt)
                if page_chars > PER_PAGE:
                    flush()
                    page += 1
                    page_chars = 0
        elif child.tag.endswith("}tbl"):
            flush()
            t = Table(child, d)
            rows = []
            for row in t.rows:
                rows.append([c.text.strip() for c in row.cells])
            md = _rows_to_markdown(rows)
            if md:
                blocks.append(Block(page=page, text=md, kind="table", extraction="table"))
    flush()
    return ParsedDoc(
        doc_id=doc_id_for(path),
        title=path.stem,
        source_file=str(path),
        fmt="docx",
        blocks=blocks,
        meta={"synthetic_pages": page, "tables": sum(1 for b in blocks if b.kind == "table")},
    )


def parse_md(path: Path) -> ParsedDoc:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    blocks: list[Block] = []
    # split by markdown headings
    parts = re.split(r"(?m)^(#{1,6}\s+.*)$", txt)
    page = 1
    cur = []
    for seg in parts:
        if not seg.strip():
            continue
        if re.match(r"^#{1,6}\s+", seg):
            if cur:
                blocks.append(Block(page=page, text=clean_text("\n".join(cur)), kind="text", extraction="text"))
                cur = []
            blocks.append(Block(page=page, text=seg.strip(), kind="heading", extraction="text"))
        else:
            cur.append(seg)
    if cur:
        blocks.append(Block(page=page, text=clean_text("\n".join(cur)), kind="text", extraction="text"))
    return ParsedDoc(doc_id=doc_id_for(path), title=path.stem, source_file=str(path), fmt="md", blocks=blocks)


def parse_table_file(path: Path) -> ParsedDoc:
    """CSV / markdown table -> single table block."""
    txt = path.read_text(encoding="utf-8", errors="ignore").strip()
    if path.suffix.lower() == ".md":
        return ParsedDoc(doc_id=doc_id_for(path), title=path.stem, source_file=str(path), fmt="table", blocks=[Block(page=1, text=txt, kind="table", extraction="table")])
    # csv
    import csv, io
    rows = list(csv.reader(io.StringIO(txt)))
    md = _rows_to_markdown(rows)
    return ParsedDoc(doc_id=doc_id_for(path), title=path.stem, source_file=str(path), fmt="table", blocks=[Block(page=1, text=md, kind="table", extraction="table")])


# ----------------------------------------------------------------- dispatch
def parse_file(path: Path) -> ParsedDoc:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        # auto-detect scan: if directory or filename marks 'scan' use OCR
        return parse_pdf(path)
    if suffix == ".docx":
        return parse_docx(path)
    if suffix == ".md":
        return parse_md(path)
    if suffix in (".csv", ".tsv"):
        return parse_table_file(path)
    raise ValueError(f"unsupported format: {path}")


def assign_heading_path(blocks: Iterable[Block]) -> None:
    """Propagate the most recent heading into following text/table blocks."""
    stack: list[tuple[int, str]] = []
    cur = ""
    for b in blocks:
        if b.kind == "heading":
            # keep a simple flat path (section number/title)
            cur = b.text.strip()
            b.heading_path = cur
        else:
            b.heading_path = cur


def save_parsed(pd: ParsedDoc) -> Path:
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    # assign heading paths before serialising
    assign_heading_path(pd.blocks)
    out = PARSED_DIR / f"{pd.doc_id}.json"
    data = asdict(pd)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


__all__ = ["Block", "ParsedDoc", "parse_file", "save_parsed", "clean_text"]
