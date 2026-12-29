"""Chunking module (flow #3).

Strategies:
  - fixed: fixed character windows with overlap
  - recursive: split on natural separators (\n\n, \n, 。, ；) recursively until <= size
  - structure: structure-aware; first split along heading_path / page boundaries,
               then recursively split any oversized section
  - semantic: sentence-embedding based boundary (optional, uses provided embed_fn)

Every chunk carries citation metadata:
    chunk_id, doc_id, title, section_path, page_start, page_end, chunk_type
so the answer can be traced back to (document, section, page, chunk).

This module is deliberately dependency-light (stdlib only) so chunking ablations
do not need torch/GPU. Embedding for the "semantic" strategy is injected.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Iterable

from .config import PROCESSED_DIR, ROOT

PARSED_DIR = ROOT / "data" / "processed" / "parsed"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    section_path: str = ""
    page_start: int = 0
    page_end: int = 0
    chunk_type: str = "text"        # text | table
    source_url: str = ""
    strategy: str = ""
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- tokenisation
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])")
_SEPS = ["\n\n", "\n", "。", "；", ";", "！", "!", "？", "?", ". ", " "]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _recursive_split(text: str, size: int, overlap: int, seps: list[str] | None = None) -> list[str]:
    """Split text recursively on the separator list, merging pieces up to `size`.

    Final chunks are hard-split if a single piece still exceeds size.
    Overlap is applied between consecutive final chunks.
    """
    seps = list(_SEPS if seps is None else seps)
    if len(text) <= size:
        return [text] if text.strip() else []

    # choose separator that occurs in the text
    sep = None
    rest = []
    for i, s in enumerate(seps):
        if s in text:
            sep = s
            rest = seps[i + 1 :]
            break

    if sep is None:
        # hard split with overlap
        step = max(1, size - overlap)
        return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]

    pieces = text.split(sep)
    pieces = [p + (sep if i < len(pieces) - 1 else "") for i, p in enumerate(pieces)]
    pieces = [p for p in pieces if p.strip()]

    merged: list[str] = []
    buf = ""
    for p in pieces:
        if len(p) > size:
            if buf:
                merged.append(buf)
                buf = ""
            merged.extend(_recursive_split(p, size, overlap, rest))
            continue
        if len(buf) + len(p) <= size:
            buf += p
        else:
            if buf:
                merged.append(buf)
            buf = p
    if buf:
        merged.append(buf)

    if overlap <= 0 or len(merged) <= 1:
        return merged

    # add overlap (tail of previous chunk) between consecutive chunks
    out = []
    for i, ch in enumerate(merged):
        if i == 0:
            out.append(ch)
        else:
            prev = merged[i - 1]
            tail = prev[-overlap:] if overlap < len(prev) else prev
            out.append(tail + ch)
    return out


# --------------------------------------------------------------- block stream
def _blocks_to_segments(parsed: dict) -> list[dict]:
    """Group heading + following text into segments bounded by structure."""
    segments = []
    cur = None
    for b in parsed.get("blocks", []):
        if b.get("kind") == "heading":
            if cur:
                segments.append(cur)
            cur = {
                "heading": b.get("text", ""),
                "section_path": b.get("heading_path", "") or b.get("text", ""),
                "page": b.get("page", 1),
                "texts": [],
                "tables": [],
            }
        else:
            if cur is None:
                cur = {"heading": "", "section_path": b.get("heading_path", ""), "page": b.get("page", 1), "texts": [], "tables": []}
            if b.get("kind") == "table":
                cur["tables"].append(b.get("text", ""))
            else:
                cur["texts"].append(b.get("text", ""))
            cur["page"] = max(cur["page"], b.get("page", 1))
    if cur:
        segments.append(cur)
    return segments


def chunk_fixed(parsed: dict, size: int = 512, overlap: int = 64, strategy_label: str = "fixed") -> list[Chunk]:
    """Fixed-length baseline: flatten all text, then fixed windows."""
    title = parsed.get("title", "")
    doc_id = parsed.get("doc_id", "")
    src = parsed.get("source_file", "")
    text_parts = []
    for b in parsed.get("blocks", []):
        if b.get("kind") in ("text", "table") and b.get("text", "").strip():
            text_parts.append((b.get("text", "").strip(), b.get("page", 1), b.get("heading_path", "") or "", b.get("kind", "text")))
    # build flat string with page markers so we can map page back
    chunks: list[Chunk] = []
    concat = "\n".join(p[0] for p in text_parts)
    step = max(1, size - overlap)
    for idx, start in enumerate(range(0, len(concat), step)):
        t = concat[start : start + size].strip()
        if not t:
            continue
        # approximate page & section by locating chunk in the parts (cheap heuristic)
        page = _approx_page(text_parts, start, len(concat))
        chunks.append(_mk_chunk(doc_id, title, t, "", page, page, "text", src, strategy_label, idx))
    return chunks


def _approx_page(parts, pos, total_len):
    acc = 0
    for txt, page, _sp, _kind in parts:
        acc += len(txt) + 1
        if acc >= pos:
            return page
    return parts[-1][1] if parts else 1


def chunk_structure(parsed: dict, size: int = 512, overlap: int = 64, strategy_label: str = "structure") -> list[Chunk]:
    """Structure-aware: keep section boundaries; split oversized sections recursively."""
    title = parsed.get("title", "")
    doc_id = parsed.get("doc_id", "")
    src = parsed.get("source_file", "")
    segs = _blocks_to_segments(parsed)
    chunks: list[Chunk] = []
    idx = 0
    for seg in segs:
        heading = seg.get("heading", "")
        section_path = seg.get("section_path", "") or heading
        page = seg.get("page", 1)
        body = "\n".join(seg.get("texts", []))
        full = (heading + "\n" if heading else "") + body
        tables = seg.get("tables", [])

        if full.strip():
            if len(full) <= size:
                chunks.append(_mk_chunk(doc_id, title, full.strip(), section_path, page, page, "text", src, strategy_label, idx, meta={"heading": heading}))
                idx += 1
            else:
                for piece in _recursive_split(full.strip(), size, overlap):
                    chunks.append(_mk_chunk(doc_id, title, piece.strip(), section_path, page, page, "text", src, strategy_label, idx, meta={"heading": heading}))
                    idx += 1
        # tables as separate chunks (preserve full table)
        for tb in tables:
            chunks.append(_mk_chunk(doc_id, title, tb.strip(), section_path, page, page, "table", src, strategy_label, idx, meta={"heading": heading}))
            idx += 1
    return chunks


def chunk_recursive(parsed: dict, size: int = 512, overlap: int = 64, strategy_label: str = "recursive") -> list[Chunk]:
    """Recursive text splitter without honouring section boundaries (flattened)."""
    title = parsed.get("title", "")
    doc_id = parsed.get("doc_id", "")
    src = parsed.get("source_file", "")
    chunks: list[Chunk] = []
    idx = 0
    for b in parsed.get("blocks", []):
        if b.get("kind") == "heading" or not b.get("text", "").strip():
            continue
        if b.get("kind") == "table":
            chunks.append(_mk_chunk(doc_id, title, b["text"].strip(), b.get("heading_path", "") or "", b.get("page", 1), b.get("page", 1), "table", src, strategy_label, idx))
            idx += 1
            continue
        for piece in _recursive_split(b["text"].strip(), size, overlap):
            chunks.append(_mk_chunk(doc_id, title, piece.strip(), b.get("heading_path", "") or "", b.get("page", 1), b.get("page", 1), "text", src, strategy_label, idx))
            idx += 1
    return chunks


def chunk_semantic(parsed: dict, size: int = 512, overlap: int = 64, embed_fn: Callable[[list[str]], list[list[float]]] | None = None, strategy_label: str = "semantic") -> list[Chunk]:
    """Semantic chunking: split at sentences, then cut where adjacent-sentence similarity drops.

    embed_fn: takes list[str] -> list[vector] (normalised). If None, falls back to structure.
    """
    import math

    if embed_fn is None:
        return chunk_structure(parsed, size, overlap, strategy_label)
    title = parsed.get("title", "")
    doc_id = parsed.get("doc_id", "")
    src = parsed.get("source_file", "")
    chunks: list[Chunk] = []
    idx = 0
    for b in parsed.get("blocks", []):
        if b.get("kind") == "heading" or not b.get("text", "").strip():
            continue
        if b.get("kind") == "table":
            chunks.append(_mk_chunk(doc_id, title, b["text"].strip(), b.get("heading_path", "") or "", b.get("page", 1), b.get("page", 1), "table", src, strategy_label, idx))
            idx += 1
            continue
        sents = split_sentences(b["text"])
        if not sents:
            continue
        if len(sents) == 1:
            chunks.append(_mk_chunk(doc_id, title, sents[0], b.get("heading_path", "") or "", b.get("page", 1), b.get("page", 1), "text", src, strategy_label, idx))
            idx += 1
            continue
        vecs = embed_fn(sents)
        def cos(a, b):
            return sum(x * y for x, y in zip(a, b)) / ((math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))) + 1e-9)
        sims = [cos(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]
        # threshold: mean - std (adaptive)
        mean = sum(sims) / len(sims)
        var = sum((s - mean) ** 2 for s in sims) / len(sims)
        thr = mean - 0.5 * math.sqrt(var)
        groups = [[sents[0]]]
        for s, sim in zip(sents[1:], sims):
            cur_len = sum(len(x) for x in groups[-1])
            if sim < thr and cur_len >= size * 0.5:
                groups.append([s])
            else:
                groups[-1].append(s)
        for g in groups:
            txt = "".join(g).strip()
            if len(txt) > size * 1.5:
                for piece in _recursive_split(txt, size, overlap):
                    chunks.append(_mk_chunk(doc_id, title, piece.strip(), b.get("heading_path", "") or "", b.get("page", 1), b.get("page", 1), "text", src, strategy_label, idx))
                    idx += 1
            else:
                chunks.append(_mk_chunk(doc_id, title, txt, b.get("heading_path", "") or "", b.get("page", 1), b.get("page", 1), "text", src, strategy_label, idx))
                idx += 1
    return chunks


def _mk_chunk(doc_id, title, text, section_path, page_start, page_end, chunk_type, src, strategy, idx, meta=None) -> Chunk:
    cid = f"{doc_id}_{idx:04d}"
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=title,
        text=text.strip(),
        section_path=section_path,
        page_start=page_start,
        page_end=page_end,
        chunk_type=chunk_type,
        source_url=src,
        strategy=strategy,
        meta=meta or {},
    )


# --------------------------------------------------------------- public API
def load_parsed(parsed_dir: Path | None = None) -> list[dict]:
    parsed_dir = Path(parsed_dir or PARSED_DIR)
    docs = []
    if parsed_dir.exists():
        for f in sorted(parsed_dir.glob("*.json")):
            try:
                docs.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                continue
    return docs


def chunk_docs(docs: list[dict], strategy: str = "structure", size: int = 512, overlap: int = 64, embed_fn=None) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        if strategy == "fixed":
            out.extend(chunk_fixed(d, size, overlap))
        elif strategy == "recursive":
            out.extend(chunk_recursive(d, size, overlap))
        elif strategy == "semantic":
            out.extend(chunk_semantic(d, size, overlap, embed_fn=embed_fn))
        else:
            out.extend(chunk_structure(d, size, overlap))
    return out


def save_chunks(chunks: Iterable[Chunk], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return path


def load_chunks(path: Path) -> list[Chunk]:
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            chunks.append(Chunk(**{k: d.get(k) for k in Chunk.__dataclass_fields__}))
    return chunks


__all__ = ["Chunk", "chunk_docs", "save_chunks", "load_chunks", "load_parsed", "split_sentences"]
