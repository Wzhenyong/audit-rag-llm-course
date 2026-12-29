"""Select the indexing corpus from parsed docs and produce chunks + stats.

Index corpus = all official PDF standards/guides (unique by title+text hash),
plus the deliberately-built samples (docx / markdown example / csv table / markdown table).
Excluded: markdown conversions of PDFs (duplicates), and the scanned OCR sample
(duplicate of standard 1211; kept only for parse-quality demonstration).

Run: python scripts/build_index_corpus.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunk import chunk_docs, load_parsed, save_chunks, Chunk  # noqa: E402

PROCESSED = ROOT / "data" / "processed"


def norm_title(t: str) -> str:
    t = re.sub(r"^3\.\d+\.", "", t)
    t = re.sub(r"^[12]\.", "", t)
    t = re.sub(r"（[^）]*修订）", "", t)
    t = re.sub(r"\s+", "", t)
    return t


def norm_text(t: str) -> str:
    return re.sub(r"\s+", "", t)


def main():
    dicts = load_parsed()
    # identify official PDFs (not scanned sample) vs samples
    official = []
    samples = []
    for d in dicts:
        title = d.get("title", "")
        fmt = d.get("fmt", "")
        src = d.get("source_file", "")
        if fmt == "pdf" and "扫描件" not in title:
            official.append(d)
        elif fmt in ("docx", "table"):
            samples.append(d)
        elif fmt == "md" and (title in ("审计报告要素示例", "审计准则条款对照表") or title.startswith("审计")):
            samples.append(d)
        # other md conversions of PDFs are duplicates -> skip

    # dedupe official docs by (normalized title, normalized text prefix)
    seen = {}
    kept = []
    for d in official:
        key = (norm_title(d.get("title", "")), norm_text("".join(b.get("text", "") for b in d.get("blocks", []))[:300]))
        if key in seen:
            continue
        seen[key] = d
        kept.append(d)
    print("official pdfs kept:", len(kept), "duplicates dropped:", len(official) - len(kept))
    all_docs = kept + samples
    print("samples:", [(d.get("fmt"), d.get("title")[:40]) for d in samples])

    chunks = chunk_docs(all_docs, strategy="structure", size=512, overlap=64)
    out = PROCESSED / "chunks_index.jsonl"
    save_chunks(chunks, out)

    stats = {
        "strategy": "structure", "size": 512, "overlap": 64,
        "n_docs": len(all_docs),
        "n_official_pdfs": len(kept),
        "n_samples": len(samples),
        "n_chunks": len(chunks),
        "n_table_chunks": sum(1 for c in chunks if c.chunk_type == "table"),
        "n_doc_ids": len({c.doc_id for c in chunks}),
        "avg_chars": round(sum(len(c.text) for c in chunks) / max(1, len(chunks)), 1),
    }
    (PROCESSED / "chunk_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
