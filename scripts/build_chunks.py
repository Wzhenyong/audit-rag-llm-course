"""Build chunks (default strategy/params) and write chunks.jsonl + stats."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunk import chunk_docs, load_parsed, save_chunks  # noqa: E402
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, PROCESSED_DIR  # noqa: E402


def main() -> None:
    strategy = sys.argv[1] if len(sys.argv) > 1 else "structure"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else CHUNK_SIZE
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else CHUNK_OVERLAP
    docs = load_parsed()
    chunks = chunk_docs(docs, strategy=strategy, size=size, overlap=overlap)
    out = PROCESSED_DIR / f"chunks_{strategy}_{size}_{overlap}.jsonl"
    save_chunks(chunks, out)
    stats = {
        "strategy": strategy, "size": size, "overlap": overlap,
        "n_docs": len(docs), "n_chunks": len(chunks),
        "n_table_chunks": sum(1 for c in chunks if c.chunk_type == "table"),
        "avg_chars": round(sum(len(c.text) for c in chunks) / max(1, len(chunks)), 1),
        "min_chars": min((len(c.text) for c in chunks), default=0),
        "max_chars": max((len(c.text) for c in chunks), default=0),
    }
    (PROCESSED_DIR / "chunk_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
