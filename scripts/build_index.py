"""Build FAISS + BM25 index from chunks and save to an output directory.

Usage: python scripts/build_index.py [chunks_file] [embed_model_name_or_path] [out_dir]
Defaults: chunks_file=data/processed/chunks_index.jsonl, embed_model=src.config.EMBED_MODEL,
          out_dir=data/processed/index
Final config: python scripts/build_index.py data/processed/chunks_index.jsonl models/gte-base-zh data/processed/index_gte
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index import Embedder, VectorStore  # noqa: E402
from src.config import EMBED_MODEL  # noqa: E402


def main() -> None:
    chunks_file = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "processed" / "chunks_index.jsonl"
    embed_name = sys.argv[2] if len(sys.argv) > 2 else EMBED_MODEL
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "data" / "processed" / "index"
    chunks = [json.loads(l) for l in chunks_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"chunks: {len(chunks)} from {chunks_file.name}")
    print(f"embed: {embed_name}")
    emb = Embedder(embed_name, batch_size=64)
    store = VectorStore(out_dir)
    t0 = time.time()
    store.build(chunks, emb)
    store.save()
    print("built in", round(time.time() - t0, 1), "s")
    print(json.dumps(store.meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
