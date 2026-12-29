"""Download local models used by the audit-domain RAG system (from ModelScope).

The delivery package already bundles:
    models/gte-base-zh        (embedding, 768-d)
    models/bge-reranker-base  (cross-encoder reranker)
These cover the knowledge index and the demo retrieval/debug pages.

The generation models are not bundled (Qwen2.5-7B is about 14 GB):
    models/Qwen2.5-7B-Instruct   -> 生成模型（4-bit 量化加载，需要约 8 GB 显存）
    models/Qwen2.5-3B-Instruct   -> LLM-as-judge（仅有 8 GB 显存时按需下载）

Ablation-only embeddings (only needed to reproduce E1/E2 from scratch):
    models/bge-small-zh-v1.5, models/bge-base-zh-v1.5, models/m3e-base

Usage:
    python scripts/download_models.py                # Qwen2.5-7B (demo generation)
    python scripts/download_models.py --all          # all models used in the report
    python scripts/download_models.py --judge        # also Qwen2.5-3B
    python scripts/download_models.py --ablations    # the three ablation embeddings

Checks whether each target directory already has a config.json and skips it.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ModelScope repo id -> local target under models/
REPOS = {
    "llm": [("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct")],
    "judge": [("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct")],
    "embed": [("AI-ModelScope/gte-base-zh", "gte-base-zh")],
    "rerank": [("Xorbits/bge-reranker-base", "bge-reranker-base")],
    "ablations": [
        ("AI-ModelScope/bge-small-zh-v1.5", "bge-small-zh-v1.5"),
        ("AI-ModelScope/bge-base-zh-v1.5", "bge-base-zh-v1.5"),
        ("AI-ModelScope/m3e-base", "m3e-base"),
    ],
}


def ensure(repo: str, target: str) -> None:
    dst = ROOT / "models" / target
    if (dst / "config.json").exists():
        print(f"[skip] {target} already exists")
        return
    dst.mkdir(parents=True, exist_ok=True)
    # keep cache inside the project so the download is self-contained
    os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / ".cache" / "modelscope"))
    from modelscope import snapshot_download

    print(f"[get ] {repo} -> {dst}")
    snapshot_download(repo, local_dir=str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="download Qwen2.5-7B-Instruct (default)")
    ap.add_argument("--judge", action="store_true", help="download Qwen2.5-3B-Instruct")
    ap.add_argument("--ablations", action="store_true", help="download the three ablation embeddings")
    ap.add_argument("--all", action="store_true", help="download everything")
    args = ap.parse_args()

    groups = []
    if args.all:
        groups = ["llm", "judge", "embed", "rerank", "ablations"]
    else:
        if not (args.llm or args.judge or args.ablations):
            args.llm = True
        if args.llm:
            groups.append("llm")
        if args.judge:
            groups.append("judge")
        if args.ablations:
            groups.append("ablations")

    for g in groups:
        for repo, target in REPOS[g]:
            ensure(repo, target)


if __name__ == "__main__":
    main()
