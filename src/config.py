"""Central configuration for the audit-domain RAG system.

All paths resolve relative to the project root so the project is relocatable.
Environment variables may override model / LLM settings without editing code.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- directories
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdf"
DOCX_DIR = RAW_DIR / "docx"
MD_DIR = RAW_DIR / "md"
SCAN_DIR = RAW_DIR / "scan"
TABLE_DIR = RAW_DIR / "table"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
MODELS_DIR = ROOT / "models"
EVAL_DIR = ROOT / "eval"
LOG_DIR = ROOT / "logs"
CONFIG_DIR = ROOT / "config"
FIGS_DIR = REPORT_DIR / "figures"

# ------------------------------------------------------------------ retrieval
# Primary defaults (selected after ablation experiments, see results/)
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "models/gte-base-zh")
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "models/bge-reranker-base")
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "64"))
TOP_K = int(os.environ.get("RAG_TOP_K", "5"))
RECALL_K = int(os.environ.get("RAG_RECALL_K", "20"))  # candidate set before rerank
RRF_K = int(os.environ.get("RAG_RRF_K", "60"))

# ------------------------------------------------------------------------ LLM
# Backends: "ollama" (local HTTP), "openai_compatible" (API), "none" (retrieval only)
LLM_BACKEND = os.environ.get("RAG_LLM_BACKEND", "ollama")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "qwen2.5:7b-instruct-q4_k_m")
LLM_JUDGE_MODEL = os.environ.get("RAG_LLM_JUDGE_MODEL", "qwen2.5:3b-instruct")
LLM_TEMPERATURE = float(os.environ.get("RAG_LLM_TEMPERATURE", "0"))
LLM_MAX_TOKENS = int(os.environ.get("RAG_LLM_MAX_TOKENS", "512"))
# OpenAI-compatible API (optional; only used when LLM_BACKEND=openai_compatible)
API_BASE_URL = os.environ.get("RAG_API_BASE_URL", "")
API_KEY = os.environ.get("RAG_API_KEY", "")
API_MODEL = os.environ.get("RAG_API_MODEL", "")

# --------------------------------------------------------------------- refusal
# If the top rerank score is below this threshold the system refuses to answer.
REFUSAL_SCORE_THRESHOLD = float(os.environ.get("RAG_REFUSAL_THRESHOLD", "0.0"))
NO_CONTEXT_REFUSAL = True

# ----------------------------------------------------------------------- misc
SEED = int(os.environ.get("RAG_SEED", "42"))
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
