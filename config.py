"""
config.py — central project configuration.

Secrets and machine-specific paths are NOT stored here. They are read from
environment variables, optionally loaded from a local `.env` file (git-ignored).
See `.env.example` for the full list. Edit settings here, not in individual scripts.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent

# Loads PROJECT_DIR/.env if present. Variables already set in the shell win.
load_dotenv(PROJECT_DIR / ".env")


def _path(name: str, default: Path) -> Path:
    """Path from an environment variable, with ~ expanded, or the default."""
    return Path(os.environ.get(name) or default).expanduser()


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing environment variable {name}. "
            "Copy .env.example to .env and set it."
        )
    return value


# ── Paths ─────────────────────────────────────────────────────────────────────
# The corpus (PDFs), derived data, logs and model weights are not part of the
# repository. Point these variables to wherever they live on your machine.
BASE_DIR = _path("SCIAM_BASE_DIR", PROJECT_DIR)  # kept for compatibility
DATA_DIR = _path("SCIAM_DATA_DIR", PROJECT_DIR / "data")
PDF_DIR_EN = _path("SCIAM_PDF_DIR_EN", DATA_DIR / "pdf" / "en")
PDF_DIR_ES = _path("SCIAM_PDF_DIR_ES", DATA_DIR / "pdf" / "es")
MODELS_DIR = _path("SCIAM_MODELS_DIR", PROJECT_DIR / "models")
LOGS_DIR = _path("SCIAM_LOGS_DIR", PROJECT_DIR / "logs")
ONTOLOGY_PATH = PROJECT_DIR / "ontology" / "sciam.rdf"
OUTPUT_DIR = DATA_DIR / "processed"
MARKER_OUTPUT_BASE = DATA_DIR / "temp"

# ── Models ────────────────────────────────────────────────────────────────────
# Name kept for compatibility: it holds the embedding model (mE5-base), not LaBSE.
LABSE_MODEL_PATH = str(MODELS_DIR / "mE5-base")
LABSE_LOCAL_ONLY = True

# ── PostgreSQL ────────────────────────────────────────────────────────────────
POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.environ.get("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.environ.get("POSTGRES_DB", "sciam_db")
POSTGRES_USER = os.environ.get("POSTGRES_USER", "postgres")
# POSTGRES_PASSWORD is resolved lazily, see __getattr__ at the end of this file.

# ── FalkorDB ──────────────────────────────────────────────────────────────────
FALKOR_HOST = "localhost"
FALKOR_PORT = 6379
FALKOR_GRAPH = "sciam_graph"

# ── Qdrant ────────────────────────────────────────────────────────────────────
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION = "sciam_chunks"
QDRANT_DIMS = 768

# ── Ollama ────────────────────────────────────────────────────────────────────
# Deliberately NOT the OLLAMA_HOST variable: the ollama CLI reads that one too
# and usually without the protocol, which this client needs.
OLLAMA_HOST = os.environ.get("SCIAM_OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL_MAIN = "qwen3_30b_q4_k_m"
OLLAMA_MODEL_BACK = "gemma3:27b"
OLLAMA_MODEL_CLEAN = "qwen3_30b_q4_k_m"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE = 300  # tokens
CHUNK_OVERLAP = 100  # tokens
CHUNK_MIN_TOKENS = 60  # merge shorter paragraphs with the next one

# ── Pipeline ──────────────────────────────────────────────────────────────────
PIPELINE_TIMEOUT_SEC = 60  # max per article

# ── Years ─────────────────────────────────────────────────────────────────────
YEARS = [2010, 2011, 2012, 2013]


def __getattr__(name: str):
    # Lazy on purpose: modules that only need paths (parsers, chunker) can import
    # config without a database password. `config.POSTGRES_PASSWORD` and
    # `from config import POSTGRES_PASSWORD` both end up here and fail with a
    # clear message if the variable is missing.
    if name == "POSTGRES_PASSWORD":
        return _required("POSTGRES_PASSWORD")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
