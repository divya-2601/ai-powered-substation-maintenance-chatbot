"""
Application configuration for Substation Maintenance Chatbot.
Supports environment variables (.env) and Streamlit secrets (st.secrets).
"""
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv, find_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load .env from project root if present, then search parent dirs
root_env = PROJECT_ROOT / ".env"
if root_env.exists():
    load_dotenv(root_env)
else:
    load_dotenv(find_dotenv())


def get_setting(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read a configuration value from env vars first, then Streamlit secrets."""
    val = os.getenv(key)
    if val is not None and str(val).strip() != "":
        return str(val).strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets[key]
            if secret_val is not None and str(secret_val).strip() != "":
                return str(secret_val).strip()
    except Exception:
        pass

    return default


def get_google_api_key() -> Optional[str]:
    """Return Google/Gemini API key supporting both GOOGLE_API_KEY and GEMINI_API_KEY."""
    return get_setting("GOOGLE_API_KEY") or get_setting("GEMINI_API_KEY")


def is_qdrant_cloud() -> bool:
    """Return True when QDRANT_URL is configured for remote/cloud Qdrant."""
    return bool(get_setting("QDRANT_URL"))


GEMINI_API_KEY = get_google_api_key()
GOOGLE_API_KEY = GEMINI_API_KEY
GEMINI_MODEL = get_setting("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACK_MODEL = get_setting("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

JWT_SECRET = get_setting("JWT_SECRET", "subbot-dev-secret-change-in-production")
JWT_EXPIRE_MINUTES = int(get_setting("JWT_EXPIRE_MINUTES", "1440"))

QDRANT_URL = get_setting("QDRANT_URL")
QDRANT_API_KEY = get_setting("QDRANT_API_KEY")
QDRANT_PATH = get_setting("QDRANT_PATH", str(PROJECT_ROOT / "data" / "qdrant_local"))
COLLECTION_NAME = get_setting("COLLECTION_NAME", "substation_docs")
EMBEDDING_MODEL = get_setting("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

BM25_INDEX_PATH = get_setting("BM25_INDEX_PATH", str(PROJECT_ROOT / "data" / "bm25_index.pkl"))
UPLOAD_DIR = get_setting("UPLOAD_DIR", str(PROJECT_ROOT / "data" / "uploads"))
SAMPLE_DOCS_DIR = str(PROJECT_ROOT / "data" / "sample_docs")

_default_db = f"sqlite:///{(PROJECT_ROOT / 'data' / 'chatbot.db').as_posix()}"
DATABASE_URL = get_setting("DATABASE_URL", _default_db)

# Paths for ML & fine-tuned models
FAULT_DETECT_MODEL = get_setting(
    "FAULT_DETECT_MODEL", str(PROJECT_ROOT / "models" / "fault_detect_clf.joblib")
)
FAULT_CLASS_MODEL = get_setting(
    "FAULT_CLASS_MODEL", str(PROJECT_ROOT / "models" / "fault_class_clf.joblib")
)
FAULT_CLASS_LE = get_setting(
    "FAULT_CLASS_LE", str(PROJECT_ROOT / "models" / "fault_class_clf_le.joblib")
)
FINETUNED_EMBEDDER = get_setting(
    "FINETUNED_EMBEDDER", str(PROJECT_ROOT / "models" / "embedder_finetuned")
)

# Optional external FastAPI backend URL (leave unset to run backend modules directly in Streamlit)
BACKEND_API_URL = get_setting("BACKEND_API_URL")
