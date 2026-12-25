"""Central configuration for PlayStore AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Load .env once without overriding explicit process environment variables
load_dotenv(dotenv_path=ENV_PATH, override=False)

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

RAW_APPS_FILENAME = "Google-Playstore.csv"
RAW_APPS_FALLBACK_FILENAMES = ("Google-Playstore.csv", "googleplaystore.csv")
RAW_REVIEWS_FILENAME = "googleplaystore_user_reviews.csv"
PROCESSED_APPS_FILENAME = "apps_cleaned.parquet"
PROCESSED_APPS_CSV_FALLBACK = "apps_cleaned.csv"
PREPROCESSING_REPORT_FILENAME = "preprocessing_report.json"
EMBEDDINGS_CACHE_FILENAME = "embeddings_cache.npz"
EMBEDDINGS_META_FILENAME = "embeddings_meta.json"

SUPPORTED_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-4-neon",
]

SUPPORTED_OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
]

KAGGLE_DATASET_SLUG = "gauthamp10/google-playstore-apps"
DEFAULT_MAX_INDEX_ROWS = 15000


def ensure_directories() -> None:
    """Create required project directories if missing."""
    for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, VECTORSTORE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def reload_env() -> None:
    """Reload .env file (useful after user updates API keys in Dataset Management)."""
    load_dotenv(dotenv_path=ENV_PATH, override=True)


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings read from environment variables."""

    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    )
    kaggle_username: str = field(
        default_factory=lambda: os.getenv("KAGGLE_USERNAME", "").strip()
    )
    kaggle_key: str = field(
        default_factory=lambda: os.getenv("KAGGLE_KEY", "").strip()
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
    )
    chroma_collection: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION", "playstore_apps").strip()
    )
    default_top_k: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "5"))
    )
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.20"))
    )
    llm_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
    )


def get_settings() -> AppSettings:
    """Return a fresh AppSettings instance from the current environment."""
    return AppSettings()
