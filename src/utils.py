"""Shared utilities: logging, formatting, hashing, and input safety."""

from __future__ import annotations

import hashlib
import html
import logging
import math
import re
from pathlib import Path
from typing import Any


def get_logger(name: str) -> logging.Logger:
    """Configure and return a module logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def is_missing(value: Any) -> bool:
    """Return True if value represents a missing/NaN value."""
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    if isinstance(value, str) and value.strip().lower() in {
        "",
        "nan",
        "none",
        "null",
        "n/a",
        "na",
    }:
        return True
    return False


def sanitize_user_input(text: str, max_length: int = 1000) -> str:
    """Normalize and bound untrusted user query input."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\x00", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
    return cleaned


def sanitize_untrusted_text(text: Any, max_length: int = 400) -> str:
    """Strip control characters and tag delimiters from dataset text."""
    if is_missing(text):
        return ""
    s = str(text).replace("\x00", " ")
    # Neutralize XML-like delimiters so dataset text cannot break prompt framing
    s = s.replace("<retrieved_records>", "[retrieved_records]")
    s = s.replace("</retrieved_records>", "[/retrieved_records]")
    s = s.replace("<system>", "[system]").replace("</system>", "[/system]")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_length:
        s = s[:max_length].rstrip() + "..."
    return s


def escape_html(value: Any) -> str:
    """Safely escape values before rendering inside HTML templates."""
    if is_missing(value):
        return "Not available"
    return html.escape(str(value))


def compute_sha256(text: str) -> str:
    """Compute SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def format_installs(value: Any) -> str:
    """Format numeric install count into a readable string (e.g., 10M+)."""
    if is_missing(value):
        return "Not available"
    try:
        num = int(float(value))
    except (TypeError, ValueError):
        return "Not available"
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.1f}B+".replace(".0B+", "B+")
    if num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M+".replace(".0M+", "M+")
    if num >= 1_000:
        return f"{num / 1_000:.1f}K+".replace(".0K+", "K+")
    return f"{num:,}+" if num > 0 else "0"


def format_number(value: Any) -> str:
    """Format integer count with commas."""
    if is_missing(value):
        return "Not available"
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return "Not available"


def format_price(value: Any, app_type: str | None = None) -> str:
    """Format numeric price cleanly."""
    if app_type and str(app_type).strip().lower() == "free":
        return "Free ($0.00)"
    if is_missing(value):
        return "Not available"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "Not available"
    if num <= 0:
        return "Free ($0.00)"
    return f"${num:,.2f}"


def format_rating(value: Any) -> str:
    """Format app rating to one decimal place."""
    if is_missing(value):
        return "Not rated"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "Not rated"
    if not (1.0 <= num <= 5.0):
        return "Not available"
    return f"{num:.1f}"


def format_size_mb(value: Any) -> str:
    """Format app size in MB."""
    if is_missing(value):
        return "Varies / N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "Varies / N/A"
    if num < 1.0:
        return f"{num * 1024:.0f} KB"
    return f"{num:.1f} MB"


def safe_slug(value: str, max_len: int = 60) -> str:
    """Create a deterministic filesystem/ID-safe slug from text."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return (slug[:max_len] or "item").strip("_")


def mask_secret(secret: str | None) -> str:
    """Return a masked placeholder for display without leaking credentials."""
    if not secret or len(secret) < 8 or secret.startswith("your_"):
        return "Not configured"
    return f"{secret[:4]}...{secret[-4:]}"


def validate_csv_upload_bytes(
    raw_bytes: bytes,
    filename: str,
    max_mb: int = 150,
    required_columns: set[str] | None = None,
) -> tuple[bool, str]:
    """Validate uploaded CSV bytes for safety, size, and schema."""
    import io
    import pandas as pd

    if not filename or not filename.lower().endswith(".csv"):
        return False, "Only .csv files are accepted."
    if not raw_bytes:
        return False, "Uploaded file is empty."
    if len(raw_bytes) > max_mb * 1024 * 1024:
        return False, f"File exceeds maximum allowed size of {max_mb} MB."
    if b"\x00" in raw_bytes[:4096]:
        return False, "File appears to be binary rather than a valid UTF-8 CSV."

    try:
        preview = pd.read_csv(io.BytesIO(raw_bytes), nrows=5, encoding_errors="replace")
    except Exception as exc:
        return False, f"Could not parse CSV file: {exc}"

    if preview.empty or len(preview.columns) < 2:
        return False, "CSV file does not contain tabular data with expected columns."

    if required_columns:
        normalized = {str(col).strip().lower() for col in preview.columns}
        missing = {c for c in required_columns if c.lower() not in normalized}
        if missing:
            return (
                False,
                f"CSV is missing required column(s): {', '.join(sorted(missing))}.",
            )
    return True, "Valid CSV file."
