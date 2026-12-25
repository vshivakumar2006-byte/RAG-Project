"""Data preprocessing and document construction for PlayStore AI."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    PREPROCESSING_REPORT_FILENAME,
    PROCESSED_APPS_CSV_FALLBACK,
    PROCESSED_APPS_FILENAME,
    PROCESSED_DATA_DIR,
    ensure_directories,
)
from src.utils import (
    compute_sha256,
    format_installs,
    format_number,
    format_price,
    format_rating,
    format_size_mb,
    get_logger,
    is_missing,
    safe_slug,
    sanitize_untrusted_text,
)

logger = get_logger(__name__)

# Canonical column aliases for automatic detection across slight CSV variations
COLUMN_ALIASES: dict[str, list[str]] = {
    "app": ["App Name", "App", "app", "name"],
    "app_id": ["App Id", "app_id", "package_name"],
    "category": ["Category", "category"],
    "rating": ["Rating", "rating"],
    "reviews": ["Rating Count", "Reviews", "reviews", "review_count"],
    "size": ["Size", "size"],
    "installs": ["Maximum Installs", "Installs", "installs", "downloads"],
    "installs_label": ["Installs", "installs"],
    "type": ["Type", "type", "pricing_type"],
    "free_bool": ["Free", "free"],
    "price": ["Price", "price"],
    "currency": ["Currency", "currency"],
    "content_rating": ["Content Rating", "content_rating", "Content_Rating"],
    "genres": ["Genres", "genres", "Genre"],
    "released": ["Released", "released"],
    "last_updated": ["Last Updated", "last_updated", "Last_Updated"],
    "current_ver": ["Current Ver", "current_ver", "Current_Ver"],
    "android_ver": ["Minimum Android", "Android Ver", "android_ver", "Android_Ver"],
    "developer": ["Developer Id", "Developer", "developer"],
    "ad_supported": ["Ad Supported", "ad_supported"],
    "in_app_purchases": ["In App Purchases", "in_app_purchases"],
    "editors_choice": ["Editors Choice", "editors_choice"],
}


@dataclass
class PreprocessingReport:
    """Summary metrics recorded during dataset cleaning."""

    raw_rows: int
    invalid_rows_removed: int
    duplicate_rows_removed: int
    clean_rows: int
    missing_ratings: int
    missing_sizes: int
    invalid_ratings_fixed_to_nan: int
    free_apps: int
    paid_apps: int
    categories_count: int
    reviews_file_merged: bool
    apps_with_review_summaries: int
    columns_detected: dict[str, str]


def detect_columns(df: pd.DataFrame) -> dict[str, str]:
    """Automatically map canonical field names to actual DataFrame columns."""
    lower_map = {col.strip().lower(): col for col in df.columns}
    detected: dict[str, str] = {}
    for canonical, candidates in COLUMN_ALIASES.items():
        for candidate in candidates:
            actual = lower_map.get(candidate.lower())
            if actual is not None:
                detected[canonical] = actual
                break
    return detected


def parse_rating(value: Any) -> float:
    """Parse app rating into [1.0, 5.0] or return NaN if invalid/missing."""
    if is_missing(value):
        return np.nan
    try:
        num = float(str(value).strip())
    except ValueError:
        return np.nan
    if 1.0 <= num <= 5.0:
        return round(num, 2)
    return np.nan


def parse_reviews(value: Any) -> float:
    """Parse review count into non-negative float (nullable int semantics) or NaN."""
    if is_missing(value):
        return np.nan
    s = str(value).strip().replace(",", "").replace("+", "")
    # Handle shorthand like 3.0M appearing in shifted/malformed Kaggle rows
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kKmMbB]?)", s)
    if not match:
        return np.nan
    num = float(match.group(1))
    suffix = match.group(2).lower()
    if suffix == "k":
        num *= 1_000
    elif suffix == "m":
        num *= 1_000_000
    elif suffix == "b":
        num *= 1_000_000_000
    return float(int(round(num))) if num >= 0 else np.nan


def parse_installs(value: Any) -> float:
    """Parse installation strings such as '1,000,000+' into numeric count or NaN."""
    if is_missing(value):
        return np.nan
    s = str(value).strip()
    if s.lower() in {"free", "paid", "varies with device"}:
        return np.nan
    cleaned = re.sub(r"[,+\s]", "", s)
    if not re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return np.nan
    return float(int(float(cleaned)))


def parse_size_mb(value: Any) -> float:
    """Parse app size strings like '19M', '540k', '1.2G' into megabytes (MB) or NaN."""
    if is_missing(value):
        return np.nan
    s = str(value).strip().lower().replace(",", "")
    if "varies" in s:
        return np.nan
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmg]?b?)", s)
    if not match:
        return np.nan
    num = float(match.group(1))
    unit = match.group(2)
    if unit.startswith("k"):
        return round(num / 1024.0, 4)
    if unit.startswith("g"):
        return round(num * 1024.0, 4)
    # Default unit in Kaggle dataset is MB
    return round(num, 4)


def parse_price(value: Any) -> float:
    """Parse price strings such as '$4.99' or '0' into float USD or NaN."""
    if is_missing(value):
        return np.nan
    s = str(value).strip()
    if s.lower() == "free":
        return 0.0
    # Strip currency symbols and commas
    cleaned = re.sub(r"[^0-9.\-]", "", s)
    if not cleaned:
        return np.nan
    try:
        num = float(cleaned)
    except ValueError:
        return np.nan
    return round(num, 2) if num >= 0 else np.nan


def parse_last_updated(value: Any) -> str | None:
    """Parse 'Last Updated' string into ISO date 'YYYY-MM-DD' or None."""
    if is_missing(value):
        return None
    dt = pd.to_datetime(str(value).strip(), errors="coerce")
    if pd.isna(dt):
        return None
    return dt.strftime("%Y-%m-%d")


def _clean_text_field(value: Any) -> str | None:
    if is_missing(value):
        return None
    s = str(value).strip()
    return s if s else None


def _normalize_category_code(value: Any) -> str | None:
    """Normalize category names like 'Health & Fitness' to 'HEALTH_AND_FITNESS'."""
    cleaned = _clean_text_field(value)
    if not cleaned:
        return None
    # Reject purely numeric malformed categories (e.g., shifted CSV row '1.9')
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return None
    norm = cleaned.upper().replace("&", "AND")
    norm = re.sub(r"[^A-Z0-9]+", "_", norm).strip("_")
    return norm or None


def _parse_bool_flag(value: Any) -> str | None:
    """Parse boolean CSV fields cleanly into 'Yes', 'No', or None."""
    if is_missing(value):
        return None
    s = str(value).strip().lower()
    if s in {"true", "1", "yes"}:
        return "Yes"
    if s in {"false", "0", "no"}:
        return "No"
    return None


def aggregate_user_reviews(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate googleplaystore_user_reviews.csv per app without fabricating data."""
    if reviews_df is None or reviews_df.empty:
        return pd.DataFrame()

    cols = {c.strip().lower(): c for c in reviews_df.columns}
    app_col = cols.get("app")
    review_col = cols.get("translated_review")
    sentiment_col = cols.get("sentiment")
    polarity_col = cols.get("sentiment_polarity")
    subjectivity_col = cols.get("sentiment_subjectivity")

    if not app_col:
        return pd.DataFrame()

    work = reviews_df.copy()
    work["_app_key"] = work[app_col].astype(str).str.strip().str.lower()
    if review_col:
        work["_review_clean"] = work[review_col].apply(
            lambda x: sanitize_untrusted_text(x, max_length=160) if not is_missing(x) else ""
        )
    else:
        work["_review_clean"] = ""

    if polarity_col:
        work["_polarity"] = pd.to_numeric(work[polarity_col], errors="coerce")
    else:
        work["_polarity"] = np.nan

    if subjectivity_col:
        work["_subjectivity"] = pd.to_numeric(work[subjectivity_col], errors="coerce")
    else:
        work["_subjectivity"] = np.nan

    if sentiment_col:
        work["_sentiment"] = work[sentiment_col].astype(str).str.strip().str.title()
    else:
        work["_sentiment"] = ""

    records: list[dict[str, Any]] = []
    for app_key, grp in work.groupby("_app_key", sort=False):
        non_empty_reviews = [r for r in grp["_review_clean"].tolist() if r]
        if not non_empty_reviews and grp["_polarity"].isna().all():
            continue

        valid_sentiments = grp["_sentiment"].isin({"Positive", "Negative", "Neutral"})
        sent_counts = grp.loc[valid_sentiments, "_sentiment"].value_counts()
        total_sent = int(sent_counts.sum())

        pos_pct = round(sent_counts.get("Positive", 0) / total_sent * 100, 1) if total_sent else np.nan
        neu_pct = round(sent_counts.get("Neutral", 0) / total_sent * 100, 1) if total_sent else np.nan
        neg_pct = round(sent_counts.get("Negative", 0) / total_sent * 100, 1) if total_sent else np.nan

        avg_pol = float(grp["_polarity"].mean()) if grp["_polarity"].notna().any() else np.nan
        avg_subj = float(grp["_subjectivity"].mean()) if grp["_subjectivity"].notna().any() else np.nan

        # Deduplicate short sample quotes (max 2 concise excerpts)
        unique_snippets: list[str] = []
        seen: set[str] = set()
        for text in non_empty_reviews:
            norm = text.lower()
            if norm not in seen and len(text) >= 15:
                seen.add(norm)
                unique_snippets.append(text)
            if len(unique_snippets) >= 2:
                break

        records.append(
            {
                "_app_key": app_key,
                "review_sample_count": int(len(non_empty_reviews)),
                "sentiment_polarity": round(avg_pol, 3) if not np.isnan(avg_pol) else np.nan,
                "sentiment_subjectivity": round(avg_subj, 3) if not np.isnan(avg_subj) else np.nan,
                "positive_review_pct": pos_pct,
                "neutral_review_pct": neu_pct,
                "negative_review_pct": neg_pct,
                "review_snippets": " | ".join(unique_snippets) if unique_snippets else "",
            }
        )

    return pd.DataFrame(records)


def _pretty_category(cat: str | None) -> str:
    if not cat:
        return "Unknown"
    return cat.replace("_", " ").strip().title()


def build_app_document(row: dict[str, Any]) -> str:
    """Convert a cleaned application row into a descriptive text document for RAG."""
    app_name = sanitize_untrusted_text(row.get("app_clean"), max_length=150) or "Unknown App"
    cat_clean = row.get("category_clean")
    raw_cat = str(cat_clean) if not is_missing(cat_clean) else "Unknown"
    category = _pretty_category(None if is_missing(cat_clean) else str(cat_clean))
    genres_raw = row.get("genres_clean")
    genres = str(genres_raw).replace(";", ", ") if not is_missing(genres_raw) else category

    rating_str = format_rating(row.get("rating_clean"))
    reviews_str = format_number(row.get("reviews_clean"))
    installs_str = format_installs(row.get("installs_clean"))
    type_raw = row.get("type_clean")
    app_type = str(type_raw) if not is_missing(type_raw) else "Not available"
    price_val = row.get("price_clean")
    currency = str(row.get("currency_clean")) if not is_missing(row.get("currency_clean")) else "USD"
    price_str = (
        f"{float(price_val):.2f} {currency}" if (not is_missing(price_val) and currency != "USD")
        else (f"${float(price_val):.2f}" if not is_missing(price_val) else "Not available")
    )
    size_str = format_size_mb(row.get("size_mb"))
    cr_raw = row.get("content_rating_clean")
    content_rating = str(cr_raw) if not is_missing(cr_raw) else "Not available"
    lu_raw = row.get("last_updated_clean")
    last_updated = str(lu_raw) if not is_missing(lu_raw) else "Not available"
    cv_raw = row.get("current_ver_clean")
    current_ver = str(cv_raw) if not is_missing(cv_raw) else "Not available"
    av_raw = row.get("android_ver_clean")
    android_ver = str(av_raw) if not is_missing(av_raw) else "Not available"
    dev_raw = row.get("developer_clean")
    developer = sanitize_untrusted_text(dev_raw, max_length=100) if not is_missing(dev_raw) else None
    app_id_raw = row.get("app_id_clean")
    app_id = str(app_id_raw) if not is_missing(app_id_raw) else None
    released_raw = row.get("released_clean")
    released = str(released_raw) if not is_missing(released_raw) else None
    ads = row.get("ad_supported_clean")
    iap = row.get("in_app_purchases_clean")
    ec = row.get("editors_choice_clean")

    lines = [
        f"Application Name: {app_name}",
    ]
    if app_id:
        lines.append(f"Package ID: {app_id}")
    if developer:
        lines.append(f"Developer: {developer}")
    lines.extend([
        f"Category: {raw_cat} ({category})",
        f"Genres: {genres}",
        f"Rating: {rating_str} out of 5",
        f"Reviews: {reviews_str}",
        f"Installs: {installs_str}",
        f"Type: {app_type}",
        f"Price: {price_str}",
        f"Size: {size_str}",
        f"Content Rating: {content_rating}",
    ])
    if released:
        lines.append(f"Released: {released}")
    lines.append(f"Last Updated: {last_updated}")
    if current_ver != "Not available":
        lines.append(f"Current Version: {current_ver}")
    lines.append(f"Android Version: {android_ver}")
    if not is_missing(ads):
        lines.append(f"Ad Supported: {ads}")
    if not is_missing(iap):
        lines.append(f"In-App Purchases: {iap}")
    if not is_missing(ec):
        lines.append(f"Editors Choice: {ec}")

    # Add concise natural-language summary sentence grounded strictly in present fields
    summary_parts = [f"{app_name} is a {app_type.lower() if app_type != 'Not available' else ''} {category} application".replace("  ", " ")]
    if genres != "Not available":
        summary_parts.append(f"in the {genres} genre")
    if rating_str not in {"Not rated", "Not available"}:
        summary_parts.append(f"with a {rating_str}/5 rating")
    if reviews_str != "Not available":
        summary_parts.append(f"based on {reviews_str} reviews")
    if installs_str != "Not available":
        summary_parts.append(f"and {installs_str} installs")
    if app_type == "Paid" and price_str != "Not available":
        summary_parts.append(f"priced at {price_str}")
    lines.append("Summary: " + " ".join(summary_parts) + ".")

    # Append aggregated user review sentiment if available
    sample_count = row.get("review_sample_count")
    if not is_missing(sample_count) and int(float(sample_count)) > 0:
        sentiment_parts = [f"User Review Sample Count: {int(float(sample_count))}"]
        pol = row.get("sentiment_polarity")
        if not is_missing(pol):
            sentiment_parts.append(f"Avg Sentiment Polarity: {float(pol):.3f}")
        pos = row.get("positive_review_pct")
        neg = row.get("negative_review_pct")
        if not is_missing(pos) and not is_missing(neg):
            sentiment_parts.append(f"Sentiment Split: {float(pos):.1f}% positive, {float(neg):.1f}% negative")
        lines.append(" | ".join(sentiment_parts))

        snippets = sanitize_untrusted_text(row.get("review_snippets"), max_length=320)
        if snippets:
            lines.append(f"Sample User Feedback: {snippets}")

    return "\n".join(lines)


def build_app_metadata(row: dict[str, Any]) -> dict[str, str | int | float]:
    """Build ChromaDB-compatible metadata dict (no None/NaN values)."""

    def _safe_str(val: Any, fallback: str = "Unknown") -> str:
        return fallback if is_missing(val) else str(val).strip()

    meta: dict[str, str | int | float] = {
        "doc_id": str(row["doc_id"]),
        "doc_hash": str(row["doc_hash"]),
        "app_name": sanitize_untrusted_text(row.get("app_clean"), max_length=150) or "Unknown",
        "category": _safe_str(row.get("category_clean"), "UNKNOWN"),
        "type": _safe_str(row.get("type_clean"), "Unknown"),
        "content_rating": _safe_str(row.get("content_rating_clean"), "Unknown"),
        "android_ver": _safe_str(row.get("android_ver_clean"), "Unknown"),
        "genres": _safe_str(row.get("genres_clean"), "Unknown"),
        "last_updated": _safe_str(row.get("last_updated_clean"), "Unknown"),
        "current_ver": _safe_str(row.get("current_ver_clean"), "Unknown"),
        "has_rating": 0 if is_missing(row.get("rating_clean")) else 1,
    }

    if not is_missing(row.get("rating_clean")):
        meta["rating"] = float(row["rating_clean"])
    if not is_missing(row.get("reviews_clean")):
        meta["reviews"] = int(float(row["reviews_clean"]))
    if not is_missing(row.get("installs_clean")):
        meta["installs"] = int(float(row["installs_clean"]))
    if not is_missing(row.get("price_clean")):
        meta["price"] = float(row["price_clean"])
    if not is_missing(row.get("size_mb")):
        meta["size_mb"] = float(row["size_mb"])
    if not is_missing(row.get("sentiment_polarity")):
        meta["sentiment_polarity"] = float(row["sentiment_polarity"])
    if not is_missing(row.get("review_sample_count")):
        meta["review_sample_count"] = int(float(row["review_sample_count"]))
    if not is_missing(row.get("app_id_clean")):
        meta["app_id"] = str(row["app_id_clean"]).strip()
    if not is_missing(row.get("developer_clean")):
        meta["developer"] = sanitize_untrusted_text(row["developer_clean"], max_length=100)
    if not is_missing(row.get("editors_choice_clean")):
        meta["editors_choice"] = str(row["editors_choice_clean"])
    if not is_missing(row.get("ad_supported_clean")):
        meta["ad_supported"] = str(row["ad_supported_clean"])
    if not is_missing(row.get("in_app_purchases_clean")):
        meta["in_app_purchases"] = str(row["in_app_purchases_clean"])

    return meta


def _generate_doc_id(app_name: str, category: str) -> str:
    """Create a stable deterministic unique ID for an application record."""
    key = f"{app_name.strip().lower()}||{category.strip().upper()}"
    digest = compute_sha256(key)[:12]
    return f"app_{safe_slug(app_name, 36)}_{digest}"


def preprocess_dataset(
    apps_df: pd.DataFrame,
    reviews_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Clean raw Play Store dataset while preserving original columns.

    Handles:
    - Shifted/malformed rows (e.g., Rating=19, Category=1.9).
    - Missing values without silent fabrication.
    - Duplicate app records (keeps record with highest reviews & completeness).
    - Currency symbols, '+'/',', MB/KB/GB sizes, ISO dates.
    - Optional merge of aggregated user review sentiments.
    """
    if apps_df is None or apps_df.empty:
        raise ValueError("Input apps DataFrame is empty.")

    raw_rows = len(apps_df)
    detected = detect_columns(apps_df)
    if "app" not in detected:
        raise ValueError(
            f"Could not identify an 'App' column. Found columns: {list(apps_df.columns)}"
        )

    # Preserve all original columns verbatim
    df = apps_df.copy()

    # Create cleaned columns
    app_col = detected["app"]
    df["app_clean"] = df[app_col].apply(_clean_text_field)

    cat_col = detected.get("category")
    df["category_clean"] = df[cat_col].apply(_normalize_category_code) if cat_col else None

    app_id_col = detected.get("app_id")
    df["app_id_clean"] = df[app_id_col].apply(_clean_text_field) if app_id_col else None

    dev_col = detected.get("developer")
    df["developer_clean"] = df[dev_col].apply(_clean_text_field) if dev_col else None

    currency_col = detected.get("currency")
    df["currency_clean"] = df[currency_col].apply(_clean_text_field) if currency_col else "USD"

    released_col = detected.get("released")
    df["released_clean"] = df[released_col].apply(parse_last_updated) if released_col else None

    ads_col = detected.get("ad_supported")
    df["ad_supported_clean"] = df[ads_col].apply(_parse_bool_flag) if ads_col else None

    iap_col = detected.get("in_app_purchases")
    df["in_app_purchases_clean"] = df[iap_col].apply(_parse_bool_flag) if iap_col else None

    ec_col = detected.get("editors_choice")
    df["editors_choice_clean"] = df[ec_col].apply(_parse_bool_flag) if ec_col else None

    rating_col = detected.get("rating")
    if rating_col:
        raw_numeric_ratings = pd.to_numeric(df[rating_col], errors="coerce")
        invalid_mask = raw_numeric_ratings.notna() & ((raw_numeric_ratings > 5.0) | (raw_numeric_ratings < 1.0))
        invalid_ratings_count = int(invalid_mask.sum())
        df["rating_clean"] = df[rating_col].apply(parse_rating)
    else:
        invalid_ratings_count = 0
        df["rating_clean"] = np.nan

    reviews_col = detected.get("reviews")
    df["reviews_clean"] = df[reviews_col].apply(parse_reviews) if reviews_col else np.nan

    size_col = detected.get("size")
    df["size_mb"] = df[size_col].apply(parse_size_mb) if size_col else np.nan

    installs_col = detected.get("installs")
    df["installs_clean"] = df[installs_col].apply(parse_installs) if installs_col else np.nan

    price_col = detected.get("price")
    df["price_clean"] = df[price_col].apply(parse_price) if price_col else np.nan

    type_col = detected.get("type")
    free_bool_col = detected.get("free_bool")
    if type_col:
        df["type_clean"] = df[type_col].apply(_clean_text_field)
    elif free_bool_col:
        def _free_bool_to_type(val: Any) -> str | None:
            flag = _parse_bool_flag(val)
            if flag == "Yes":
                return "Free"
            if flag == "No":
                return "Paid"
            return None
        df["type_clean"] = df[free_bool_col].apply(_free_bool_to_type)
    else:
        df["type_clean"] = None

    # Normalize type strictly from explicit Type or verified numeric Price
    def _normalize_type(row: pd.Series) -> str | None:
        t = row["type_clean"]
        p = row["price_clean"]
        if not is_missing(t) and str(t).strip().lower() in {"free", "paid"}:
            return str(t).strip().title()
        if not is_missing(p):
            return "Paid" if float(p) > 0 else "Free"
        return None

    df["type_clean"] = df.apply(_normalize_type, axis=1)

    # Ensure Free apps have price_clean=0.0 only when explicitly Free and price missing
    free_missing_price = (df["type_clean"] == "Free") & (df["price_clean"].isna())
    df.loc[free_missing_price, "price_clean"] = 0.0

    content_col = detected.get("content_rating")
    df["content_rating_clean"] = df[content_col].apply(_clean_text_field) if content_col else None

    genres_col = detected.get("genres")
    df["genres_clean"] = df[genres_col].apply(_clean_text_field) if genres_col else None

    updated_col = detected.get("last_updated")
    df["last_updated_clean"] = df[updated_col].apply(parse_last_updated) if updated_col else None

    cur_ver_col = detected.get("current_ver")
    df["current_ver_clean"] = df[cur_ver_col].apply(_clean_text_field) if cur_ver_col else None

    android_col = detected.get("android_ver")
    df["android_ver_clean"] = df[android_col].apply(_clean_text_field) if android_col else None

    # Remove severely malformed / shifted rows:
    # - Missing app name
    # - Category is purely numeric (like the infamous '1.9' shifted row)
    # - Type is invalid string like '0' while rating > 5
    valid_name = df["app_clean"].notna() & (df["app_clean"].str.len() > 0)
    valid_cat = df["category_clean"].notna() & ~df["category_clean"].str.fullmatch(r"\d+(?:\.\d+)?")
    if rating_col:
        raw_num = pd.to_numeric(df[rating_col], errors="coerce")
        shifted_row = raw_num.notna() & (raw_num > 5.0) & ~valid_cat
    else:
        shifted_row = pd.Series(False, index=df.index)

    valid_mask = valid_name & valid_cat & ~shifted_row
    invalid_rows_removed = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    # Deduplicate by (app_clean lower, category_clean): keep highest reviews, then most non-null cleaned fields
    df["_app_key"] = df["app_clean"].str.strip().str.lower()
    df["_reviews_sort"] = df["reviews_clean"].fillna(-1)
    clean_cols_for_score = [
        "rating_clean",
        "reviews_clean",
        "size_mb",
        "installs_clean",
        "type_clean",
        "price_clean",
        "content_rating_clean",
        "genres_clean",
        "last_updated_clean",
        "android_ver_clean",
    ]
    df["_completeness"] = df[clean_cols_for_score].notna().sum(axis=1)
    df = df.sort_values(
        by=["_reviews_sort", "_completeness", "rating_clean"],
        ascending=[False, False, False],
        na_position="last",
    )
    before_dedup = len(df)
    dedup_cols = ["app_id_clean"] if (app_id_col and df["app_id_clean"].notna().any()) else ["_app_key", "category_clean"]
    df = df.drop_duplicates(subset=dedup_cols, keep="first").copy()
    duplicate_rows_removed = int(before_dedup - len(df))

    # Merge optional user reviews summary
    reviews_merged = False
    apps_with_reviews = 0
    if reviews_df is not None and not reviews_df.empty:
        rev_agg = aggregate_user_reviews(reviews_df)
        if not rev_agg.empty:
            df = df.merge(rev_agg, on="_app_key", how="left")
            reviews_merged = True
            apps_with_reviews = int(df["review_sample_count"].notna().sum())

    if "review_sample_count" not in df.columns:
        df["review_sample_count"] = np.nan
        df["sentiment_polarity"] = np.nan
        df["sentiment_subjectivity"] = np.nan
        df["positive_review_pct"] = np.nan
        df["neutral_review_pct"] = np.nan
        df["negative_review_pct"] = np.nan
        df["review_snippets"] = ""
    else:
        df["review_snippets"] = df["review_snippets"].fillna("")

    df = df.drop(columns=["_app_key", "_reviews_sort", "_completeness"], errors="ignore")
    df = df.sort_values(
        by=["installs_clean", "reviews_clean", "app_clean"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    # Generate deterministic doc_id, rich RAG document, and content hash
    doc_ids: list[str] = []
    documents: list[str] = []
    doc_hashes: list[str] = []

    for row in df.to_dict(orient="records"):
        app_str = str(row["app_clean"]) if not is_missing(row.get("app_clean")) else "Unknown"
        cat_str = str(row["category_clean"]) if not is_missing(row.get("category_clean")) else "UNKNOWN"
        app_id_val = row.get("app_id_clean")
        if not is_missing(app_id_val):
            did = f"app_{safe_slug(str(app_id_val), 48)}_{compute_sha256(str(app_id_val))[:8]}"
        else:
            did = _generate_doc_id(app_str, cat_str)
        text = build_app_document(row)
        doc_ids.append(did)
        documents.append(text)
        doc_hashes.append(compute_sha256(text))

    df["doc_id"] = doc_ids
    df["rag_document"] = documents
    df["doc_hash"] = doc_hashes

    # Ensure unique doc_id even if rare slug collision occurs
    if df["doc_id"].duplicated().any():
        df["doc_id"] = [
            f"{did}_{i}" if dup else did
            for i, (did, dup) in enumerate(zip(df["doc_id"], df["doc_id"].duplicated()))
        ]

    report = PreprocessingReport(
        raw_rows=int(raw_rows),
        invalid_rows_removed=invalid_rows_removed,
        duplicate_rows_removed=duplicate_rows_removed,
        clean_rows=int(len(df)),
        missing_ratings=int(df["rating_clean"].isna().sum()),
        missing_sizes=int(df["size_mb"].isna().sum()),
        invalid_ratings_fixed_to_nan=invalid_ratings_count,
        free_apps=int((df["type_clean"] == "Free").sum()),
        paid_apps=int((df["type_clean"] == "Paid").sum()),
        categories_count=int(df["category_clean"].nunique(dropna=True)),
        reviews_file_merged=reviews_merged,
        apps_with_review_summaries=apps_with_reviews,
        columns_detected=detected,
    )
    logger.info(
        "Preprocessing complete: %d raw -> %d clean (%d invalid removed, %d duplicates removed)",
        report.raw_rows,
        report.clean_rows,
        report.invalid_rows_removed,
        report.duplicate_rows_removed,
    )
    return df, report


def save_processed_dataset(
    df: pd.DataFrame,
    report: PreprocessingReport,
    output_dir: Path | None = None,
) -> Path:
    """Persist processed dataset (Parquet with CSV fallback) and JSON report."""
    ensure_directories()
    out_dir = Path(output_dir or PROCESSED_DATA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / PROCESSED_APPS_FILENAME
    saved_path = parquet_path
    try:
        # Convert non-numeric columns cleanly to avoid mixed-type pyarrow errors (pandas 2/3 safe)
        export_df = df.copy()
        for col in export_df.columns:
            if pd.api.types.is_object_dtype(export_df[col]) or pd.api.types.is_string_dtype(export_df[col]):
                export_df[col] = export_df[col].apply(
                    lambda x: None if is_missing(x) else str(x)
                )
        export_df.to_parquet(parquet_path, index=False)
    except Exception as exc:
        logger.warning("Parquet save failed (%s); falling back to CSV.", exc)
        csv_path = out_dir / PROCESSED_APPS_CSV_FALLBACK
        df.to_csv(csv_path, index=False)
        saved_path = csv_path

    report_path = out_dir / PREPROCESSING_REPORT_FILENAME
    report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    logger.info("Saved processed dataset to %s", saved_path)
    return saved_path


def load_processed_dataset(
    input_dir: Path | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    """Load persisted processed dataset and preprocessing report if available."""
    in_dir = Path(input_dir or PROCESSED_DATA_DIR)
    parquet_path = in_dir / PROCESSED_APPS_FILENAME
    csv_path = in_dir / PROCESSED_APPS_CSV_FALLBACK
    report_path = in_dir / PREPROCESSING_REPORT_FILENAME

    df: pd.DataFrame | None = None
    if parquet_path.exists():
        try:
            df = pd.read_parquet(parquet_path)
        except Exception as exc:
            logger.warning("Failed reading parquet (%s); checking CSV fallback.", exc)
    if df is None and csv_path.exists():
        df = pd.read_csv(csv_path, low_memory=False)

    report: dict[str, Any] | None = None
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report = None

    return df, report
