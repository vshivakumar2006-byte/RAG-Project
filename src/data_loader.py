"""Dataset ingestion module supporting Kaggle API and manual CSV uploads."""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    KAGGLE_DATASET_SLUG,
    RAW_APPS_FALLBACK_FILENAMES,
    RAW_APPS_FILENAME,
    RAW_DATA_DIR,
    RAW_REVIEWS_FILENAME,
    ensure_directories,
    get_settings,
)
from src.utils import get_logger, validate_csv_upload_bytes

logger = get_logger(__name__)

APPS_REQUIRED_COLUMNS = {"Category", "Rating", "Installs"}
REVIEWS_REQUIRED_COLUMNS = {"App", "Translated_Review"}


def resolve_raw_apps_path() -> Path | None:
    """Return the active raw apps CSV path, supporting both new and legacy filenames."""
    for name in RAW_APPS_FALLBACK_FILENAMES:
        candidate = RAW_DATA_DIR / name
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


@dataclass
class DatasetStatus:
    """Status of raw dataset files on disk."""

    apps_path: Path | None
    reviews_path: Path | None
    apps_exists: bool
    reviews_exists: bool
    apps_size_mb: float = 0.0
    reviews_size_mb: float = 0.0
    kaggle_configured: bool = False
    kaggle_source: str = "Not configured"


def check_kaggle_credentials() -> tuple[bool, str]:
    """Check whether Kaggle API credentials are available via env or kaggle.json."""
    settings = get_settings()
    if (
        settings.kaggle_username
        and settings.kaggle_key
        and not settings.kaggle_username.startswith("your_")
        and not settings.kaggle_key.startswith("your_")
    ):
        return True, "Environment variables (KAGGLE_USERNAME / KAGGLE_KEY)"

    default_json = Path.home() / ".kaggle" / "kaggle.json"
    if default_json.exists() and default_json.stat().st_size > 0:
        return True, str(default_json)

    return False, "Not configured"


def get_dataset_status() -> DatasetStatus:
    """Inspect data/raw directory for Google Play Store CSV files."""
    ensure_directories()
    apps_path = resolve_raw_apps_path()
    reviews_path = RAW_DATA_DIR / RAW_REVIEWS_FILENAME

    apps_exists = apps_path is not None and apps_path.exists() and apps_path.stat().st_size > 0
    reviews_exists = reviews_path.exists() and reviews_path.stat().st_size > 0

    kaggle_ok, kaggle_src = check_kaggle_credentials()

    return DatasetStatus(
        apps_path=apps_path if apps_exists else None,
        reviews_path=reviews_path if reviews_exists else None,
        apps_exists=apps_exists,
        reviews_exists=reviews_exists,
        apps_size_mb=round(apps_path.stat().st_size / (1024 * 1024), 2)
        if apps_exists
        else 0.0,
        reviews_size_mb=round(reviews_path.stat().st_size / (1024 * 1024), 2)
        if reviews_exists
        else 0.0,
        kaggle_configured=kaggle_ok,
        kaggle_source=kaggle_src,
    )


def download_kaggle_dataset(
    dataset_slug: str = KAGGLE_DATASET_SLUG,
    target_dir: Path | None = None,
    username: str | None = None,
    api_key: str | None = None,
) -> tuple[bool, str, list[Path]]:
    """Download the Google Play Store dataset via the official Kaggle API.

    Supports credentials passed explicitly, via .env/environment variables,
    or via ~/.kaggle/kaggle.json.
    """
    ensure_directories()
    destination = Path(target_dir or RAW_DATA_DIR)
    destination.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    if username and api_key:
        os.environ["KAGGLE_USERNAME"] = username.strip()
        os.environ["KAGGLE_KEY"] = api_key.strip()
    elif settings.kaggle_username and settings.kaggle_key:
        os.environ["KAGGLE_USERNAME"] = settings.kaggle_username
        os.environ["KAGGLE_KEY"] = settings.kaggle_key

    configured, _ = check_kaggle_credentials()
    if not configured and not (username and api_key):
        return (
            False,
            (
                "Kaggle API credentials not found. Add KAGGLE_USERNAME and KAGGLE_KEY "
                "to your .env file, place kaggle.json at ~/.kaggle/kaggle.json, or upload "
                "googleplaystore.csv manually below."
            ),
            [],
        )

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        logger.info("Downloading Kaggle dataset '%s' into %s", dataset_slug, destination)
        api.dataset_download_files(
            dataset=dataset_slug,
            path=str(destination),
            unzip=True,
            quiet=True,
        )
    except Exception as exc:
        logger.exception("Kaggle dataset download failed")
        msg = str(exc)
        if "401" in msg or "403" in msg or "Unauthorized" in msg:
            return (
                False,
                "Kaggle authentication failed (401/403). Verify your KAGGLE_USERNAME and KAGGLE_KEY.",
                [],
            )
        return False, f"Failed to download dataset from Kaggle: {msg}", []

    # Extract any residual zip archives safely
    for zip_file in destination.glob("*.zip"):
        try:
            with zipfile.ZipFile(zip_file, "r") as zf:
                for member in zf.namelist():
                    member_path = (destination / member).resolve()
                    if not str(member_path).startswith(str(destination.resolve())):
                        continue
                    zf.extract(member, destination)
        except Exception as exc:
            logger.warning("Could not unzip %s: %s", zip_file.name, exc)

    csv_files = sorted(destination.glob("*.csv"))
    if not csv_files:
        return False, "Download completed, but no CSV files were found.", []

    return (
        True,
        f"Successfully downloaded {len(csv_files)} CSV file(s): {', '.join(f.name for f in csv_files)}",
        csv_files,
    )


def save_uploaded_dataset(
    raw_bytes: bytes,
    original_filename: str,
    dataset_kind: str = "apps",
    target_dir: Path | None = None,
) -> tuple[bool, str, Path | None]:
    """Validate and save an uploaded CSV dataset file.

    Args:
        raw_bytes: File contents.
        original_filename: Original filename from uploader.
        dataset_kind: Either "apps" (googleplaystore.csv) or "reviews" (googleplaystore_user_reviews.csv).
        target_dir: Optional override directory.
    """
    ensure_directories()
    destination = Path(target_dir or RAW_DATA_DIR)
    destination.mkdir(parents=True, exist_ok=True)

    if dataset_kind == "apps":
        required_cols = APPS_REQUIRED_COLUMNS
        target_name = RAW_APPS_FILENAME
    elif dataset_kind == "reviews":
        required_cols = REVIEWS_REQUIRED_COLUMNS
        target_name = RAW_REVIEWS_FILENAME
    else:
        return False, f"Unknown dataset kind: {dataset_kind}", None

    ok, msg = validate_csv_upload_bytes(
        raw_bytes=raw_bytes,
        filename=original_filename,
        required_columns=required_cols,
    )
    if not ok:
        return False, msg, None

    target_path = destination / target_name
    target_path.write_bytes(raw_bytes)
    logger.info("Saved uploaded %s dataset to %s (%d bytes)", dataset_kind, target_path, len(raw_bytes))
    return True, f"Saved {original_filename} as {target_name}.", target_path


def load_raw_apps(
    path: Path | None = None,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load the raw Google Play Store apps CSV into a Pandas DataFrame.

    For very large datasets (e.g., 2.3M+ rows in Google-Playstore.csv), passing
    `max_rows` keeps only the highest-impact records (all Editors' Choice apps
    plus top rows ranked by Rating Count / Installs) while preserving exact
    full-dataset statistics via `stream_prepare_large_dataset`.
    """
    csv_path = Path(path) if path else resolve_raw_apps_path()
    if csv_path is None or not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found in {RAW_DATA_DIR}. Download via Kaggle API or upload Google-Playstore.csv."
        )
    df = pd.read_csv(
        csv_path,
        encoding="utf-8",
        encoding_errors="replace",
        low_memory=False,
        nrows=max_rows,
    )
    df.columns = [str(c).strip() for c in df.columns]
    logger.info("Loaded raw apps dataset (%s): %d rows, %d columns", csv_path.name, len(df), len(df.columns))
    return df


def load_top_raw_apps_chunked(
    path: Path | None = None,
    top_n: int = 15000,
    chunksize: int = 200_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream a large Google-Playstore.csv in chunks to:
    1) Compute exact full-dataset statistics across ALL rows.
    2) Select the top `top_n` highest-impact unique apps (Editors' Choice first,
       then highest Rating Count & Maximum Installs).
    """
    import numpy as np

    csv_path = Path(path) if path else resolve_raw_apps_path()
    if csv_path is None or not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found in {RAW_DATA_DIR}.")

    # Lightweight preview to check schema
    cols = [str(c).strip() for c in pd.read_csv(csv_path, nrows=0).columns]
    has_rating_count = "Rating Count" in cols
    has_max_installs = "Maximum Installs" in cols
    has_free = "Free" in cols
    has_editors = "Editors Choice" in cols

    total_rows = 0
    free_count = 0
    paid_count = 0
    rated_count = 0
    rating_sum = 0.0
    cat_counts: dict[str, int] = {}
    editors_count = 0

    kept_frames: list[pd.DataFrame] = []
    # Keep per-chunk top slice larger than top_n/num_chunks so global top_n is exact
    per_chunk_cap = max(int(top_n * 1.2), 15000)

    for chunk in pd.read_csv(
        csv_path,
        encoding="utf-8",
        encoding_errors="replace",
        low_memory=False,
        chunksize=chunksize,
    ):
        chunk.columns = [str(c).strip() for c in chunk.columns]
        total_rows += len(chunk)

        # Track exact full-dataset aggregates
        if "Category" in chunk.columns:
            vc = chunk["Category"].dropna().astype(str).str.strip().value_counts()
            for cat, cnt in vc.items():
                cat_counts[cat] = cat_counts.get(cat, 0) + int(cnt)

        if has_free:
            free_series = chunk["Free"].astype(str).str.strip().str.lower()
            free_count += int(free_series.isin({"true", "1", "yes"}).sum())
            paid_count += int(free_series.isin({"false", "0", "no"}).sum())
        elif "Type" in chunk.columns:
            type_series = chunk["Type"].astype(str).str.strip().str.lower()
            free_count += int((type_series == "free").sum())
            paid_count += int((type_series == "paid").sum())

        if "Rating" in chunk.columns:
            r_num = pd.to_numeric(chunk["Rating"], errors="coerce")
            valid_r = r_num[(r_num >= 1.0) & (r_num <= 5.0)]
            rated_count += int(len(valid_r))
            rating_sum += float(valid_r.sum())

        # Ranking score to retain highest-impact apps + all Editors' Choice
        rev_col = "Rating Count" if has_rating_count else ("Reviews" if "Reviews" in chunk.columns else None)
        inst_col = "Maximum Installs" if has_max_installs else ("Installs" if "Installs" in chunk.columns else None)

        rev_num = pd.to_numeric(chunk[rev_col], errors="coerce").fillna(0) if rev_col else pd.Series(0, index=chunk.index)
        if inst_col == "Maximum Installs":
            inst_num = pd.to_numeric(chunk[inst_col], errors="coerce").fillna(0)
        elif inst_col == "Installs":
            inst_num = pd.to_numeric(
                chunk[inst_col].astype(str).str.replace(r"[,+\s]", "", regex=True),
                errors="coerce",
            ).fillna(0)
        else:
            inst_num = pd.Series(0, index=chunk.index)

        editors_flag = (
            chunk["Editors Choice"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            if has_editors
            else pd.Series(False, index=chunk.index)
        )
        editors_count += int(editors_flag.sum())

        # Always keep Editors' Choice + highest review/install apps in chunk
        editors_df = chunk.loc[editors_flag]
        score = np.log1p(rev_num.clip(lower=0)) * 2.0 + np.log1p(inst_num.clip(lower=0))
        top_idx = score.nlargest(min(per_chunk_cap, len(chunk))).index
        combined_idx = editors_df.index.union(top_idx)
        kept_frames.append(chunk.loc[combined_idx])

        # Periodically compact running pool to cap RAM usage
        if len(kept_frames) >= 4:
            pool = pd.concat(kept_frames, ignore_index=True)
            p_rev = pd.to_numeric(pool[rev_col], errors="coerce").fillna(0) if rev_col else pd.Series(0, index=pool.index)
            p_inst = (
                pd.to_numeric(pool[inst_col], errors="coerce").fillna(0)
                if inst_col == "Maximum Installs"
                else pd.Series(0, index=pool.index)
            )
            p_ed = (
                pool["Editors Choice"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
                if has_editors
                else pd.Series(False, index=pool.index)
            )
            p_score = p_ed.astype(float) * 100.0 + np.log1p(p_rev.clip(lower=0)) * 2.0 + np.log1p(p_inst.clip(lower=0))
            pool = pool.assign(_sel_score=p_score)
            if "App Id" in pool.columns:
                pool = pool.sort_values("_sel_score", ascending=False).drop_duplicates(subset=["App Id"], keep="first")
            pool = pool.nlargest(int(top_n * 1.4), "_sel_score").drop(columns=["_sel_score"])
            kept_frames = [pool]

    all_kept = pd.concat(kept_frames, ignore_index=True) if kept_frames else pd.DataFrame()
    if not all_kept.empty:
        rev_col = "Rating Count" if has_rating_count else ("Reviews" if "Reviews" in all_kept.columns else None)
        inst_col = "Maximum Installs" if has_max_installs else ("Installs" if "Installs" in all_kept.columns else None)
        p_rev = pd.to_numeric(all_kept[rev_col], errors="coerce").fillna(0) if rev_col else pd.Series(0, index=all_kept.index)
        p_inst = (
            pd.to_numeric(all_kept[inst_col], errors="coerce").fillna(0)
            if inst_col == "Maximum Installs"
            else pd.Series(0, index=all_kept.index)
        )
        p_ed = (
            all_kept["Editors Choice"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            if has_editors
            else pd.Series(False, index=all_kept.index)
        )
        all_kept = all_kept.assign(
            _sel_score=p_ed.astype(float) * 100.0 + np.log1p(p_rev.clip(lower=0)) * 2.0 + np.log1p(p_inst.clip(lower=0))
        )
        all_kept = all_kept.sort_values("_sel_score", ascending=False)
        if "App Id" in all_kept.columns:
            all_kept = all_kept.drop_duplicates(subset=["App Id"], keep="first")
        all_kept = all_kept.head(top_n).drop(columns=["_sel_score"]).reset_index(drop=True)

    top_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    full_stats = {
        "source_file": csv_path.name,
        "total_raw_rows": total_rows,
        "total_categories": len(cat_counts),
        "free_apps": free_count,
        "paid_apps": paid_count,
        "rated_apps": rated_count,
        "avg_rating": round(rating_sum / rated_count, 2) if rated_count else None,
        "editors_choice_apps": editors_count,
        "top_categories": [{"category": c, "count": n} for c, n in top_cats],
        "indexed_top_n": len(all_kept),
    }
    logger.info(
        "Streamed %s (%d total rows, %d categories) -> selected top %d apps.",
        csv_path.name,
        total_rows,
        len(cat_counts),
        len(all_kept),
    )
    return all_kept, full_stats


def load_raw_reviews(path: Path | None = None) -> pd.DataFrame | None:
    """Load the optional user reviews CSV if present."""
    csv_path = Path(path or (RAW_DATA_DIR / RAW_REVIEWS_FILENAME))
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace", low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    logger.info("Loaded raw user reviews dataset: %d rows, %d columns", len(df), len(df.columns))
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Automatically inspect a DataFrame and summarize schema, types, and missingness."""
    columns_info = []
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        columns_info.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "non_null": int(len(df) - null_count),
                "missing": null_count,
                "missing_pct": round((null_count / len(df) * 100) if len(df) else 0.0, 2),
                "unique": int(df[col].nunique(dropna=True)),
                "sample": str(df[col].dropna().iloc[0])[:60] if df[col].notna().any() else "N/A",
            }
        )
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns_info,
    }
