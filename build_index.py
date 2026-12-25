"""CLI helper script to preprocess the Play Store dataset and build ChromaDB index."""

from __future__ import annotations

import argparse
import json
import sys

from src.config import (
    DEFAULT_MAX_INDEX_ROWS,
    PREPROCESSING_REPORT_FILENAME,
    PROCESSED_DATA_DIR,
)
from src.data_loader import (
    download_kaggle_dataset,
    get_dataset_status,
    load_raw_apps,
    load_raw_reviews,
    load_top_raw_apps_chunked,
)
from src.embeddings import EmbeddingManager
from src.preprocessing import preprocess_dataset, save_processed_dataset
from src.utils import get_logger
from src.vector_database import PlayStoreVectorDB

logger = get_logger("build_index")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build PlayStore AI processed dataset & ChromaDB index.")
    parser.add_argument("--download", action="store_true", help="Attempt to download dataset via Kaggle API first.")
    parser.add_argument("--rebuild", action="store_true", help="Force recomputing embeddings and rebuilding ChromaDB.")
    parser.add_argument("--batch-size", type=int, default=128, help="Embedding batch size.")
    parser.add_argument(
        "--max-index-rows",
        type=int,
        default=DEFAULT_MAX_INDEX_ROWS,
        help="For huge CSVs (>100 MB), stream & index top N apps (Editors' Choice + highest reviews/installs).",
    )
    args = parser.parse_args()

    if args.download:
        ok, msg, _ = download_kaggle_dataset()
        logger.info(msg)
        if not ok:
            return 1

    status = get_dataset_status()
    if not status.apps_exists or status.apps_path is None:
        logger.error(
            "Raw dataset not found in data/raw/. "
            "Run with --download (after setting Kaggle credentials) or place Google-Playstore.csv in data/raw/."
        )
        return 1

    full_stats = None
    if status.apps_size_mb > 50 and args.max_index_rows and args.max_index_rows > 0:
        logger.info(
            "Large dataset detected (%s, %.1f MB). Streaming all rows for exact stats and selecting top %d apps...",
            status.apps_path.name,
            status.apps_size_mb,
            args.max_index_rows,
        )
        raw_apps, full_stats = load_top_raw_apps_chunked(
            path=status.apps_path,
            top_n=args.max_index_rows,
        )
        logger.info("Full-dataset stats: %s", json.dumps(full_stats))
    else:
        logger.info("Loading raw dataset %s...", status.apps_path.name)
        raw_apps = load_raw_apps(path=status.apps_path)

    raw_reviews = load_raw_reviews() if status.reviews_exists else None

    logger.info("Preprocessing dataset (%d selected rows)...", len(raw_apps))
    clean_df, report = preprocess_dataset(raw_apps, raw_reviews)
    saved_path = save_processed_dataset(clean_df, report)

    if full_stats is not None:
        report_path = PROCESSED_DATA_DIR / PREPROCESSING_REPORT_FILENAME
        report_data = json.loads(report_path.read_text(encoding="utf-8"))
        report_data["full_dataset_stats"] = full_stats
        report_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    logger.info("Saved processed dataset: %s (%d clean apps)", saved_path, report.clean_rows)

    logger.info("Generating / loading cached embeddings...")
    emb_mgr = EmbeddingManager(batch_size=args.batch_size)
    emb_matrix, emb_stats = emb_mgr.get_or_compute_embeddings(
        texts=clean_df["rag_document"].tolist(),
        doc_hashes=clean_df["doc_hash"].tolist(),
        force_recompute=args.rebuild,
    )
    logger.info("Embedding stats: %s", emb_stats)

    logger.info("Updating ChromaDB vector index...")
    vdb = PlayStoreVectorDB()
    if args.rebuild:
        db_stats = vdb.rebuild_index(clean_df, emb_matrix)
    else:
        db_stats = vdb.upsert_dataframe(clean_df, emb_matrix, incremental=True)
    logger.info("Vector DB stats: %s", db_stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
