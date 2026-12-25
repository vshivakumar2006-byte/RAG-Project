"""Persistent ChromaDB vector database wrapper for PlayStore AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.config import VECTORSTORE_DIR, ensure_directories, get_settings
from src.preprocessing import build_app_metadata
from src.utils import get_logger

logger = get_logger(__name__)


def build_chroma_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert a simple filter dict into a valid ChromaDB `where` clause."""
    if not filters:
        return None

    clauses: list[dict[str, Any]] = []

    category = filters.get("category")
    if category and str(category).strip().upper() not in {"", "ALL"}:
        if isinstance(category, (list, tuple, set)):
            cats = [str(c).strip().upper() for c in category if c]
            if len(cats) == 1:
                clauses.append({"category": {"$eq": cats[0]}})
            elif len(cats) > 1:
                clauses.append({"category": {"$in": cats}})
        else:
            clauses.append({"category": {"$eq": str(category).strip().upper()}})

    app_type = filters.get("type")
    if app_type and str(app_type).strip().lower() not in {"", "all"}:
        clauses.append({"type": {"$eq": str(app_type).strip().title()}})

    content_rating = filters.get("content_rating")
    if content_rating and str(content_rating).strip().lower() not in {"", "all"}:
        clauses.append({"content_rating": {"$eq": str(content_rating).strip()}})

    min_rating = filters.get("min_rating")
    if min_rating is not None and float(min_rating) > 0:
        clauses.append({"has_rating": {"$eq": 1}})
        clauses.append({"rating": {"$gte": float(min_rating)}})

    max_price = filters.get("max_price")
    if max_price is not None:
        clauses.append({"price": {"$lte": float(max_price)}})

    min_installs = filters.get("min_installs")
    if min_installs is not None and int(min_installs) > 0:
        clauses.append({"installs": {"$gte": int(min_installs)}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _chroma_safe_path(path: Path) -> str:
    """Return an ASCII-safe path for ChromaDB/hnswlib on Windows when path has Unicode chars."""
    resolved = str(path.resolve())
    if resolved.isascii():
        return resolved
    try:
        import ctypes
        import os

        if os.name == "nt":
            buf = ctypes.create_unicode_buffer(1024)
            length = ctypes.windll.kernel32.GetShortPathNameW(resolved, buf, len(buf))
            if length > 0 and buf.value.isascii():
                logger.info("Using ASCII short path for ChromaDB persistence: %s", buf.value)
                return buf.value
    except Exception as exc:
        logger.warning("Could not resolve Windows short path (%s); using original path.", exc)
    return resolved


class PlayStoreVectorDB:
    """Manages persistent ChromaDB collection for Google Play Store applications."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        import chromadb
        from chromadb.config import Settings

        settings = get_settings()
        ensure_directories()
        self.persist_dir = Path(persist_dir or VECTORSTORE_DIR)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection

        self._client = chromadb.PersistentClient(
            path=_chroma_safe_path(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of vectors stored in the collection."""
        return int(self._collection.count())

    def get_existing_hashes(self) -> dict[str, str]:
        """Return mapping of doc_id -> doc_hash for all indexed records."""
        total = self.count()
        if total == 0:
            return {}
        existing: dict[str, str] = {}
        batch_size = 2000
        for offset in range(0, total, batch_size):
            res = self._collection.get(
                include=["metadatas"],
                limit=batch_size,
                offset=offset,
            )
            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            for doc_id, meta in zip(ids, metas):
                if meta and "doc_hash" in meta:
                    existing[doc_id] = str(meta["doc_hash"])
                else:
                    existing[doc_id] = ""
        return existing

    def upsert_dataframe(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        batch_size: int = 250,
        incremental: bool = True,
        prune_removed: bool = True,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Upsert processed app records and embeddings into ChromaDB without duplicates."""
        if len(df) != len(embeddings):
            raise ValueError("DataFrame row count must match embeddings length.")

        existing_hashes = self.get_existing_hashes() if incremental else {}
        current_ids = set(df["doc_id"].astype(str).tolist())

        # Determine which rows are new or updated
        to_upsert_indices: list[int] = []
        skipped = 0
        for idx, row in enumerate(df[["doc_id", "doc_hash"]].itertuples(index=False)):
            doc_id = str(row.doc_id)
            doc_hash = str(row.doc_hash)
            if incremental and existing_hashes.get(doc_id) == doc_hash:
                skipped += 1
                continue
            to_upsert_indices.append(idx)

        total_upsert = len(to_upsert_indices)
        rows_records = df.iloc[to_upsert_indices].to_dict(orient="records") if total_upsert else []

        for start in range(0, total_upsert, batch_size):
            end = min(start + batch_size, total_upsert)
            batch_idx = to_upsert_indices[start:end]
            batch_rows = rows_records[start:end]

            ids = [str(r["doc_id"]) for r in batch_rows]
            docs = [str(r["rag_document"]) for r in batch_rows]
            metas = [build_app_metadata(r) for r in batch_rows]
            vecs = embeddings[batch_idx].astype(np.float32).tolist()

            self._collection.upsert(
                ids=ids,
                embeddings=vecs,
                documents=docs,
                metadatas=metas,
            )
            if progress_callback:
                progress_callback(end, total_upsert)

        pruned = 0
        if prune_removed and existing_hashes:
            removed_ids = [did for did in existing_hashes.keys() if did not in current_ids]
            if removed_ids:
                self.delete_by_ids(removed_ids)
                pruned = len(removed_ids)

        if total_upsert == 0 and progress_callback:
            progress_callback(1, 1)

        stats = {
            "upserted": total_upsert,
            "skipped_unchanged": skipped,
            "pruned": pruned,
            "total_in_collection": self.count(),
        }
        logger.info("Vector DB upsert complete: %s", stats)
        return stats

    def rebuild_index(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        batch_size: int = 250,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Drop and rebuild the ChromaDB collection from scratch."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()
        return self.upsert_dataframe(
            df=df,
            embeddings=embeddings,
            batch_size=batch_size,
            incremental=False,
            prune_removed=False,
            progress_callback=progress_callback,
        )

    def delete_by_ids(self, ids: list[str], batch_size: int = 500) -> None:
        """Delete records by ID in batches."""
        for start in range(0, len(ids), batch_size):
            self._collection.delete(ids=ids[start : start + batch_size])

    def semantic_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Perform cosine similarity search with optional metadata filtering."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(max(int(top_k), 1), total)
        where_clause = build_chroma_where(filters)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause is not None:
            query_kwargs["where"] = where_clause

        try:
            res = self._collection.query(**query_kwargs)
        except Exception as exc:
            logger.warning("ChromaDB filtered query failed (%s).", exc)
            return []

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for doc_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance is in [0, 2]; similarity = 1 - distance
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                {
                    "doc_id": doc_id,
                    "document": doc_text or "",
                    "metadata": meta or {},
                    "distance": round(float(dist), 4),
                    "semantic_score": round(similarity, 4),
                }
            )
        return results

    def get_all_documents(self) -> list[dict[str, Any]]:
        """Retrieve all stored documents and metadata (used for BM25 hybrid index)."""
        total = self.count()
        if total == 0:
            return []
        items: list[dict[str, Any]] = []
        batch_size = 2000
        for offset in range(0, total, batch_size):
            res = self._collection.get(
                include=["documents", "metadatas"],
                limit=batch_size,
                offset=offset,
            )
            ids = res.get("ids") or []
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            for doc_id, doc_text, meta in zip(ids, docs, metas):
                items.append(
                    {
                        "doc_id": doc_id,
                        "document": doc_text or "",
                        "metadata": meta or {},
                    }
                )
        return items

    def get_stats(self) -> dict[str, Any]:
        """Return summary statistics for the vector database collection."""
        total = self.count()
        categories: set[str] = set()
        if total > 0:
            batch_size = 2000
            for offset in range(0, total, batch_size):
                res = self._collection.get(
                    include=["metadatas"],
                    limit=batch_size,
                    offset=offset,
                )
                for meta in res.get("metadatas") or []:
                    if meta and meta.get("category"):
                        categories.add(str(meta["category"]))
        return {
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "total_documents": total,
            "unique_categories": len(categories),
            "categories": sorted(categories),
        }
