"""Embedding generation with batching, persistent caching, and incremental updates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import (
    EMBEDDINGS_CACHE_FILENAME,
    EMBEDDINGS_META_FILENAME,
    PROCESSED_DATA_DIR,
    ensure_directories,
    get_settings,
)
from src.utils import get_logger

logger = get_logger(__name__)


class EmbeddingManager:
    """Manages SentenceTransformer embeddings with disk cache keyed by doc_hash."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: Path | None = None,
        batch_size: int = 64,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.cache_dir = Path(cache_dir or PROCESSED_DATA_DIR)
        self.batch_size = batch_size
        self._model = None

        self.cache_path = self.cache_dir / EMBEDDINGS_CACHE_FILENAME
        self.meta_path = self.cache_dir / EMBEDDINGS_META_FILENAME

    def _load_model(self):
        """Lazily load SentenceTransformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_query(self, query: str) -> list[float]:
        """Encode a single query string into a normalized vector."""
        model = self._load_model()
        vec = model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vec.astype(np.float32).tolist()

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Encode a list of texts in batches into normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._load_model()
        bs = batch_size or self.batch_size
        total = len(texts)
        chunks: list[np.ndarray] = []

        for start in range(0, total, bs):
            end = min(start + bs, total)
            batch = texts[start:end]
            embs = model.encode(
                batch,
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            chunks.append(np.asarray(embs, dtype=np.float32))
            if progress_callback:
                progress_callback(end, total)

        return np.vstack(chunks)

    def _load_cache(self) -> tuple[dict[str, int], np.ndarray | None]:
        """Load cached embeddings keyed by doc_hash if model matches."""
        if not (self.cache_path.exists() and self.meta_path.exists()):
            return {}, None
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if meta.get("model_name") != self.model_name:
                logger.info("Embedding cache model mismatch; cache will be rebuilt.")
                return {}, None
            hashes: list[str] = meta.get("hashes", [])
            data = np.load(self.cache_path)
            vectors = np.asarray(data["embeddings"], dtype=np.float32)
            if len(hashes) != len(vectors):
                logger.warning("Embedding cache length mismatch; ignoring cache.")
                return {}, None
            return {h: idx for idx, h in enumerate(hashes)}, vectors
        except Exception as exc:
            logger.warning("Could not load embedding cache (%s); rebuilding.", exc)
            return {}, None

    def _save_cache(self, hashes: list[str], vectors: np.ndarray) -> None:
        """Persist embeddings and hash index to disk."""
        ensure_directories()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.cache_path, embeddings=vectors.astype(np.float32))
        meta = {
            "model_name": self.model_name,
            "count": len(hashes),
            "dimension": int(vectors.shape[1]) if vectors.ndim == 2 and len(vectors) else 0,
            "hashes": hashes,
        }
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        logger.info("Saved %d cached embeddings to %s", len(hashes), self.cache_path)

    def get_or_compute_embeddings(
        self,
        texts: list[str],
        doc_hashes: list[str],
        force_recompute: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Return aligned embeddings for all texts, reusing cached vectors by doc_hash.

        Returns:
            (embeddings_matrix, stats_dict) where stats_dict reports cache_hits and newly_computed.
        """
        if len(texts) != len(doc_hashes):
            raise ValueError("texts and doc_hashes must have the same length.")
        if not texts:
            return np.empty((0, 0), dtype=np.float32), {"cache_hits": 0, "newly_computed": 0}

        hash_to_idx: dict[str, int] = {}
        cached_vectors: np.ndarray | None = None
        if not force_recompute:
            hash_to_idx, cached_vectors = self._load_cache()

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        seen_new_hashes: dict[str, int] = {}

        for i, h in enumerate(doc_hashes):
            if h in hash_to_idx or h in seen_new_hashes:
                continue
            seen_new_hashes[h] = len(missing_texts)
            missing_indices.append(i)
            missing_texts.append(texts[i])

        cache_hits = len(texts) - len(missing_texts)
        newly_computed = len(missing_texts)

        if missing_texts:
            logger.info(
                "Computing %d new embeddings (%d served from cache).",
                newly_computed,
                cache_hits,
            )
            new_vectors = self.encode_texts(
                missing_texts,
                progress_callback=progress_callback,
            )
            dim = new_vectors.shape[1]
        else:
            logger.info("All %d embeddings served from disk cache.", cache_hits)
            new_vectors = np.empty((0, cached_vectors.shape[1] if cached_vectors is not None else 0), dtype=np.float32)
            dim = cached_vectors.shape[1] if cached_vectors is not None else 0
            if progress_callback:
                progress_callback(len(texts), len(texts))

        # Assemble aligned output array
        aligned = np.empty((len(texts), dim), dtype=np.float32)
        for i, h in enumerate(doc_hashes):
            if h in hash_to_idx and cached_vectors is not None:
                aligned[i] = cached_vectors[hash_to_idx[h]]
            else:
                aligned[i] = new_vectors[seen_new_hashes[h]]

        # Update persistent cache only with unique hashes from current corpus (keeps cache bounded & fresh)
        if newly_computed > 0 or force_recompute or not self.cache_path.exists():
            unique_hashes: list[str] = []
            unique_rows: list[int] = []
            seen: set[str] = set()
            for idx, h in enumerate(doc_hashes):
                if h not in seen:
                    seen.add(h)
                    unique_hashes.append(h)
                    unique_rows.append(idx)
            self._save_cache(unique_hashes, aligned[unique_rows])

        return aligned, {"cache_hits": cache_hits, "newly_computed": newly_computed}

    def cache_info(self) -> dict[str, int | str | bool]:
        """Return metadata about the on-disk embedding cache."""
        if not (self.cache_path.exists() and self.meta_path.exists()):
            return {"exists": False, "count": 0, "dimension": 0, "model_name": self.model_name}
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return {
                "exists": True,
                "count": int(meta.get("count", 0)),
                "dimension": int(meta.get("dimension", 0)),
                "model_name": str(meta.get("model_name", "")),
            }
        except Exception:
            return {"exists": False, "count": 0, "dimension": 0, "model_name": self.model_name}
