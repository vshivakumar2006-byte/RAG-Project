"""Unit tests for embeddings, ChromaDB vector database, and hybrid retriever."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import preprocess_dataset
from src.retriever import HybridRetriever, extract_query_filters
from src.vector_database import PlayStoreVectorDB, build_chroma_where


class FakeEmbeddingManager:
    """Deterministic lightweight bag-of-keywords embedder for fast offline tests."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.model_name = "fake-test-embedder"
        self._vocab = {
            "photo": 0, "camera": 0, "edit": 1, "filter": 1,
            "game": 2, "gaming": 2, "action": 3, "puzzle": 3,
            "learn": 4, "education": 4, "coding": 5, "programming": 5,
            "python": 5, "free": 6, "paid": 7, "productivity": 8,
            "notes": 8, "calendar": 9, "instagram": 10, "snapchat": 11,
            "social": 12, "fitness": 13, "workout": 14, "health": 14,
        }

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        for word, idx in self._vocab.items():
            if word in low:
                vec[idx] += 1.0
        # Add tiny deterministic tie-breaker hash so zero-vectors stay unit-length
        if np.linalg.norm(vec) == 0:
            h = int(hashlib.md5(low.encode("utf-8")).hexdigest()[:4], 16) % self.dim
            vec[h] = 1.0
        vec /= np.linalg.norm(vec)
        return vec

    def encode_query(self, query: str) -> list[float]:
        return self._embed_one(query).tolist()

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed_one(t) for t in texts])


def _build_test_corpus(tmp_path: Path):
    raw = pd.DataFrame(
        [
            {"App": "Snapseed Photo Editor", "Category": "PHOTOGRAPHY", "Rating": "4.6", "Reviews": "800000", "Size": "25M", "Installs": "50,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Everyone", "Genres": "Photography", "Last Updated": "July 1, 2018", "Current Ver": "2.18", "Android Ver": "4.4 and up"},
            {"App": "ProCam Studio", "Category": "PHOTOGRAPHY", "Rating": "4.3", "Reviews": "20000", "Size": "18M", "Installs": "500,000+", "Type": "Paid", "Price": "$4.99", "Content Rating": "Everyone", "Genres": "Photography", "Last Updated": "June 1, 2018", "Current Ver": "1.5", "Android Ver": "5.0 and up"},
            {"App": "SoloLearn Coding", "Category": "EDUCATION", "Rating": "4.7", "Reviews": "350000", "Size": "15M", "Installs": "10,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Everyone", "Genres": "Education", "Last Updated": "July 20, 2018", "Current Ver": "3.0", "Android Ver": "4.1 and up"},
            {"App": "Clash Action Game", "Category": "GAME", "Rating": "4.5", "Reviews": "900000", "Size": "95M", "Installs": "100,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Teen", "Genres": "Action", "Last Updated": "July 15, 2018", "Current Ver": "5.0", "Android Ver": "4.4 and up"},
            {"App": "Paid Puzzle Quest", "Category": "GAME", "Rating": "4.8", "Reviews": "45000", "Size": "60M", "Installs": "1,000,000+", "Type": "Paid", "Price": "$2.99", "Content Rating": "Everyone", "Genres": "Puzzle", "Last Updated": "May 10, 2018", "Current Ver": "2.0", "Android Ver": "4.1 and up"},
            {"App": "Instagram", "Category": "SOCIAL", "Rating": "4.5", "Reviews": "66577313", "Size": "Varies with device", "Installs": "1,000,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Teen", "Genres": "Social", "Last Updated": "July 31, 2018", "Current Ver": "Varies with device", "Android Ver": "Varies with device"},
            {"App": "Snapchat", "Category": "SOCIAL", "Rating": "4.0", "Reviews": "17014787", "Size": "Varies with device", "Installs": "500,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Teen", "Genres": "Social", "Last Updated": "July 30, 2018", "Current Ver": "Varies with device", "Android Ver": "Varies with device"},
        ]
    )
    clean_df, _ = preprocess_dataset(raw)
    emb_mgr = FakeEmbeddingManager()
    vectors = emb_mgr.encode_texts(clean_df["rag_document"].tolist())
    vdb = PlayStoreVectorDB(persist_dir=tmp_path / "chroma_test", collection_name="test_apps")
    vdb.rebuild_index(clean_df, vectors)
    retriever = HybridRetriever(vector_db=vdb, embedding_manager=emb_mgr)
    return clean_df, vdb, retriever, vectors


def test_chroma_insert_and_metadata_filter(tmp_path: Path) -> None:
    clean_df, vdb, _, vectors = _build_test_corpus(tmp_path)
    assert vdb.count() == len(clean_df)

    # Incremental re-upsert should skip all unchanged records
    stats = vdb.upsert_dataframe(clean_df, vectors, incremental=True)
    assert stats["upserted"] == 0
    assert stats["skipped_unchanged"] == len(clean_df)

    where = build_chroma_where({"category": "GAME", "type": "Free", "min_rating": 4.0})
    assert "$and" in where


def test_semantic_and_hybrid_retrieval(tmp_path: Path) -> None:
    _, _, retriever, _ = _build_test_corpus(tmp_path)

    # Photography free query
    results, filters = retriever.retrieve(
        "Find free photography apps",
        top_k=5,
        similarity_threshold=0.0,
        use_hybrid=True,
    )
    assert filters.get("category") == "PHOTOGRAPHY"
    assert filters.get("type") == "Free"
    assert len(results) == 1
    assert results[0].app_name == "Snapseed Photo Editor"

    # Gaming without type filter returns both free & paid games
    game_results, _ = retriever.retrieve(
        "best gaming apps",
        top_k=5,
        similarity_threshold=0.0,
    )
    assert {r.app_name for r in game_results} == {"Clash Action Game", "Paid Puzzle Quest"}

    # Follow-up filter keeps only free gaming app
    free_games = retriever.filter_existing_results(game_results, {"type": "Free"})
    assert [r.app_name for r in free_games] == ["Clash Action Game"]


def test_extract_query_filters() -> None:
    cats = {"PHOTOGRAPHY", "GAME", "EDUCATION", "PRODUCTIVITY"}
    f1 = extract_query_filters("Find free productivity apps with rating above 4.5", cats)
    assert f1 == {"type": "Free", "min_rating": 4.5, "category": "PRODUCTIVITY"}

    f2 = extract_query_filters("Compare Instagram and Snapchat", cats)
    assert "category" not in f2


def test_find_apps_by_name(tmp_path: Path) -> None:
    _, _, retriever, _ = _build_test_corpus(tmp_path)
    found = retriever.find_apps_by_name(["Instagram", "Snapchat"])
    assert [a.app_name for a in found] == ["Instagram", "Snapchat"]
