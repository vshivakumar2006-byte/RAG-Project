"""Unit tests for LLM provider error handling and RAG pipeline orchestration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.llm_provider import (
    BaseLLMProvider,
    GeminiProvider,
    LLMAuthError,
    LLMConfigError,
    LLMRateLimitError,
    LLMResponse,
    _classify_exception,
)
from src.preprocessing import preprocess_dataset
from src.rag_pipeline import PlayStoreRAGPipeline, is_aggregate_dataset_query, is_followup_filter_query
from src.retriever import HybridRetriever
from src.vector_database import PlayStoreVectorDB
from tests.test_retriever import FakeEmbeddingManager


class StubLLMProvider(BaseLLMProvider):
    """Captures prompts and returns grounded stub text for pipeline testing."""

    provider_name = "Stub LLM"

    def __init__(self, reply: str = "Grounded test answer.") -> None:
        super().__init__(api_key="stub-key", model="stub-model")
        self.reply = reply
        self.last_system: str = ""
        self.last_prompt: str = ""

    def generate(self, system_instruction: str, user_prompt: str, temperature: float = 0.2) -> LLMResponse:
        self.last_system = system_instruction
        self.last_prompt = user_prompt
        return LLMResponse(text=self.reply, provider=self.provider_name, model=self.model, latency_ms=12.5)


def _setup_pipeline(tmp_path: Path, llm: BaseLLMProvider):
    raw = pd.DataFrame(
        [
            {"App": "Clash Action Game", "Category": "GAME", "Rating": "4.5", "Reviews": "900000", "Size": "95M", "Installs": "100,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Teen", "Genres": "Action", "Last Updated": "July 15, 2018", "Current Ver": "5.0", "Android Ver": "4.4 and up"},
            {"App": "Paid Puzzle Quest", "Category": "GAME", "Rating": "4.8", "Reviews": "45000", "Size": "60M", "Installs": "1,000,000+", "Type": "Paid", "Price": "$2.99", "Content Rating": "Everyone", "Genres": "Puzzle", "Last Updated": "May 10, 2018", "Current Ver": "2.0", "Android Ver": "4.1 and up"},
            {"App": "Instagram", "Category": "SOCIAL", "Rating": "4.5", "Reviews": "66577313", "Size": "Varies with device", "Installs": "1,000,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Teen", "Genres": "Social", "Last Updated": "July 31, 2018", "Current Ver": "Varies with device", "Android Ver": "Varies with device"},
            {"App": "Snapchat", "Category": "SOCIAL", "Rating": "4.0", "Reviews": "17014787", "Size": "Varies with device", "Installs": "500,000,000+", "Type": "Free", "Price": "0", "Content Rating": "Teen", "Genres": "Social", "Last Updated": "July 30, 2018", "Current Ver": "Varies with device", "Android Ver": "Varies with device"},
        ]
    )
    clean_df, _ = preprocess_dataset(raw)
    emb_mgr = FakeEmbeddingManager()
    vecs = emb_mgr.encode_texts(clean_df["rag_document"].tolist())
    vdb = PlayStoreVectorDB(persist_dir=tmp_path / "rag_chroma", collection_name="rag_test")
    vdb.rebuild_index(clean_df, vecs)
    retriever = HybridRetriever(vdb, emb_mgr)
    return PlayStoreRAGPipeline(retriever=retriever, apps_df=clean_df, llm_provider=llm)


def test_missing_and_invalid_api_key_handling() -> None:
    with pytest.raises(LLMConfigError):
        GeminiProvider(api_key="")

    with pytest.raises(LLMConfigError):
        GeminiProvider(api_key="your_gemini_api_key_here")

    auth_err = _classify_exception(Exception("401 API_KEY_INVALID"), "Google Gemini")
    assert isinstance(auth_err, LLMAuthError)

    rl_err = _classify_exception(Exception("429 RESOURCE_EXHAUSTED quota exceeded"), "Google Gemini")
    assert isinstance(rl_err, LLMRateLimitError)


def test_rag_pipeline_grounding_and_followup(tmp_path: Path) -> None:
    stub = StubLLMProvider()
    pipeline = _setup_pipeline(tmp_path, stub)

    # First turn: gaming apps
    r1 = pipeline.answer("Find the best gaming apps", top_k=5, similarity_threshold=0.0)
    assert r1.error is None
    assert len(r1.sources) == 2
    assert "<retrieved_records>" in stub.last_prompt
    assert "NEVER invent" in stub.last_system

    # Second turn: conversational follow-up filter
    assert is_followup_filter_query("Which ones are free?") is True
    r2 = pipeline.answer(
        "Which ones are free?",
        previous_sources=r1.sources,
        similarity_threshold=0.0,
    )
    assert r2.used_previous_context is True
    assert r2.retrieval_mode == "follow-up filter"
    assert [s.app_name for s in r2.sources] == ["Clash Action Game"]


def test_rag_aggregate_query_includes_exact_pandas_stats(tmp_path: Path) -> None:
    stub = StubLLMProvider()
    pipeline = _setup_pipeline(tmp_path, stub)

    assert is_aggregate_dataset_query("How many apps are free vs paid?") is True
    res = pipeline.answer("How many apps are free vs paid?", top_k=2, similarity_threshold=0.0)
    assert res.dataset_stats_included is True
    assert "<dataset_statistics>" in stub.last_prompt
    assert "Total Cleaned Applications: 4" in stub.last_prompt
    assert "Free Apps: 3 (75.0%)" in stub.last_prompt


def test_compare_apps_table_and_sources(tmp_path: Path) -> None:
    stub = StubLLMProvider("Instagram has higher ratings than Snapchat in this sample.")
    pipeline = _setup_pipeline(tmp_path, stub)

    table, res = pipeline.compare_apps(["Instagram", "Snapchat"])
    assert list(table.columns) == ["Instagram", "Snapchat"]
    assert "Rating" in table.index
    assert res.error is None
    assert len(res.sources) == 2
