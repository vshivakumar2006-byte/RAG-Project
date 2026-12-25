"""Shared Streamlit UI styling, cached resource loaders, and reusable widgets."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import get_settings
from src.embeddings import EmbeddingManager
from src.llm_provider import get_llm_status
from src.preprocessing import load_processed_dataset
from src.rag_pipeline import PlayStoreRAGPipeline
from src.recommendations import RecommendationEngine
from src.retriever import HybridRetriever, RetrievedApp
from src.utils import (
    escape_html,
    format_installs,
    format_number,
    format_price,
    format_rating,
    format_size_mb,
)
from src.vector_database import PlayStoreVectorDB

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Main subtle radial gradient canvas */
.stApp {
    background: radial-gradient(circle at 12% 10%, rgba(99, 102, 241, 0.10), transparent 35%),
                radial-gradient(circle at 88% 8%, rgba(34, 211, 238, 0.08), transparent 32%),
                #0B0F19;
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background: #0F1523;
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

/* Hero container */
.ps-hero {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.16) 0%, rgba(19, 25, 38, 0.92) 55%, rgba(34, 211, 238, 0.12) 100%);
    border: 1px solid rgba(99, 102, 241, 0.28);
    border-radius: 18px;
    padding: 2rem 2.2rem;
    margin-bottom: 1.5rem;
}
.ps-badge {
    display: inline-block;
    background: rgba(99, 102, 241, 0.20);
    border: 1px solid rgba(129, 140, 248, 0.40);
    color: #C7D2FE;
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.85rem;
}
.ps-hero h1 {
    margin: 0 0 0.5rem 0;
    font-size: 2.25rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    background: linear-gradient(90deg, #FFFFFF 0%, #C7D2FE 55%, #67E8F9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.ps-hero p {
    margin: 0;
    color: #CBD5E1;
    font-size: 1.02rem;
    max-width: 760px;
    line-height: 1.55;
}

/* KPI Card */
.ps-kpi {
    background: rgba(19, 25, 38, 0.86);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    height: 100%;
    transition: border-color 0.18s ease, transform 0.18s ease;
}
.ps-kpi:hover {
    border-color: rgba(99, 102, 241, 0.48);
    transform: translateY(-1px);
}
.ps-kpi-label {
    color: #94A3B8;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.ps-kpi-value {
    color: #F8FAFC;
    font-size: 1.75rem;
    font-weight: 700;
    margin: 0.25rem 0 0.15rem 0;
    line-height: 1.15;
}
.ps-kpi-sub {
    color: #64748B;
    font-size: 0.78rem;
}

/* Navigation / Feature Card */
.ps-card {
    background: rgba(19, 25, 38, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
    margin-bottom: 0.85rem;
}
.ps-card h3 {
    margin: 0 0 0.35rem 0;
    font-size: 1.04rem;
    font-weight: 700;
    color: #F1F5F9;
}
.ps-card p {
    margin: 0;
    font-size: 0.87rem;
    color: #94A3B8;
    line-height: 1.48;
}

/* Source Card */
.ps-source-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(99, 102, 241, 0.24);
    border-left: 3px solid #6366F1;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
}
.ps-source-title {
    font-weight: 700;
    color: #F8FAFC;
    font-size: 0.96rem;
    margin-bottom: 0.25rem;
}
.ps-pill {
    display: inline-block;
    background: rgba(34, 211, 238, 0.12);
    border: 1px solid rgba(34, 211, 238, 0.28);
    color: #67E8F9;
    padding: 0.12rem 0.52rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    margin-right: 0.35rem;
    margin-top: 0.25rem;
}
.ps-pill-indigo {
    background: rgba(99, 102, 241, 0.14);
    border-color: rgba(99, 102, 241, 0.32);
    color: #C7D2FE;
}
.ps-pill-green {
    background: rgba(16, 185, 129, 0.14);
    border-color: rgba(16, 185, 129, 0.32);
    color: #6EE7B7;
}
.ps-pill-amber {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.32);
    color: #FCD34D;
}
.ps-source-meta {
    color: #CBD5E1;
    font-size: 0.82rem;
    margin-top: 0.35rem;
}

/* Status indicator */
.ps-status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}
.ps-dot-ok { background: #10B981; box-shadow: 0 0 8px rgba(16,185,129,0.65); }
.ps-dot-warn { background: #F59E0B; box-shadow: 0 0 8px rgba(245,158,11,0.55); }
.ps-dot-err { background: #EF4444; box-shadow: 0 0 8px rgba(239,68,68,0.55); }

/* Rounded buttons & inputs */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: all 0.16s ease;
}
div[data-testid="stChatMessage"] {
    background: rgba(19, 25, 38, 0.60);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 14px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
}
.ps-page-header {
    margin-bottom: 1.25rem;
}
.ps-page-header h1 {
    font-size: 1.9rem;
    font-weight: 800;
    margin: 0 0 0.25rem 0;
    color: #F8FAFC;
    letter-spacing: -0.02em;
}
.ps-page-header p {
    margin: 0;
    color: #94A3B8;
    font-size: 0.95rem;
}
</style>
"""


def setup_page(page_title: str, page_icon: str = "📱") -> None:
    """Apply consistent page config, dark SaaS theme, and sidebar status widget."""
    st.set_page_config(
        page_title=f"{page_title} | PlayStore AI",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_sidebar_brand()


@st.cache_resource(show_spinner=False)
def get_embedding_manager() -> EmbeddingManager:
    return EmbeddingManager()


@st.cache_resource(show_spinner=False)
def get_vector_db() -> PlayStoreVectorDB:
    return PlayStoreVectorDB()


@st.cache_resource(show_spinner=False)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(
        vector_db=get_vector_db(),
        embedding_manager=get_embedding_manager(),
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_processed_df() -> pd.DataFrame | None:
    df, _ = load_processed_dataset()
    return df


@st.cache_data(ttl=300, show_spinner=False)
def get_preprocessing_report() -> dict[str, Any] | None:
    _, report = load_processed_dataset()
    return report


def get_rag_pipeline() -> PlayStoreRAGPipeline:
    return PlayStoreRAGPipeline(
        retriever=get_retriever(),
        apps_df=get_processed_df(),
    )


def get_recommendation_engine() -> RecommendationEngine:
    return RecommendationEngine(
        retriever=get_retriever(),
        rag_pipeline=get_rag_pipeline(),
    )


def clear_all_caches() -> None:
    """Invalidate cached dataset and BM25 state after dataset/index updates."""
    get_processed_df.clear()
    get_preprocessing_report.clear()
    try:
        get_retriever().refresh_keyword_index(force=True)
    except Exception:
        pass


def get_active_llm_override() -> tuple[str | None, str | None, str | None]:
    """Return session-level LLM provider/model/key overrides (never persisted to disk)."""
    provider = st.session_state.get("llm_provider_override")
    model = st.session_state.get("llm_model_override")
    api_key = st.session_state.get("llm_api_key_override")
    return provider, model, api_key


def render_sidebar_brand() -> None:
    """Render sidebar header and live system health indicators."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 1rem 0; border-bottom: 1px solid rgba(148,163,184,0.12); margin-bottom: 0.9rem;">
                <div style="font-size: 1.25rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em;">
                    ⚡ PlayStore <span style="color:#818CF8;">AI</span>
                </div>
                <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 2px;">
                    RAG App Intelligence System
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Compact status readout
        df = get_processed_df()
        try:
            vec_count = get_vector_db().count()
        except Exception:
            vec_count = 0

        provider_override = st.session_state.get("llm_provider_override")
        key_override = st.session_state.get("llm_api_key_override")
        env_ok, env_label, env_model = get_llm_status(provider_override)
        llm_ok = bool(key_override) or env_ok
        active_model = st.session_state.get("llm_model_override") or env_model

        ds_dot = "ps-dot-ok" if df is not None and len(df) > 0 else "ps-dot-warn"
        vs_dot = "ps-dot-ok" if vec_count > 0 else "ps-dot-warn"
        llm_dot = "ps-dot-ok" if llm_ok else "ps-dot-err"

        ds_text = f"{len(df):,} apps" if df is not None and len(df) > 0 else "Not loaded"
        vs_text = f"{vec_count:,} vectors" if vec_count > 0 else "Not built"
        llm_text = f"{env_label} ready" if llm_ok else "API key missing"

        st.markdown(
            f"""
            <div style="background:rgba(19,25,38,0.8); border:1px solid rgba(148,163,184,0.12); border-radius:12px; padding:0.75rem 0.9rem; font-size:0.8rem; color:#CBD5E1;">
                <div style="font-weight:700; color:#94A3B8; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.45rem;">System Status</div>
                <div style="margin-bottom:0.28rem;"><span class="ps-status-dot {ds_dot}"></span>Dataset: <b>{escape_html(ds_text)}</b></div>
                <div style="margin-bottom:0.28rem;"><span class="ps-status-dot {vs_dot}"></span>ChromaDB: <b>{escape_html(vs_text)}</b></div>
                <div><span class="ps-status-dot {llm_dot}"></span>LLM: <b>{escape_html(llm_text)}</b></div>
                <div style="color:#64748B; font-size:0.72rem; margin-top:0.28rem;">Model: {escape_html(active_model)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        settings = get_settings()
        st.caption(f"Embeddings: `{settings.embedding_model.split('/')[-1]}`")


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ps-page-header">
            <h1>{escape_html(title)}</h1>
            <p>{escape_html(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="ps-kpi">
            <div class="ps-kpi-label">{escape_html(label)}</div>
            <div class="ps-kpi-value">{escape_html(value)}</div>
            <div class="ps-kpi-sub">{escape_html(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_dataset_banner() -> None:
    st.warning(
        "**No processed dataset found yet.** Go to **Dataset Management** to download "
        "`googleplaystore.csv` via the Kaggle API or upload your CSV file manually, then build the vector index."
    )
    if st.button("Open Dataset Management →", type="primary"):
        st.switch_page("pages/6_Dataset_Management.py")


def render_source_cards(sources: list[RetrievedApp], expanded: bool = False, title: str = "Retrieved Sources & Evidence") -> None:
    """Render transparent, expandable source evidence cards for a RAG response."""
    if not sources:
        return
    with st.expander(f"🔎 {title} ({len(sources)} app record{'s' if len(sources) != 1 else ''})", expanded=expanded):
        for idx, src in enumerate(sources, start=1):
            m = src.metadata
            cat_pretty = str(m.get("category", "Unknown")).replace("_", " ").title()
            rating_str = format_rating(m.get("rating"))
            reviews_str = format_number(m.get("reviews"))
            installs_str = format_installs(m.get("installs"))
            price_str = format_price(m.get("price"), m.get("type"))
            size_str = format_size_mb(m.get("size_mb"))
            content_rating = m.get("content_rating", "Not available")
            app_type = m.get("type", "Unknown")
            type_pill_cls = "ps-pill-green" if str(app_type).lower() == "free" else "ps-pill-amber"

            score_badge = f"Similarity: {src.semantic_score:.3f}"
            kw_badge = f"BM25: {src.keyword_score:.2f}" if src.keyword_score > 0 else ""

            st.markdown(
                f"""
                <div class="ps-source-card">
                    <div class="ps-source-title">{idx}. {escape_html(src.app_name)}</div>
                    <div>
                        <span class="ps-pill ps-pill-indigo">{escape_html(cat_pretty)}</span>
                        <span class="ps-pill {type_pill_cls}">{escape_html(price_str)}</span>
                        <span class="ps-pill">{escape_html(score_badge)}</span>
                        {f'<span class="ps-pill">{escape_html(kw_badge)}</span>' if kw_badge else ''}
                    </div>
                    <div class="ps-source-meta">
                        ⭐ <b>{escape_html(rating_str)}</b> &nbsp;|&nbsp;
                        💬 {escape_html(reviews_str)} reviews &nbsp;|&nbsp;
                        📥 {escape_html(installs_str)} installs &nbsp;|&nbsp;
                        📦 {escape_html(size_str)} &nbsp;|&nbsp;
                        🛡️ {escape_html(content_rating)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.popover(f"View raw document #{idx}", use_container_width=False):
                st.text(src.document)
