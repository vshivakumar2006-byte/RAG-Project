"""Conversational RAG Chatbot page for PlayStore AI."""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.ui_components import (
    get_active_llm_override,
    get_processed_df,
    get_rag_pipeline,
    get_retriever,
    get_vector_db,
    render_missing_dataset_banner,
    render_page_header,
    render_source_cards,
    setup_page,
)
from src.utils import escape_html

setup_page("AI Chatbot", "💬")
render_page_header(
    "AI Chatbot",
    "Ask natural-language questions about Google Play Store apps. Supports multi-turn follow-ups and source transparency.",
)

df = get_processed_df()
try:
    vec_count = get_vector_db().count()
except Exception:
    vec_count = 0

if df is None or df.empty:
    render_missing_dataset_banner()
    st.stop()

if vec_count == 0:
    st.warning(
        "The ChromaDB vector index is empty. Open **Dataset Management** and click **Build / Sync Vector Index** first."
    )
    if st.button("Go to Dataset Management →", type="primary"):
        st.switch_page("pages/6_Dataset_Management.py")
    st.stop()

settings = get_settings()

# Sidebar retrieval controls
with st.sidebar:
    st.markdown("---")
    st.markdown("### Retrieval Settings")
    top_k = st.slider("Top K results", min_value=1, max_value=15, value=settings.default_top_k, step=1)
    sim_threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=0.80,
        value=min(max(settings.similarity_threshold, 0.0), 0.80),
        step=0.05,
    )
    use_hybrid = st.toggle("Hybrid Search (Semantic + BM25)", value=True)
    use_reranking = st.toggle("Enable Reranking", value=True)

    categories = sorted(get_retriever().available_categories)
    selected_cat = st.selectbox("Category filter", options=["ALL"] + categories, index=0)
    selected_type = st.selectbox("Pricing filter", options=["All", "Free", "Paid"], index=0)
    min_rating = st.slider("Minimum rating", min_value=0.0, max_value=5.0, value=0.0, step=0.1)

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state["chat_messages"] = []
        st.session_state["last_retrieved_sources"] = []
        st.rerun()

# Initialize session chat state
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
if "last_retrieved_sources" not in st.session_state:
    st.session_state["last_retrieved_sources"] = []

# Suggested prompts when chat is fresh
suggested_prompts = [
    "Find the best photography apps",
    "Show highly rated educational apps",
    "Find free productivity applications",
    "Find the best gaming apps",
    "Which ones are free?",
    "Compare Instagram and Snapchat",
    "Recommend apps for fitness",
    "How many apps are free vs paid in the dataset?",
]

if not st.session_state["chat_messages"]:
    st.markdown("#### Suggested Prompts")
    row1 = st.columns(4)
    row2 = st.columns(4)
    for col, prompt in zip(row1 + row2, suggested_prompts):
        if col.button(prompt, key=f"sug_{prompt}", use_container_width=True):
            st.session_state["pending_chat_prompt"] = prompt
            st.rerun()

# Render existing conversation history
for msg_idx, msg in enumerate(st.session_state["chat_messages"]):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            meta = msg.get("meta") or {}
            badges: list[str] = []
            if meta.get("retrieval_mode"):
                badges.append(f"Mode: {meta['retrieval_mode']}")
            if meta.get("provider_name") and meta.get("model_name"):
                badges.append(f"{meta['provider_name']} ({meta['model_name']})")
            if meta.get("latency_ms"):
                badges.append(f"{meta['latency_ms']:.0f} ms")
            if meta.get("applied_filters"):
                filter_str = ", ".join(f"{k}={v}" for k, v in meta["applied_filters"].items())
                badges.append(f"Filters: {filter_str}")
            if meta.get("dataset_stats_included"):
                badges.append("Exact Pandas stats")
            if badges:
                badge_html = " ".join(f'<span class="ps-pill ps-pill-indigo">{escape_html(b)}</span>' for b in badges)
                st.markdown(f"<div style='margin-top:0.4rem;'>{badge_html}</div>", unsafe_allow_html=True)

            if meta.get("error"):
                st.caption("Tip: You can configure your Gemini or OpenAI API key in `.env` or temporarily under **Dataset Management → LLM API Settings**.")

            sources = msg.get("sources") or []
            if sources:
                render_source_cards(sources, expanded=False)

# Handle user input (either from chat box or queued quick prompt)
user_prompt = st.chat_input("Ask about apps, ratings, categories, comparisons, or follow up on results...")
if not user_prompt and st.session_state.get("pending_chat_prompt"):
    user_prompt = st.session_state.pop("pending_chat_prompt")

if user_prompt:
    st.session_state["chat_messages"].append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    explicit_filters = {}
    if selected_cat != "ALL":
        explicit_filters["category"] = selected_cat
    if selected_type != "All":
        explicit_filters["type"] = selected_type
    if min_rating > 0:
        explicit_filters["min_rating"] = min_rating

    provider_ov, model_ov, key_ov = get_active_llm_override()
    rag = get_rag_pipeline()

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant Play Store records and generating grounded answer..."):
            result = rag.answer(
                question=user_prompt,
                top_k=top_k,
                similarity_threshold=sim_threshold,
                filters=explicit_filters or None,
                use_hybrid=use_hybrid,
                use_reranking=use_reranking,
                chat_history=st.session_state["chat_messages"][:-1],
                previous_sources=st.session_state.get("last_retrieved_sources", []),
                provider_name=provider_ov,
                model_name=model_ov,
                api_key_override=key_ov,
            )

        if result.error:
            st.error(result.answer)
        else:
            st.markdown(result.answer)

        meta_info = {
            "retrieval_mode": result.retrieval_mode,
            "provider_name": result.provider_name,
            "model_name": result.model_name,
            "latency_ms": result.latency_ms,
            "applied_filters": result.applied_filters,
            "dataset_stats_included": result.dataset_stats_included,
            "error": result.error,
        }

        badges = []
        if meta_info["retrieval_mode"]:
            badges.append(f"Mode: {meta_info['retrieval_mode']}")
        if meta_info["provider_name"] and meta_info["model_name"]:
            badges.append(f"{meta_info['provider_name']} ({meta_info['model_name']})")
        if meta_info["latency_ms"]:
            badges.append(f"{meta_info['latency_ms']:.0f} ms")
        if meta_info["applied_filters"]:
            filter_str = ", ".join(f"{k}={v}" for k, v in meta_info["applied_filters"].items())
            badges.append(f"Filters: {filter_str}")
        if meta_info["dataset_stats_included"]:
            badges.append("Exact Pandas stats")
        if badges:
            badge_html = " ".join(f'<span class="ps-pill ps-pill-indigo">{escape_html(b)}</span>' for b in badges)
            st.markdown(f"<div style='margin-top:0.4rem;'>{badge_html}</div>", unsafe_allow_html=True)

        if result.sources:
            render_source_cards(result.sources, expanded=True)
            st.session_state["last_retrieved_sources"] = result.sources

    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": result.answer,
            "sources": result.sources,
            "meta": meta_info,
        }
    )
