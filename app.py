"""PlayStore AI - Home Dashboard."""

from __future__ import annotations

import streamlit as st

from src.analytics import compute_kpis
from src.ui_components import (
    get_processed_df,
    get_vector_db,
    render_kpi_card,
    render_missing_dataset_banner,
    setup_page,
)
from src.utils import escape_html, format_number

setup_page("Home Dashboard", "⚡")

# Hero Banner
st.markdown(
    """
    <div class="ps-hero">
        <div class="ps-badge">Retrieval-Augmented Generation • ChromaDB • Gemini</div>
        <h1>PlayStore AI</h1>
        <p>
            Ask natural-language questions, compare Android apps side-by-side, discover personalized
            recommendations, and explore interactive market analytics — every answer strictly grounded
            in the real Google Play Store dataset with full source transparency.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

df = get_processed_df()
try:
    vec_count = get_vector_db().count()
except Exception:
    vec_count = 0

if df is None or df.empty:
    render_missing_dataset_banner()
else:
    kpis = compute_kpis(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Applications", f"{kpis['total_apps']:,}", "Cleaned unique records")
    with c2:
        render_kpi_card("Categories", f"{kpis['total_categories']}", "App Store verticals")
    with c3:
        render_kpi_card("Avg Rating", f"{kpis['avg_rating']:.2f} ★", f"{kpis['rated_apps']:,} rated apps")
    with c4:
        render_kpi_card("Free Apps", f"{kpis['free_pct']:.1f}%", f"{kpis['free_count']:,} free / {kpis['paid_count']:,} paid")
    with c5:
        render_kpi_card("Vector Index", f"{vec_count:,}", "Indexed in ChromaDB")

    st.markdown("<div style='height:1.15rem;'></div>", unsafe_allow_html=True)

    # Quick Search Bar -> Sends query directly to AI Chatbot
    st.markdown("### Ask PlayStore AI")
    qs_col, btn_col = st.columns([5, 1])
    with qs_col:
        quick_query = st.text_input(
            "Quick search",
            placeholder="e.g., Find the best free photography apps with rating above 4.5...",
            label_visibility="collapsed",
        )
    with btn_col:
        ask_clicked = st.button("Ask AI →", type="primary", use_container_width=True)

    if ask_clicked and quick_query.strip():
        st.session_state["pending_chat_prompt"] = quick_query.strip()
        st.switch_page("pages/1_AI_Chatbot.py")

    # Quick prompt pills
    sample_qs = [
        "Find the best photography apps",
        "Compare Instagram and Snapchat",
        "Show free productivity applications",
        "Recommend apps for learning programming",
        "What is the average rating and free vs paid split?",
    ]
    pill_cols = st.columns(len(sample_qs))
    for col, q in zip(pill_cols, sample_qs):
        if col.button(q, use_container_width=True, key=f"home_q_{q}"):
            st.session_state["pending_chat_prompt"] = q
            st.switch_page("pages/1_AI_Chatbot.py")

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    # Recent Questions + Popular Categories
    left_col, right_col = st.columns([1.2, 1])
    with left_col:
        st.markdown("### Popular Categories")
        top_cats = df["category_clean"].value_counts().head(10)
        cat_rows = st.columns(2)
        for idx, (cat, count) in enumerate(top_cats.items()):
            pretty = str(cat).replace("_", " ").title()
            target_col = cat_rows[idx % 2]
            if target_col.button(f"{pretty}  •  {count:,} apps", use_container_width=True, key=f"cat_btn_{cat}"):
                st.session_state["explorer_category"] = cat
                st.switch_page("pages/2_App_Explorer.py")

    with right_col:
        st.markdown("### Recent Questions")
        recent_qs = [
            msg["content"]
            for msg in st.session_state.get("chat_messages", [])
            if msg.get("role") == "user"
        ][-5:][::-1]
        if recent_qs:
            for i, rq in enumerate(recent_qs):
                if st.button(f"↩ {rq[:68]}", key=f"recent_{i}", use_container_width=True):
                    st.session_state["pending_chat_prompt"] = rq
                    st.switch_page("pages/1_AI_Chatbot.py")
        else:
            st.markdown(
                """
                <div class="ps-card">
                    <h3>No questions asked yet</h3>
                    <p>Start a conversation in the <b>AI Chatbot</b> or click any suggested prompt above to explore grounded insights.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"Total user reviews across dataset: **{format_number(kpis['total_reviews'])}**")

st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

# Navigation Feature Cards
st.markdown("### Explore PlayStore AI")
nav_items = [
    ("💬 AI Chatbot", "Multi-turn conversational RAG assistant with context-aware follow-ups and source citations.", "pages/1_AI_Chatbot.py"),
    ("🔍 App Explorer", "Filter, search, and sort every cleaned Play Store app by category, rating, pricing, and installs.", "pages/2_App_Explorer.py"),
    ("⚖️ App Comparison", "Compare two or more apps side-by-side in a structured table with AI-generated analysis.", "pages/3_App_Comparison.py"),
    ("🎯 AI Recommendations", "Get personalized app recommendations with evidence-backed explanations from real records.", "pages/4_AI_Recommendations.py"),
    ("📊 Dataset Analytics", "Interactive Plotly charts computed directly in Pandas for accurate market statistics.", "pages/5_Dataset_Analytics.py"),
    ("🗄️ Dataset Management", "Download via Kaggle API, upload CSVs, inspect schemas, and build/rebuild ChromaDB.", "pages/6_Dataset_Management.py"),
]

row1 = st.columns(3)
row2 = st.columns(3)
for col, (title, desc, target) in zip(row1 + row2, nav_items):
    with col:
        st.markdown(
            f"""
            <div class="ps-card">
                <h3>{escape_html(title)}</h3>
                <p>{escape_html(desc)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"Open {title.split(' ', 1)[1]} →", key=f"nav_{target}", use_container_width=True):
            st.switch_page(target)
