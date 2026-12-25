"""Side-by-side App Comparison page with structured table, charts, and AI analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import DARK_LAYOUT, PALETTE
from src.rag_pipeline import build_comparison_dataframe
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

setup_page("App Comparison", "⚖️")
render_page_header(
    "App Comparison",
    "Compare two or more Google Play Store applications side-by-side using real dataset records and AI analysis.",
)

df = get_processed_df()
if df is None or df.empty:
    render_missing_dataset_banner()
    st.stop()

try:
    vec_count = get_vector_db().count()
except Exception:
    vec_count = 0

all_app_names = df["app_clean"].dropna().drop_duplicates().tolist()

# Sensible defaults only if present in the actual dataset
default_selection = [
    candidate
    for candidate in ("Instagram", "Snapchat")
    if candidate in all_app_names
]

col_sel, col_custom = st.columns([2.2, 1.3])
with col_sel:
    selected_apps = st.multiselect(
        "Select 2 to 5 applications from the dataset",
        options=all_app_names,
        default=default_selection,
        max_selections=5,
        placeholder="Search app names (e.g., Instagram, Snapchat, WhatsApp)...",
    )
with col_custom:
    custom_text = st.text_input(
        "Or type comma-separated names",
        placeholder="e.g., Instagram, Snapchat, TikTok",
    )

final_names = list(selected_apps)
if custom_text.strip():
    for part in custom_text.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in final_names:
            final_names.append(cleaned)
final_names = final_names[:5]

b1, b2 = st.columns([1.4, 3])
with b1:
    compare_btn = st.button("Compare Applications", type="primary", use_container_width=True)
with b2:
    run_llm = st.checkbox("Generate AI side-by-side analysis (requires LLM API key)", value=True)

if compare_btn or (len(final_names) >= 2 and "comparison_auto_ran" not in st.session_state and vec_count > 0):
    st.session_state["comparison_auto_ran"] = True
    if len(final_names) < 2:
        st.warning("Please select or enter at least two applications to compare.")
        st.stop()

    if vec_count == 0:
        st.warning("Vector index is empty. Please build the index in **Dataset Management** first.")
        st.stop()

    if run_llm:
        provider_ov, model_ov, key_ov = get_active_llm_override()
        with st.spinner("Comparing selected applications and generating grounded analysis..."):
            comp_df, rag_result = get_rag_pipeline().compare_apps(
                app_names=final_names,
                provider_name=provider_ov,
                model_name=model_ov,
                api_key_override=key_ov,
            )
        sources = rag_result.sources
    else:
        sources = get_retriever().find_apps_by_name(final_names, top_k_per_app=1)
        comp_df = build_comparison_dataframe(sources)
        rag_result = None

    if comp_df.empty:
        st.info("Could not find matching records for the requested application names.")
        st.stop()

    st.markdown("### Side-by-Side Comparison Table")
    st.dataframe(comp_df, use_container_width=True)

    # Visual comparison charts
    if len(sources) >= 2:
        chart_rows = []
        for s in sources:
            m = s.metadata
            chart_rows.append(
                {
                    "App": s.app_name,
                    "Rating": float(m["rating"]) if m.get("rating") is not None else 0.0,
                    "Reviews": int(m["reviews"]) if m.get("reviews") is not None else 0,
                    "Installs": int(m["installs"]) if m.get("installs") is not None else 0,
                }
            )
        cdf = pd.DataFrame(chart_rows)
        c1, c2 = st.columns(2)
        with c1:
            fig_r = px.bar(
                cdf, x="App", y="Rating", color="App", text="Rating", color_discrete_sequence=PALETTE
            )
            fig_r.update_layout(**DARK_LAYOUT, title="Rating Comparison (out of 5)", showlegend=False, height=340)
            fig_r.update_yaxes(range=[0, 5.4])
            st.plotly_chart(fig_r, use_container_width=True)

        with c2:
            fig_i = px.bar(
                cdf, x="App", y="Reviews", color="App", text_auto=".2s", color_discrete_sequence=PALETTE
            )
            fig_i.update_layout(**DARK_LAYOUT, title="Review Count Comparison", showlegend=False, height=340)
            st.plotly_chart(fig_i, use_container_width=True)

    if rag_result is not None:
        st.markdown("### AI Comparison Analysis")
        if rag_result.error:
            st.error(rag_result.answer)
            st.caption("The structured comparison table above is computed directly from the real dataset even without an LLM key.")
        else:
            st.markdown(rag_result.answer)
            if rag_result.provider_name:
                st.caption(f"Generated by {rag_result.provider_name} ({rag_result.model_name}) in {rag_result.latency_ms:.0f} ms")

    render_source_cards(sources, expanded=False, title="Matched Dataset Records")
