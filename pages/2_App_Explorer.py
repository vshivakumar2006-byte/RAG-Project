"""Interactive App Explorer page for browsing and filtering the Play Store dataset."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui_components import (
    get_processed_df,
    render_kpi_card,
    render_missing_dataset_banner,
    render_page_header,
    setup_page,
)
from src.utils import (
    escape_html,
    format_installs,
    format_number,
    format_price,
    format_rating,
    format_size_mb,
)

setup_page("App Explorer", "🔍")
render_page_header(
    "App Explorer",
    "Browse, search, filter, and sort every cleaned application record in the dataset.",
)

df = get_processed_df()
if df is None or df.empty:
    render_missing_dataset_banner()
    st.stop()

# Filter bar
f1, f2, f3, f4 = st.columns([2, 1.3, 1, 1])
with f1:
    search_text = st.text_input(
        "Search by app name or genre",
        placeholder="e.g., WhatsApp, Photoshop, Duolingo...",
    )
with f2:
    all_cats = ["ALL"] + sorted(df["category_clean"].dropna().unique().tolist())
    preset_cat = st.session_state.pop("explorer_category", "ALL")
    default_idx = all_cats.index(preset_cat) if preset_cat in all_cats else 0
    selected_cat = st.selectbox(
        "Category",
        options=all_cats,
        index=default_idx,
        format_func=lambda x: "All Categories" if x == "ALL" else x.replace("_", " ").title(),
    )
with f3:
    app_type = st.selectbox("Pricing", options=["All", "Free", "Paid"])
with f4:
    content_opts = ["All"] + sorted(df["content_rating_clean"].dropna().unique().tolist())
    content_filter = st.selectbox("Content Rating", options=content_opts)

s1, s2, s3 = st.columns([1.4, 1.4, 1.2])
with s1:
    min_rating, max_rating = st.slider("Rating range", 1.0, 5.0, (1.0, 5.0), step=0.1)
    include_unrated = st.checkbox("Include unrated apps", value=(min_rating == 1.0 and max_rating == 5.0))
with s2:
    sort_choice = st.selectbox(
        "Sort by",
        options=[
            "Most Installed",
            "Most Reviewed",
            "Highest Rated",
            "Highest Price",
            "Lowest Price",
            "App Name (A–Z)",
        ],
    )
with s3:
    max_rows = st.selectbox("Rows to display", options=[25, 50, 100, 250], index=1)

# Apply filters in Pandas
filtered = df.copy()
if search_text.strip():
    term = search_text.strip().lower()
    mask = (
        filtered["app_clean"].fillna("").str.lower().str.contains(term, regex=False)
        | filtered["genres_clean"].fillna("").str.lower().str.contains(term, regex=False)
        | filtered["category_clean"].fillna("").str.lower().str.contains(term, regex=False)
    )
    filtered = filtered[mask]

if selected_cat != "ALL":
    filtered = filtered[filtered["category_clean"] == selected_cat]

if app_type != "All":
    filtered = filtered[filtered["type_clean"] == app_type]

if content_filter != "All":
    filtered = filtered[filtered["content_rating_clean"] == content_filter]

if include_unrated:
    filtered = filtered[
        filtered["rating_clean"].isna()
        | ((filtered["rating_clean"] >= min_rating) & (filtered["rating_clean"] <= max_rating))
    ]
else:
    filtered = filtered[
        filtered["rating_clean"].notna()
        & (filtered["rating_clean"] >= min_rating)
        & (filtered["rating_clean"] <= max_rating)
    ]

# Sort mapping
sort_map = {
    "Most Installed": (["installs_clean", "reviews_clean"], [False, False]),
    "Most Reviewed": (["reviews_clean", "installs_clean"], [False, False]),
    "Highest Rated": (["rating_clean", "reviews_clean"], [False, False]),
    "Highest Price": (["price_clean", "reviews_clean"], [False, False]),
    "Lowest Price": (["price_clean", "installs_clean"], [True, False]),
    "App Name (A–Z)": (["app_clean"], [True]),
}
sort_cols, sort_asc = sort_map[sort_choice]
filtered = filtered.sort_values(by=sort_cols, ascending=sort_asc, na_position="last")

# Summary strip
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Matching Apps", f"{len(filtered):,}", f"of {len(df):,} total")
with k2:
    avg_r = filtered["rating_clean"].mean()
    render_kpi_card("Avg Rating", f"{avg_r:.2f} ★" if pd.notna(avg_r) else "N/A", "Within selection")
with k3:
    free_c = int((filtered["type_clean"] == "Free").sum())
    render_kpi_card("Free Apps", f"{free_c:,}", f"{(free_c/len(filtered)*100) if len(filtered) else 0:.1f}% of match")
with k4:
    med_inst = filtered["installs_clean"].median()
    render_kpi_card("Median Installs", format_installs(med_inst), "Selection midpoint")

st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

if filtered.empty:
    st.info("No applications match your current filter settings.")
    st.stop()

# Display table
display_df = filtered.head(max_rows)[
    [
        "app_clean",
        "category_clean",
        "rating_clean",
        "reviews_clean",
        "installs_clean",
        "type_clean",
        "price_clean",
        "size_mb",
        "content_rating_clean",
        "last_updated_clean",
    ]
].copy()
display_df.columns = [
    "App Name",
    "Category",
    "Rating",
    "Reviews",
    "Installs",
    "Type",
    "Price (USD)",
    "Size (MB)",
    "Content Rating",
    "Last Updated",
]
display_df["Category"] = display_df["Category"].fillna("Unknown").str.replace("_", " ").str.title()

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Rating": st.column_config.NumberColumn(format="%.1f ★"),
        "Reviews": st.column_config.NumberColumn(format="%d"),
        "Installs": st.column_config.NumberColumn(format="%d"),
        "Price (USD)": st.column_config.NumberColumn(format="$%.2f"),
        "Size (MB)": st.column_config.NumberColumn(format="%.1f"),
    },
)

# Detailed inspector for a chosen app
st.markdown("### Inspect Application Details")
app_options = filtered.head(200)["app_clean"].tolist()
chosen_name = st.selectbox("Select an app to view full record", options=app_options)
if chosen_name:
    row = filtered[filtered["app_clean"] == chosen_name].iloc[0]
    d1, d2 = st.columns([1.4, 1])
    with d1:
        st.markdown(
            f"""
            <div class="ps-card">
                <h3 style="font-size:1.3rem;">{escape_html(row['app_clean'])}</h3>
                <div style="margin:0.35rem 0 0.75rem 0;">
                    <span class="ps-pill ps-pill-indigo">{escape_html(str(row['category_clean']).replace('_', ' ').title())}</span>
                    <span class="ps-pill {'ps-pill-green' if row['type_clean'] == 'Free' else 'ps-pill-amber'}">{escape_html(format_price(row['price_clean'], row['type_clean']))}</span>
                    <span class="ps-pill">{escape_html(row['content_rating_clean'])}</span>
                </div>
                <div style="color:#CBD5E1; font-size:0.9rem; line-height:1.75;">
                    ⭐ <b>Rating:</b> {escape_html(format_rating(row['rating_clean']))}<br/>
                    💬 <b>Reviews:</b> {escape_html(format_number(row['reviews_clean']))}<br/>
                    📥 <b>Installs:</b> {escape_html(format_installs(row['installs_clean']))}<br/>
                    📦 <b>Size:</b> {escape_html(format_size_mb(row['size_mb']))}<br/>
                    🏷️ <b>Genres:</b> {escape_html(str(row['genres_clean']).replace(';', ', '))}<br/>
                    🤖 <b>Android Version:</b> {escape_html(row['android_ver_clean'])}<br/>
                    🔄 <b>Current Version:</b> {escape_html(row['current_ver_clean'])}<br/>
                    📅 <b>Last Updated:</b> {escape_html(row['last_updated_clean'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"Ask AI about {chosen_name} →", type="primary"):
            st.session_state["pending_chat_prompt"] = (
                f"Tell me everything available in the dataset about {chosen_name}."
            )
            st.switch_page("pages/1_AI_Chatbot.py")
    with d2:
        st.markdown("**RAG Document Representation**")
        st.text_area(
            "Indexed text",
            value=str(row.get("rag_document", "")),
            height=290,
            disabled=True,
            label_visibility="collapsed",
        )
