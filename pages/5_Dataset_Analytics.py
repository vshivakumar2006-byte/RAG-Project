"""Interactive Dataset Analytics dashboard computed strictly with Pandas & Plotly."""

from __future__ import annotations

import streamlit as st

from src.analytics import (
    chart_avg_rating_by_category,
    chart_category_distribution,
    chart_content_rating_distribution,
    chart_free_vs_paid,
    chart_most_installed,
    chart_price_distribution,
    chart_rating_distribution,
    chart_rating_vs_installs,
    compute_kpis,
    get_most_installed_apps,
    get_top_rated_apps,
)
from src.ui_components import (
    get_processed_df,
    render_kpi_card,
    render_missing_dataset_banner,
    render_page_header,
    setup_page,
)
from src.utils import format_number

setup_page("Dataset Analytics", "📊")
render_page_header(
    "Dataset Analytics",
    "Interactive Plotly dashboards calculated directly in Pandas for exact, verifiable dataset statistics.",
)

df = get_processed_df()
if df is None or df.empty:
    render_missing_dataset_banner()
    st.stop()

# Optional category filter scope
all_cats = ["ALL"] + sorted(df["category_clean"].dropna().unique().tolist())
scope_col, rev_col = st.columns([2, 1.2])
with scope_col:
    scope_cat = st.selectbox(
        "Filter analytics scope",
        options=all_cats,
        format_func=lambda x: "Entire Dataset (All Categories)" if x == "ALL" else x.replace("_", " ").title(),
    )
with rev_col:
    min_rev_top = st.number_input("Min reviews for Top-Rated table", min_value=0, max_value=1_000_000, value=10_000, step=5_000)

view_df = df if scope_cat == "ALL" else df[df["category_clean"] == scope_cat].copy()
kpis = compute_kpis(view_df)

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Total Apps", f"{kpis['total_apps']:,}", "Cleaned unique records")
with k2:
    render_kpi_card("Categories", f"{kpis['total_categories']}", "Distinct verticals")
with k3:
    render_kpi_card("Average Rating", f"{kpis['avg_rating']:.2f} ★", f"Median: {kpis['median_rating']:.2f}")
with k4:
    render_kpi_card("Free vs Paid", f"{kpis['free_pct']:.1f}% Free", f"{kpis['paid_count']:,} paid apps")
with k5:
    render_kpi_card("Avg Paid Price", f"${kpis['avg_paid_price']:.2f}", f"{format_number(kpis['total_reviews'])} total reviews")

st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Ratings & Installs", "Pricing & Content", "Leaderboards"])

with tab1:
    c1, c2 = st.columns([1.45, 1])
    with c1:
        st.plotly_chart(chart_category_distribution(view_df, top_n=15), use_container_width=True)
    with c2:
        st.plotly_chart(chart_free_vs_paid(view_df), use_container_width=True)
    if scope_cat == "ALL":
        st.plotly_chart(chart_avg_rating_by_category(view_df, min_apps=20), use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_rating_distribution(view_df), use_container_width=True)
    with c2:
        st.plotly_chart(chart_most_installed(view_df, top_n=12), use_container_width=True)
    st.plotly_chart(chart_rating_vs_installs(view_df), use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        cap = st.slider("Max price shown in histogram ($)", 10, 400, 50, step=10)
        st.plotly_chart(chart_price_distribution(view_df, max_price_cap=float(cap)), use_container_width=True)
    with c2:
        st.plotly_chart(chart_content_rating_distribution(view_df), use_container_width=True)

with tab4:
    st.markdown(f"#### Top-Rated Applications (≥ {min_rev_top:,} reviews)")
    top_rated = get_top_rated_apps(view_df, top_n=15, min_reviews=int(min_rev_top))
    top_rated.columns = ["App Name", "Category", "Rating", "Reviews", "Installs", "Type", "Price (USD)"]
    top_rated["Category"] = top_rated["Category"].str.replace("_", " ").str.title()
    st.dataframe(
        top_rated,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rating": st.column_config.NumberColumn(format="%.2f ★"),
            "Reviews": st.column_config.NumberColumn(format="%d"),
            "Installs": st.column_config.NumberColumn(format="%d"),
            "Price (USD)": st.column_config.NumberColumn(format="$%.2f"),
        },
    )

    st.markdown("#### Most-Installed Applications")
    most_inst = get_most_installed_apps(view_df, top_n=15)
    most_inst.columns = ["App Name", "Category", "Rating", "Reviews", "Installs", "Type", "Price (USD)"]
    most_inst["Category"] = most_inst["Category"].str.replace("_", " ").str.title()
    st.dataframe(
        most_inst,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rating": st.column_config.NumberColumn(format="%.2f ★"),
            "Reviews": st.column_config.NumberColumn(format="%d"),
            "Installs": st.column_config.NumberColumn(format="%d"),
            "Price (USD)": st.column_config.NumberColumn(format="$%.2f"),
        },
    )
