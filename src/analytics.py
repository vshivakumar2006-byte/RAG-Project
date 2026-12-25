"""Pure Pandas & Plotly analytics module for PlayStore AI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Consistent dark AI SaaS chart palette
PALETTE = [
    "#6366F1",  # Indigo
    "#22D3EE",  # Cyan
    "#A855F7",  # Violet
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#EC4899",  # Pink
    "#3B82F6",  # Blue
    "#14B8A6",  # Teal
]

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(19,25,38,0.65)",
    font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
    margin=dict(l=20, r=20, t=48, b=24),
    hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font_color="#F8FAFC"),
)


def _style_fig(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(text=title, font=dict(size=15, color="#F8FAFC"), x=0.02),
        height=height,
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)")
    return fig


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate exact dataset KPIs using Pandas (never LLM)."""
    if df is None or df.empty:
        return {
            "total_apps": 0,
            "total_categories": 0,
            "avg_rating": 0.0,
            "median_rating": 0.0,
            "free_count": 0,
            "paid_count": 0,
            "free_pct": 0.0,
            "paid_pct": 0.0,
            "total_reviews": 0,
            "avg_paid_price": 0.0,
            "rated_apps": 0,
        }

    total_apps = int(len(df))
    free_count = int((df["type_clean"] == "Free").sum())
    paid_count = int((df["type_clean"] == "Paid").sum())
    paid_prices = df.loc[(df["type_clean"] == "Paid") & df["price_clean"].notna(), "price_clean"]
    rated = df["rating_clean"].dropna()

    return {
        "total_apps": total_apps,
        "total_categories": int(df["category_clean"].nunique(dropna=True)),
        "avg_rating": round(float(rated.mean()), 2) if not rated.empty else 0.0,
        "median_rating": round(float(rated.median()), 2) if not rated.empty else 0.0,
        "free_count": free_count,
        "paid_count": paid_count,
        "free_pct": round(free_count / total_apps * 100, 1) if total_apps else 0.0,
        "paid_pct": round(paid_count / total_apps * 100, 1) if total_apps else 0.0,
        "total_reviews": int(df["reviews_clean"].fillna(0).sum()),
        "avg_paid_price": round(float(paid_prices.mean()), 2) if not paid_prices.empty else 0.0,
        "rated_apps": int(len(rated)),
    }


def get_top_rated_apps(df: pd.DataFrame, top_n: int = 15, min_reviews: int = 10000) -> pd.DataFrame:
    """Return top-rated apps filtered by minimum review count for statistical fairness."""
    work = df[df["rating_clean"].notna()].copy()
    if min_reviews > 0:
        filtered = work[work["reviews_clean"].fillna(0) >= min_reviews]
        if not filtered.empty:
            work = filtered
    work = work.sort_values(
        by=["rating_clean", "reviews_clean", "installs_clean"],
        ascending=[False, False, False],
    ).head(top_n)
    cols = ["app_clean", "category_clean", "rating_clean", "reviews_clean", "installs_clean", "type_clean", "price_clean"]
    return work[cols].reset_index(drop=True)


def get_most_installed_apps(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Return most-installed apps sorted by installs and reviews."""
    work = df[df["installs_clean"].notna()].copy()
    work = work.sort_values(
        by=["installs_clean", "reviews_clean", "rating_clean"],
        ascending=[False, False, False],
    ).head(top_n)
    cols = ["app_clean", "category_clean", "rating_clean", "reviews_clean", "installs_clean", "type_clean", "price_clean"]
    return work[cols].reset_index(drop=True)


def chart_category_distribution(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    counts = (
        df["category_clean"]
        .value_counts()
        .head(top_n)
        .reset_index()
    )
    counts.columns = ["Category", "Apps"]
    counts["Category"] = counts["Category"].str.replace("_", " ").str.title()
    counts = counts.sort_values("Apps", ascending=True)

    fig = px.bar(
        counts,
        x="Apps",
        y="Category",
        orientation="h",
        color="Apps",
        color_continuous_scale=["#312E81", "#6366F1", "#22D3EE"],
        text="Apps",
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_coloraxes(showscale=False)
    return _style_fig(fig, f"Top {top_n} Categories by Application Count", height=430)


def chart_free_vs_paid(df: pd.DataFrame) -> go.Figure:
    counts = df["type_clean"].fillna("Unknown").value_counts().reset_index()
    counts.columns = ["Type", "Count"]
    fig = px.pie(
        counts,
        values="Count",
        names="Type",
        hole=0.58,
        color="Type",
        color_discrete_map={"Free": "#6366F1", "Paid": "#22D3EE", "Unknown": "#64748B"},
    )
    fig.update_traces(textinfo="label+percent", textfont_size=13, pull=[0.02, 0.04])
    return _style_fig(fig, "Free vs. Paid Applications", height=360)


def chart_rating_distribution(df: pd.DataFrame) -> go.Figure:
    rated = df[df["rating_clean"].notna()].copy()
    fig = px.histogram(
        rated,
        x="rating_clean",
        nbins=30,
        color_discrete_sequence=["#A855F7"],
        labels={"rating_clean": "Rating (1.0 - 5.0)"},
    )
    mean_val = float(rated["rating_clean"].mean()) if not rated.empty else 0
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color="#22D3EE",
        annotation_text=f"Mean: {mean_val:.2f}",
        annotation_position="top left",
    )
    fig.update_traces(marker_line_color="#0B0F19", marker_line_width=0.6)
    fig.update_layout(yaxis_title="Number of Apps", xaxis_title="Rating")
    return _style_fig(fig, "Rating Distribution", height=360)


def chart_price_distribution(df: pd.DataFrame, max_price_cap: float = 50.0) -> go.Figure:
    paid = df[(df["type_clean"] == "Paid") & df["price_clean"].notna() & (df["price_clean"] > 0)].copy()
    capped = paid[paid["price_clean"] <= max_price_cap]
    fig = px.histogram(
        capped,
        x="price_clean",
        nbins=25,
        color_discrete_sequence=["#10B981"],
        labels={"price_clean": "Price (USD)"},
    )
    fig.update_traces(marker_line_color="#0B0F19", marker_line_width=0.6)
    fig.update_layout(yaxis_title="Paid Apps", xaxis_title="Price (USD)")
    return _style_fig(fig, f"Paid App Price Distribution (≤ ${max_price_cap:.0f})", height=360)


def chart_avg_rating_by_category(df: pd.DataFrame, min_apps: int = 20) -> go.Figure:
    stats = (
        df[df["rating_clean"].notna()]
        .groupby("category_clean")["rating_clean"]
        .agg(["mean", "count"])
        .reset_index()
    )
    stats = stats[stats["count"] >= min_apps].sort_values("mean", ascending=False).head(15)
    stats["Category"] = stats["category_clean"].str.replace("_", " ").str.title()
    stats["Avg Rating"] = stats["mean"].round(2)
    stats = stats.sort_values("Avg Rating", ascending=True)

    fig = px.bar(
        stats,
        x="Avg Rating",
        y="Category",
        orientation="h",
        color="Avg Rating",
        color_continuous_scale=["#4338CA", "#A855F7", "#EC4899"],
        hover_data={"count": True, "mean": False},
        text="Avg Rating",
    )
    fig.update_traces(textposition="outside")
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(range=[3.5, 4.7])
    return _style_fig(fig, "Highest Average Rating by Category", height=430)


def chart_content_rating_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["content_rating_clean"].fillna("Unknown").value_counts().reset_index()
    counts.columns = ["Content Rating", "Apps"]
    fig = px.bar(
        counts,
        x="Content Rating",
        y="Apps",
        color="Content Rating",
        color_discrete_sequence=PALETTE,
        text="Apps",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return _style_fig(fig, "Content Rating Distribution", height=360)


def chart_rating_vs_installs(df: pd.DataFrame, sample_size: int = 1200) -> go.Figure:
    work = df[df["rating_clean"].notna() & df["installs_clean"].notna() & (df["installs_clean"] > 0)].copy()
    if len(work) > sample_size:
        work = work.sample(sample_size, random_state=42)
    work["Category"] = work["category_clean"].str.replace("_", " ").str.title()
    work["Type"] = work["type_clean"].fillna("Unknown")

    fig = px.scatter(
        work,
        x="installs_clean",
        y="rating_clean",
        color="Type",
        hover_name="app_clean",
        hover_data={"Category": True, "reviews_clean": ":,.0f", "price_clean": ":$.2f"},
        log_x=True,
        opacity=0.68,
        color_discrete_map={"Free": "#6366F1", "Paid": "#F59E0B", "Unknown": "#94A3B8"},
    )
    fig.update_layout(xaxis_title="Installs (log scale)", yaxis_title="Rating")
    return _style_fig(fig, "Rating vs. Installs Relationship", height=400)


def chart_most_installed(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    top = get_most_installed_apps(df, top_n=top_n).sort_values("installs_clean", ascending=True)
    fig = px.bar(
        top,
        x="installs_clean",
        y="app_clean",
        orientation="h",
        color="rating_clean",
        color_continuous_scale=["#6366F1", "#22D3EE", "#10B981"],
        labels={"installs_clean": "Installs", "app_clean": "App", "rating_clean": "Rating"},
        hover_data={"category_clean": True, "reviews_clean": ":,.0f"},
    )
    fig.update_layout(xaxis_title="Installs", yaxis_title="")
    return _style_fig(fig, f"Top {top_n} Most-Installed Applications", height=420)
