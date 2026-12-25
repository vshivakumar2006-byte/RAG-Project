"""Grounded application recommendation engine for PlayStore AI."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.rag_pipeline import RAGResult, PlayStoreRAGPipeline
from src.retriever import HybridRetriever, RetrievedApp
from src.utils import format_installs, format_number, format_price, format_rating


@dataclass
class RecommendationItem:
    """Structured recommendation backed strictly by dataset metadata."""

    app: RetrievedApp
    match_score: float
    evidence_reasons: list[str] = field(default_factory=list)


def _compute_recommendation_reasons(app: RetrievedApp, user_goal: str, app_type: str | None) -> tuple[float, list[str]]:
    """Compute transparent recommendation score and dataset-grounded explanation tags."""
    m = app.metadata
    score = app.combined_score * 0.6
    reasons: list[str] = []

    rating = m.get("rating")
    if rating is not None:
        r_val = float(rating)
        score += (r_val / 5.0) * 0.22
        if r_val >= 4.5:
            reasons.append(f"High user rating ({format_rating(r_val)}/5)")
        elif r_val >= 4.0:
            reasons.append(f"Solid rating ({format_rating(r_val)}/5)")

    reviews = m.get("reviews")
    if reviews is not None and int(reviews) > 0:
        rev_val = int(reviews)
        score += min(math.log10(rev_val + 1) / 8.0, 1.0) * 0.10
        if rev_val >= 100_000:
            reasons.append(f"Widely reviewed ({format_number(rev_val)} reviews)")

    installs = m.get("installs")
    if installs is not None and int(installs) > 0:
        inst_val = int(installs)
        score += min(math.log10(inst_val + 1) / 10.0, 1.0) * 0.08
        if inst_val >= 10_000_000:
            reasons.append(f"Highly adopted ({format_installs(inst_val)} installs)")

    price_type = str(m.get("type", ""))
    if app_type and app_type.lower() == "free" and price_type.lower() == "free":
        reasons.append("Free to download")
    elif price_type.lower() == "free":
        reasons.append("Free pricing")
    elif price_type.lower() == "paid":
        reasons.append(f"Paid ({format_price(m.get('price'), price_type)})")

    sentiment = m.get("sentiment_polarity")
    if sentiment is not None and float(sentiment) >= 0.2:
        reasons.append(f"Positive review sentiment ({float(sentiment):.2f})")

    cat_pretty = str(m.get("category", "")).replace("_", " ").title()
    if cat_pretty:
        reasons.append(f"Category: {cat_pretty}")

    return round(score, 4), reasons[:4]


class RecommendationEngine:
    """Produces personalized, dataset-grounded app recommendations."""

    def __init__(self, retriever: HybridRetriever, rag_pipeline: PlayStoreRAGPipeline) -> None:
        self.retriever = retriever
        self.rag_pipeline = rag_pipeline

    def recommend(
        self,
        user_need: str,
        top_k: int = 6,
        app_type: str | None = None,
        category: str | None = None,
        min_rating: float = 0.0,
        max_price: float | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        api_key_override: str | None = None,
        generate_ai_summary: bool = True,
    ) -> tuple[list[RecommendationItem], RAGResult | None]:
        """Retrieve, rank, and optionally explain recommended apps using real dataset records."""
        filters: dict[str, Any] = {}
        if app_type and app_type.lower() != "all":
            filters["type"] = app_type
        if category and category.upper() != "ALL":
            filters["category"] = category
        if min_rating and min_rating > 0:
            filters["min_rating"] = float(min_rating)
        if max_price is not None:
            filters["max_price"] = float(max_price)

        apps, effective_filters = self.retriever.retrieve(
            query=user_need,
            top_k=max(top_k, 5),
            similarity_threshold=0.12,
            filters=filters,
            use_hybrid=True,
            use_reranking=True,
            auto_extract_filters=True,
        )

        items: list[RecommendationItem] = []
        for app in apps:
            score, reasons = _compute_recommendation_reasons(app, user_need, app_type)
            items.append(RecommendationItem(app=app, match_score=score, evidence_reasons=reasons))

        items.sort(key=lambda x: x.match_score, reverse=True)
        items = items[:top_k]

        rag_result: RAGResult | None = None
        if generate_ai_summary and items:
            question = (
                f"Recommend the best applications for: '{user_need}'. "
                "For each recommended app, explain clearly WHY it is recommended using "
                "only the actual rating, reviews, installs, pricing, category, and review sentiment "
                "from the retrieved dataset records."
            )
            rag_result = self.rag_pipeline.answer(
                question=question,
                top_k=top_k,
                similarity_threshold=0.12,
                filters=effective_filters,
                previous_sources=[item.app for item in items],
                provider_name=provider_name,
                model_name=model_name,
                api_key_override=api_key_override,
                include_dataset_stats=False,
            )

        return items, rag_result
