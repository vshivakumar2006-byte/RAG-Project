"""Hybrid semantic + BM25 keyword retriever with metadata filtering and reranking."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from rank_bm25 import BM25Okapi

from src.embeddings import EmbeddingManager
from src.utils import get_logger
from src.vector_database import PlayStoreVectorDB

logger = get_logger(__name__)

# Friendly natural-language phrases mapped to canonical Kaggle Play Store categories
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "PHOTOGRAPHY": ["photography", "photo", "camera", "image editor", "photo editing", "filter app"],
    "EDUCATION": ["education", "educational", "learning", "study", "student", "students", "programming", "coding", "math", "language"],
    "PRODUCTIVITY": ["productivity", "todo", "to-do", "notes", "note-taking", "calendar", "organizer", "office", "task"],
    "GAME": ["game", "games", "gaming", "gamer", "arcade", "puzzle", "action game", "racing game"],
    "ACTION": ["action game", "shooter", "fighting game"],
    "ARCADE": ["arcade game", "arcade"],
    "PUZZLE": ["puzzle game", "puzzle"],
    "RACING": ["racing game", "car racing"],
    "STRATEGY": ["strategy game", "strategy"],
    "SIMULATION": ["simulation game", "simulator"],
    "ROLE_PLAYING": ["rpg", "role playing game"],
    "HEALTH_AND_FITNESS": ["fitness", "workout", "exercise", "gym", "health", "wellness", "yoga", "meditation", "running"],
    "VIDEO_PLAYERS": ["video editing", "video editor", "video player", "video", "streaming", "movies"],
    "VIDEO_PLAYERS_AND_EDITORS": ["video editing", "video editor", "video player", "video", "streaming", "movies"],
    "COMMUNICATION": ["communication", "messaging", "chat", "messenger", "calling", "email"],
    "SOCIAL": ["social media", "social networking", "social"],
    "FINANCE": ["finance", "banking", "budget", "investing", "money", "expense", "wallet"],
    "SHOPPING": ["shopping", "ecommerce", "e-commerce", "buy", "deals"],
    "MUSIC_AND_AUDIO": ["music", "audio", "podcast", "radio", "mp3"],
    "TRAVEL_AND_LOCAL": ["travel", "navigation", "maps", "flight", "hotel", "trip"],
    "FOOD_AND_DRINK": ["food", "recipe", "recipes", "restaurant", "cooking", "delivery"],
    "BOOKS_AND_REFERENCE": ["books", "ebook", "reading", "dictionary", "reference"],
    "NEWS_AND_MAGAZINES": ["news", "magazine", "journal", "headlines"],
    "BUSINESS": ["business", "crm", "invoice", "enterprise", "workplace"],
    "TOOLS": ["tools", "utility", "utilities", "calculator", "flashlight", "vpn", "scanner"],
    "LIFESTYLE": ["lifestyle", "daily routine", "habit"],
    "SPORTS": ["sports", "football", "cricket", "basketball", "scores"],
    "WEATHER": ["weather", "forecast", "temperature"],
    "MEDICAL": ["medical", "doctor", "medicine", "clinic"],
    "ENTERTAINMENT": ["entertainment", "tv", "comedy", "fun"],
    "COMICS": ["comics", "manga"],
    "ART_AND_DESIGN": ["art", "design", "drawing", "sketch", "graphic"],
    "DATING": ["dating", "match"],
    "MAPS_AND_NAVIGATION": ["gps", "maps", "navigation", "traffic"],
    "AUTO_AND_VEHICLES": ["car", "auto", "vehicle", "driving"],
    "PARENTING": ["parenting", "baby", "kids care"],
    "HOUSE_AND_HOME": ["home decor", "interior", "real estate", "house"],
    "BEAUTY": ["beauty", "makeup", "skincare"],
    "EVENTS": ["events", "tickets", "concert"],
    "LIBRARIES_AND_DEMO": ["library", "sdk", "demo"],
    "PERSONALIZATION": ["wallpaper", "theme", "launcher", "icon pack"],
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "with", "by", "at",
    "is", "are", "was", "were", "be", "me", "my", "i", "show", "find", "give", "list",
    "recommend", "suggest", "tell", "about", "what", "which", "best", "top", "good",
    "app", "apps", "application", "applications", "please", "some", "any", "compare",
    "between", "vs", "versus",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword retrieval."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def metadata_matches_filters(meta: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Check whether a metadata dictionary satisfies all supplied filters."""
    if not filters:
        return True

    category = filters.get("category")
    if category and str(category).strip().upper() not in {"", "ALL"}:
        app_cat = str(meta.get("category", "")).upper()
        if isinstance(category, (list, tuple, set)):
            allowed = {str(c).strip().upper() for c in category if c}
            if allowed and app_cat not in allowed:
                return False
        elif app_cat != str(category).strip().upper():
            return False

    app_type = filters.get("type")
    if app_type and str(app_type).strip().lower() not in {"", "all"}:
        if str(meta.get("type", "")).strip().lower() != str(app_type).strip().lower():
            return False

    content_rating = filters.get("content_rating")
    if content_rating and str(content_rating).strip().lower() not in {"", "all"}:
        if str(meta.get("content_rating", "")).strip().lower() != str(content_rating).strip().lower():
            return False

    min_rating = filters.get("min_rating")
    if min_rating is not None and float(min_rating) > 0:
        r = meta.get("rating")
        if r is None or float(r) < float(min_rating):
            return False

    max_price = filters.get("max_price")
    if max_price is not None:
        p = meta.get("price")
        if p is None or float(p) > float(max_price):
            return False

    min_installs = filters.get("min_installs")
    if min_installs is not None and int(min_installs) > 0:
        inst = meta.get("installs")
        if inst is None or int(inst) < int(min_installs):
            return False

    return True


def extract_query_filters(query: str, available_categories: set[str] | None = None) -> dict[str, Any]:
    """Safely extract explicit metadata constraints from a natural-language query."""
    q = query.lower()
    inferred: dict[str, Any] = {}

    # Free / Paid detection
    wants_free = bool(re.search(r"\b(free|no cost|zero price|without paying)\b", q))
    wants_paid = bool(re.search(r"\b(paid|premium|costs? money|priced)\b", q))
    if wants_free and not wants_paid:
        inferred["type"] = "Free"
    elif wants_paid and not wants_free:
        inferred["type"] = "Paid"

    # Explicit rating threshold e.g., "above 4.5", "rating >= 4.2", "at least 4 stars", "over 4.6"
    rating_match = re.search(
        r"(?:rating(?:s)?|rated|stars?)?\s*(?:above|over|greater than|at least|minimum|>=|>)\s*([1-5](?:\.\d+)?)",
        q,
    )
    if rating_match:
        val = float(rating_match.group(1))
        if 1.0 <= val <= 5.0:
            inferred["min_rating"] = val
    elif "highly rated" in q or "high rating" in q or "top rated" in q or "top-rated" in q:
        inferred["min_rating"] = 4.3

    # Explicit price ceiling e.g. "under $5"
    price_match = re.search(r"(?:under|below|less than|<=|<)\s*\$\s*(\d+(?:\.\d+)?)", q)
    if price_match:
        inferred["max_price"] = float(price_match.group(1))

    # Category hint (skip for comparison queries spanning categories)
    is_comparison = bool(re.search(r"\b(compare|vs\.?|versus|difference between)\b", q))
    if not is_comparison:
        matched_cats: list[str] = []
        for cat, keywords in CATEGORY_KEYWORDS.items():
            if available_categories and cat not in available_categories:
                continue
            for kw in keywords:
                if re.search(rf"\b{re.escape(kw)}\b", q):
                    matched_cats.append(cat)
                    break
        # Keep only when unambiguous (1 category match)
        if len(matched_cats) == 1:
            inferred["category"] = matched_cats[0]

    return inferred


@dataclass
class RetrievedApp:
    """Single retrieved application record with transparency scores."""

    doc_id: str
    app_name: str
    document: str
    metadata: dict[str, Any]
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    combined_score: float = 0.0
    rerank_reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    """Combines ChromaDB semantic search with BM25 lexical search and reranking."""

    def __init__(
        self,
        vector_db: PlayStoreVectorDB,
        embedding_manager: EmbeddingManager,
    ) -> None:
        self.vector_db = vector_db
        self.embedding_manager = embedding_manager

        self._bm25: BM25Okapi | None = None
        self._corpus_items: list[dict[str, Any]] = []
        self._doc_id_to_item: dict[str, dict[str, Any]] = {}
        self._categories: set[str] = set()
        self._indexed_count: int = -1

    def refresh_keyword_index(self, force: bool = False) -> None:
        """Build or refresh in-memory BM25 index from ChromaDB documents."""
        current_count = self.vector_db.count()
        if not force and self._bm25 is not None and current_count == self._indexed_count:
            return

        items = self.vector_db.get_all_documents()
        self._corpus_items = items
        self._doc_id_to_item = {item["doc_id"]: item for item in items}
        self._categories = {
            str(item["metadata"].get("category", "")).upper()
            for item in items
            if item.get("metadata", {}).get("category")
        }
        self._indexed_count = len(items)

        if items:
            tokenized_corpus = [
                tokenize(f"{item['metadata'].get('app_name', '')} {item['document']}")
                for item in items
            ]
            self._bm25 = BM25Okapi(tokenized_corpus)
            logger.info("BM25 keyword index built over %d documents.", len(items))
        else:
            self._bm25 = None

    @property
    def available_categories(self) -> set[str]:
        self.refresh_keyword_index()
        return set(self._categories)

    def filter_existing_results(
        self,
        results: list[RetrievedApp],
        filters: dict[str, Any],
    ) -> list[RetrievedApp]:
        """Filter previously retrieved apps (for conversational follow-ups)."""
        return [r for r in results if metadata_matches_filters(r.metadata, filters)]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        filters: dict[str, Any] | None = None,
        use_hybrid: bool = True,
        use_reranking: bool = True,
        auto_extract_filters: bool = True,
    ) -> tuple[list[RetrievedApp], dict[str, Any]]:
        """Retrieve relevant applications using hybrid search, filtering, and reranking.

        Returns:
            (retrieved_apps, effective_filters)
        """
        if not query or not query.strip():
            return [], {}

        self.refresh_keyword_index()
        if self._indexed_count == 0:
            return [], {}

        # Merge auto-extracted filters with explicit UI filters (explicit wins)
        effective_filters: dict[str, Any] = {}
        if auto_extract_filters:
            effective_filters.update(extract_query_filters(query, self._categories))
        if filters:
            for k, v in filters.items():
                if v is not None and str(v).strip().lower() not in {"", "all"}:
                    effective_filters[k] = v

        # Fetch a wider candidate pool before fusion & reranking
        candidate_k = min(max(top_k * 6, 30), self._indexed_count)
        query_vec = self.embedding_manager.encode_query(query)

        semantic_hits = self.vector_db.semantic_search(
            query_embedding=query_vec,
            top_k=candidate_k,
            filters=effective_filters,
        )

        # Graceful fallback if strict auto-extracted filter yielded zero hits
        if not semantic_hits and auto_extract_filters and effective_filters:
            # Keep explicit UI filters only and re-try
            explicit_only = {
                k: v
                for k, v in (filters or {}).items()
                if v is not None and str(v).strip().lower() not in {"", "all"}
            }
            if explicit_only != effective_filters:
                logger.info("Relaxing auto-extracted filters %s because no matches found.", effective_filters)
                effective_filters = explicit_only
                semantic_hits = self.vector_db.semantic_search(
                    query_embedding=query_vec,
                    top_k=candidate_k,
                    filters=effective_filters,
                )

        # Index semantic results
        candidates: dict[str, RetrievedApp] = {}
        semantic_ranks: dict[str, int] = {}
        for rank, hit in enumerate(semantic_hits, start=1):
            did = hit["doc_id"]
            semantic_ranks[did] = rank
            candidates[did] = RetrievedApp(
                doc_id=did,
                app_name=str(hit["metadata"].get("app_name", "Unknown")),
                document=hit["document"],
                metadata=hit["metadata"],
                semantic_score=float(hit["semantic_score"]),
            )

        # BM25 keyword search (hybrid mode)
        keyword_ranks: dict[str, int] = {}
        if use_hybrid and self._bm25 is not None:
            q_tokens = tokenize(query)
            if q_tokens:
                bm25_scores = self._bm25.get_scores(q_tokens)
                max_bm25 = float(max(bm25_scores)) if len(bm25_scores) else 0.0
                if max_bm25 > 0:
                    ranked_indices = sorted(
                        range(len(bm25_scores)),
                        key=lambda i: bm25_scores[i],
                        reverse=True,
                    )
                    bm25_added = 0
                    for idx in ranked_indices:
                        raw_score = float(bm25_scores[idx])
                        if raw_score <= 0:
                            break
                        item = self._corpus_items[idx]
                        if not metadata_matches_filters(item["metadata"], effective_filters):
                            continue
                        norm_score = round(raw_score / max_bm25, 4)
                        did = item["doc_id"]
                        bm25_added += 1
                        keyword_ranks[did] = bm25_added
                        if did in candidates:
                            candidates[did].keyword_score = norm_score
                        else:
                            candidates[did] = RetrievedApp(
                                doc_id=did,
                                app_name=str(item["metadata"].get("app_name", "Unknown")),
                                document=item["document"],
                                metadata=item["metadata"],
                                semantic_score=0.0,
                                keyword_score=norm_score,
                            )
                        if bm25_added >= candidate_k:
                            break

        if not candidates:
            return [], effective_filters

        # Combine semantic + keyword via Reciprocal Rank Fusion + weighted similarity
        rrf_k = 60.0
        q_lower = query.lower()
        wants_quality_boost = bool(
            re.search(r"\b(best|top|highest|popular|most installed|highly rated|recommend|great)\b", q_lower)
        )

        scored_list: list[RetrievedApp] = []
        for did, app in candidates.items():
            # Apply similarity threshold to purely semantic entries; keep strong lexical hits
            if (
                app.semantic_score < similarity_threshold
                and app.keyword_score < 0.35
                and did not in semantic_ranks
            ):
                continue
            if not use_hybrid and app.semantic_score < similarity_threshold:
                continue

            sem_rrf = 1.0 / (rrf_k + semantic_ranks[did]) if did in semantic_ranks else 0.0
            kw_rrf = 1.0 / (rrf_k + keyword_ranks[did]) if did in keyword_ranks else 0.0
            rrf_norm = (sem_rrf + (0.65 * kw_rrf if use_hybrid else 0.0)) * 50.0

            base_score = 0.60 * app.semantic_score + 0.25 * app.keyword_score + 0.15 * min(rrf_norm, 1.0)
            reasons: list[str] = []

            if use_reranking:
                # Exact or partial app name match boost (crucial for comparison/lookup queries)
                app_name_low = app.app_name.lower()
                if len(app_name_low) >= 3 and app_name_low in q_lower:
                    base_score += 0.45
                    reasons.append("Exact name match")
                elif any(tok in app_name_low for tok in tokenize(query) if len(tok) >= 4):
                    base_score += 0.10
                    reasons.append("Name keyword match")

                # Subtle quality/popularity boost only when user asks for "best"/"top"/"recommend"
                if wants_quality_boost:
                    rating = app.metadata.get("rating")
                    reviews = app.metadata.get("reviews") or 0
                    installs = app.metadata.get("installs") or 0
                    if rating is not None:
                        base_score += ((float(rating) - 3.0) / 2.0) * 0.10
                        reasons.append("Rating-weighted")
                    if reviews > 0:
                        base_score += min(math.log10(reviews + 1) / 8.0, 1.0) * 0.06
                    if installs > 0:
                        base_score += min(math.log10(installs + 1) / 10.0, 1.0) * 0.05

            app.combined_score = round(min(base_score, 1.5), 4)
            app.rerank_reason = ", ".join(dict.fromkeys(reasons)) if reasons else "Semantic similarity"

            # Final threshold guard for weak semantic hits without keyword overlap
            if app.semantic_score >= similarity_threshold or app.keyword_score >= 0.45 or "Exact name match" in app.rerank_reason:
                scored_list.append(app)

        scored_list.sort(key=lambda x: x.combined_score, reverse=True)
        return scored_list[:top_k], effective_filters

    def find_apps_by_name(self, app_names: list[str], top_k_per_app: int = 1) -> list[RetrievedApp]:
        """Look up specific applications by exact/fuzzy name for accurate comparisons."""
        self.refresh_keyword_index()
        found: list[RetrievedApp] = []
        seen_ids: set[str] = set()

        for raw_name in app_names:
            name = raw_name.strip()
            if not name:
                continue
            target_low = name.lower()

            # 1) Exact case-insensitive match first
            exact_matches = [
                item
                for item in self._corpus_items
                if str(item["metadata"].get("app_name", "")).strip().lower() == target_low
            ]
            if exact_matches:
                # Pick highest-reviewed match if multiple categories share a name
                exact_matches.sort(
                    key=lambda x: (x["metadata"].get("reviews") or 0, x["metadata"].get("installs") or 0),
                    reverse=True,
                )
                for item in exact_matches[:top_k_per_app]:
                    if item["doc_id"] not in seen_ids:
                        seen_ids.add(item["doc_id"])
                        found.append(
                            RetrievedApp(
                                doc_id=item["doc_id"],
                                app_name=str(item["metadata"].get("app_name", "Unknown")),
                                document=item["document"],
                                metadata=item["metadata"],
                                semantic_score=1.0,
                                keyword_score=1.0,
                                combined_score=1.0,
                                rerank_reason="Exact name match",
                            )
                        )
                continue

            # 2) Substring match sorted by popularity
            sub_matches = [
                item
                for item in self._corpus_items
                if target_low in str(item["metadata"].get("app_name", "")).lower()
            ]
            if sub_matches:
                sub_matches.sort(
                    key=lambda x: (
                        len(str(x["metadata"].get("app_name", ""))),
                        -(x["metadata"].get("reviews") or 0),
                    )
                )
                # Prefer high-review popular match first
                sub_matches.sort(key=lambda x: x["metadata"].get("reviews") or 0, reverse=True)
                for item in sub_matches[:top_k_per_app]:
                    if item["doc_id"] not in seen_ids:
                        seen_ids.add(item["doc_id"])
                        found.append(
                            RetrievedApp(
                                doc_id=item["doc_id"],
                                app_name=str(item["metadata"].get("app_name", "Unknown")),
                                document=item["document"],
                                metadata=item["metadata"],
                                semantic_score=0.92,
                                keyword_score=1.0,
                                combined_score=0.95,
                                rerank_reason="Substring name match",
                            )
                        )
                continue

            # 3) Semantic fallback
            hits, _ = self.retrieve(
                query=name,
                top_k=top_k_per_app,
                similarity_threshold=0.25,
                use_hybrid=True,
                use_reranking=True,
                auto_extract_filters=False,
            )
            for h in hits:
                if h.doc_id not in seen_ids:
                    seen_ids.add(h.doc_id)
                    found.append(h)

        return found
