"""Unit tests for dataset loading, validation, and preprocessing."""

from __future__ import annotations

import math
import pandas as pd
import pytest

from src.preprocessing import (
    build_app_document,
    build_app_metadata,
    detect_columns,
    parse_installs,
    parse_last_updated,
    parse_price,
    parse_rating,
    parse_reviews,
    parse_size_mb,
    preprocess_dataset,
)
from src.utils import validate_csv_upload_bytes


def _sample_raw_apps() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "App": "WhatsApp Messenger",
                "Category": "COMMUNICATION",
                "Rating": "4.4",
                "Reviews": "69119316",
                "Size": "Varies with device",
                "Installs": "1,000,000,000+",
                "Type": "Free",
                "Price": "0",
                "Content Rating": "Everyone",
                "Genres": "Communication",
                "Last Updated": "August 3, 2018",
                "Current Ver": "Varies with device",
                "Android Ver": "Varies with device",
            },
            # Duplicate with fewer reviews (should be dropped)
            {
                "App": "WhatsApp Messenger",
                "Category": "COMMUNICATION",
                "Rating": "4.4",
                "Reviews": "1000",
                "Size": "20M",
                "Installs": "1,000,000,000+",
                "Type": "Free",
                "Price": "0",
                "Content Rating": "Everyone",
                "Genres": "Communication",
                "Last Updated": "August 1, 2018",
                "Current Ver": "1.0",
                "Android Ver": "4.1 and up",
            },
            # Paid app with KB size and missing rating
            {
                "App": "Tiny Pro Tool",
                "Category": "TOOLS",
                "Rating": "NaN",
                "Reviews": "15",
                "Size": "512k",
                "Installs": "1,000+",
                "Type": "Paid",
                "Price": "$2.99",
                "Content Rating": "Everyone",
                "Genres": "Tools",
                "Last Updated": "May 15, 2018",
                "Current Ver": "2.0",
                "Android Ver": "5.0 and up",
            },
            # Infamous shifted/invalid row (rating 19, numeric category)
            {
                "App": "Life Made WI-Fi Touchscreen Photo Frame",
                "Category": "1.9",
                "Rating": "19",
                "Reviews": "3.0M",
                "Size": "1,000+",
                "Installs": "Free",
                "Type": "0",
                "Price": "Everyone",
                "Content Rating": "",
                "Genres": "February 11, 2018",
                "Last Updated": "1.0.19",
                "Current Ver": "4.0 and up",
                "Android Ver": "",
            },
        ]
    )


def test_field_parsers() -> None:
    assert parse_rating("4.5") == 4.5
    assert math.isnan(parse_rating("19"))
    assert math.isnan(parse_rating("0.5"))
    assert math.isnan(parse_rating("NaN"))

    assert parse_reviews("1,250") == 1250.0
    assert parse_reviews("3.0M") == 3_000_000.0
    assert math.isnan(parse_reviews("invalid"))

    assert parse_installs("1,000,000+") == 1_000_000.0
    assert math.isnan(parse_installs("Free"))

    assert parse_size_mb("19M") == 19.0
    assert parse_size_mb("512k") == pytest.approx(0.5, rel=1e-3)
    assert parse_size_mb("1.5G") == pytest.approx(1536.0, rel=1e-3)
    assert math.isnan(parse_size_mb("Varies with device"))

    assert parse_price("$4.99") == 4.99
    assert parse_price("0") == 0.0
    assert math.isnan(parse_price("Everyone"))

    assert parse_last_updated("August 3, 2018") == "2018-08-03"
    assert parse_last_updated("not a date") is None


def test_preprocess_preserves_original_and_cleans_data() -> None:
    raw = _sample_raw_apps()
    reviews = pd.DataFrame(
        [
            {
                "App": "WhatsApp Messenger",
                "Translated_Review": "Very reliable messaging app for daily communication.",
                "Sentiment": "Positive",
                "Sentiment_Polarity": 0.65,
                "Sentiment_Subjectivity": 0.5,
            }
        ]
    )

    clean_df, report = preprocess_dataset(raw, reviews)

    # Original columns preserved
    for col in raw.columns:
        assert col in clean_df.columns

    # Shifted row removed + duplicate removed
    assert report.raw_rows == 4
    assert report.invalid_rows_removed == 1
    assert report.duplicate_rows_removed == 1
    assert report.clean_rows == 2
    assert report.reviews_file_merged is True
    assert report.apps_with_review_summaries == 1

    # Highest-review WhatsApp kept
    wa = clean_df[clean_df["app_clean"] == "WhatsApp Messenger"].iloc[0]
    assert wa["reviews_clean"] == 69119316.0
    assert wa["installs_clean"] == 1_000_000_000.0
    assert wa["type_clean"] == "Free"
    assert wa["price_clean"] == 0.0
    assert "Very reliable messaging app" in wa["rag_document"]

    # Missing rating NOT fabricated
    paid = clean_df[clean_df["app_clean"] == "Tiny Pro Tool"].iloc[0]
    assert pd.isna(paid["rating_clean"])
    assert paid["price_clean"] == 2.99
    assert paid["size_mb"] == pytest.approx(0.5, rel=1e-3)
    assert "Not rated" in paid["rag_document"]

    # Chroma metadata excludes NaN/None values
    meta = build_app_metadata(paid.to_dict())
    assert "rating" not in meta
    assert meta["has_rating"] == 0
    assert meta["price"] == 2.99
    assert meta["type"] == "Paid"


def test_detect_columns_and_document_format() -> None:
    raw = _sample_raw_apps()
    detected = detect_columns(raw)
    assert detected["app"] == "App"
    assert detected["category"] == "Category"
    assert detected["installs"] == "Installs"

    clean_df, _ = preprocess_dataset(raw)
    doc = build_app_document(clean_df.iloc[0].to_dict())
    assert "Application Name:" in doc
    assert "Category:" in doc
    assert "Rating:" in doc
    assert "Installs:" in doc


def test_csv_upload_validation() -> None:
    good_csv = b"App,Category,Rating,Reviews,Installs\nDemo,TOOLS,4.5,100,1000+\n"
    ok, _ = validate_csv_upload_bytes(good_csv, "googleplaystore.csv", required_columns={"App", "Category"})
    assert ok is True

    bad_ext, _ = validate_csv_upload_bytes(good_csv, "notes.txt")
    assert bad_ext is False

    missing_cols, msg = validate_csv_upload_bytes(b"Foo,Bar\n1,2\n", "bad.csv", required_columns={"App", "Category"})
    assert missing_cols is False
    assert "missing" in msg.lower()
