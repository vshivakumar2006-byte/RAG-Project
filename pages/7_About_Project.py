"""About Project page describing architecture, RAG workflow, and tech stack."""

from __future__ import annotations

import streamlit as st

from src.ui_components import render_page_header, setup_page

setup_page("About Project", "ℹ️")
render_page_header(
    "About PlayStore AI",
    "End-to-end Retrieval-Augmented Generation (RAG) system built for intelligent analysis of Google Play Store apps.",
)

st.markdown(
    """
    <div class="ps-card">
        <h3>Project Overview</h3>
        <p>
            <b>PlayStore AI</b> transforms the raw Kaggle Google Play Store Apps dataset into a searchable,
            grounded AI intelligence platform. Instead of relying on LLM memory (which can hallucinate
            ratings, downloads, or prices), every query retrieves real application records from a persistent
            <b>ChromaDB</b> vector store combined with <b>BM25 keyword search</b>, then passes only verified
            evidence to <b>Google Gemini</b> (or optionally <b>OpenAI</b>).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="ps-card">
            <h3>RAG Pipeline Architecture</h3>
            <p>
                1. <b>Data Ingestion:</b> Kaggle API download or manual CSV upload (apps + optional user reviews).<br/>
                2. <b>Preprocessing:</b> Preserves original columns, fixes shifted/invalid rows, parses installs/sizes/prices, deduplicates cleanly, and merges sentiment aggregates.<br/>
                3. <b>Document & Metadata Generation:</b> Each app becomes a rich natural-language document with structured metadata.<br/>
                4. <b>Embeddings:</b> Batched <code>all-MiniLM-L6-v2</code> vectors with content-hash disk caching.<br/>
                5. <b>Vector Store:</b> Persistent ChromaDB collection (<code>playstore_apps</code>) with cosine similarity & metadata filtering.<br/>
                6. <b>Hybrid Retrieval:</b> Dense semantic + BM25 lexical search with RRF fusion and reranking.<br/>
                7. <b>Grounded Generation:</b> Gemini API / OpenAI API with strict anti-hallucination and anti-prompt-injection framing.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="ps-card">
            <h3>Technology Stack</h3>
            <p>
                • <b>Frontend:</b> Streamlit (dark AI SaaS dashboard)<br/>
                • <b>Data Processing:</b> Pandas & NumPy (Parquet persistence)<br/>
                • <b>Visualizations:</b> Plotly Express / Graph Objects<br/>
                • <b>Embeddings:</b> Sentence Transformers (<code>all-MiniLM-L6-v2</code>)<br/>
                • <b>Vector Database:</b> ChromaDB (persistent local store)<br/>
                • <b>Keyword Search:</b> Rank-BM25 (hybrid retrieval)<br/>
                • <b>LLM Integration:</b> Google GenAI SDK (Gemini) & OpenAI SDK<br/>
                • <b>Testing:</b> Pytest unit & integration test suite
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="ps-card">
        <h3>Grounding, Reliability & Security Safeguards</h3>
        <p>
            • Never fabricates missing ratings, reviews, downloads, or prices.<br/>
            • Exact dataset analytics are calculated directly in <b>Pandas</b>, never guessed by the LLM.<br/>
            • Retrieved records and user reviews are wrapped as untrusted data blocks separate from system instructions.<br/>
            • Uploaded CSVs are validated for file type, size, binary content, and required schema.<br/>
            • API keys are loaded strictly from environment variables (<code>.env</code>) and never committed to Git.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
