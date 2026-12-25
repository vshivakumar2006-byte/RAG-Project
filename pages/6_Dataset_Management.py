"""Dataset Management: Kaggle download, CSV upload, preprocessing, vector index, & LLM config."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_MAX_INDEX_ROWS,
    KAGGLE_DATASET_SLUG,
    PREPROCESSING_REPORT_FILENAME,
    PROCESSED_DATA_DIR,
    SUPPORTED_GEMINI_MODELS,
    SUPPORTED_OPENAI_MODELS,
    get_settings,
)
from src.data_loader import (
    download_kaggle_dataset,
    get_dataset_status,
    inspect_dataset,
    load_raw_apps,
    load_raw_reviews,
    load_top_raw_apps_chunked,
    save_uploaded_dataset,
)
from src.llm_provider import get_llm_status
from src.preprocessing import preprocess_dataset, save_processed_dataset
from src.ui_components import (
    clear_all_caches,
    get_embedding_manager,
    get_preprocessing_report,
    get_processed_df,
    get_vector_db,
    render_kpi_card,
    render_page_header,
    setup_page,
)
from src.utils import mask_secret

setup_page("Dataset Management", "🗄️")
render_page_header(
    "Dataset Management & Vector Index",
    "Download from Kaggle or upload CSVs, inspect data quality, build embeddings in ChromaDB, and configure LLM settings.",
)

settings = get_settings()
ds_status = get_dataset_status()
processed_df = get_processed_df()
report = get_preprocessing_report()
emb_mgr = get_embedding_manager()
vdb = get_vector_db()
vdb_stats = vdb.get_stats()
cache_info = emb_mgr.cache_info()

# Status KPI row
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Raw Apps CSV",
        "Found" if ds_status.apps_exists else "Missing",
        f"{ds_status.apps_size_mb:.2f} MB" if ds_status.apps_exists else "googleplaystore.csv",
    )
with k2:
    render_kpi_card(
        "User Reviews CSV",
        "Found" if ds_status.reviews_exists else "Optional",
        f"{ds_status.reviews_size_mb:.2f} MB" if ds_status.reviews_exists else "Not uploaded",
    )
with k3:
    render_kpi_card(
        "Processed Apps",
        f"{len(processed_df):,}" if processed_df is not None else "0",
        "Cleaned records ready",
    )
with k4:
    render_kpi_card(
        "ChromaDB Index",
        f"{vdb_stats['total_documents']:,}",
        f"Collection: {vdb_stats['collection_name']}",
    )

st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

tab_ingest, tab_index, tab_inspect, tab_llm = st.tabs(
    ["1. Acquire Dataset", "2. Preprocess & Vector Index", "3. Schema & Quality Report", "4. LLM API Settings"]
)

with tab_ingest:
    c_kaggle, c_upload = st.columns(2)
    with c_kaggle:
        st.markdown("### Option A: Download via Kaggle API")
        st.caption(f"Dataset slug: `{KAGGLE_DATASET_SLUG}`")
        st.write(f"Credentials status: **{'Configured' if ds_status.kaggle_configured else 'Not configured'}** ({ds_status.kaggle_source})")
        with st.expander("Enter Kaggle credentials for this download (optional)"):
            k_user = st.text_input("Kaggle Username", value="")
            k_key = st.text_input("Kaggle API Key", type="password", value="")
            st.caption("For persistent setup, add `KAGGLE_USERNAME` and `KAGGLE_KEY` to `.env` or place `kaggle.json` in `~/.kaggle/`.")

        if st.button("Download from Kaggle", type="primary", use_container_width=True):
            with st.spinner("Downloading dataset via Kaggle API..."):
                ok, msg, _ = download_kaggle_dataset(
                    username=k_user or None,
                    api_key=k_key or None,
                )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with c_upload:
        st.markdown("### Option B: Upload CSV Manually")
        apps_file = st.file_uploader(
            "Upload googleplaystore.csv (Required)",
            type=["csv"],
            key="upload_apps_csv",
        )
        if apps_file is not None and st.button("Save Apps CSV", use_container_width=True):
            ok, msg, _ = save_uploaded_dataset(
                apps_file.getvalue(),
                apps_file.name,
                dataset_kind="apps",
            )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

        reviews_file = st.file_uploader(
            "Upload googleplaystore_user_reviews.csv (Optional)",
            type=["csv"],
            key="upload_reviews_csv",
        )
        if reviews_file is not None and st.button("Save Reviews CSV", use_container_width=True):
            ok, msg, _ = save_uploaded_dataset(
                reviews_file.getvalue(),
                reviews_file.name,
                dataset_kind="reviews",
            )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

with tab_index:
    st.markdown("### Data Preprocessing & ChromaDB Indexing")
    st.write(
        "Runs full data cleaning, constructs descriptive RAG documents for every valid app, "
        "caches SentenceTransformer embeddings by content hash, and persists vectors in ChromaDB."
    )
    st.caption(
        f"Embedding model: `{emb_mgr.model_name}` | "
        f"Cached vectors: **{cache_info['count']:,}** (dim: {cache_info['dimension']})"
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        run_prep_only = st.button("Run Preprocessing Only", use_container_width=True)
    with col_b:
        run_sync = st.button("Build / Sync Vector Index (Incremental)", type="primary", use_container_width=True)
    with col_c:
        run_rebuild = st.button("Force Full Rebuild", use_container_width=True)

    if run_prep_only:
        if not ds_status.apps_exists or ds_status.apps_path is None:
            st.error("Raw dataset not found. Acquire it first in Tab 1.")
        else:
            with st.spinner("Loading and cleaning raw CSV dataset..."):
                full_stats = None
                if ds_status.apps_size_mb > 50:
                    raw_apps, full_stats = load_top_raw_apps_chunked(
                        path=ds_status.apps_path,
                        top_n=DEFAULT_MAX_INDEX_ROWS,
                    )
                else:
                    raw_apps = load_raw_apps(path=ds_status.apps_path)
                raw_reviews = load_raw_reviews() if ds_status.reviews_exists else None
                clean_df, rep = preprocess_dataset(raw_apps, raw_reviews)
                saved = save_processed_dataset(clean_df, rep)
                if full_stats is not None:
                    import json as _json
                    rp = PROCESSED_DATA_DIR / PREPROCESSING_REPORT_FILENAME
                    data = _json.loads(rp.read_text(encoding="utf-8"))
                    data["full_dataset_stats"] = full_stats
                    rp.write_text(_json.dumps(data, indent=2), encoding="utf-8")
                clear_all_caches()
            st.success(f"Cleaned {rep.clean_rows:,} apps (removed {rep.invalid_rows_removed} invalid, {rep.duplicate_rows_removed} duplicates). Saved to `{saved.name}`.")
            st.rerun()

    if run_sync or run_rebuild:
        if not ds_status.apps_exists or ds_status.apps_path is None:
            st.error("Raw dataset not found. Acquire it first in Tab 1.")
        else:
            prog = st.progress(0.0, text="Step 1/3: Preprocessing dataset...")
            full_stats = None
            if ds_status.apps_size_mb > 50:
                raw_apps, full_stats = load_top_raw_apps_chunked(
                    path=ds_status.apps_path,
                    top_n=DEFAULT_MAX_INDEX_ROWS,
                )
            else:
                raw_apps = load_raw_apps(path=ds_status.apps_path)
            raw_reviews = load_raw_reviews() if ds_status.reviews_exists else None
            clean_df, rep = preprocess_dataset(raw_apps, raw_reviews)
            save_processed_dataset(clean_df, rep)
            if full_stats is not None:
                import json as _json
                rp = PROCESSED_DATA_DIR / PREPROCESSING_REPORT_FILENAME
                data = _json.loads(rp.read_text(encoding="utf-8"))
                data["full_dataset_stats"] = full_stats
                rp.write_text(_json.dumps(data, indent=2), encoding="utf-8")

            def _emb_progress(done: int, total: int) -> None:
                frac = 0.15 + 0.55 * (done / max(total, 1))
                prog.progress(min(frac, 0.70), text=f"Step 2/3: Generating embeddings ({done:,}/{total:,})...")

            emb_matrix, emb_stats = emb_mgr.get_or_compute_embeddings(
                texts=clean_df["rag_document"].tolist(),
                doc_hashes=clean_df["doc_hash"].tolist(),
                force_recompute=run_rebuild,
                progress_callback=_emb_progress,
            )

            def _db_progress(done: int, total: int) -> None:
                frac = 0.70 + 0.30 * (done / max(total, 1))
                prog.progress(min(frac, 1.0), text=f"Step 3/3: Indexing into ChromaDB ({done:,}/{total:,})...")

            if run_rebuild:
                db_stats = vdb.rebuild_index(clean_df, emb_matrix, progress_callback=_db_progress)
            else:
                db_stats = vdb.upsert_dataframe(clean_df, emb_matrix, incremental=True, progress_callback=_db_progress)

            clear_all_caches()
            prog.progress(1.0, text="Complete!")
            st.success(
                f"Indexed **{db_stats['total_in_collection']:,}** apps in ChromaDB | "
                f"Embeddings: {emb_stats['cache_hits']:,} cached, {emb_stats['newly_computed']:,} newly computed | "
                f"Vector DB: {db_stats['upserted']:,} upserted, {db_stats['skipped_unchanged']:,} unchanged, {db_stats['pruned']:,} pruned."
            )
            st.rerun()

with tab_inspect:
    if ds_status.apps_exists and ds_status.apps_path is not None:
        st.markdown("### Raw Dataset Schema Inspection")
        raw_preview = load_raw_apps(path=ds_status.apps_path, max_rows=50000 if ds_status.apps_size_mb > 50 else None)
        info = inspect_dataset(raw_preview)
        if ds_status.apps_size_mb > 50:
            st.caption(f"Showing schema inspection over the first 50,000 rows of `{ds_status.apps_path.name}` ({ds_status.apps_size_mb:.1f} MB) for instant loading.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows Inspected", f"{info['row_count']:,}")
        c2.metric("Columns", f"{info['column_count']}")
        c3.metric("Exact Duplicate Rows", f"{info['duplicate_rows']:,}")
        st.dataframe(pd.DataFrame(info["columns"]), use_container_width=True, hide_index=True)

    if report:
        st.markdown("### Latest Preprocessing Report")
        st.json(report)

    if processed_df is not None and not processed_df.empty:
        st.markdown("### Sample Processed Records")
        st.dataframe(
            processed_df[
                ["app_clean", "category_clean", "rating_clean", "reviews_clean", "installs_clean", "type_clean", "price_clean", "size_mb", "last_updated_clean"]
            ].head(10),
            use_container_width=True,
            hide_index=True,
        )

with tab_llm:
    st.markdown("### LLM Provider Configuration")
    st.info(
        "For security, API keys are read from `.env` (never hardcoded or saved by the frontend). "
        "Below you can view `.env` status or apply a **temporary session-only** override."
    )
    gem_ok, _, gem_model = get_llm_status("gemini")
    oai_ok, _, oai_model = get_llm_status("openai")

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(f"**Google Gemini (Default)** — `.env` key: `{mask_secret(settings.gemini_api_key)}` | Ready: **{gem_ok}** | Default model: `{gem_model}`")
    with sc2:
        st.markdown(f"**OpenAI (Optional)** — `.env` key: `{mask_secret(settings.openai_api_key)}` | Ready: **{oai_ok}** | Default model: `{oai_model}`")

    st.markdown("#### Temporary Session Override")
    prov = st.selectbox(
        "Active Provider",
        options=["gemini", "openai"],
        index=0 if (st.session_state.get("llm_provider_override") or settings.llm_provider) == "gemini" else 1,
    )
    model_options = SUPPORTED_GEMINI_MODELS if prov == "gemini" else SUPPORTED_OPENAI_MODELS
    chosen_model = st.selectbox("Model", options=model_options, index=0)
    custom_key = st.text_input(
        f"Temporary {prov.title()} API Key (in-memory only, cleared on refresh)",
        type="password",
        value=st.session_state.get("llm_api_key_override", ""),
    )

    bc1, bc2 = st.columns(2)
    if bc1.button("Apply Session Settings", type="primary", use_container_width=True):
        st.session_state["llm_provider_override"] = prov
        st.session_state["llm_model_override"] = chosen_model
        st.session_state["llm_api_key_override"] = custom_key.strip()
        st.success(f"Applied session override: **{prov.title()}** (`{chosen_model}`).")
        st.rerun()
    if bc2.button("Reset to .env Defaults", use_container_width=True):
        for k in ("llm_provider_override", "llm_model_override", "llm_api_key_override"):
            st.session_state.pop(k, None)
        st.info("Reverted to `.env` configuration.")
        st.rerun()

    st.markdown("#### Persistent `.env` Setup")
    st.code(
        """# Copy .env.example to .env and update:
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash

# Optional OpenAI:
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini""",
        language="dotenv",
    )
