# PlayStore AI — RAG-Based Google Play Store App Intelligence System

An end-to-end **Retrieval-Augmented Generation (RAG)** platform built on the **Kaggle Google Play Store Apps** dataset. PlayStore AI lets users search Android apps in natural language, compare applications side-by-side, receive evidence-backed recommendations, ask multi-turn follow-up questions, and explore interactive analytics — with every AI response strictly grounded in retrieved dataset records and full source transparency.

---

## 1. Project Introduction

**PlayStore AI** transforms raw tabular Google Play Store data (`googleplaystore.csv` and `googleplaystore_user_reviews.csv`) into a semantic, searchable knowledge base powered by **Sentence Transformers**, **ChromaDB**, **BM25 hybrid retrieval**, and **Google Gemini** (with optional **OpenAI** support), presented inside a modern dark-themed **Streamlit** SaaS dashboard.

## 2. Problem Statement

Large app marketplaces contain thousands of applications with messy metadata (missing ratings, inconsistent size units like MB/KB, `+`/`,` install strings, shifted/corrupt rows, and duplicates). Standard LLM chatbots either lack access to the specific dataset or hallucinate ratings, prices, and download counts. Keyword-only filters also miss natural-language intent such as *"recommend free apps for learning programming"* or *"which of those are free?"*.

## 3. Project Objectives

- Ingest and rigorously clean the real Kaggle Google Play Store dataset without silently fabricating missing values.
- Convert each application record (and optional aggregated user review sentiments) into a descriptive RAG document with filterable metadata.
- Generate and cache dense vector embeddings using `sentence-transformers/all-MiniLM-L6-v2` with incremental update support.
- Persist embeddings and metadata locally in **ChromaDB** (`playstore_apps` collection) and combine semantic search with **BM25 keyword search** and reranking.
- Ground every LLM response strictly in retrieved records and exact Pandas calculations (for dataset-wide statistics).
- Deliver a polished, multi-page **Streamlit** dashboard with full source transparency.

## 4. Technologies Used

| Layer | Technology |
| --- | --- |
| **UI & Dashboard** | Streamlit (custom dark SaaS CSS theme) |
| **Data Processing** | Pandas, NumPy, PyArrow (Parquet storage) |
| **Interactive Charts** | Plotly Express / Graph Objects |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) |
| **Vector Database** | ChromaDB (persistent local HNSW cosine index) |
| **Hybrid Keyword Search** | `rank-bm25` (`BM25Okapi`) + Reciprocal Rank Fusion (RRF) |
| **LLM Providers** | Google Gemini (`google-genai` SDK, default) & OpenAI (`openai` SDK, optional) |
| **Dataset Acquisition** | Kaggle API (`kaggle`) + validated manual CSV upload |
| **Config & Testing** | `python-dotenv`, `pytest` |

## 5. System Architecture

```text
playstore-ai/ (RAG Project/)
├── app.py                        # Home Dashboard
├── build_index.py                # CLI preprocessing, embedding & ChromaDB builder
├── requirements.txt
├── .env.example
├── .gitignore
├── .streamlit/config.toml        # Dark theme configuration
├── data/
│   ├── raw/                      # googleplaystore.csv & googleplaystore_user_reviews.csv
│   └── processed/                # apps_cleaned.parquet, preprocessing_report.json, embedding cache
├── vectorstore/                  # Persistent ChromaDB storage (playstore_apps)
├── src/
│   ├── config.py                 # Paths & environment settings
│   ├── utils.py                  # Logging, formatting, hashing, sanitization, upload validation
│   ├── data_loader.py            # Kaggle API download & CSV upload validation
│   ├── preprocessing.py          # Data cleaning, review aggregation, RAG doc & metadata builder
│   ├── embeddings.py             # Batched SentenceTransformer encoding + disk hash cache
│   ├── vector_database.py        # Persistent ChromaDB wrapper with metadata filtering & sync
│   ├── retriever.py              # Hybrid semantic + BM25 retriever + filter extraction + reranker
│   ├── llm_provider.py           # Configurable Gemini & OpenAI provider layer with error handling
│   ├── rag_pipeline.py           # Grounded RAG orchestration, follow-ups, comparisons, Pandas stats
│   ├── recommendations.py        # Evidence-backed app recommendation engine
│   ├── analytics.py              # Pure Pandas & Plotly analytics charts/KPIs
│   └── ui_components.py          # Shared dark SaaS components & cached Streamlit loaders
├── pages/
│   ├── 1_AI_Chatbot.py           # Conversational RAG Chatbot
│   ├── 2_App_Explorer.py         # Filterable App Explorer
│   ├── 3_App_Comparison.py       # Side-by-side App Comparison
│   ├── 4_AI_Recommendations.py   # Personalized AI Recommendations
│   ├── 5_Dataset_Analytics.py    # Interactive Plotly Analytics
│   ├── 6_Dataset_Management.py   # Kaggle download, upload, preprocessing, index & API settings
│   └── 7_About_Project.py        # Architecture & academic overview
└── tests/
    ├── test_preprocessing.py
    ├── test_retriever.py
    └── test_rag_pipeline.py
```

## 6. RAG Workflow

```text
User Natural-Language Query
        │
        ▼
Input Sanitization & Intent Detection
  ├── Follow-up filter? ("Which ones are free?") ──► Filter previously retrieved apps
  ├── Comparison? ("Compare Instagram and Snapchat") ──► Exact/fuzzy name lookup
  └── Standard query ──► Extract metadata constraints (category, Free/Paid, min rating, max price)
        │
        ▼
Hybrid Retrieval (ChromaDB Cosine + BM25 Lexical + RRF Fusion + Reranking)
        │
        ▼
Optional Exact Pandas Statistics (for global questions like averages/totals)
        │
        ▼
Grounded Prompt Construction (<retrieved_records> treated strictly as untrusted DATA)
        │
        ▼
LLM Generation (Google Gemini / OpenAI) with strict anti-hallucination system instruction
        │
        ▼
Response + Expandable Source Transparency Cards (Similarity Scores, Raw Docs, Metadata)
```

## 7. Dataset Source

- **Kaggle Dataset**: [Google Play Store Apps (`gauthamp10/google-playstore-apps`)](https://www.kaggle.com/datasets/gauthamp10/google-playstore-apps)
- **Primary File**: `Google-Playstore.csv` (**2,312,944** raw rows, 645.1 MB, 24 columns including `App Id`, `Developer Id`, `Rating Count`, `Minimum/Maximum Installs`, `Free`, `Currency`, `Minimum Android`, `Released`, `Ad Supported`, `In App Purchases`, and `Editors Choice`).
- **Indexing Strategy**: `build_index.py` streams all 2.31M rows in chunks to compute exact full-dataset statistics, then indexes the **top 15,000 highest-impact unique apps** (all Editors' Choice apps plus highest `Rating Count` / `Maximum Installs`) into ChromaDB for fast local RAG retrieval. Adjust with `--max-index-rows`.
- **Legacy Compatibility**: Also supports uploading `googleplaystore.csv` and optional `googleplaystore_user_reviews.csv` manually.

## 8. Installation Instructions

### Using `uv` (recommended)

```bash
uv venv --python 3.11 .venv
# Windows PowerShell
.venv\Scripts\activate
uv pip install -r requirements.txt
```

### Using standard `pip`

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## 9. Kaggle API Setup

You have **two ways** to provide the dataset:

1. **Kaggle API (automated):**
   - Go to [Kaggle Account Settings](https://www.kaggle.com/settings) → **API** → **Create New Token** to download `kaggle.json`.
   - Either place `kaggle.json` at `~/.kaggle/kaggle.json` (on Windows: `C:\Users\<YourName>\.kaggle\kaggle.json`), **OR** add `KAGGLE_USERNAME` and `KAGGLE_KEY` to your `.env` file.
   - Run `python build_index.py --download` or use **Dataset Management → Download from Kaggle**.
2. **Manual CSV Upload:**
   - Download `googleplaystore.csv` (and optionally `googleplaystore_user_reviews.csv`) manually and upload them in **Dataset Management → Option B: Upload CSV Manually**.

## 10. Gemini API Key Setup

1. Create a free/paid API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Set your key and preferred model in `.env`:
   ```env
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.8-flash
   ```
4. *(Optional)* To use OpenAI instead:
   ```env
   LLM_PROVIDER=openai
   OPENAI_API_KEY=your_openai_api_key_here
   OPENAI_MODEL=gpt-4o-mini
   ```

> **Security note:** `.env` is listed in `.gitignore`. API keys are never hardcoded or exposed in frontend code. You can also supply a temporary in-memory key per session under **Dataset Management → 4. LLM API Settings**.

## 11. How to Run the Project

### Step 1: Build the Processed Dataset & ChromaDB Vector Index

```bash
# If dataset CSVs are already in data/raw/
python build_index.py

# Or download from Kaggle first (requires Kaggle credentials)
python build_index.py --download

# Force full recomputation of embeddings & ChromaDB rebuild
python build_index.py --rebuild
```

### Step 2: Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Step 3: Run Automated Tests

```bash
pytest -v
```

## 12. Features

- **Home Dashboard**: Live KPI cards, quick AI search bar, popular category shortcuts, recent questions, and navigation cards.
- **AI Chatbot (Multi-Turn RAG)**: Context-aware follow-ups (e.g., *"Find the best gaming apps"* → *"Which ones are free?"*), configurable Top K / similarity threshold / hybrid / reranking / metadata filters, suggested prompts, and expandable source evidence cards.
- **App Explorer**: Instant Pandas search, category/pricing/content-rating/rating-range filters, sorting, and raw RAG document inspector.
- **App Comparison**: Compare 2–5 apps side-by-side in a transposed table with Plotly comparison charts and grounded LLM analysis.
- **AI Recommendations**: Scenario presets, structured scoring combining semantic relevance + rating + log-reviews + log-installs + sentiment, and evidence-backed explanations.
- **Dataset Analytics**: Interactive Plotly dashboards (category distribution, Free vs Paid donut, rating histogram, paid price distribution, average rating by category, rating vs installs scatter, content ratings, top-rated & most-installed leaderboards).
- **Dataset Management**: Kaggle API download, validated CSV uploads, schema & missingness inspection, preprocessing report, incremental ChromaDB sync/rebuild, and session LLM configuration.
- **Source Transparency & Anti-Hallucination**: Every response lists retrieved app names, metadata pills, semantic & BM25 scores, and expandable raw document text.

## 13. Screenshots Section

> Run `streamlit run app.py` and capture screenshots of your deployment here:
> - `docs/screenshots/home_dashboard.png` — Home Dashboard
> - `docs/screenshots/ai_chatbot.png` — Conversational RAG Chatbot with Sources
> - `docs/screenshots/app_comparison.png` — Side-by-Side Comparison Table & Charts
> - `docs/screenshots/dataset_analytics.png` — Interactive Plotly Analytics

## 14. Future Enhancements

- Cross-encoder reranker (e.g., `ms-marco-MiniLM-L-6-v2`) toggle for higher precision on nuanced queries.
- Live Play Store scraper integration for continuously updated app metrics.
- User feedback (thumbs up/down) logging and automated RAG evaluation (RAGAS / faithfulness metrics).
- Exportable PDF/Markdown comparison and analytics reports.
- Optional FastAPI REST backend decoupled from the Streamlit frontend.
#   P L A Y S T O R E - A I - R A G -  
 #   P L A Y S T O R E - A I - R A G -  
 #   P L A Y S T O R E - A I - R A G -  
 