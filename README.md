# 🔍 RAG Infrastructure & MCP Data Pipeline

[![CI](https://github.com/itsnikhile/rag-mcp-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/itsnikhile/rag-mcp-pipeline/actions/workflows/ci.yml)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](#-tech-stack)
[![pgvector](https://img.shields.io/badge/Vector%20Store-pgvector-336791?logo=postgresql&logoColor=white)](#-tech-stack)
[![MCP](https://img.shields.io/badge/MCP-server-8A63D2)](#%EF%B8%8F-mcp-tools)

> RAG infrastructure that turns messy, multi-source data into grounded context for Claude. Data is cleaned and quality-scored on ingest, stored in pgvector, and served through an MCP server and a FastAPI layer with hybrid retrieval.

Built by [Nikhil E](https://github.com/itsnikhile), AI & Data Engineer.

<p align="center">
  <img src="docs/assets/how-it-works.gif" width="900"
       alt="Animated diagram. Ingest: sources flow through normalize, profile (quality score 0.94), chunk, embed, into pgvector. Query: Claude calls the MCP server's search_data tool, which runs dense and full-text search against pgvector in parallel, fuses the rankings with RRF, and returns chunks with sources to Claude.">
</p>

## 🎯 What This Project Does

Most RAG demos start with clean PDFs. Real enterprise data doesn't look like that. It arrives as messy CSVs, inconsistent JSON, database tables, and API responses, with mismatched column names, mixed types, duplicates, and missing values.

This system handles that end to end. It ingests **messy, multi-source data**, cleans and normalizes it, chunks and embeds it into a vector store, and exposes it through:

- An **MCP server** so Claude (Claude Code, Claude Desktop, or any MCP client) can search, inspect, profile, and query the data directly
- A **FastAPI REST layer** with search, ingest, profile, sources, and evaluation endpoints
- **Retrieval evaluation** (precision@k, recall@k, MRR) on the same code path that serves queries

## ✨ Highlights

- **Messy data in, grounded context out:** column-alias remapping (`email_address`, `e_mail`, `mail` → `email`), type coercion, deduplication, and text / date / phone / email standardization before anything is embedded
- **Data quality is measured, not assumed:** every source is profiled for null rates, duplicate rate, cardinality, outliers, and schema drift, with a 0.0 to 1.0 quality score returned on ingest
- **Hybrid retrieval:** dense embeddings (pgvector, HNSW) and Postgres full-text search (GIN) fused with Reciprocal Rank Fusion
- **Built for agents:** 5 MCP tools, including a SQL tool that runs inside a read-only transaction with a timeout and a hard row cap
- **Evaluation is a first-class endpoint:** `POST /evaluate` on labeled test queries

## 🔀 How hybrid search works

<p align="center">
  <img src="docs/assets/rrf-fusion.gif" width="900"
       alt="Animated Reciprocal Rank Fusion example. Dense search ranks late-ship-1042, delay-policy, refund-2210, weather-ops, carrier-sla. Full-text ranks refund-2210, late-ship-1042, refund-policy, carrier-sla, returns-faq. Each chunk scores 1/(60+rank) per list; summing gives the fused order late-ship-1042, refund-2210, carrier-sla, delay-policy, refund-policy.">
</p>

The question is embedded with the same model used at indexing time. Dense (cosine, HNSW) and full-text (`ts_rank`, GIN) retrieval each return a ranked list, and each chunk scores `Σ 1 / (60 + rank)` across the lists it appears in. RRF works on **ranks**, not raw scores, so cosine similarity and `ts_rank` never need to be put on the same scale, and chunks that both retrievers agree on rise to the top. Every result keeps its `source_id`.

## 🛠️ MCP Tools

The MCP server (`rag-data-server`, stdio transport) registers 5 tools:

| Tool | What it does |
|---|---|
| `search_data` | Hybrid (or dense-only) search over indexed chunks, optional per-source filter |
| `get_context` | Assemble grounded context for a topic within a token budget |
| `query_schema` | List indexed sources, or inspect one source's chunk count, dates, and metadata keys |
| `profile_dataset` | Run a data quality profile on an indexed source |
| `run_sql` | Run a read-only `SELECT` / `WITH` query (see guardrails below) |

**`run_sql` guardrails:** queries are validated in `src/mcp_server/sql_guard.py` (single statement, `SELECT`/`WITH` only, comments stripped), wrapped so the row cap (default 100, max 1000) always applies, and executed inside a `READ ONLY` transaction with a statement timeout (`MCP_SQL_TIMEOUT_MS`, default 15 s). The database enforces read-only even if a query slips past the string checks. In production, also point the MCP server at a database role that only has `SELECT` grants.

## ▶️ Demo

Once the API is running (see Quick Start below):

**1. Ingest a CSV, cleaned, profiled, chunked, embedded, and indexed in one call:**

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "source_type": "csv",
    "source_path": "path/to/your.csv",
    "source_id": "my_source",
    "text_columns": ["description"]
  }'
```

The response reports `rows_ingested`, `chunks_indexed`, a data `quality_score`, and any `issues` found during cleaning and profiling.

**2. Run a hybrid search:**

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{ "query": "your natural language question", "top_k": 5 }'
```

Each result returns the chunk content, `source_id`, relevance `score`, `rank`, and metadata, plus the query `latency_ms`.

**3. List what's indexed, or evaluate retrieval quality:**

```bash
curl http://localhost:8000/sources

curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "top_k": 5,
    "test_queries": [
      { "query": "your test question", "relevant_ids": ["chunk_id_1"] }
    ]
  }'
```

**4. Or let Claude use the data directly:** add the server to your MCP client config (e.g. Claude Desktop's `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "rag-data-server": {
      "command": "/absolute/path/to/rag-mcp-pipeline/.venv/bin/python",
      "args": ["-m", "src.mcp_server.server"],
      "cwd": "/absolute/path/to/rag-mcp-pipeline",
      "env": {
        "DATABASE_URL": "postgresql://raguser:ragpass@localhost:5432/ragdb",
        "OPENAI_API_KEY": "your-openai-api-key"
      }
    }
  }
}
```

For Claude Code, from the repo root:

```bash
claude mcp add rag-data-server \
  -e DATABASE_URL=postgresql://raguser:ragpass@localhost:5432/ragdb \
  -e OPENAI_API_KEY=your-openai-api-key \
  -- .venv/bin/python -m src.mcp_server.server
```

## 🏗️ Architecture

<details>
<summary>Component diagram (Mermaid)</summary>

```mermaid
flowchart TD
    A["Raw sources<br/>CSV · JSON · PostgreSQL · REST APIs"] --> B["Connectors<br/>src/ingestion/connectors.py"]
    B --> C["SchemaNormalizer<br/>alias remapping · type coercion · dedup"]
    C --> D["DataProfiler<br/>null / duplicate / anomaly checks<br/>quality score + schema drift"]
    D --> E["DocumentChunker<br/>fixed · sentence · paragraph"]
    E --> F["VectorStore<br/>OpenAI text-embedding-3-small · 1536 dims"]
    F --> G[("PostgreSQL + pgvector<br/>rag_chunks table<br/>HNSW + full-text GIN indexes")]
    G --> H["Hybrid search<br/>dense + full-text, fused with RRF"]
    H --> I["FastAPI REST API<br/>/search · /ingest · /profile<br/>/sources · /evaluate"]
    H --> J["MCP Server<br/>search_data · get_context · query_schema<br/>profile_dataset · run_sql"]
    I --> K["Developers / applications"]
    J --> L["Claude Code / AI agents"]
```

</details>

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker (for the pgvector database)
- An OpenAI API key (used for embeddings)

### 1. Clone & install

```bash
git clone https://github.com/itsnikhile/rag-mcp-pipeline.git
cd rag-mcp-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
cp .env.example .env   # then fill in OPENAI_API_KEY
```

### 2. Start the stack

```bash
export OPENAI_API_KEY="your-openai-api-key"
docker compose -f infra/docker-compose.yml up -d --build   # pgvector + API on :8000
```

Or run only the database in Docker and the API locally:

```bash
docker compose -f infra/docker-compose.yml up -d db
export DATABASE_URL="postgresql://raguser:ragpass@localhost:5432/ragdb"
uvicorn src.api.main:app --reload --port 8000
```

The credentials above are local-development defaults that match `infra/docker-compose.yml` and CI. Use real secrets anywhere else.

### 3. Connect Claude

Add the MCP server as shown in [Demo step 4](#%EF%B8%8F-demo). The MCP server speaks stdio, so your MCP client starts it on demand, so there is nothing to leave running.

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/search` | Hybrid or dense search (`query`, `top_k` 1 to 50, optional `source_filter`, `hybrid` on by default) |
| `POST` | `/ingest` | Ingest, clean, chunk, embed, and index a CSV / JSON source; returns rows, chunks, quality score, issues |
| `POST` | `/profile` | Data quality profile for an indexed source, including its quality score |
| `GET` | `/sources` | Indexed sources with chunk counts and first / last indexed times |
| `POST` | `/evaluate` | Retrieval evaluation on labeled test queries (precision@k, recall@k, MRR) |

## 📊 Evaluation

Retrieval quality is evaluated with the same code path used to serve queries:

- **Metrics:** precision@k, recall@k, and MRR, computed by `VectorStore.evaluate_retrieval()` and exposed through `POST /evaluate`
- **Inputs:** labeled test queries, `{ "query": "...", "relevant_ids": ["chunk_id", ...] }`
- **Latency** is returned on every `/search` response (`latency_ms`)
- **Data quality** is scored on every ingest (0.0 to 1.0, penalizing null rate, duplicate rate, and detected anomalies), so a bad source is visible before it degrades answers

Scores depend on your data and labeled set, so run `/evaluate` against your own sources.

## 🗂️ Project Structure

```
rag-mcp-pipeline/
├── src/
│   ├── ingestion/connectors.py    # CSV, JSON, PostgreSQL, REST API connectors
│   ├── cleaning/
│   │   ├── normalizer.py          # Schema remapping, type casting, dedup
│   │   └── profiler.py            # Quality profiling, anomaly & drift detection
│   ├── rag/
│   │   ├── chunker.py             # Fixed, sentence & paragraph chunking
│   │   └── vector_store.py        # pgvector indexing, hybrid search + RRF, evaluation
│   ├── mcp_server/
│   │   ├── server.py              # MCP server (rag-data-server), 5 tools
│   │   └── sql_guard.py           # Validation for the read-only run_sql tool
│   └── api/
│       ├── main.py                # FastAPI app & lifecycle
│       └── routes.py              # search, ingest, profile, sources, evaluate
├── tests/unit/                    # normalizer, profiler, chunker, SQL guard, search SQL
├── infra/docker-compose.yml       # pgvector, API, and (on-demand) MCP services
├── scripts/render_readme_gifs.py  # Regenerates the README animations
├── docs/
│   ├── assets/                    # README GIFs
│   └── rag_mcp_pipeline_presentation.pptx
├── .github/workflows/ci.yml       # Lint, tests (3.11/3.12), Docker build
├── Dockerfile
├── pyproject.toml
├── requirements.txt               # runtime
└── requirements-dev.txt           # + pytest, ruff, black
```

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Data ingestion | pandas, SQLAlchemy, httpx |
| Cleaning & profiling | pandas, NumPy, custom normalizer and profiler |
| Chunking | Custom `DocumentChunker`: fixed (with overlap), sentence, paragraph |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims, batched) |
| Vector store | PostgreSQL 16 + pgvector, HNSW (vectors), GIN (full-text) |
| Retrieval | Hybrid dense + full-text, Reciprocal Rank Fusion (k = 60) |
| MCP server | MCP Python SDK 1.x, stdio transport |
| API | FastAPI + Uvicorn, Pydantic models |
| Testing & CI | pytest, Ruff, Black, GitHub Actions |
| Infrastructure | Docker, Docker Compose |

## 🧪 Testing & CI

```bash
pytest tests/unit
ruff check src/ tests/
black --check src/ tests/
```

The unit tests need no database or API key: the search SQL is checked by rendering the exact query and parameters psycopg2 would send. GitHub Actions runs lint and tests on Python 3.11 and 3.12 and builds the Docker image.

## 🗺️ Roadmap

- Semantic and structured (field-aware) chunking. The enum values exist and currently fall back to sentence chunking with a logged warning
- Integration tests against the pgvector service container in CI
- Expose the PostgreSQL and REST API connectors through `POST /ingest` (the API route handles CSV / JSON today)
- Publish evaluation results on a sample dataset as a worked example

## License

[MIT](LICENSE)
