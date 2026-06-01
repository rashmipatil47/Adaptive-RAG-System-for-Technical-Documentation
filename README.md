# Adaptive Learning RAG System

A production-grade Retrieval-Augmented Generation (RAG) system where **user feedback continuously improves retrieval quality** through a feedback-aware reranking mechanism.

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                  Retrieval Pipeline                  │
│                                                     │
│  MultiQuery Expander (3 phrasings via Claude)       │
│       │                                             │
│  HyDE (Hypothetical Document Embeddings)            │
│       │                                             │
│  Dense Retrieval (Qdrant)  +  BM25 Keyword Search  │
│       │                                             │
│  Feedback-Aware Reranker                            │
│    • Cohere Rerank score  × 0.7                    │
│    • User feedback boost  × 0.3                    │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                 Generation Pipeline                  │
│                                                     │
│  Claude (claude-sonnet-4-20250514)                  │
│       │                                             │
│  Self-Evaluation (Faithfulness + Hallucination)     │
│       │                                             │
│  Sentence-Level Citation Builder                    │
└─────────────────────────────────────────────────────┘
    │
    ▼
Answer + Citations + Confidence Score
    │
    ▼ (User rates 1-5)
┌─────────────────────────────────────────────────────┐
│                  Feedback Loop                       │
│                                                     │
│  Rating saved → Source reputation updated           │
│  Next query: high-rated sources get boost ↑         │
│  Next query: low-rated sources get penalty ↓        │
└─────────────────────────────────────────────────────┘
```

## Key Design Decisions

### Feedback-Aware Reranking Formula

```python
final_score = cohere_score * 0.7 + feedback_boost * 0.3

# Where:
feedback_boost = (avg_rating - 1) / 4   # Maps 1-5 → 0-1
# Rating 1.0 → boost 0.00 (penalised)
# Rating 3.0 → boost 0.50 (neutral, default for new sources)
# Rating 5.0 → boost 1.00 (maximum boost)
```

Cohere remains dominant (70%) to prevent poorly-worded but popular content from gaming the system. Feedback provides a meaningful edge (30%) for sources consistently rated well.

A 5-minute TTL in-memory cache prevents a DB round-trip on every rerank call.

### HyDE (Hypothetical Document Embeddings)

Generates a hypothetical answer to the query via Claude, embeds that instead of the raw query. The hypothetical answer's embedding is closer to real answer documents in vector space than the raw query's embedding.

### MultiQuery Expansion

Generates 3 alternative phrasings via Claude (temperature=0.7 for diversity), retrieves in parallel, merges results. Improves recall for queries where user vocabulary doesn't match document vocabulary.

### Self-Evaluation Before Return

Every generated answer is evaluated for faithfulness and hallucination before being returned. If `faithfulness < 0.7`, the pipeline retries with a degraded strategy:
1. HyDE → disabled (retry with plain dense)
2. Hybrid → dense only
3. Return best answer found

## Stack

| Component | Technology |
|-----------|-----------|
| API | FastAPI + async |
| LLM | Anthropic Claude (claude-sonnet-4-20250514) |
| Embeddings | HuggingFace all-MiniLM-L6-v2 |
| Vector Store | Qdrant |
| Sparse Search | BM25 (rank_bm25) |
| Reranking | Cohere Rerank v3 |
| Database | PostgreSQL + SQLAlchemy async |
| Task Queue | Celery + Redis |
| Observability | Langfuse |
| Analytics | Snowflake (optional) |
| Evaluation | RAGAS + Claude judge |

## Quick Start

### 1. Clone and configure

```bash
git clone <repo>
cd adaptive-rag-system
cp .env.example .env
# Edit .env — at minimum set ANTHROPIC_API_KEY and COHERE_API_KEY
```

### 2. Start with Docker Compose

```bash
docker-compose up -d
```

Services started:
- `http://localhost:8000` — FastAPI app
- `http://localhost:5555` — Flower (Celery monitoring)
- `http://localhost:6333` — Qdrant
- PostgreSQL on port 5432
- Redis on port 6379

### 3. Verify health

```bash
curl http://localhost:8000/health
```

### 4. Query the system

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I use asyncio in Python?"}'
```

### 5. Submit feedback

```bash
curl -X POST http://localhost:8000/feedback/{query_id} \
  -H "Content-Type: application/json" \
  -d '{"rating": 4, "comment": "Good answer, covered the basics"}'
```

### 6. Ingest new documents

```bash
# Web page
curl -X POST http://localhost:8000/ingest/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://docs.python.org/3/library/asyncio.html"}'

# GitHub repo
curl -X POST http://localhost:8000/ingest/github \
  -H "Content-Type: application/json" \
  -d '{"repo_url": "https://github.com/tiangolo/fastapi"}'

# PDF
curl -X POST http://localhost:8000/ingest/pdf \
  -F "file=@/path/to/document.pdf"
```

### 7. Check ingestion status

```bash
curl http://localhost:8000/ingest/status/{task_id}
```

## Running Evaluations

```bash
# Single strategy
python -m eval.run_eval --strategy hybrid_hyde --samples 5

# A/B/C comparison (Strategy A: dense, B: hybrid, C: full pipeline)
python -m eval.run_eval --ab-comparison --samples 10

# Full evaluation on all 20 golden samples
python -m eval.run_eval --ab-comparison
```

Results saved to `eval/results/`.

## API Reference

Interactive docs: `http://localhost:8000/docs`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/query` | POST | Answer a question |
| `/query/{id}` | GET | Get stored query |
| `/query` | GET | List queries |
| `/query/stream` | POST | Streaming SSE response |
| `/ingest/url` | POST | Ingest web page |
| `/ingest/pdf` | POST | Ingest PDF file |
| `/ingest/github` | POST | Ingest GitHub repo |
| `/ingest/markdown` | POST | Ingest Markdown file |
| `/ingest/status/{task_id}` | GET | Check ingestion status |
| `/feedback/{query_id}` | POST | Submit rating (1-5) |
| `/health` | GET | System health check |

## Environment Variables

See `.env.example` for full list. Required:

```bash
ANTHROPIC_API_KEY=sk-ant-...
COHERE_API_KEY=...
```

Optional (have defaults for local dev):
```bash
DATABASE_URL=postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb
QDRANT_HOST=localhost
REDIS_URL=redis://localhost:6379/0
LANGFUSE_PUBLIC_KEY=...   # Observability
SNOWFLAKE_ENABLED=false   # Analytics
```

## Project Structure

```
adaptive-rag-system/
├── main.py                    # FastAPI app, lifespan, routers
├── config.py                  # Pydantic Settings
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
│
├── db/
│   ├── models.py              # SQLAlchemy ORM models
│   ├── connection.py          # Async engine, session factory
│   └── crud.py                # All database operations
│
├── ingestion/
│   ├── loaders/               # PDF, Web, GitHub, Markdown loaders
│   ├── chunkers/              # Adaptive, Semantic, Code, Markdown chunkers
│   ├── pipeline.py            # Orchestration: load→chunk→embed→store
│   └── tasks.py               # Celery async tasks
│
├── retrieval/
│   ├── embeddings.py          # HuggingFace embedding model
│   ├── vector_store.py        # Qdrant operations
│   ├── bm25_store.py          # BM25 sparse index
│   ├── hyde.py                # Hypothetical Document Embeddings
│   ├── multi_query.py         # MultiQuery expansion
│   ├── reranker.py            # Feedback-aware Cohere reranker ← key file
│   └── hybrid_retriever.py   # Full pipeline orchestration
│
├── generation/
│   ├── prompts.py             # All prompt templates
│   ├── citation_builder.py    # Sentence-level citation extraction
│   ├── self_evaluator.py      # Faithfulness + hallucination detection
│   └── generator.py           # End-to-end generation with retry logic
│
├── feedback/
│   ├── collector.py           # Save ratings, trigger reputation update
│   └── aggregator.py          # Compute per-source avg ratings
│
├── analytics/
│   └── snowflake_client.py    # Optional Snowflake logging
│
├── observability/
│   └── langfuse_client.py     # Langfuse tracing helpers
│
├── api/
│   ├── schemas.py             # All Pydantic request/response models
│   └── routes/
│       ├── query.py           # Query endpoints
│       ├── ingest.py          # Ingestion endpoints
│       ├── feedback.py        # Feedback endpoint
│       └── health.py          # Health check
│
├── eval/
│   ├── golden_dataset.json    # 20 hand-curated Q&A pairs
│   ├── ragas_eval.py          # RAGAS evaluation harness
│   ├── ab_comparison.py       # A/B/C strategy comparison
│   └── run_eval.py            # CLI entry point
│
└── scripts/
    └── seed_documents.py      # Idempotent document seeder
```
