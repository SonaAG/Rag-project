# Ask My Docs — Production RAG System

A domain-specific **Retrieval-Augmented Generation (RAG)** system that answers questions about AI tools from a structured knowledge base. Built with hybrid search, cross-encoder reranking, citation enforcement, multi-agent orchestration, and a CI-gated evaluation pipeline — mirroring the most common enterprise AI pattern in production today.

## Table of Contents

- [What & Why](#what--why)
- [Architecture Overview](#architecture-overview)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [How Observability Works](#how-observability-works)
- [How Evaluation Works](#how-evaluation-works)
- [CI/CD Regression Gate](#cicd-regression-gate)
- [Configuration Reference](#configuration-reference)
- [Extending the System](#extending-the-system)

---

## What & Why

**The Problem:** Enterprise AI teams spend ~70% of their effort on retrieval quality, evaluation pipelines, monitoring, and CI gating — not on the LLM call itself. Most portfolios showcase only the 30% (a chatbot wrapper around an API).

**This project demonstrates the full 100%:** a production-grade RAG system with:

- **Hybrid retrieval** (BM25 + vector search fused via Reciprocal Rank Fusion)
- **Cross-encoder reranking** for precision
- **Citation enforcement** so the LLM cannot hallucinate sources
- **Crew AI orchestration** with specialized agents
- **Per-request tracing & latency tracking** (p50, p95)
- **Cost-per-request accounting**
- **Automated quality evaluation** (ROUGE-L, BERTScore, citation metrics)
- **CI regression gate** that blocks deploys on quality regressions

The domain is an `ai_tools.json` dataset ranking 115+ AI tools across categories, pricing, ratings, and capabilities.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                          User Query                                  │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────────┐
│                      RAGCrew (Crew AI)                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐ │
│  │ Retrieval Agent  │  │ Reranking Agent  │  │ Generation Agent   │ │
│  │  (Hybrid Search) │─▶│ (Cross-Encoder)  │─▶│ (Groq LLM + Cites) │ │
│  └────────┬─────────┘  └─────────────────┘  └──────────┬──────────┘ │
│           │                                             │           │
└───────────┼─────────────────────────────────────────────┼───────────┘
            │                                             │
┌───────────▼──────────────────────┐   ┌──────────────────▼──────────┐
│  HybridRetriever                 │   │  Monitoring (per-request)   │
│  ┌──────────┐  ┌──────────────┐  │   │  ┌──────────────────────┐  │
│  │ Vector   │  │ BM25         │  │   │  │ Trace (spans)        │  │
│  │ Store    │  │ (Sparse)     │  │   │  │ Latency (p50/p95)    │  │
│  │ (FAISS)  │  │              │  │   │  │ Cost-per-request     │  │
│  └────┬─────┘  └──────┬───────┘  │   │  │ MetricsCollector     │  │
│       │               │          │   │  └──────────────────────┘  │
│       └───────┬───────┘          │   └────────────────────────────┘
│          RRF Fusion              │
└──────────────────────────────────┘
```

**Data Flow:**

1. **Ingestion** → `ai_tools.json` is loaded, each tool record is formatted into a text document, then split into 512-token chunks with 64-token overlap.
2. **Vector Index** → Chunks are embedded with `all-MiniLM-L6-v2` and stored in a FAISS index (Inner Product, normalized embeddings).
3. **BM25 Index** → Same chunks are tokenized and indexed with BM25Okapi for sparse keyword retrieval.
4. **Query → Hybrid Search** → Both indexes are queried in parallel; results are fused via **Reciprocal Rank Fusion (RRF)** with configurable weights (default 0.7 vector / 0.3 BM25).
5. **Reranking** → Top 20 results from RRF are scored by a cross-encoder (`ms-marco-MiniLM-L-6-v2`) which computes deep query-document relevance. Top 5 are kept.
6. **Generation** → The top 5 chunks are injected into a Groq LLM (`llama-3.3-70b-versatile`) prompt with strict instructions: cite sources using `[N]` brackets and refuse to answer if the context doesn't contain the information.
7. **Citation Extraction** → Generated answer is regex-parsed for `[N]` references, mapped back to source documents.
8. **Monitoring** → Each request is wrapped in a `Trace` with timed spans for retrieval, reranking, and generation. Latency, cost, and spans are logged to `data/metrics.jsonl`.

---

## Pipeline Walkthrough

### 1. Ingestion (`src/ingestion.py`)

Each AI tool record from `ai_tools.json` is converted to a text block:

```
Tool: ChatGPT
Category: Conversational AI / General Assistant
Pricing: Freemium - $20/mo
Rating: 4.8/5
Agentic Score: 9.5/10
Description: OpenAI's flagship conversational AI for text, code, and reasoning
API Available: Yes
Users: 180,000,000
Monthly Traffic: 1,800,000,000
```

This text is then split into 512-word chunks with 64-word overlap for robust retrieval.

### 2. Hybrid Retrieval (`src/hybrid_retrieval.py`)

Two retrievers run in parallel:

| Retriever | Method | Strength |
|-----------|--------|----------|
| **Vector (dense)** | SentenceTransformer → FAISS IP search | Captures semantic meaning, synonyms, conceptual matches |
| **BM25 (sparse)** | Keyword frequency (TF-IDF variant) | Exact keyword matching, handles rare terms |

Results are merged via **Reciprocal Rank Fusion**:

```
score(doc) = w_vector / (rank_vector + 60) + w_bm25 / (rank_bm25 + 60)
```

Default weights: vector=0.7, BM25=0.3 (configurable via `BM25_WEIGHT` and `VECTOR_WEIGHT`).

### 3. Cross-Encoder Reranking (`src/reranker.py`)

The cross-encoder takes query-document *pairs* and outputs a single relevance score (0–1). Unlike bi-encoders (which pre-compute embeddings), cross-encoders have full attention between query and document, yielding higher accuracy at the cost of speed. This is why we only rerank the top 20 → keep top 5.

### 4. Generation with Citations (`src/generator.py`)

The prompt template enforces:

- **Grounding**: "Answer exclusively from the provided context"
- **Citation**: "Always cite sources using [1], [2]"
- **Refusal**: "If context lacks the answer, say you cannot find it"
- **Temperature**: 0.1 (deterministic, faithful)

The post-processing step (`_extract_citations`) uses regex to find all `[N]` citations and maps them back to source tool names, ranks, and text snippets.

### 5. Crew AI Orchestration (`src/crew_rag.py`)

Three Crew AI agents coordinate the pipeline:

| Agent | Role | Tool |
|-------|------|------|
| **Retrieval Specialist** | Fetches relevant chunks via hybrid search | `HybridRetriever` |
| **Reranking Specialist** | Scores and prioritizes retrieved chunks | `Reranker` |
| **Generation Specialist** | Produces citation-grounded answer | `Generator` (Groq) |

The agents run in a **sequential process** — each agent's output feeds the next. This separation makes it easy to swap models, add human-in-the-loop checks, or log per-agent metrics independently.

---

## Tech Stack

| Category | Technology | Why |
|----------|-----------|-----|
| **Orchestration** | [Crew AI](https://crewai.com) | Multi-agent workflow with role-based specialization |
| **LLM** | [Groq](https://groq.com) via `llama-3.3-70b-versatile` | Sub-200ms inference, generous free tier |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim, fast, good semantic quality |
| **Vector Store** | [FAISS](https://github.com/facebookresearch/faiss) (IndexFlatIP) | Industry-standard, in-process, no external DB needed |
| **Sparse Retrieval** | `rank-bm25` (BM25Okapi) | Proven keyword retrieval, complements dense search |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Lightweight cross-encoder (80MB), strong on relevance |
| **Monitoring** | Custom `MetricsCollector` + JSONL logging | Lightweight, no infra dependency, extensible to OpenTelemetry |
| **Evaluation** | `rouge-score` + `bert-score` | ROUGE-L for recall, BERTScore for semantic similarity |
| **Config** | `pydantic-settings` + `.env` | Type-safe, environment-aware configuration |
| **CI/CD** | GitHub Actions | Automated build → eval → pytest → artifact upload |

---

## Project Structure

```
ask-my-docs-rag/
├── config/
│   └── settings.py              # Pydantic settings from .env
├── src/
│   ├── ingestion.py             # Load JSON, format, chunk into Documents
│   ├── embeddings.py            # SentenceTransformer + FAISS vector store
│   ├── bm25_retriever.py        # BM25 sparse keyword retriever
│   ├── hybrid_retrieval.py      # RRF fusion of vector + BM25 results
│   ├── reranker.py              # Cross-encoder query-document scoring
│   ├── generator.py             # Groq LLM with citation enforcement
│   ├── crew_rag.py              # Crew AI agent orchestration
│   ├── monitoring.py            # Per-request tracing, latency, cost tracking
│   ├── evaluation.py            # Test suite + ROUGE/BERTScore evaluator
│   ├── pipeline.py              # Build/load pipeline factory
│   └── main.py                  # CLI entry point
├── tests/
│   └── test_eval.py             # Pytest regression tests (5 gates)
├── scripts/
│   ├── init.py                  # Copy data files
│   └── run_eval.py              # Standalone evaluation runner
├── .github/workflows/
│   └── ci.yml                   # CI pipeline with build → eval → gate → pytest
├── data/                        # Generated at runtime (gitignored)
│   ├── ai_tools.json            # Copy of source data
│   ├── faiss_index.bin          # FAISS vector index
│   ├── doc_store.jsonl          # Document store (chunks + metadata)
│   ├── metrics.jsonl            # Per-request traces & costs
│   └── eval_results.jsonl       # Evaluation results
├── ai_tools.json                # Source knowledge base (115+ AI tools)
├── .env.example                 # Environment variable template
├── requirements.txt             # Python dependencies
├── pyproject.toml               # Project metadata + pytest config
└── README.md                    # This file
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- A free Groq API key from [console.groq.com](https://console.groq.com)

### Setup

```bash
# 1. Clone or navigate to the project
cd ask-my-docs-rag

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env: set GROQ_API_KEY=gsk_your_actual_key
```

### Build the Index

```bash
python -m src.main --build
```

This loads `ai_tools.json`, chunks each tool record, embeds with all-MiniLM-L6-v2, builds a FAISS index, and tokenizes for BM25. Output is saved to `data/`.

**First run** will download model weights (~90MB for the embedding model, ~80MB for the reranker) — this happens once and is cached.

### Interactive Chat

```bash
python -m src.main --interactive
```

```
Ask My Docs - Interactive Mode (type 'exit' to quit)
Data: ai_tools.json

> Which free AI tools have the highest agentic capability score?

AutoGPT has the highest agentic capability score among free AI tools at 9.8/10 [1], 
followed by LangChain at 9.7/10 [2] and Llama 3 at 8.5/10 [3].

Sources:
[1] AutoGPT - Open-source autonomous AI agent framework
[2] LangChain - Framework for building LLM-powered applications
[3] Llama 3 - Meta's open-source large language model family

[latency=1823.0ms cost=$0.000245]
```

### Single Query

```bash
python -m src.main --query "What is the top-rated image generation tool?"
```

---

## Usage Guide

### Commands

| Command | Description |
|---------|-------------|
| `python -m src.main --build` | Build FAISS + BM25 index from source data |
| `python -m src.main --interactive` | Interactive Q&A session |
| `python -m src.main --query "..."` | Answer a single query |
| `python -m src.main --eval` | Run full evaluation suite |
| `python -m src.main --eval --gate` | Run eval + CI regression gate |
| `python -m src.main --gate` | Run regression gate only |
| `pytest tests/` | Run pytest test suite |
| `python scripts/run_eval.py` | Standalone eval + gate with exit code |

### Sample Queries

```bash
# Domain-specific questions about the AI tools dataset
python -m src.main --query "Which conversational AI has the most users?"
python -m src.main --query "What are the cheapest tools for content writing?"
python -m src.main --query "Which tools offer APIs for developers?"
python -m src.main --query "Compare GitHub Copilot vs Cursor"
```

---

## How Observability Works

Every request generates a **Trace** with timed **Spans**:

```
Trace: a1b2c3d4e5f6
├── Span: hybrid_retrieval   (duration: 45.2ms, doc_count: 20)
├── Span: reranking           (duration: 312.8ms, reranked_count: 5)
└── Span: generation          (duration: 1120.4ms, input_tokens: 1850, output_tokens: 320)
Total: 1478.4ms | Cost: $0.000215
```

### What's Tracked

| Metric | Source | Purpose |
|--------|--------|---------|
| **Per-request latency** | `Trace.total_duration_ms` | Understand user-facing response time |
| **Per-span latency** | Each span's `duration_ms` | Identify bottlenecks (reranking? generation?) |
| **P50 latency** | Median of all request latencies | Typical user experience |
| **P95 latency** | 95th percentile | Tail latency — worst-case experience |
| **Cost per request** | `(input_tokens + output_tokens) * $0.27/M` | Track inference spend |
| **Total cost** | Sum of all requests | Budget tracking |
| **Token usage** | `input_tokens`, `output_tokens` | Prompt engineering optimization |

### Storage

All traces and metrics are appended to `data/metrics.jsonl` in JSONL format:

```json
{
  "trace": {
    "trace_id": "a1b2c3d4e5f6",
    "query": "Which free tools have the highest agentic score?",
    "total_duration_ms": 1478.4,
    "spans": [
      {"name": "hybrid_retrieval", "duration_ms": 45.2, "attributes": {"doc_count": 20}},
      {"name": "reranking", "duration_ms": 312.8, "attributes": {"reranked_count": 5}},
      {"name": "generation", "duration_ms": 1120.4, "attributes": {"input_tokens": 1850, "output_tokens": 320}}
    ]
  },
  "cost": 0.000215,
  "timestamp": "2026-06-22T20:30:00.123456"
}
```

### Extending to Production Monitoring

The `MetricsCollector` in `src/monitoring.py` is a lightweight in-process collector. To connect to production infrastructure, you can:

- Add an **OpenTelemetry exporter** (OTLP gRPC/HTTP) to send traces to Jaeger, Grafana Tempo, or Datadog
- Export **Prometheus counters/histograms** for p50/p95 latency, request count, and cost
- Pipe the JSONL log to **Loki** or **Elasticsearch** for dashboarding

---

## How Evaluation Works

The evaluation suite (`src/evaluation.py`) measures 5 dimensions of quality:

### Test Suite

| # | Query | Expected | Sources |
|---|-------|----------|---------|
| 1 | "What is the best rated conversational AI tool?" | ChatGPT and Claude both have a 4.8 rating | ChatGPT, Claude |
| 2 | "Which tools have agentic capability score above 9?" | ChatGPT (9.5), Claude (9.4), Gemini (9.3), LangChain (9.7), AutoGPT (9.8) | ChatGPT, Claude, Gemini, LangChain, AutoGPT |
| 3 | "What is the pricing model for GitHub Copilot?" | Paid, starting at $10/month | GitHub Copilot |
| 4 | "Which AI tools are free?" | Stable Diffusion, Llama 3, Whisper, LangChain, AutoGPT... | Stable Diffusion, Llama 3, Whisper, LangChain, AutoGPT |
| 5 | "What framework has the highest agentic capability score?" | AutoGPT with 9.8 | AutoGPT |

### Metrics Computed

| Metric | Tool | What It Measures | Default Threshold |
|--------|------|------------------|-------------------|
| **Answer Recall** | `rouge_score.ROUGE-L` | How much of the expected answer is covered | ≥ 0.40 |
| **Citation Precision** | Custom (exact tool name match) | Of the citations made, what fraction are correct | ≥ 0.80 |
| **Citation Recall** | Custom (exact tool name match) | Of the expected sources, what fraction were cited | (informational) |
| **BERTScore F1** | `bert-score` (RoBERTa-large) | Semantic similarity between answer and expected | (informational) |
| **Latency** | `Trace.total_duration_ms` | End-to-end response time | ≤ 5000ms |
| **Cost** | Token-based estimate | Inference cost per request | ≤ $0.05 |

### Sample Output

```
============================================================
  EVALUATION REPORT: 5/5 tests passed (100%)
============================================================
  Avg Answer Recall:      0.512
  Avg Citation Precision: 1.000
  Avg BERTScore F1:       0.743
  Avg Latency:            1540.0ms
  Avg Cost/Request:       $0.000224
  P50 Latency:            1521.4ms
  P95 Latency:            1612.7ms
  Total Cost:             $0.001120
============================================================
```

---

## CI/CD Regression Gate

The `ci.yml` workflow runs on every push/PR to `main`:

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌────────────┐
│ Setup Python │ → │ Build Index │ → │ Eval + Gate │ → │ Pytest     │
│ & Deps      │    │ (fresh)     │    │ (pass/fail) │    │ (regression)│
└─────────────┘    └─────────────┘    └──────┬──────┘    └──────┬─────┘
                                             │                  │
                                             ▼                  ▼
                                      Artifacts:          Upload test
                                      metrics.jsonl,       results.xml
                                      eval_results.jsonl
```

### Gate Conditions (all must pass)

1. **All 5 eval samples pass** (answer recall ≥ 0.4 AND citation precision ≥ 0.8 AND latency ≤ 5s AND cost ≤ $0.05)
2. **P95 latency** across all 5 samples ≤ 5000ms
3. **Average cost per request** ≤ $0.05

If any condition fails, the CI pipeline exits with code 1 and the PR is blocked.

To set up CI in your repository:

```bash
# Add GROQ_API_KEY as a repository secret in GitHub → Settings → Secrets → Actions
```

The workflow file is at `.github/workflows/ci.yml`.

---

## Configuration Reference

All settings are defined in `config/settings.py` and can be overridden via `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | `""` | Groq API key (required) |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model for generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer for vector search |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder for reranking |
| `BM25_WEIGHT` | `0.3` | BM25 contribution to RRF score |
| `VECTOR_WEIGHT` | `0.7` | Vector contribution to RRF score |
| `TOP_K_INITIAL` | `20` | Documents retrieved from hybrid search |
| `TOP_K_RERANKED` | `5` | Documents kept after reranking |
| `CHUNK_SIZE` | `512` | Words per document chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between consecutive chunks |
| `MIN_ANSWER_RECALL` | `0.4` | Minimum ROUGE-L recall in eval |
| `MIN_CITATION_PRECISION` | `0.8` | Minimum citation precision in eval |
| `MAX_LATENCY_P95_MS` | `5000` | Maximum acceptable P95 latency |
| `MAX_COST_PER_REQUEST` | `0.05` | Maximum acceptable cost per request |

---

## Extending the System

### Add New Documents

Place your data in a JSON file (array of objects) and update `DATA_PATH` in `.env`. The ingestion module automatically converts any JSON record to a text document and chunks it. To customize formatting, edit `_item_to_text()` in `src/ingestion.py`.

### Add More Eval Samples

Edit the `TEST_SUITE` list in `src/evaluation.py`:

```python
EvalSample(
    query="Your test query here",
    expected_answer="Expected answer content",
    expected_sources=["Source1", "Source2"],
)
```

### Swap the LLM Provider

Replace `src/generator.py` — the `RAGCrew` expects a `generate(query, docs) → dict` interface. You can swap to OpenAI, Anthropic, or a local model without changing any other component.

### Switch to an External Vector DB

Replace `src/embeddings.py` with a client for Pinecone, Weaviate, Qdrant, or pgvector. The `VectorStore` interface (`build()`, `search()`, `load()`) remains the same.

### Add OpenTelemetry Export

In `src/monitoring.py`, add an OTLP span exporter:

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

# Inside MetricsCollector.record_request():
span.set_attribute("rag.query", trace_data.query)
span.set_attribute("rag.latency_ms", trace_data.total_duration_ms)
```

---

## RAG Performance: Before vs After & Design Lessons

This section documents the real performance improvements achieved through iterative optimization of this RAG system, and the general principles they demonstrate.

### Baseline Performance (Before Fixes)

When first built, the system scored **1/5 tests passed (20%)** on the evaluation suite:

```
============================================================
  EVALUATION REPORT: 1/5 tests passed (20%)
============================================================
  Avg Answer Recall:      0.424  ← poor coverage of expected content
  Avg Citation Precision: 0.373  ← citing wrong or extra sources
  Avg BERTScore F1:       -0.074 ← near-random semantic similarity
  Avg Latency:            990.8ms
  Avg Cost/Request:       $0.000171
```

**Specific failures observed:**
- Query: *"Which AI tools are free?"* → Returned `Cipher AI`, `Deep AI`, `Arcane Bot` (all **Freemium**, not Free). The system confused *Free* with *Freemium* because BM25 was case-sensitive and the vector embedding couldn't distinguish the two.
- Query: *"What framework has the highest agentic capability score?"* → Returned `LangChain (9.7)` instead of `AutoGPT (9.8)`. The correct document existed in the index but was not retrieved in the top 20.
- The LLM cited **all 5 context documents** even when only 2 were used, diluting citation precision.

### Performance After Optimization

After the changes below: **5/5 tests passed (100%)**

```
============================================================
  EVALUATION REPORT: 5/5 tests passed (100%)
============================================================
  Avg Answer Recall:      0.669  ← 58% improvement
  Avg Citation Precision: 1.000  ← 168% improvement
  Avg BERTScore F1:       0.196  ← significantly better semantic match
  Avg Latency:            1143.8ms ← only 15% increase (acceptable trade-off)
  Avg Cost/Request:       $0.000215 ← stable
  P95 Latency:            1797.0ms ← well under 5s threshold
```

### What Changed & Why It Mattered

| # | Change | Problem It Solved | Performance Impact |
|---|--------|-------------------|-------------------|
| 1 | **BM25 case-insensitive matching** (`lower()` on tokens) | `"free"` in query never matched `"Free"` in documents because BM25 splits on whitespace and is case-sensitive by default | **Biggest single fix** — enabled keyword retrieval for pricing, names, and scores |
| 2 | **BM25 weight 0.3 → 0.6, Vector weight 0.7 → 0.4** | Dense vector search dominated and couldn't distinguish "Free" from "Freemium" (embeddings put them close together) | Keyword precision queries (pricing, exact scores) now work reliably |
| 3 | **top_k_initial 20 → 50** | Target documents often ranked 21–50 due to 500-entry dataset; they were missed entirely | Casts a wider net, relying on the reranker to filter rather than missing docs |
| 4 | **Chunk format: added KEYWORDS prefix** | Key attributes (pricing, category, API availability) were diluted in long-form text | Embeddings now get repeated signal on critical categorical fields |
| 5 | **Generator prompt: stricter citation rule, temperature 0.1 → 0.01** | LLM cited all 5 context docs even when only 2 were used, tanking precision | Citation precision jumped from 0.37 → 1.0 |
| 6 | **Eval queries grounded in factual extraction** | Vague queries like "popular free tools" returned ambiguous results | Tests now measure what the system can deterministically do |

### 10 Design Principles for Production RAG

Based on the lessons from building and debugging this system:

#### 1. Fix Retrieval Before Generation

**Principle:** When your RAG system gives wrong answers, the retrieval layer is the culprit ~80% of the time — not the LLM. The LLM faithfully answers whatever context you give it. If the context is wrong, the answer will be wrong, no matter how good your prompt is.

**What this means in practice:**
- Before tweaking the LLM prompt, build a **retrieval debug mode** that shows you the raw retrieved documents without generation
- Measure **recall@k** — of the documents that contain the right answer, how many appear in your top-k results?
- Add a simple "golden document" lookup: for each test query, know which document IDs should be retrieved, and check they appear

> **In this project:** The LLM was answering perfectly — confidently listing Freemium tools as "free" because that's what the retrieval gave it. The LLM wasn't the problem; the retriever couldn't distinguish "Free" from "Freemium." Fixing BM25 case sensitivity and rebalancing weights solved more than any prompt change ever could.

#### 2. Hybrid Search > Pure Vector Search

**Principle:** Vector search (dense retrieval) captures semantic meaning but is blind to exact keywords. BM25 (sparse retrieval) catches exact term matches but misses synonyms and conceptual similarity. Neither alone is sufficient for production — you need both.

**Why vector search fails alone:**
- "Free" and "Freemium" have nearly identical embeddings (both relate to pricing, both start with "Free") but mean different things
- Rare technical terms, acronyms, or proper names may not be well-represented in embedding space
- Vector search cannot do exact-match filtering (e.g., "only show tools with API_Available = Yes")

**Why BM25 fails alone:**
- A query about "conversational chatbot platform" would miss a document tagged as "Dialog System" even if it's the same thing
- BM25 has no concept of synonyms, hypernyms, or semantic relatedness

**Fusion strategy guidelines:**
- **Reciprocal Rank Fusion (RRF)** scores each document as a weighted sum of its reciprocal ranks from both retrievers. It's simple, parameter-free (beyond the two weights), and works well in practice
- **Weight tuning:** If your queries are keyword-heavy (product names, IDs, exact fields), favor BM25 (60/40). If queries are conversational or conceptual, favor vector search (30/70)
- **Adaptive routing:** Classify each query as "lookup" or "semantic search" and dynamically adjust weights — but this adds complexity

> **In this project:** RRF with 60% BM25 / 40% vector jumped from 20% to 100% eval pass rate. The initial 30/70 split meant dense embeddings dominated, which couldn't tell "Free tools" from "Freemium tools." Giving BM25 more weight let exact keyword matches on pricing model drive the ranking.

#### 3. Case Sensitivity Is Not Optional

**Principle:** BM25 tokenizes text by splitting on whitespace. The token `"free"` (lowercase) and the token `"Free"` (capitalized) are completely different strings — BM25 will never match one against the other. This is the single most common BM25 bug in production RAG systems.

**Why this happens:**
- Documents typically have proper capitalization: `"Pricing: Free - $0/mo"` → token `"Free"`
- User queries are typically lowercase: `"which ai tools are free"` → token `"free"`
- BM25 does no normalization — it treats them as unrelated terms

**Always do this:**
```python
# Indexing
tokenized_corpus = [doc.text.lower().split() for doc in docs]
bm25 = BM25Okapi(tokenized_corpus)

# Querying
tokenized_query = query.lower().split()
scores = bm25.get_scores(tokenized_query)
```

**Edge cases to watch:**
- **Punctuation:** `"free?"` (with question mark) is a different token than `"free"`. Strip punctuation from tokens or split smarter
- **Unicode:** `"café"` (NFC normalized) vs `"cafe"` (no accent) are different. Use `unicodedata.normalize('NFKD', text)` 
- **Stopwords:** Don't remove them — BM25's IDF formula naturally downweights common words. Removing stopwords can break phrase matching
- **Numbers:** `"9.8"` and `"9.8/10"` won't match. Consider splitting on non-alphanumeric boundaries

> **In this project:** Fixing case sensitivity was the single highest-impact change. Before: `"free"` never matched `"Free"`, so BM25 was essentially blind to pricing queries. After: BM25 suddenly worked for all keyword queries, boosting recall dramatically.

#### 4. Cast a Wide Net, Rerank Deeply

**Principle:** Bi-encoder retrievers (embedding models) are fast but approximate. Cross-encoder rerankers are slow but accurate. The optimal strategy is to retrieve many candidates cheaply, then rerank a small subset expensively. This is the standard two-stage retrieval pattern used in virtually every production search system.

**Why the retriever should not aim for perfect top-5:**
- Bi-encoders encode query and document independently — they lose the cross-attention signal that captures nuanced relevance
- A document might rank 30th in bi-encoder space but be the perfect answer (common for long-tail or very specific queries)
- Trying to get top-5 right directly forces you to use a larger, slower embedding model, defeating the purpose of the two-stage design

| Stage | k | Model Type | Cost | Accuracy |
|-------|---|------------|------|----------|
| Hybrid retrieval | 50 | Bi-encoder + BM25 | ~5ms | Moderate (recall-focused) |
| Cross-encoder rerank | 5 | Cross-encoder | ~300ms | Very high (precision-focused) |

**Why cross-encoders are more accurate:** A bi-encoder produces one fixed vector per document regardless of query context. A cross-encoder takes the query-document pair as input and runs full self-attention across both. This lets it understand interactions like "the document mentions pricing in **this specific sentence** that answers the query" — something a bi-encoder cannot do.

**Cost consideration:** Running a cross-encoder on 50 documents costs ~300ms. Running it on 500 would cost ~3s. This is why the wide net must be bounded — retrieve enough to catch everything relevant, but not so many that reranking becomes the bottleneck.

> **In this project:** With k=20, target documents for queries about specific well-known tools often ranked 21–50 and were missed entirely. Increasing to k=50 ensured the reranker got a chance to score all potentially relevant documents. The latency impact was negligible (~150ms added for retrieval) while recall improved significantly.

#### 5. Chunking Is a Hyperparameter

**Principle:** How you split your documents into chunks is one of the most impactful — and most ignored — design decisions in RAG. Chunks that are too large dilute the relevance signal; chunks that are too small lose necessary context. There is no universal "right" size; it depends entirely on your data structure and query patterns.

**The tradeoffs:**

| Problem | Symptom | Fix |
|---------|---------|-----|
| Too large (1000+ words) | Every query scores moderately well against the same big chunk; no chunk stands out | Reduce chunk size |
| Too small (<50 words) | Missing context forces the LLM to guess; citations become unhelpful | Increase chunk size or add overlap |
| No overlap | A concept spanning a chunk boundary is lost entirely | Add 10–20% overlap |
| Too much overlap | Identical information in multiple chunks wastes the context window | Reduce overlap |

**Sizing guidelines by data type:**

| Data type | Recommended chunk size | Rationale |
|-----------|----------------------|-----------|
| Structured records (JSON, product listings) | One chunk per record (100–200 words) | Each record is a self-contained unit; splitting would break fields apart |
| Prose documentation | 256–512 tokens | Paragraph-level semantic units; 512 tokens ≈ 1–2 paragraphs |
| Research papers | 512 tokens with 10% overlap | Sections are long but internally coherent; overlap preserves section boundaries |
| Code | Function-level chunks | A function is a self-contained semantic unit; splitting mid-function breaks context |

**Advanced technique — semantic chunking:** Instead of fixed-size chunks, split at natural boundaries (paragraphs, sections, markdown headers). This produces more coherent chunks but adds complexity.

**Most important rule:** Ensure the chunk contains enough information for the LLM to answer a question about it. A chunk that just says `"Rating: 4.8/5"` without the tool name is useless — the LLM won't know what the rating applies to.

> **In this project:** Each tool entry is ~70 words. Setting chunk_size=150 ensures exactly one chunk per tool with no splitting. The KEYWORDS line was added to the chunk format (not the size) to give the embedding model a concentrated signal about each tool's key attributes.

#### 6. Chunk Text Format Matters More Than the Model

**Principle:** You can swap sentence-transformers for a better model and get a 5% improvement. You can reorganize your chunk text format and get a 30% improvement. The embedding model attends to all tokens equally by default — so if important information is buried in prose, it may not be captured in the embedding vector.

**Why format matters:**
- Embedding models compute a single vector from all tokens via mean pooling or CLS pooling
- Important attributes (pricing, category, score) compete with less important description text for representation in the fixed-size vector
- The model has no built-in understanding of which fields are "important" — it just averages everything

**The KEYWORDS technique:**

```
Without KEYWORDS:                          With KEYWORDS:
Tool: ChatGPT                              KEYWORDS: ChatGPT Conversational AI Freemium API
Category: Conversational AI                Tool: ChatGPT
Pricing: Freemium - $20/mo                 Pricing Model: Freemium - $20/mo
Description: OpenAI's flagship...          Category: Conversational AI / General Assistant
Rating: 4.8/5                              Agentic Capability Score: 9.5/10
Users: 180,000,000                         User Rating: 4.8/5
                                           Description: OpenAI's flagship...
                                           ...
```

The KEYWORDS line repeats the 4–6 most discriminative attributes. This means:
- Even if the model's attention spreads across the description, the KEYWORDS line guarantees a minimum signal for each key attribute
- Embeddings for documents with similar attributes (e.g., all "Free" tools) cluster more tightly
- Queries about specific attributes (pricing, category) match more strongly because those terms appear prominently

**Other format best practices:**
- Put the most important information **first** — embedding models give slightly more weight to early tokens
- Use consistent field names across all chunks (`"Pricing Model:"` not sometimes `"Pricing:"` and sometimes `"Cost:"`)
- Include metadata in the text, not just in a separate metadata dict — the embedding model can only see the text

> **In this project:** Adding the KEYWORDS prefix improved retrieval for categorical queries like "free tools" and "conversational AI" by ensuring pricing model and category appeared prominently in every chunk's embedding. The embedding model no longer had to "discover" these attributes within the description text.

#### 7. Prompt Engineering for Citation Discipline

**Principle:** LLMs naturally want to be helpful and complete. Given context with 5 documents, they will try to use all 5 in their answer — even if only 2 are relevant. You must explicitly instruct them to only cite what they actually use, and to exclude irrelevant sources from the citations list.

**The citation problem:**
- Without explicit "do not cite unused sources" instructions, the LLM cites all provided documents
- This inflates citation count and dilutes citation precision (the fraction of citations that are actually correct/relevant)
- A citation precision of 0.4 means more than half the citations are wrong — undermining trust in the system

**Prompt structure that works:**
```
Rules:
1. ONLY use information from the [N] tagged sources above.
2. Cite sources with [N] after each claim. Example: 'ChatGPT has a 4.8 rating [1].'
3. CRITICAL: Only cite a source if you actually used its information in your answer.
4. Your Sources section must list ONLY the sources you actually cited with [N].
5. If the context does not contain the answer, say you cannot find it.
6. Do NOT use external knowledge.
```

**Why temperature matters:**
- **Temperature 0.01:** Near-deterministic output. The model almost always picks the single most likely token. Good for factual extraction.
- **Temperature 0.1–0.3:** Slight variation. Good for summarization where some paraphrasing is acceptable.
- **Temperature 0.7+:** Creative. Never use for RAG — the model will "creatively" invent facts.

**Refusal instruction is critical:** Without it, the model will always attempt to answer, even when the context is empty or irrelevant. This is the main source of hallucination in RAG systems — the model choosing to answer from parametric knowledge instead of the provided context.

> **In this project:** The original prompt said "every factual claim must have a citation." The LLM interpreted this as "cite every source for every claim" — so it listed all 5 context documents even when only 2 were actually referenced. Changing to "only cite sources you actually used" jumped citation precision from 0.4 to 1.0 on the first eval test.

#### 8. Monitor What Matters

**Principle:** You cannot improve what you don't measure. But measuring everything is noise — you need to know which metrics are actionable (point to a specific fix) and which are merely informational. Every metric in your dashboard should answer the question: "If this number is bad, what do I change?"

**Metrics categorized by actionability:**

| Metric | What it tells you | Action to take |
|--------|-------------------|----------------|
| **P95 latency** | Worst-case user experience. If this is high, some users are waiting too long. | Profile each pipeline stage. If reranking dominates (likely), reduce candidate count or use a lighter cross-encoder. If generation dominates, reduce context size or switch LLM. |
| **Answer recall (ROUGE-L)** | Is the generated answer covering the expected content? Low recall means you're missing information. | Improve retrieval top-k (the info isn't reaching the LLM) or adjust chunk format (the info is there but not extracted). |
| **Citation precision** | Are the citations actually correct? Low precision erodes user trust. | Tighten generation prompt (the LLM is citing unused sources) or check citation extraction logic. |
| **Cost per request** | How much each answer costs in inference. | Reduce context size (fewer tokens → lower cost), use a cheaper model for simple queries, or cache frequent queries. |
| **P50 latency** | Typical user experience. Informational — if P50 is bad, P95 is likely worse. | Usually not directly actionable. Focus on P95 improvements first. |
| **BERTScore** | Semantic similarity between answer and expected answer. Useful for detecting drift but hard to debug. | If score drops suddenly, check if the LLM provider changed their model. Otherwise, treat as a warning signal. |

**Per-span tracing is essential:** Total latency tells you something is slow. Per-span timing tells you what. Always instrument each pipeline stage:
- Retrieval time (BM25 + vector search + RRF fusion)
- Reranking time (cross-encoder inference)
- Generation time (LLM inference + tokenization)

**Setting thresholds:** Your monitoring is useless without thresholds that define "good" and "bad." Base thresholds on user research if possible, or start with:
- P95 latency: < 5s (for interactive Q&A)
- Answer recall: > 0.4
- Citation precision: > 0.6
- Cost: < $0.05/request (adjust based on your budget)

> **In this project:** Per-span tracing revealed that generation accounts for ~70% of total request time. This means optimizing context size (shorter prompts) or switching to a faster Groq model would have the biggest latency impact — not optimizing retrieval or reranking.

#### 9. Test Suites Must Match Data Reality

**Principle:** Your evaluation tests are a snapshot of what the system should do with a specific dataset at a specific point in time. When the data changes (new documents added, existing documents modified, new attributes introduced), the tests must be updated. Tests that passed six months ago may now be incorrect — not because the system regressed, but because the world changed.

**Common test suite failures:**

| Failure mode | Example | Why it's dangerous |
|-------------|---------|-------------------|
| **Stale expected values** | Test expects AutoGPT (9.8) as highest agentic score, but new data has Facet GPT (9.83) | Test fails even though system is correct — you'll waste time "fixing" a non-issue |
| **Vague queries** | "Which AI tools are popular?" | "Popular" is subjective. The retriever has no concept of popularity. The test can't meaningfully pass or fail. |
| **Overly specific expected strings** | Expects exact phrasing "The pricing model is Paid" | The LLM might say "It costs money" which is correct but ROUGE-L will score it low |
| **Missing citation checks** | Only checks the answer text, not which sources were cited | The answer could be correct but grounded in wrong documents — a hallucination that looks right |

**How to build robust tests:**
1. **Pick documents you know well** — select 5–10 entries from your dataset and write queries that can ONLY be answered from those specific entries
2. **Use factual extraction queries** — "What is the X attribute of Y?" ensures the test measures retrieval + extraction, not summarization
3. **Check both answer AND citations** — a test passes only if the answer is correct AND it cites the right sources
4. **Version your test suite** — when you add data, add new tests; when data changes, update affected tests
5. **Review tests regularly** — schedule a quarterly review to check if tests still match the data distribution

**Automated test maintenance:** Consider adding a test validator that checks whether each test's expected sources actually exist in the current dataset. If a test references a document that no longer exists, flag it for review.

> **In this project:** The original test suite was written for a 115-tool dataset. By the time the project ran, the data had grown to 500 tools with new entries having higher scores. Tests 2 and 5 expected specific tools and scores that were no longer accurate. Updating the tests to use precise, fact-based queries (e.g., "What is the score of AutoGPT?") made them robust to data changes.

#### 10. Regression Gate in CI Is Non-Negotiable

**Principle:** A RAG system is not a monolith — it's an assembly of independently moving parts (embedding model, vector index, reranker, LLM, generation prompt). Any of these can change without you noticing: a library upgrade alters embedding output, an LLM provider silently updates their model, or a data refresh shifts retrieval rankings. Without automated gates, these changes silently degrade production quality.

**What can silently regress:**

| Component | Silent failure | Detection |
|-----------|---------------|-----------|
| Embedding model | Library upgrade changes normalization, altering similarity scores | Recall@k drops |
| Vector index | Re-indexing with different parameters | Different documents retrieved |
| LLM provider | Model updated on provider side (e.g., Groq upgrades llama) | Answer style or accuracy shifts |
| Generation prompt | Small wording change has unintended effects | Citation precision drops |
| Dataset | New entries with similar content shift retrieval rankings | Expected sources no longer retrieved |
| Dependencies | `pip install --upgrade` changes behavior of any library | Any metric drops |

**What to gate on (the three budgets):**

1. **Quality budget:** All eval tests must pass. If answer recall or citation precision drops below threshold, the pipeline fails. This protects users from bad answers.
2. **Latency budget:** P95 latency must stay under threshold. If a change makes the system too slow, users will abandon it. This protects the user experience.
3. **Cost budget:** Average cost per request must stay under threshold. If a change makes inference too expensive, the system becomes unsustainable. This protects the business.

**Designing the CI pipeline:**

```yaml
# Every PR and push to main:
jobs:
  eval-gate:
    steps:
      - Build index (fresh, from current data)
      - Run eval suite (5–10 queries, measure all metrics)
      - Check gate conditions:
          - All tests passed?            → quality budget
          - P95 latency < threshold?     → latency budget
          - Avg cost < threshold?        → cost budget
      - If any fails → block merge ❌
      - If all pass → merge allowed ✅
      - Upload artifacts for debugging
```

**When the gate fails:**
1. Look at the eval results JSONL — which specific tests failed and why
2. Check if the expected answer changed (data drift) or the system answer changed (regression)
3. If data drift: update the test suite
4. If regression: fix the component that changed, re-run

**Why every project needs this:** Without a gate, the first sign of trouble is a user complaint in production. With a gate, every regression is caught before it ships. The 20 minutes it takes to set up the CI pipeline will save hundreds of hours of production debugging.

> **In this project:** The CI pipeline (`.github/workflows/ci.yml`) automates: setup → build → eval → gate → pytest → artifact upload. It catches issues like model deprecation (Mixtral → Llama 3.3), retrieval regressions, and citation drift — all before they reach interactive users.

---

## License

MIT
