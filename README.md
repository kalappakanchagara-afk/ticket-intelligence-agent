# Ticket Intelligence & Bounded SRE Root Cause Analysis (RCA) Agent

An end-to-end operational AI platform that ingests messy IT service-desk tickets, infrastructure change logs, and microservice dependency graphs into a clean relational store (`SQLite` / `PostgreSQL`), powers citation-grounded **Hybrid RAG** Q&A (`BAAI/bge-small-en-v1.5` + `Okapi BM25` RRF), and runs a bounded **4-Node LangGraph SRE RCA Agent** (`openai/gpt-oss-120b` / `gpt-oss-20b`) to diagnose multi-hop outages or safely escalate out-of-scope incidents.

## 1. Repository & Documentation Map

All architecture notes, database specifications, operational runbooks, and sample audit logs live inside `docs/`:

| Document / Path | Description | 
| ----- | ----- | 
| **`docs/operation_runbook`** | Step-by-step operational & interactive demo runbook with tested queries and CLI commands. | 
| **`docs/database_schema_design.md`** | Entity-Relationship design, 5-table relational schema (`tickets`, `service_catalog`, `change_log`, `duplicate_tickets`, `tickets_enriched`), and ground-truth isolation rules. | 
| **`docs/etl_pipeline_notes.md`** | ETL design rationale, SQLAlchemy Core architecture, and 6-pass data hygiene walkthrough. | 
| **`docs/prompt_log.md`** | Iterative, constraint-driven prompting log used across development. | 
| **`docs/sample_agent_logs/`** | Curated sample of RCA run traces showing step-by-step tool calls, arguments, and reasoning. | 
| **`data/processed/data_quality_log.md`** | *(Generated on ETL run)* Automated audit report logging exact defect counts, sample ticket IDs, and remediation actions. | 

## 2. Project Structure

```
ticket-intelligence-agent/
├── .env.example                    # Environment overrides (GROQ_API_KEY, OPENAI_API_KEY, DATABASE_URL)
├── .gitignore                      # Ignores .env, .venv, logs/, tickets.db & ChromaDB vectorstore
├── config.yaml                     # Runtime config (seed, paths, cleaning maps, models, retrieval)
├── README.md                       # Project overview, architecture & quick-start guide
├── requirements.txt                # Python 3.12 dependencies
├── data/
│   ├── eval/                       # Isolated ground truth (answer_key.csv, rag_eval_set.json)
│   ├── processed/                  # tickets.db, vectorstore/, data_quality_log.md
│   └── raw/                        # Raw Excel workbooks (tickets.xlsx, changes_and_assets.xlsx)
├── docs/
│   ├── RUNBOOK.md                  # Operational runbook & tested demo commands
│   ├── database_schema_design.md   # Relational schema specification
│   ├── etl_pipeline_notes.md       # ETL hygiene & architectural notes
│   ├── prompt_log.md               # Development prompt log
│   └── sample_agent_logs/          # Curated RCA run traces (*.json)
├── logs/                           # Local per-run JSON traces (logs/rca_runs/) & audit logs
└── src/
    ├── __init__.py
    ├── agent/
    │   ├── __init__.py
    │   ├── cli.py                  # Interactive SRE RCA REPL with /trace, /json & /budget commands
    │   ├── rca_agent.py            # Bounded 4-node LangGraph RCA workflow & structural citation gate
    │   └── tools.py                # 5 read-only Pydantic-validated SQLite + Hybrid RAG diagnostic tools
    ├── core/
    │   ├── __init__.py
    │   ├── config.py               # Typed Pydantic + dataclass YAML/.env config loader
    │   ├── embedding_factory.py    # Configurable embedding model factory
    │   ├── llm_factory.py          # Configurable LLM provider factory (Groq / OpenAI / Ollama)
    │   ├── logger.py               # Centralized structured logging
    │   └── vectorstore_factory.py  # Configurable vector store factory (Chroma / FAISS)
    ├── data/
    │   ├── __init__.py
    │   ├── generator.py            # Deterministic synthetic dataset generator (seed=42)
    │   ├── scenarios.py            # 13-service catalog, 10 RCA scenarios (RC-01..10), 2 decoys & noise
    │   └── validator.py            # 6-gate dataset integrity & zero-leakage validator
    ├── eval/
    │   ├── __init__.py
    │   ├── build_rag_eval_set.py   # Stratified 20+ question RAG evaluation set builder
    │   ├── rag_eval.py             # End-to-end RAG evaluation harness (correctness, Recall@5, citations)
    │   └── rca_eval.py             # Stratified RCA evaluation harness (accuracy, CBW rate, escalation)
    └── ingestion/
        ├── pipeline.py             # Config-driven ETL pipeline & Data-Quality Log generator
        └── schema.py               # Dialect-neutral SQLAlchemy Core DDL (SQLite / PostgreSQL)
    └── rag/
        ├── __init__.py
        ├── benchmark.py            # Retrieval strategy comparison (dense vs. hybrid vs. hybrid_rerank)
        ├── cli.py                  # Self-querying RAG Q&A assistant with [INC-XXXXXX] citations
        ├── indexer.py              # SHA-256 incremental, quality-gated ChromaDB vector indexer
        └── retriever.py            # Metadata-filtered Dense + BM25 RRF + Cross-Encoder retriever

```

## 3. Prerequisites & Setup

### 3.1 Create Virtual Environment & Install Dependencies

Requires **Python 3.11+** (tested on Python 3.12):

```
git clone <your-repo-url>
cd ticket-intelligence-agent

python3.12 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

```

### 3.2 Configure Environment Variables

Copy `.env.example` to `.env` and configure your LLM API key (and optional production `DATABASE_URL`):

```
cp .env.example .env
# Edit .env and set:
# GROQ_API_KEY=your_groq_api_key_here
# OPENAI_API_KEY=your_openai_key_here      # Optional if llm.provider="openai"
# DATABASE_URL=postgresql+psycopg2://...   # Optional production database override

```

## 4. End-to-End Execution Guide

### One-Command Full Pipeline Build & Sample Diagnosis

```
python3.12 -m src.data.generator && \
python3.12 -m src.data.validator && \
python3.12 -m src.ingestion.pipeline && \
python3.12 -m src.rag.indexer --rebuild && \
python3.12 -m src.agent.rca_agent --ticket INC-000353

```

### Stage-by-Stage Execution

1. **Generate & Validate Synthetic Corpus (Task 1):**

   ```
   python3.12 -m src.data.generator
   python3.12 -m src.data.validator
   
   ```

2. **Clean, Deduplicate & Load SQLite Database (Task 2):**

   ```
   python3.12 -m src.ingestion.pipeline
   
   ```

   *Outputs `data/processed/tickets.db` (`5` tables: `service_catalog`, `change_log`, `tickets`, `duplicate_tickets`, `tickets_enriched`) and `data/processed/data_quality_log.md`.*

3. **Build Vector Index & Query Hybrid RAG (Tasks 3–4):**

   ```
   python3.12 -m src.rag.indexer --rebuild
   python3.12 -m src.rag.retriever --query "CHG-0004 upstream orders-db" --strategy hybrid
   python3.12 -m src.rag.cli -q "What caused the downstream cascading failures after CHG-0004, and how was it fixed?"
   
   ```

4. **Run Bounded LangGraph SRE RCA Agent (Tasks 5–7):**

   ```
   # Single-shot diagnosis (diagnosable upstream cascade RC-06)
   python3.12 -m src.agent.rca_agent --ticket INC-000353
   
   # Single-shot escalation check (out-of-scope intermittent latency RC-09)
   python3.12 -m src.agent.rca_agent --ticket INC-000043
   
   # Interactive SRE REPL with step-by-step /trace audit inspection
   python3.12 -m src.agent.cli
   
   ```

5. **Run Evaluation Benchmarks (Tasks 4 & 6):**

   ```
   python3.12 -m src.rag.benchmark --output data/eval/rag_benchmark.json
   python3.12 -m src.eval.build_rag_eval_set
   python3.12 -m src.eval.rag_eval
   python3.12 -m src.eval.rca_eval
   
   ```

*(See **`docs/RUNBOOK.md`** for a full list of tested queries, REPL commands, and troubleshooting tips.)*

## 5. Architecture & Evaluation Highlights

```
[Excel Raw Files] -> [ETL Pipeline (SQLAlchemy)] -> [SQLite: tickets_enriched, change_log, service_catalog]
                                                            │
                        ┌───────────────────────────────────┴───────────────────────────────────┐
                        ▼                                                                       ▼
        [Dual-Index Hybrid RAG (Tasks 2-4)]                                     [4-Node LangGraph Agent (Tasks 5-7)]
        • ChromaDB + BAAI/bge-small-en-v1.5 (384d)                              • Node 1: fetch_initial_ticket (SQL)
        • Okapi BM25 + metadata pre-filtering                                   • Node 2: investigate_reasoner (MoE LLM)
        • Weighted RRF + MiniLM Cross-Encoder                                   • Node 3: execute_tools (5 tools, <=6 calls)
        • Grounded [INC-XXXXXX] Q&A CLI                                         • Node 4: synthesize_verdict (Pydantic + Gate)

```

* **Hybrid RAG (`97.50%` Answer Correctness):** Combines metadata pre-filtering with dense cosine similarity (`BAAI/bge-small-en-v1.5`, 384d CPU), `Okapi BM25`, weighted Reciprocal Rank Fusion (`0.7` dense / `0.3` sparse), optional `ms-marco-MiniLM-L-6-v2` cross-encoder re-ranking, and SQLite hydration—achieving **95.00% Recall@5**, **0.9167 MRR**, and **1.0000 Citation Precision**.

* **Bounded LangGraph RCA Agent (`100%` Adjusted In-Scope Accuracy):** Uses deterministic Step-1 ticket hydration, split bound (`investigate_reasoner`) vs. unbound (`synthesize_verdict`) LLM calls, a hard `max_tool_calls = 6` ceiling, and a deterministic `ToolMessage` citation & two-signal corroboration gate—solving **16/16** in-scope incidents across `RC-01`..`RC-08` in **3.00 average tool calls**.

## 6. Enterprise Production Roadmap

For deployment against live enterprise ticketing systems (ServiceNow, Jira Service Management, PagerDuty), the architecture extends to:

1. **Authenticated FastAPI Gateway & Per-Tool Token Propagation:** OAuth2/JWT bearer validation at ingress passing user tokens into every tool (`InjectedToolArg`) to enforce row-level **`tenant_id`** and **`user_id` / RBAC** isolation across PostgreSQL and `pgvector`/Qdrant.

2. **Tenant-Isolated Two-Tier Caching:** Exact Redis caching paired with a `tenant_id`-partitioned semantic cache (`BAAI/bge-small-en-v1.5`, cosine `>= 0.92`) to eliminate redundant LLM calls with zero cross-tenant leakage.

3. **Role-Based Agents & Complexity Routing:** Routing routine L1 queries to a smaller, faster model/agent (`gpt-oss-20b`) and escalating multi-hop infrastructure cascades to `gpt-oss-120b` (L2/L3 SRE Agent).

4. **RAG-Based Dynamic Tool Retrieval:** Embedding tool signatures and docstrings so that as integrations scale to 50–200+ enterprise tools, only the Top-$K$ semantically matched, RBAC-authorized tools are bound per request.

5. **Ingress Guardrails & PII Redaction:** Screening requests with **Llama Prompt Guard 2** against prompt injection and scrubbing PII/credentials via **Microsoft Presidio** prior to caching, embedding, or LLM inference.