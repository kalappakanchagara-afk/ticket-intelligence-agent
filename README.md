# Ticket Intelligence & Bounded SRE Root Cause Analysis (RCA) Agent

An end-to-end operational AI platform that ingests messy IT service-desk tickets, infrastructure change logs, and microservice dependency graphs into a clean relational store (`SQLite` / `PostgreSQL`), powers citation-grounded **Hybrid RAG** Q&A (`BAAI/bge-small-en-v1.5` + `Okapi BM25` RRF), and runs a bounded **4-Node LangGraph SRE RCA Agent** (`openai/gpt-oss-120b` / `gpt-oss-20b`) to diagnose multi-hop outages or safely escalate out-of-scope incidents.

---

## 1. Key Capabilities & Evaluation Highlights

* **Non-Destructive ETL & Master Data Hygiene:** Deduplicates and quarantines duplicate rows (`714` raw $\rightarrow$ `700` clean primary tickets + `14` quarantined duplicates), resolves malformed service names (`paymnts-api`, `cart-servce`) via a 3-tier MDM funnel, interpolates missing timestamps with lineage flags, tags low-signal stub resolutions (`done`, `fixed`), and writes `data/processed/data_quality_log.md`.
* **Dual-Index Hybrid RAG (`97.50%` Answer Correctness):** Combines metadata pre-filtering (`affected_service`, `priority`, `category`, `resolution_quality`, `created_at_ts`, `related_change_id`) with dense cosine search (`BAAI/bge-small-en-v1.5`, 384d CPU), `Okapi BM25` lexical scoring, weighted Reciprocal Rank Fusion (`0.7` dense / `0.3` sparse), optional `ms-marco-MiniLM-L-6-v2` cross-encoder re-ranking, and authoritative SQL hydration—achieving **95.00% Recall@5**, **0.9167 MRR**, and **1.0000 Citation Precision**.
* **Bounded 4-Node LangGraph RCA Agent (`100%` Adjusted In-Scope Accuracy):** Separates deterministic Step-1 ticket hydration (`fetch_initial_ticket`), tool-bound reasoning (`investigate_reasoner`), fault-tolerant tool execution (`execute_tools`, `max_tool_calls=6`, `recursion_limit=17`), and unbound Pydantic JSON synthesis (`synthesize_verdict`) with structural `ToolMessage` citation verification and two-signal corroboration guardrails—solving **16/16** in-scope incidents across `RC-01`..`RC-08` in **3.00 average tool calls**.

---

## 2. Repository Structure

```text
ticket-intelligence-agent/
├── config.yaml                     # Runtime config (seed, paths, cleaning maps, models, retrieval)
├── .env.example                    # Environment variables (GROQ_API_KEY, OPENAI_API_KEY, DATABASE_URL)
├── requirements.txt                # Python 3.12 dependencies
├── README.md                       # Project overview, architecture & quick-start guide
├── RUNBOOK.md                      # Step-by-step operational & interactive demo runbook
├── data/
│   ├── raw/                        # Raw Excel workbooks (tickets.xlsx, changes_and_assets.xlsx)
│   ├── eval/                       # Isolated ground truth (answer_key.csv, rag_eval_set.json)
│   └── processed/                  # tickets.db, ChromaDB vectorstore/, data_quality_log.md
├── docs/                           # Design notes, schema specs, sample agent logs & walkthrough deck
├── logs/                           # Per-run JSON audit traces (logs/rca_runs/) & JSONL checkpoints
└── src/
    ├── core/
    │   ├── config.py               # Typed Pydantic + dataclass YAML/.env config loader
    │   └── logger.py               # Centralized structured logging
    ├── data/
    │   ├── scenarios.py            # 13-service catalog, 10 RCA scenarios (RC-01..10), 2 decoys & noise
    │   ├── generator.py            # Deterministic synthetic dataset generator (seed=42)
    │   └── validator.py            # 6-gate dataset integrity & zero-leakage validator
    ├── ingestion/
    │   ├── schema.py               # Dialect-neutral SQLAlchemy Core DDL (SQLite / PostgreSQL)
    │   └── pipeline.py             # Config-driven ETL pipeline & Data-Quality Log generator
    ├── rag/
    │   ├── indexer.py              # SHA-256 incremental, quality-gated ChromaDB vector indexer
    │   ├── retriever.py            # Metadata-filtered Dense + BM25 RRF + Cross-Encoder retriever
    │   ├── cli.py                  # Self-querying RAG Q&A assistant with [INC-XXXXXX] citations
    │   └── benchmark.py            # Retrieval strategy comparison (dense vs. hybrid vs. hybrid_rerank)
    ├── agent/
    │   ├── tools.py                # 5 read-only Pydantic-validated SQLite + Hybrid RAG diagnostic tools
    │   ├── rca_agent.py            # Bounded 4-node LangGraph RCA workflow & structural citation gate
    │   └── cli.py                  # Interactive SRE RCA REPL with /trace, /json & /budget commands
    └── eval/
        └── rca_eval.py             # Stratified RCA evaluation harness (accuracy, CBW rate, escalation)
```

---

## 3. Prerequisites & Setup

### 3.1 Create Virtual Environment & Install Dependencies
Requires **Python 3.11+** (tested on Python 3.12):

```bash
git clone <your-repo-url>
cd ticket-intelligence-agent

python3.12 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3.2 Configure Environment Variables
Copy `.env.example` to `.env` and configure your LLM API key (and optional production `DATABASE_URL`):

```bash
cp .env.example .env
# Edit .env and set:
# GROQ_API_KEY=your_groq_api_key_here
# OPENAI_API_KEY=your_openai_key_here      # Optional if llm.provider="openai"
# DATABASE_URL=postgresql+psycopg2://...   # Optional production database override
```

---

## 4. End-to-End Quick Start

### One-Command Full Pipeline Build & Sample Diagnosis
```bash
python3.12 -m src.data.generator && \
python3.12 -m src.data.validator && \
python3.12 -m src.ingestion.pipeline && \
python3.12 -m src.rag.indexer --rebuild && \
python3.12 -m src.agent.rca_agent --ticket INC-000353
```

### Stage-by-Stage Execution

1. **Generate & Validate Synthetic Corpus (Tasks 1):**
   ```bash
   python3.12 -m src.data.generator
   python3.12 -m src.data.validator
   ```
2. **Clean, Deduplicate & Load SQLite Database (Task 2):**
   ```bash
   python3.12 -m src.ingestion.pipeline
   ```
   *Outputs `data/processed/tickets.db` (`5` tables: `service_catalog`, `change_log`, `tickets`, `duplicate_tickets`, `tickets_enriched`) and `data/processed/data_quality_log.md`.*
3. **Build Vector Index & Query Hybrid RAG (Tasks 3–4):**
   ```bash
   python3.12 -m src.rag.indexer --rebuild
   python3.12 -m src.rag.retriever --query "CHG-0004 upstream orders-db" --strategy hybrid
   python3.12 -m src.rag.cli -q "What caused the downstream cascading failures after CHG-0004, and how was it fixed?"
   ```
4. **Run Bounded LangGraph SRE RCA Agent (Tasks 5–7):**
   ```bash
   # Single-shot diagnosis (diagnosable upstream cascade RC-06)
   python3.12 -m src.agent.rca_agent --ticket INC-000353

   # Single-shot escalation check (out-of-scope intermittent latency RC-09)
   python3.12 -m src.agent.rca_agent --ticket INC-000043

   # Interactive SRE REPL with step-by-step /trace audit inspection
   python3.12 -m src.agent.cli
   ```
5. **Run Evaluation Benchmarks (Tasks 4 & 6):**
   ```bash
   python3.12 -m src.rag.benchmark --output data/eval/rag_benchmark.json
   python3.12 -m src.eval.rca_eval
   ```

*(See **`RUNBOOK.md`** for a full list of tested queries, REPL commands, and troubleshooting tips.)*

---

## 5. Architecture & Design Decisions

```text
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

* **Why `BAAI/bge-small-en-v1.5` + Okapi BM25 RRF:** `bge-small-en-v1.5` (33.4M params, ~133 MB, 384d) runs locally on CPU in single-digit milliseconds without GPU dependencies, while Okapi BM25 and `ms-marco-MiniLM-L-6-v2` reranking preserve exact incident codes (`x509`, `403`, `NXDOMAIN`, `CHG-0004`).
* **Why `openai/gpt-oss-120b` & `gpt-oss-20b`:** Apache 2.0 Mixture-of-Experts models activating `5.1B` / `3.6B` parameters per token with `131K` context—delivering strong tool-calling accuracy on Groq LPUs during development while remaining self-hostable in private enterprise VPCs.
* **Why LangGraph Over Standard ReAct:** Enables deterministic Step-1 ticket hydration (`0` wasted LLM turns), split bound (`investigate_reasoner`) vs. unbound (`synthesize_verdict`) model calls to avoid JSON schema collisions, a hard `max_tool_calls = 6` ceiling, and a deterministic structural citation gate.

---

## 6. Enterprise Production Roadmap

For deployment against live enterprise ticketing systems (ServiceNow, Jira Service Management, PagerDuty), the architecture extends to:
1. **Authenticated FastAPI Gateway & Per-Tool Token Propagation:** OAuth2/JWT bearer validation at ingress passing user tokens into every tool (`InjectedToolArg`) to enforce row-level **`tenant_id`** and **`user_id` / RBAC** isolation across PostgreSQL and `pgvector`/Qdrant.
2. **Tenant-Isolated Two-Tier Caching:** Exact Redis caching paired with a `tenant_id`-partitioned semantic cache (`BAAI/bge-small-en-v1.5`, cosine `>= 0.92`) to eliminate redundant LLM calls with zero cross-tenant leakage.
3. **Role-Based Agents & Complexity Routing:** Routing routine L1 queries to a smaller, faster model/agent (`gpt-oss-20b`) and escalating multi-hop infrastructure cascades to `gpt-oss-120b` (L2/L3 SRE Agent).
4. **RAG-Based Dynamic Tool Retrieval:** Embedding tool signatures and docstrings so that as integrations scale to 50–200+ enterprise tools, only the Top-$K$ semantically matched, RBAC-authorized tools are bound per request.
5. **Ingress Guardrails & PII Redaction:** Screening requests with **Llama Prompt Guard 2** against prompt injection and scrubbing PII/credentials via **Microsoft Presidio** prior to caching, embedding, or LLM inference.